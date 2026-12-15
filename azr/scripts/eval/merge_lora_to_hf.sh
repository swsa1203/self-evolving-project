#!/usr/bin/env bash
#SBATCH --job-name=videoazr-merge-8b
#SBATCH --partition=batch_vll
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
# ^ No --nodelist: this job wants no GPU and touches nothing node-local -- it
#   reads checkpoint shards and writes the merged model, both on NAS. Pinning it
#   to the training node (a leftover from the retired sbatch_train.sh) only made it queue
#   behind whatever was on that one node.
#   48G, not the old 200G: that was an 8B-era guess. Measured MaxRSS for the 2B
#   merge is 10.1G (job 181869), and both stages are torch.load + a matmul-free
#   fold, so peak scales with one model copy. An 8B merge needs this raised.
#SBATCH --time=04:00:00
#SBATCH --output=/data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH --error=/data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
# ^ fallback only (was /tmp, which a compute node discards after the job): the real log path comes from the caller's sbatch --output.
#
# Turn the newest verl checkpoint into a plain HF model directory that any
# evaluation harness can `from_pretrained` with no knowledge of verl or LoRA.
#
# Two stages, because verl's model_merger deliberately does NOT fold LoRA:
#   1. verl.model_merger  : fsdp rank shards -> HF base weights in MERGE_TMP,
#                           with the adapter split out to MERGE_TMP/lora_adapter
#   2. peft merge_and_unload : base + adapter -> single merged model in OUT_DIR
# Tokenizer/processor files are copied from the BASE snapshot because the
# checkpoint's huggingface/ dir carries no preprocessor_config.json.
#
# Runs on CPU only (gpu:0): both stages are torch.load + matmul-free folds.
# OUT_DIR is the stable path the MoDirect eval configs point at; it is written
# last and atomically (tmp name + mv), so a half-finished merge can never be
# picked up by a dependent eval job.
set -xeuo pipefail

export PATH=/data/lwi2765/anaconda3/envs/videoazr/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Spool copy -> checkout root must arrive via the environment (the caller's --export).
WT="${VIDEOAZR_ROOT:?set VIDEOAZR_ROOT to the checkout root (sbatch --export=VIDEOAZR_ROOT=...)}"
source "${WT}/azr/scripts/env.sh"   # the ONE place PYTHONPATH is assembled

CKPTS_DIR=${CKPTS_DIR:?set CKPTS_DIR to the checkpoint root of the run}
BASE_SNAPSHOT=${BASE_SNAPSHOT:-/data/mreraser/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b}
OUT_DIR=${OUT_DIR:-${CKPTS_DIR}/merged_hf}

# STEP can be overridden to merge an earlier save (e.g. STEP=25 for a
# forgetting curve); default is the newest checkpoint.
STEP=${STEP:-$(cat "${CKPTS_DIR}/latest_checkpointed_iteration.txt")}
ACTOR_DIR="${CKPTS_DIR}/global_step_${STEP}/actor"
MERGE_TMP="${CKPTS_DIR}/merge_tmp_step_${STEP}"

echo "Merging global_step_${STEP} from ${ACTOR_DIR}"
rm -rf "${MERGE_TMP}" "${OUT_DIR}.tmp"

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${ACTOR_DIR}" \
    --target_dir "${MERGE_TMP}"

python - "$MERGE_TMP" "$OUT_DIR.tmp" <<'PYEOF'
import shutil, sys
import torch
from transformers import AutoModelForImageTextToText

merge_tmp, out_dir = sys.argv[1], sys.argv[2]
base = AutoModelForImageTextToText.from_pretrained(
    merge_tmp, dtype=torch.bfloat16, device_map="cpu")
adapter = f"{merge_tmp}/lora_adapter"
try:
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, adapter)
    model = model.merge_and_unload()
    print("LoRA adapter folded into base weights")
except FileNotFoundError:
    # LORA_RANK=0 full-finetune checkpoints have no adapter; base IS the model.
    model = base
    print("No lora_adapter found; saving base weights as-is")
model.save_pretrained(out_dir, safe_serialization=True)
PYEOF

# The eval harness loads with AutoProcessor; those files live only in the base
# snapshot, not in the checkpoint.
for f in "${BASE_SNAPSHOT}"/*.json "${BASE_SNAPSHOT}"/*.jinja "${BASE_SNAPSHOT}"/tokenizer* "${BASE_SNAPSHOT}"/merges.txt "${BASE_SNAPSHOT}"/vocab.json; do
    name=$(basename "$f")
    case "$name" in
        # The base's shard index names model-0000X files that do not exist
        # here (save_pretrained wrote one model.safetensors); copying it makes
        # from_pretrained chase the missing shards. README is just noise.
        *safetensors.index.json|README*) continue ;;
    esac
    # never clobber what save_pretrained wrote (weights)
    [ -e "${OUT_DIR}.tmp/${name}" ] || cp "$f" "${OUT_DIR}.tmp/${name}" 2>/dev/null || true
done

# config.json comes from the BASE snapshot, clobbering the one save_pretrained
# wrote. This env's transformers (5.5.3) writes the new config schema
# (rope_parameters); the eval env's older transformers expects rope_scaling and
# dies on the new form ('NoneType' object has no attribute 'get' -- the first
# 4-node eval round, jobs 181333-6, failed exactly there). The weights are
# schema-independent (identical 750 tensor names either way, verified), and the
# base config describes this architecture in the oldest dialect every consumer
# understands. The load check below runs with the NEW transformers, so it
# proves the base config is forward-compatible too.
cp "${BASE_SNAPSHOT}/config.json" "${OUT_DIR}.tmp/config.json"

# Prove the directory is loadable exactly the way the eval harness loads it,
# BEFORE it is published: the dependent eval jobs only run if this exits 0.
python - "$OUT_DIR.tmp" <<'PYEOF'
import sys
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

out_dir = sys.argv[1]
AutoProcessor.from_pretrained(out_dir, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(
    out_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True)
# Not a size gate for one particular model -- the 8B-shaped `> 8e9` version
# of this line failed the perfectly good 2B merge. What it must catch is a
# directory that loads as an empty or skeletal shell.
n = sum(p.numel() for p in model.parameters())
assert n > 1e9, f"merged model has only {n} params"
print(f"Load check passed: {n/1e9:.2f}B params, processor OK")
PYEOF

rm -rf "${OUT_DIR}" "${MERGE_TMP}"
mv "${OUT_DIR}.tmp" "${OUT_DIR}"
echo "Merged model ready at ${OUT_DIR} (from global_step_${STEP})"
