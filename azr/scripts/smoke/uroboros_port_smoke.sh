#!/usr/bin/bash
#SBATCH -J uroport-smoke
#SBATCH --gres=gpu:5
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=280G
#SBATCH -p batch_vll
#SBATCH --exclude=vll1,vll7
#SBATCH -t 03:00:00
#SBATCH -o /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH -e /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
# uroboros 접목분(2026-09-20) GPU 스모크 — ARM 2 설정 그대로 2스텝.
#
#   sbatch azr/scripts/smoke/uroboros_port_smoke.sh
#
# CPU 테스트(azr/tests/test_uroboros_port.py)와 드라이런은 배선만 본다. 아래 넷은 여기서만 확인된다:
#   (a) 트림된 propose/solve 서브배치가 pad_align 뒤 실제 old_log_prob·update 를 통과하는가
#       -> 스텝 1 joint/actor/ppo_kl ≈ 0 (step-1 가드가 |kl|>0.1 이면 스스로 죽는다),
#          motion/tokens/{propose,solve}/kept_fraction < 1
#   (b) 역할별 max_tokens 가 vLLM 에서 실제로 자르는가 -> motion/tokens/solve/response <= 32,
#       motion/solve_length_exceeded 가 0~1 사이의 값으로 기록
#   (c) 런 중 어댑터 저장 -> <ckpt>/adapters/checkpoint-step-000001/{adapter_model.bin,adapter_metadata.json}
#       그리고 그 파일이 extract_verl_lora_adapter.py 산출물과 같은 키 집합인가(아래 끝에서 대조)
#   (d) held-out 거부가 켜진 채로 시딩·버퍼가 정상인가 -> motion/heldout_hits 기록(0 이 정상)
#
# 폴더는 원자적 mkdir 로 만들어 재사용·동시 제출을 거부한다. 끝나면 폴더를 지워도 된다(2스텝은 resume 할 일이 없다).
set -euo pipefail
ROOT=/data/lwi2765/repos/motion-understanding/videomaze
NAME_SUFFIX="-uroport-smoke-${SLURM_JOB_ID:-manual}"
# arm_2b.sh 2 의 기본 RBAR_MODE(both_penalty)가 폴더 이름을 arm2-rbar-both_penalty 로 정한다. 첫 제출(215189)은
# 여기를 arm2-structure 로 잘못 짚어 학습은 완주했는데 뒤의 확인 단계만 "NO ADAPTER" 로 죽었다.
RUN_DIR="${ROOT}/azr/checkpoints/arm2-rbar-both_penalty${NAME_SUFFIX}"
mkdir "${RUN_DIR}"
export NAME_SUFFIX TOTAL_STEPS=2 WANDB_MODE=offline
# 응답 상한·토큰 감시선은 train.sh 가 기본으로 켠다(PORTED=1). 2스텝 스모크라 어댑터 주기만 1 로 명시한다
# (hydra 는 같은 키가 겹치면 뒤의 것 -- 즉 여기 값 -- 을 쓴다).
bash "${ROOT}/azr/scripts/jobs/arm_2b.sh" 2 \
    motion.adapter_every=1 \
    trainer.save_freq=2 trainer.test_freq=1 trainer.resume_mode=disable

echo "== adapter files =="
ls -la "${RUN_DIR}/adapters/"*/ || { echo "NO ADAPTER EXPORTED" >&2; exit 1; }
/data/lwi2765/anaconda3/envs/videoazr/bin/python - "${RUN_DIR}" <<'PY'
import json, sys, torch, pathlib
run = pathlib.Path(sys.argv[1])
d = sorted((run / "adapters").glob("checkpoint-step-*"))[-1]
t = torch.load(d / "adapter_model.bin", map_location="cpu", weights_only=True)
m = json.loads((d / "adapter_metadata.json").read_text())
assert set(m["lora_parameter_names"]) == set(t), "metadata 와 텐서 키 불일치"
assert all(".lora_A." in k or ".lora_B." in k for k in t)
assert all(k.startswith("base_model.model.") and ".default." in k for k in t), "extract 스크립트와 다른 키 규약"
print(f"adapter ok: {len(t)} tensors, rank {m['lora_rank']} alpha {m['lora_alpha']}, "
      f"{sum(v.numel() for v in t.values())/1e6:.1f}M params, source_format={m['source_format']}")
PY
echo "== step metrics of interest =="
grep -hoE "joint/actor/ppo_kl[^,]*|motion/tokens/[a-z]+/(prompt|response|kept_fraction)[^,]*|motion/solve_length_exceeded[^,]*|motion/heldout_hits[^,]*" \
    "${ROOT}/logs/${SLURM_JOB_ID:-manual}-uroport-smoke.out" | sort | uniq | head -40 || true
