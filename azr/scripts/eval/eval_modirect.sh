#!/usr/bin/env bash
#SBATCH --job-name=videoazr-eval
#SBATCH --partition=batch_vll
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=30G
# ^ 랭크 수 = 할당된 GPU 수이고 24k 클립을 균등 분할하므로, GPU 를 반으로 줄이면
#   시간은 두 배가 된다 (8 GPU 25분 -> 4 GPU 약 50분). 그럼에도 기본을 4로 두는
#   이유는, 8 GPU 가 통째로 빈 노드는 이 클러스터에서 드물게 나고 vll7 은 아예
#   GPU 가 6장뿐이라 gpu:8 요청이 후보에서 빠지기 때문이다. 여러 체크포인트를
#   동시에 평가할 때는 잡 하나가 8장을 오래 기다리는 것보다 4장씩 세 잡이 같이
#   도는 편이 빠르다. 노드가 한가하면 제출 시 -G 8 로 덮어쓰면 된다.
#   메모리는 55G/GPU 였는데, 8 GPU 기준 440G 가 되어 vll3(총 329G)에서
#   "Requested node configuration is not available" 로 제출이 거절됐다.
#   랭크 하나당 하는 일은 2B bf16 가중치 + decord 디코딩 버퍼뿐이다.
#SBATCH --exclude=vll7
# ^ vll7 은 RTX PRO 6000 Blackwell(sm_120)인데, 평가가 도는 taesoo270 님 qwen3vl
#   환경의 torch 에는 그 아키텍처 커널이 안 들어 있다. 모델은 올라가고 첫 generate
#   에서 "CUDA error: no kernel image is available for execution on the device" 로
#   전 랭크가 죽는다 (잡 182026). 다른 노드는 전부 4090/3090 계열이라 문제없다.
#   vll7 이 자주 한가해 보이는 것도 이 때문이니, 비었다고 넣으면 안 된다.
#SBATCH --time=06:00:00
#SBATCH --output=logs/%A-%x.out
#SBATCH --error=logs/%A-%x.err
# ^ 폴백일 뿐이다(예전엔 /tmp 였는데 계산 노드 /tmp 는 잡이 끝나면 사라진다). 실제 로그는 하네스의 eval.sh 가 인자 검증 후
#   ${HARNESS}/logs/evaluation/<benchmark>/<model>-<jobid>.{out,err} 로 재지정한다.
#
# 머지된 Video-AZR 체크포인트의 MoDirect-SynBench 평가.
#
# 예전 버전은 카테고리당 한 잡(2 GPU)으로 쪼갰지만, 지금 하네스는 네 카테고리를
# 한 config 에 담고 rank 로 샘플 단위 분할을 한 뒤 카테고리별 정확도를 알아서
# 분해해 준다. 그래서 한 잡이 24k 클립을 통째로 맡고 GPU 수만큼 랭크로 나눈다.
#
# 하네스는 taesoo270 님 것을 그대로 쓰되, 사본을 우리 트리에 둔다:
#   - 그쪽 디렉토리는 우리에게 쓰기 권한이 없다 (775, group taesoo270).
#   - 새 하네스는 결과 경로를 benchmark.py 의 __file__ 위치에서 유도하므로,
#     그쪽 소스를 직접 실행하면 outputs/ 를 그쪽에 쓰려다 죽는다.
#   사본 생성/갱신은 setup_eval_harness.sh 가 한다.
#
# 사용법:
#   sbatch --export=ALL,CKPT=<merged HF dir>,RUN_TAG=<태그> azr/scripts/eval/eval_modirect.sh
#   (RUN_TAG 가 결과 디렉토리를 가르므로 서로 다른 체크포인트끼리 겹치지 않게 붙인다.
#    같은 RUN_TAG 로 두 잡을 동시에 돌리면 안 된다 — 잡별 작업 디렉토리가 겹친다.)
#
# adapter 모드 (병합하지 않은 LoRA-only 체크포인트, 예: shapebias SFT 산출물):
#   sbatch --export=ALL,CKPT=<원래 base HF dir>,ADAPTER=<adapter_model.bin 이 든 dir>,RUN_TAG=<태그> \
#       azr/scripts/eval/eval_modirect.sh
#   병합은 bf16 수치 경로 차이로 예측이 흔들려 shapebias repair 실험에서 기각됐다
#   (repair_configs/../merge_equivalence.json). 하네스의 MODE=finetuned VARIANT=lora_only
#   가 base 위에 adapter 를 얹어 학습·평가와 같은 경로로 돌므로 이쪽을 쓴다.
#
# 결과: ${HARNESS}/outputs/<benchmark>/<model>_vanilla_<benchmark>_<RUN_TAG>/
#   (adapter 모드에서는 <model>_finetuned_<benchmark>_lora_only_<RUN_TAG>/)
set -euo pipefail

CKPT="${CKPT:?CKPT 에 HF 체크포인트 디렉토리를 지정해야 한다 (머지 산출물, 또는 ADAPTER 와 함께 원래 base)}"
RUN_TAG="${RUN_TAG:?RUN_TAG 를 지정해야 한다 — 결과 디렉토리 접미사 (예: main_2b_video_step100)}"
ADAPTER="${ADAPTER:-}"
MODEL="${MODEL:-qwen3vl_2b}"
BENCHMARK="${BENCHMARK:-R2R_video_4way_1500_mid_nas}"

# sbatch 는 스크립트를 스풀로 복사해 돌리므로 BASH_SOURCE 는 저장소를 가리키지
# 않는다. 제출 디렉토리(SLURM_SUBMIT_DIR)가 저장소 루트일 때 그걸 먼저 쓴다.
if [ -z "${VIDEOAZR_ROOT:-}" ] && [ -d "${SLURM_SUBMIT_DIR:-}/azr" ]; then
    VIDEOAZR_ROOT="${SLURM_SUBMIT_DIR}"
fi
AZR="${VIDEOAZR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}/azr"
HARNESS="${HARNESS:-${AZR}/eval/vlm_harness}"

[ -d "${CKPT}" ] || { echo "CKPT 가 없다: ${CKPT}" >&2; exit 1; }
[ -f "${HARNESS}/scripts/eval.sh" ] || {
    echo "하네스 사본이 없다. 먼저: bash ${AZR}/scripts/eval/setup_eval_harness.sh" >&2; exit 1; }

if [ -n "${ADAPTER}" ]; then
    # 하네스 트레이너는 output_dir 루트에 latest 포인터만 남기고 실제 어댑터는
    # checkpoint-step-XXXXXXXX/ 아래에 있다. 평가 로더는 포인터를 모르므로
    # 여기서 해석해 준다 (init_equivalence_check.py 와 같은 규칙).
    if [ -f "${ADAPTER}/latest" ] && [ ! -f "${ADAPTER}/adapter_model.bin" ]; then
        ADAPTER="${ADAPTER}/$(cat "${ADAPTER}/latest" | tr -d '[:space:]')"
    fi
    for f in adapter_model.bin adapter_metadata.json; do
        [ -f "${ADAPTER}/${f}" ] || {
            echo "ADAPTER 가 lora_only 체크포인트가 아니다 (${f} 없음): ${ADAPTER}" >&2
            exit 1; }
    done
    # adapter 는 자신이 학습된 base 를 metadata 에 기록한다. CKPT 가 그와 다르면
    # (예: 실수로 merged 디렉토리를 줬다면) 다른 모델을 평가하게 되므로 막는다.
    META_BASE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('model_path',''))" \
                "${ADAPTER}/adapter_metadata.json")
    if [ -n "${META_BASE}" ] && [ "$(readlink -f "${META_BASE}")" != "$(readlink -f "${CKPT}")" ]; then
        echo "ERROR: CKPT 가 adapter 가 학습된 base 와 다르다." >&2
        echo "  CKPT             : ${CKPT}" >&2
        echo "  adapter 의 base  : ${META_BASE}" >&2
        exit 1
    fi
    LORA_ALPHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['lora_alpha'])" \
                 "${ADAPTER}/adapter_metadata.json")
fi

# --- 잡별 PROJECT_ROOT ---------------------------------------------------
# 모델 YAML 의 파일명은 MODEL 이름으로 고정돼 있다(하네스가 MODEL 을 화이트리스트로
# 검사하고 src/models/<MODEL>.py 를 컴파일하므로 이름을 마음대로 못 바꾼다).
# 그래서 같은 MODEL 로 서로 다른 체크포인트를 동시에 평가하면 세 잡이 같은
# configs/eval_vanilla/qwen3vl_2b.yaml 을 서로 덮어쓴다 — 마지막에 쓴 체크포인트가
# 세 번 평가되고 결과 디렉토리 이름만 서로 다른, 눈치채기 어려운 오염이 된다.
#
# 잡마다 하네스 사본을 따로 두어 그 경합을 없앤다. src+configs+scripts 는 ~4MB 라
# 복사가 싸고, outputs/logs 만 공유 트리로 심링크해 결과는 한곳에 모은다.
# benchmark.py 는 저장 경로를 __file__ 기준 parents[2] 로 잡으므로 PROJECT_ROOT 는
# 이 사본이 되지만, 그 아래 outputs 가 심링크라 실제 쓰기는 공유 트리로 간다.
RUN_ROOT="${HARNESS}/.runs/${RUN_TAG}"
rm -rf "${RUN_ROOT}"
mkdir -p "${RUN_ROOT}"
cp -a "${HARNESS}/src" "${HARNESS}/scripts" "${HARNESS}/configs" "${RUN_ROOT}/"
ln -s "${HARNESS}/outputs" "${RUN_ROOT}/outputs"
ln -s "${HARNESS}/logs"    "${RUN_ROOT}/logs"

# 머지 산출물은 LoRA 가 이미 접혀 있는 완전한 가중치라 adapter overlay 가 없다.
# 즉 하네스 용어로는 MODE=vanilla 이고, 우리 체크포인트를 가리키는 모델 YAML 만
# 있으면 된다.
#
# 파일명을 하나로 못 박지 않는 이유 (2026-08-11, 잡 182641-5 를 통째로 날린 사고):
# 업스트림이 모델 config 이름을 <model>.yaml 에서 <model>_vanilla.yaml 로 바꿨다.
# 우리는 옛 이름으로 쓰고 있었으므로 하네스는 우리 파일을 무시하고 업스트림 기본
# config 을 읽었고, 그건 taesoo270 님의 스톡 2B 를 가리킨다. 다섯 체크포인트가
# 전부 "정답 8674/24000" 으로 똑같이 나왔다 -- 실패가 아니라 성공처럼 보이는
# 종류의 사고다. 그래서 (가) 후보 이름 전부에 같은 내용을 쓰고,
# (나) eval.sh 가 실제로 읽을 경로를 eval.sh 소스에서 다시 유도해 검증한다.
mkdir -p "${RUN_ROOT}/configs/eval_vanilla"
render_model_yaml() {
    cat > "$1" <<EOF
# 자동 생성: azr/scripts/eval/eval_modirect.sh (job ${SLURM_JOB_ID:-interactive})
# RUN_TAG=${RUN_TAG}
model:
  ckpt_path: ${CKPT}
  device: auto
  attention: flash_attention_2
  batch_size: 8
EOF
}
for name in "${MODEL}" "${MODEL}_vanilla"; do
    render_model_yaml "${RUN_ROOT}/configs/eval_vanilla/${name}.yaml"
done
# 업스트림이 남긴 같은 모델의 다른 이름들도 우리 것으로 덮는다. 어느 이름이 선택되든
# 우리 체크포인트가 평가되게 하려는 것이지, 남의 설정을 지우려는 게 아니다
# (RUN_ROOT 는 이 잡만의 사본이라 공유 트리는 건드리지 않는다).
for f in "${RUN_ROOT}/configs/eval_vanilla/${MODEL}"*.yaml; do
    [ -e "${f}" ] && render_model_yaml "${f}"
done

# eval.sh 가 읽을 경로를 그 소스에서 다시 유도한다. 이름 규약이 또 바뀌면 여기서
# 즉시 죽어야 한다 -- 40분을 태우고 base 점수를 돌려받는 것보다 낫다.
_cfg_tpl=$(grep -oE 'MODEL_CONFIG="\$\{PROJECT_ROOT\}/[^"]+"' "${RUN_ROOT}/scripts/eval.sh" \
           | head -1 | sed -E 's/^MODEL_CONFIG="//; s/"$//')
[ -n "${_cfg_tpl}" ] || { echo "eval.sh 에서 MODEL_CONFIG 를 못 찾았다" >&2; exit 1; }
MODEL_CONFIG_PATH=$(PROJECT_ROOT="${RUN_ROOT}" MODEL="${MODEL}" \
                    eval "echo \"${_cfg_tpl}\"")
if ! grep -qF "ckpt_path: ${CKPT}" "${MODEL_CONFIG_PATH}" 2>/dev/null; then
    echo "ERROR: 하네스가 읽을 모델 config 가 우리 체크포인트를 안 가리킨다." >&2
    echo "  읽을 파일: ${MODEL_CONFIG_PATH}" >&2
    echo "  기대한 값: ckpt_path: ${CKPT}" >&2
    echo "  실제 내용: $(grep -h ckpt_path "${MODEL_CONFIG_PATH}" 2>/dev/null || echo '(파일 없음)')" >&2
    exit 1
fi
echo "MODEL_CONFIG 검증 통과: ${MODEL_CONFIG_PATH}"

# adapter 모드: base 를 가리키는 vanilla YAML 위에 finetuned overlay 를 얹는다.
# overlay 파일명 규약(eval_<variant>/<model>_<variant>.yaml)은 eval.sh 소스에서
# 다시 유도해 검증한다 — MODEL_CONFIG 와 같은 이유(이름 규약 변경의 조기 검출).
if [ -n "${ADAPTER}" ]; then
    mkdir -p "${RUN_ROOT}/configs/eval_lora_only"
    OVERLAY="${RUN_ROOT}/configs/eval_lora_only/${MODEL}_lora_only.yaml"
    cat > "${OVERLAY}" <<EOF
# 자동 생성: azr/scripts/eval/eval_modirect.sh (job ${SLURM_JOB_ID:-interactive})
# RUN_TAG=${RUN_TAG}
adapter_path: ${ADAPTER}
lora_alpha: ${LORA_ALPHA}
EOF
    _ft_tpl=$(grep -oE 'FINETUNED_CONFIG="\$\{PROJECT_ROOT\}/[^"]+"' "${RUN_ROOT}/scripts/eval.sh" \
              | head -1 | sed -E 's/^FINETUNED_CONFIG="//; s/"$//')
    [ -n "${_ft_tpl}" ] || { echo "eval.sh 에서 FINETUNED_CONFIG 를 못 찾았다" >&2; exit 1; }
    FT_CONFIG_PATH=$(PROJECT_ROOT="${RUN_ROOT}" MODEL="${MODEL}" VARIANT=lora_only \
                     eval "echo \"${_ft_tpl}\"")
    if ! grep -qF "adapter_path: ${ADAPTER}" "${FT_CONFIG_PATH}" 2>/dev/null; then
        echo "ERROR: 하네스가 읽을 finetuned overlay 가 우리 adapter 를 안 가리킨다." >&2
        echo "  읽을 파일: ${FT_CONFIG_PATH}" >&2
        echo "  쓴 파일  : ${OVERLAY}" >&2
        exit 1
    fi
    echo "FINETUNED_CONFIG 검증 통과: ${FT_CONFIG_PATH}"
fi

# 평가는 taesoo270 님 conda 환경에서 돈다. 우리 쪽 qwen3vl 환경에는 flash_attn 이
# 없어서 attention: flash_attention_2 로 즉사한다. 절대경로로 넘기면 conda base 가
# 무엇이든 이 환경이 활성화된다.
export CONDA_ENV="${EVAL_CONDA_ENV:-/data/taesoo270/anaconda3/envs/qwen3vl}"
# eval.sh 가 conda info --base 를 부르므로 conda 자체는 PATH 에 있어야 한다.
export PATH="${CONDA_BIN_DIR:-/data/lwi2765/anaconda3/condabin}:${PATH}"

export PROJECT_ROOT="${RUN_ROOT}"
export RUN_TAG
# 바이트코드는 런타임 쓰레기다. 하네스 사본 안에 남겨 git status 를 어지럽히지 않는다.
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/data/lwi2765/.cache/pycache-vlm-harness}"

echo "CKPT=${CKPT}"
[ -n "${ADAPTER}" ] && echo "ADAPTER=${ADAPTER} (lora_alpha=${LORA_ALPHA})"
echo "MODEL=${MODEL}  BENCHMARK=${BENCHMARK}  RUN_TAG=${RUN_TAG}"
echo "HARNESS=${HARNESS}"
echo "PROJECT_ROOT=${RUN_ROOT}"

# WORLD_SIZE 는 넘기지 않는다 — eval.sh 가 SLURM_GPUS_ON_NODE 로 자동 설정한다.
if [ -n "${ADAPTER}" ]; then
    exec bash "${RUN_ROOT}/scripts/eval.sh" "${MODEL}" "${BENCHMARK}" finetuned lora_only
else
    exec bash "${RUN_ROOT}/scripts/eval.sh" "${MODEL}" "${BENCHMARK}" vanilla
fi
