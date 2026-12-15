#!/usr/bin/env bash
# 기본 런처: `python -m video_azr.main_video_azr`를 호출하는 유일한 스크립트.
# 다른 모든 런처(jobs/*, smoke/*)는 이 스크립트를 감싸고 hydra 인자만 덧붙인다.
#
# 런마다 변하지 않는 설정(스택 호환 핀, PPO 하이퍼파라미터, 로거 등)은 전부
# video_azr/configs/video_azr_trainer.yaml에 있다. 여기서는 환경변수로
# 바꿔 끼우는 값만 넘긴다: 모델 경로, LoRA, rollout 메모리 정책, 실험 이름.
# 스택: vllm==0.18.0, transformers@cc7ab9be, verl은 azr/verl 체크아웃
# (커밋: verl_commit.txt), conda env `videoazr`.
set -xeuo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
VIDEO_AZR_DIR="${AZR_DIR}"

MODEL_PATH=${MODEL_PATH:-/data/lwi2765/ckpts/Qwen3.5-0.8B-Base-chat}
CKPTS_DIR=${CKPTS_DIR:-${VIDEO_AZR_DIR}/checkpoints/motion_0p8b}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-video-azr-0p8b}

# LoRA. `.*visual.*`은 비전 타워를 동결하고, `.*linear_attn.*`은 0.8B 하이브리드
# 모델 전용 예외다(vLLM이 GDN linear-attention의 fused in_proj_qkv에 LoRA를 못
# 붙임). 2B(qwen3_vl)에서는 이 예외가 아무 효과 없는 무해한 조항.
# LORA_RANK=0이면 전체 파인튜닝.
LORA_RANK=${LORA_RANK:-16}
LORA_ALPHA=${LORA_ALPHA:-32}

# rollout 메모리 정책. 기본값은 24GB GPU 기준: vLLM이 phase 사이에 잠들어
# (free_cache_engine) FSDP에 자리를 내준다. 96GB 노드(vll7)에서는
# FREE_CACHE_ENGINE=False GPU_MEM_UTIL=0.45~0.7로 vLLM을 상주시키는 편이
# 훨씬 빠르다(잠자는 엔진 문제는 generation.py의 wake 로직 참조).
FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-True}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.55}

cd "${VIDEO_AZR_DIR}"

# ---- uroboros 접목분 기본 ON (2026-09-20) --------------------------------------
# 모든 런처가 이 스크립트를 지나므로 여기 한 곳에서 켠다. 넷 중 둘(트림, held-out 거부)은 yaml 기본값이
# 이미 true 이고, 여기서는 나머지 둘 -- 역할별 응답 상한과 런 중 어댑터 저장 -- 과 토큰 감시선을 넣는다.
#   solver 응답 상한   32 토큰 (uroboros 결정 #21). solver CoT 가 켜진 런은 추론을 써야 하므로 256.
#                      SOLVER_MAX_ANSWER_TOKENS 로 바꾼다. 상한에 닿은 응답은 length_exceeded(-0.5).
#   어댑터 저장 주기   10 스텝 (uroboros 결정 #12). ADAPTER_EVERY 로 바꾼다.
#   토큰 감시선        넘어도 자르지 않고 motion/tokens_over_budget/<role> 지표만 1.
# **서명에 들어간다.** 그래서 2026-09-20 이전에 시작한 폴더에 이어 돌릴 때는 PORTED=0 으로 꺼야 서명이
# 맞는다(같은 이유로 새 런은 자동으로 새 폴더가 된다). 아래 값은 호출자의 override 보다 **앞에** 넣어
# 런처·스모크가 명시한 값(예: adapter_every=1)이 이긴다 -- hydra 는 같은 키가 겹치면 뒤의 것을 쓴다.
PORTED="${PORTED:-1}"
if [[ "${PORTED}" == "1" ]]; then
    _cap="${SOLVER_MAX_ANSWER_TOKENS:-32}"
    # cli.py 는 --solver-cot=true|True|TRUE 를 전부 받으므로 여기서도 소문자로 내려 본다.
    _args_lc="${*,,}"
    case " ${_args_lc} " in
        *"motion.solver_cot=true"*|*"--solver-cot=true"*)
            _cap="${SOLVER_MAX_ANSWER_TOKENS:-256}" ;;
    esac
    set -- \
        motion.solver_max_answer_tokens="${_cap}" \
        motion.adapter_every="${ADAPTER_EVERY:-10}" \
        "motion.token_budget={propose:{prompt:2048,response:512},solve:{prompt:2304,response:${_cap}}}" \
        "$@"
else
    echo "[train.sh] PORTED=0: uroboros 접목분(응답 상한·어댑터 저장·토큰 감시선)을 켜지 않는다 -- 2026-09-20 이전 폴더 resume 용" >&2
fi

# ---- 실험 기록 + 폴더 재사용 안전장치 (A안, 2026-08-08) --------------------
# 체크포인트 폴더 안에 "언제 / 어떤 잡이 / 어떤 인자로" 썼는지를 남긴다.
#   - experiment_signature.txt: 이 폴더를 처음 쓴 실험의 인자 서명.
#     같은 폴더를 다른 인자의 실험이 재사용하면 resume이 옛 체크포인트를
#     이어받아 실험이 오염되므로, 서명이 다르면 시작을 거부한다.
#     (죽은 런을 같은 스크립트로 재제출하는 정상 resume은 서명이 같으므로 통과)
#   - run_info_<잡번호>_<시각>.json: 제출 이력. 제출할 때마다 하나씩 쌓인다.
# 의도적으로 폴더를 재사용해야 할 때만 ALLOW_DIFFERENT_ARGS=1로 우회.
mkdir -p "${CKPTS_DIR}"
# trainer.total_training_steps 는 서명에서 뺀다. 이 값은 "어디까지 돌릴까"이지 실험의
# 정체성이 아니다. 100스텝짜리 런을 300스텝으로 늘려 이어 돌리는 것은 이 가드가 통과시켜야
# 하는 정상 resume 인데, 값이 서명에 들어 있으면 그것만으로 "다른 실험"이 되어 막힌다
# (잡 182140이 그렇게 죽었다). 저장된 옛 서명에도 이 값이 들어 있으므로 양쪽에서 똑같이
# 지우고 비교한다 -- 그래야 이 수정 이전에 만들어진 폴더도 그대로 이어받을 수 있다.
#
# trainer.save_freq 도 같은 이유로 뺀다. 체크포인트를 몇 스텝마다 남기느냐는 디스크와
# 크래시 복구 사이의 운영 선택이지 학습 결과에 닿지 않는다. 300->1000스텝으로 늘리면서
# 저장 주기를 10에서 25로 낮추려 했을 때 이 가드가 잡 182427을 거부했는데, 그건 막아야
# 할 오염이 아니라 통과시켜야 할 정상 resume 이었다.
_sig_norm() {
    sed -E 's/ ?trainer\.total_training_steps=[0-9]+//g; s/ ?trainer\.save_freq=[0-9]+//g'
}
SIGNATURE="$(printf '%s' "model=${MODEL_PATH} lora=${LORA_RANK}/${LORA_ALPHA} args=$*" | _sig_norm)"
SIG_FILE="${CKPTS_DIR}/experiment_signature.txt"
if [[ -f "${SIG_FILE}" && "$(_sig_norm < "${SIG_FILE}")" != "${SIGNATURE}" \
      && "${ALLOW_DIFFERENT_ARGS:-0}" != "1" ]]; then
    echo "ERROR: ${CKPTS_DIR}는 다른 인자의 실험이 쓰던 폴더입니다." >&2
    echo "  기존: $(cat "${SIG_FILE}")" >&2
    echo "  지금: ${SIGNATURE}" >&2
    echo "  새 실험이면 CKPTS_DIR를 바꾸세요. 의도적 재사용이면 ALLOW_DIFFERENT_ARGS=1." >&2
    exit 1
fi
echo "${SIGNATURE}" > "${SIG_FILE}"
cat > "${CKPTS_DIR}/run_info_${SLURM_JOB_ID:-manual}_$(date +%Y%m%d_%H%M%S).json" <<RUNINFO
{
  "timestamp": "$(date -Is)",
  "slurm_job_id": "${SLURM_JOB_ID:-manual}",
  "node": "$(hostname)",
  "experiment_name": "${EXPERIMENT_NAME}",
  "model_path": "${MODEL_PATH}",
  "lora_rank": "${LORA_RANK}",
  "lora_alpha": "${LORA_ALPHA}",
  "free_cache_engine": "${FREE_CACHE_ENGINE}",
  "gpu_mem_util": "${GPU_MEM_UTIL}",
  "git_commit": "$(git -C "${VIDEO_AZR_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)",
  "extra_args": "$*"
}
RUNINFO

${PYLAUNCH:-python} -m video_azr.main_video_azr \
    motion.config_path="${VIDEO_AZR_DIR}/data/motionworld/config.json" \
    motion.asset_root="${VIDEO_AZR_DIR}/data/motionworld/assets" \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.lora_rank=${LORA_RANK} \
    actor_rollout_ref.model.lora_alpha=${LORA_ALPHA} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE} \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${CKPTS_DIR}" \
    "$@"
