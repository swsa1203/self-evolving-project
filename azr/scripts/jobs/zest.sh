#!/usr/bin/bash
#SBATCH -J zest-2b
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=300G
#SBATCH -p batch_vll
#SBATCH -t 4-00:00:00
#SBATCH -o logs/%A-%x.out
#SBATCH -e logs/%A-%x.err
#
# ZEST 본 실험 (보고서 IV.1): Qwen3-VL-2B-Instruct 에서 SFT 없이 500 self-play step.
#
#   mkdir -p logs && sbatch azr/scripts/jobs/zest.sh          # 저장소 루트에서
#   TOTAL_STEPS=600 sbatch azr/scripts/jobs/zest.sh            # 같은 폴더에서 이어 돌리기 (resume 자동)
#
# 구조는 arm_2b.sh 의 ARM 2 그대로다: 클래스 조건화, 클래스별 buffer, 역할-클래스별 advantage
# 정규화(solver class_whiten, proposer class_zscore), buffer task 당 solver rollout 1회, 새 proposal
# 채점 rollout K=8, reference 6개(성공률 없이), batch 160, PPO mini-batch 80. 여기서 더하는 것:
#
#   보상     RBAR_MODE=legacy_arm2 -- 유효 proposal 의 r_bar in {0,1} 은 0 (보고서 식 (2)).
#   옵티마이저 lr 1e-5, linear warm-up 10 step, weight decay 0. LoRA(rank 16 / alpha 32)만 학습하므로
#            verl 의 full-finetune 기본값(1e-6, wd 0.01)은 10배 느리고 B 행렬을 0 쪽으로 당긴다.
#   기하     GPU 8장 단일 노드, micro batch 10. GPU 수를 바꾸면 이 폴더로는 resume 할 수 없다
#            (체크포인트가 model_world_size_<N>_rank_<r>.pt 로 저장된다).
#   평가     held-out 40 클립 x 10 질의, 학습 전 1회 + 10 step 마다. checkpoint 도 10 step 마다.
#
# 경로: 학습 환경은 VIDEOAZR_ENV(conda env 디렉토리), 베이스 모델은 MODEL_PATH 로 덮는다.
# 기본값은 원래 클러스터의 경로다.

set -uo pipefail

VIDEOAZR_ROOT="${VIDEOAZR_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
export VIDEOAZR_ROOT
PY="${VIDEOAZR_ENV:-/data/lwi2765/anaconda3/envs/videoazr}/bin/python"

# liger 커널은 속도만 바꾸고 수식은 그대로다. verl 이 가드 없이 import 하므로 없으면 전 랭크가 모델
# 초기화에서 죽는다 -- 여기서 2초 만에 거부한다.
USE_LIGER="${USE_LIGER:-1}"
if [[ "${USE_LIGER}" == "1" ]] && ! "${PY}" -c "import liger_kernel" 2>/dev/null; then
    echo "ERROR: liger_kernel 이 학습 환경에 없습니다. 설치하거나 USE_LIGER=0 으로 던지세요." >&2
    exit 1
fi
LIGER_ARG=()
[[ "${USE_LIGER}" == "1" ]] && LIGER_ARG=(actor_rollout_ref.model.use_liger=True)

export NAME_SUFFIX="${NAME_SUFFIX:--zest}"
export RBAR_MODE=legacy_arm2
export TOTAL_STEPS="${TOTAL_STEPS:-500}"

bash "${VIDEOAZR_ROOT}/azr/scripts/jobs/arm_2b.sh" 2 \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.weight_decay=0.0 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    "${LIGER_ARG[@]}" \
    motion.knob_glossary=True \
    motion.n_val_mcq_rollouts=10 \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    ray_kwargs.ray_init.object_store_memory=32000000000 \
    trainer.n_gpus_per_node=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=10 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=10 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=10 \
    "$@"
