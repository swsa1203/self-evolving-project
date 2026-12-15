#!/usr/bin/bash
#SBATCH -J videoazr-fused-ab
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=80G
#SBATCH -p batch_vll
#SBATCH --exclude=vll1
#SBATCH -t 0-03:00:00
#SBATCH -o /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH -e /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
#
# fused kernel A/B 스모크 (2026-08-08)
#
# 질문: 확률표(logits)를 통째로 만들지 않는 use_fused_kernels를 켜면 GPU 메모리가
#       얼마나 줄고, 그 대가로 얼마나 느려지는가? 마이크로배치를 얼마나 키울 수 있나?
#
# 배경: 어휘 151,936개 x 시퀀스 4608토큰 x 4바이트 = 시퀀스 하나당 2.8GB.
#       현재 마이크로배치 2에서 학습 프로세스가 14.1GB를 쓴다(잡 181808 실측).
#       verl의 fused kernel은 512토큰씩 잘라 계산해 전체 확률표를 만들지 않는다
#       (monkey_patch.py가 qwen3_vl을 fused forward로 교체).
#
# 세 가지를 같은 하드웨어에서 순서대로 돌려 비교한다:
#   A. fused 끔  + 마이크로배치 2  <- 기준점
#   B. fused 켬  + 마이크로배치 2  <- fused만의 절감 효과
#   C. fused 켬  + 마이크로배치 8  <- 키울 수 있는 여지
#
# 각 3스텝, 체크포인트 저장 없음, 검증 없음. 24GB 카드 2장.
# 배치 16 = GPU당 제안 8행이라 마이크로배치 8까지 나눠떨어진다.

set -uo pipefail
VIDEOAZR_ROOT=/data/lwi2765/repos/motion-understanding/videomaze
AZR="${VIDEOAZR_ROOT}/azr"
export PATH=/data/lwi2765/anaconda3/envs/videoazr/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset VIDEOAZR_DEBUGPY VIDEOAZR_DEBUGPY_WAIT
export WANDB_MODE=disabled
export PYTORCH_ALLOC_CONF=expandable_segments:True

SCRATCH=/data/lwi2765/tmp/fused_ab
rm -rf "${SCRATCH}"; mkdir -p "${SCRATCH}"

MODEL=/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203

run_variant () {
    local tag="$1" fused="$2" micro="$3"
    echo "############ VARIANT ${tag}: fused=${fused} micro=${micro} ############"
    VIDEOAZR_ROOT="${VIDEOAZR_ROOT}" \
    MODEL_PATH="${MODEL}" \
    FREE_CACHE_ENGINE=True \
    GPU_MEM_UTIL=0.40 \
    EXPERIMENT_NAME="fused-${tag}" \
    CKPTS_DIR="${SCRATCH}/${tag}" \
    ALLOW_DIFFERENT_ARGS=1 \
    bash "${AZR}/scripts/train.sh" \
        data.train_batch_size=16 \
        actor_rollout_ref.actor.ppo_mini_batch_size=16 \
        trainer.n_gpus_per_node=2 \
        actor_rollout_ref.model.use_fused_kernels="${fused}" \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${micro}" \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${micro}" \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${micro}" \
        actor_rollout_ref.rollout.max_model_len=4608 \
        motion.input_mode=video \
        trainer.total_training_steps=3 \
        trainer.save_freq=0 \
        trainer.test_freq=0 \
        trainer.val_before_train=False \
        trainer.logger=[console] \
        trainer.resume_mode=disable \
      2>&1 | grep -E "VARIANT|max_memory_reserved_gb|max_memory_allocated_gb|timing_s/step|step:[0-9]|Error|error|Traceback|out of memory|NotImplementedError" \
      | tail -25
    echo "############ VARIANT ${tag} 종료 (exit=$?) ############"
}

run_variant A False 2
run_variant B True  2
run_variant C True  8
echo "==== 스모크 완료 ===="
