#!/usr/bin/bash
#SBATCH -J videoazr-lowleak-zs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=192G
#SBATCH -p batch_vll
#SBATCH -w vll6               # 여유 RAM 351G. vll7은 디스크 100%, vll2는 RAM 여유 2G
#SBATCH -t 0-02:00:00
#SBATCH -o /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH -e /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
#
# 저누출 진단셋 제로샷 측정 (학습 없음, 몇 분)
#
# 이걸 먼저 재야 하는 이유: 앞으로 나올 모든 숫자의 해석이 여기 걸려 있다.
#   0.28 근처   -> "위치 단서는 막혔고 아직 움직임은 못 본다"는 깨끗한 출발점.
#                  이후 상승분이 전부 진짜 학습이다.
#   0.28보다 낮음 -> 4% 클립이 애초에 잘 안 보인다는 신호. 학습이 잘 돼도 점수가
#                  안 오를 수 있으므로 속도 상한 5~6% 세트를 하나 더 만들어야 한다.
#                  런을 다 돌린 뒤에 알게 되면 그 런들의 해석이 통째로 애매해진다.
# 0.28은 세트 자체의 위치 누출 실측치(단일 프레임, 8프레임 중 최악). 찍기는 0.20.
#
# total_training_steps=0이라 val만 돌고 끝난다.
#
# 100문제만 쓰는 이유: 200문제 x 10회전 = 2000행을 한 번에 생성하다 액터가 죽었다
# (잡 181893). 앞 100문제만 써도 누출은 0.280으로 같고 클래스도 19~21개씩 균형이라
# 잃는 게 없다.
#
# OOM 두 번(181893 2000행, 181901 1000행) 뒤에 바꾼 것들. 두 잡의 MaxRSS가 86.1G와
# 85.9G로 사실상 같았다 -- 행 수를 절반으로 줄여도 피크가 안 내려갔다는 건 병목이
# lowleak 행 수가 아니라는 뜻이다. validate_motion은 패스를 둘 돌리는데
# (기본 평가셋 -> lowleak) _eval_pass가 전 행의 프레임을 한 번에 메모리에 올리고
# 첫 패스 몫이 충분히 안 풀린 채 두 번째가 그 위에 쌓인다. 실제로 181901은
# validation.py:83, 즉 두 번째 패스에서 죽었다.
#
#   1) mem 96G -> 192G, 노드는 vll6 고정 (여유 351G)
#   2) val_specs=8 -- 첫 패스를 8문제로 축소해 사실상 비운다. 여기서 재려는 건
#      lowleak 기준선이고 기본 평가셋 제로샷은 38.0%로 이미 안다. 완전히 건너뛰는
#      플래그는 없으므로 최소로 돌린다(코드 경로는 그대로 유지).
#   3) n_val_mcq_rollouts=5 -- lowleak를 1000행에서 500행으로. 회전 주기가 5라
#      5회전이면 한 주기를 다 덮으므로 정확도는 편향 없이 같고 노이즈만 조금 는다.
#      ARM 런처도 5를 쓰므로 기준선과 본 실험의 조건이 오히려 맞아떨어진다.
#
# 남은 구조적 결함(별도 수정 대상): 두 패스 결과를 딕셔너리 하나에 모아 끝에 한 번만
# 로깅해서, 두 번째 패스가 죽으면 멀쩡히 끝난 첫 패스 결과까지 같이 날아간다.

VIDEOAZR_ROOT=/data/lwi2765/repos/motion-understanding/videomaze
AZR="${VIDEOAZR_ROOT}/azr"
export PATH=/data/lwi2765/anaconda3/envs/videoazr/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset VIDEOAZR_DEBUGPY VIDEOAZR_DEBUGPY_WAIT

EXPERIMENT_NAME=lowleak-zeroshot-2b
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-${VIDEOAZR_ROOT}/logs/wandb}"
export WANDB_RUN_ID="${EXPERIMENT_NAME}-${SLURM_JOB_ID:-manual}"
mkdir -p "${WANDB_DIR}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

VIDEOAZR_ROOT="${VIDEOAZR_ROOT}" \
MODEL_PATH=/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203 \
GPU_MEM_UTIL=0.45 \
FREE_CACHE_ENGINE=True \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
CKPTS_DIR="${AZR}/checkpoints/lowleak_zeroshot" \
ALLOW_DIFFERENT_ARGS=1 \
bash "${AZR}/scripts/train.sh" \
    data.train_batch_size=8 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.max_model_len=4608 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    motion.input_mode=video \
    motion.eval_specs_lowleak_path="${AZR}/data/motionworld/eval_specs_lowleak.json" \
    motion.val_lowleak_specs=100 \
    motion.val_specs=8 \
    motion.n_val_mcq_rollouts=5 \
    trainer.total_training_steps=0 \
    trainer.val_before_train=True \
    trainer.resume_mode=disable \
    "$@"
