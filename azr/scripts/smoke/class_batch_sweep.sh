#!/usr/bin/bash
#SBATCH -J videoazr-bg-sweep
#SBATCH --gres=gpu:5
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=80G
#SBATCH -p batch_vll
#SBATCH --exclude=vll1
#SBATCH -t 0-08:00:00
#SBATCH -o /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH -e /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
#
# B(클래스당 클립 수)와 G(제안 채점 롤아웃)를 실측으로 정하는 스윕.
#
# 왜 재야 하는가: 클래스 조건화로 배치 의미가 "총 클립 수"에서 "클래스당 개수"로
# 바뀌면서 생성량이 크게 늘었다. 지금 구조에서 스텝당 vLLM 생성 행 수는
#     제안 5B + 채점 5B x G + 풀이 5B x 1
# 이라 G가 지배한다. B=16, G=8이면 80 + 640 + 80 = 800행으로, frames 캠페인의
# 190행에서 4배가 넘는다. 메모리는 fused kernel로 이미 풀렸으니(마이크로배치
# 2->8에 +0.7GB 실측) 남은 제약은 스텝 시간뿐이고, 그건 재봐야 안다.
#
# B x G 격자 여섯 조합을 같은 노드에서 순서대로 3스텝씩 돌린다. 격자로 채우는 이유는
# B의 효과와 G의 효과를 따로 읽기 위해서다(같은 B 안에서 G만 비교, 같은 G 안에서 B만 비교).
# 싼 것부터 돌려서 이른 데이터를 먼저 얻는다:
#   A  B=8  G=8      D  B=16 G=10
#   B  B=8  G=10     E  B=32 G=8
#   C  B=16 G=8      F  B=32 G=10
#
# B=8은 속도로는 이기겠지만 통계적으로 불리하다는 걸 알고 넣는다. advantage를 클래스
# 안에서 계산하므로 그 클래스 B개가 전부 정답이거나 전부 오답이면 advantage가 전부 0이
# 되어 그 스텝에 그 클래스는 학습 기여가 없다. 확률 p^B + (1-p)^B:
#
#     그 클래스 정답률   B=8     B=16    B=32
#     0.95 (정지)       66.3%   44.0%   19.4%
#     0.90              43.0%   18.5%    3.4%
#     0.80              16.8%    2.8%    0.1%
#     0.20 (up/down)    16.8%    2.8%    0.1%
#     0.05              66.3%   44.0%   19.4%
#
# 즉 B=8이면 하필 살리려는 클래스(정지 0.95, up/down 0.05~0.2)가 스텝 3분의 2에서
# 업데이트에 안 들어간다. 그래도 재는 것은 이 맞바꿈의 크기를 숫자로 알기 위해서다.
# AZR TRR++는 구성당 64행이라 32가 정직한 최소치다.
#
# G의 하한이 8인 이유(5를 넣지 않는 이유): 계산 절약이 아니라 zero-cliff 오발률
# 문제다. 진짜 난이도 0.15인 문제가 0/G로 측정될 확률이 G=10에서 20%, G=8에서
# 27%, G=5에서 44%다. 문제되는 클래스가 확률 양 끝에 몰려 있어 타격이 크다.
# AZR의 N Samples도 8이다.
#
# 5 GPU 합법 기하(check_batch_geometry가 시작 시 검사, 여섯 조합 전부 통과 확인함).
# 스텝당 업데이트 횟수를 2회로 맞추기 위해 mini는 총합의 절반으로 두고, micro는
# 각 B에서 합법인 최댓값을 쓴다(micro는 결과를 안 바꾸고 속도/메모리만 바꾼다):
#   B=8  -> 총 40,  mini 20, micro 4    (mini 20 + micro 8 은 불법: rank당 mini 4)
#   B=16 -> 총 80,  mini 40, micro 8
#   B=32 -> 총 160, mini 80, micro 16
# yaml 기본 ppo_mini_batch_size=16은 5로 안 나눠떨어져 불법이므로 반드시 덮어쓴다.

# 어느 변형을 돌릴지는 인자로 받는다:  sbatch -w vll6 class_batch_sweep.sh A C E
# 인자를 안 주면 여섯 개를 순서대로 다 돌린다.
#
# EXTRA_ARGS 로 hydra 오버라이드를 하나 더 얹을 수 있다. 같은 변형을 설정 하나만
# 바꿔 돌려 그 설정의 효과만 떼어 재는 용도다. 예:
#   sbatch --export=ALL,EXTRA_ARGS="actor_rollout_ref.rollout.enable_prefix_caching=True" \
#          -w vll6 class_batch_sweep.sh C
#
# 노드를 나눠 병렬로 돌릴 때 주의: vll6/vll5는 RTX 4090, vll4/vll3/vll2는 RTX 3090,
# vll7은 RTX PRO 6000 Blackwell(98GB)이다. 스텝 시간을 비교하려면 반드시 같은 GPU
# 모델끼리만 나눠야 한다. 4090은 vll6와 vll5 둘뿐이다.
set -uo pipefail
VIDEOAZR_ROOT=/data/lwi2765/repos/motion-understanding/videomaze
AZR="${VIDEOAZR_ROOT}/azr"
export PATH=/data/lwi2765/anaconda3/envs/videoazr/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset VIDEOAZR_DEBUGPY VIDEOAZR_DEBUGPY_WAIT
export WANDB_MODE=disabled
export PYTORCH_ALLOC_CONF=expandable_segments:True

SCRATCH=/data/lwi2765/tmp/bg_sweep_${SLURM_JOB_ID:-manual}
rm -rf "${SCRATCH}"; mkdir -p "${SCRATCH}"
MODEL=/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203

run () {
    local tag="$1" B="$2" G="$3" mini="$4" micro="$5"
    local total=$((B * 5))
    echo "############ VARIANT ${tag}: B=${B} (총 ${total}클립) G=${G} mini=${mini} micro=${micro} ############"
    VIDEOAZR_ROOT="${VIDEOAZR_ROOT}" \
    MODEL_PATH="${MODEL}" \
    FREE_CACHE_ENGINE=False \
    GPU_MEM_UTIL=0.45 \
    EXPERIMENT_NAME="bgsweep-${tag}" \
    CKPTS_DIR="${SCRATCH}/${tag}" \
    ALLOW_DIFFERENT_ARGS=1 \
    bash "${AZR}/scripts/train.sh" \
        data.train_batch_size="${total}" \
        actor_rollout_ref.actor.ppo_mini_batch_size="${mini}" \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${micro}" \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${micro}" \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${micro}" \
        actor_rollout_ref.model.use_fused_kernels=True \
        actor_rollout_ref.rollout.max_model_len=4608 \
        actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
        trainer.n_gpus_per_node=5 \
        motion.input_mode=video \
        motion.class_conditioned=True \
        motion.per_class_buffer=True \
        motion.solver_adv_mode=class_whiten \
        motion.proposer_adv_mode=class_zscore \
        motion.n_mcq_rollouts=1 \
        motion.n_score_mcq_rollouts="${G}" \
        motion.refresh_replay_r_bar=False \
        motion.ref_show_r_bar=False \
        motion.n_refs=6 \
        trainer.total_training_steps=3 \
        trainer.save_freq=0 \
        trainer.test_freq=0 \
        trainer.val_before_train=False \
        trainer.logger=[console] \
        trainer.resume_mode=disable \
        ${EXTRA_ARGS:-} \
      2>&1 | grep --line-buffered -E "max_memory_reserved_gb|max_memory_allocated_gb|timing_s/|step:[0-9]|Spilled|out of memory|Traceback|geometry is illegal"
    echo "############ VARIANT ${tag} 종료 ############"
}
# grep에 --line-buffered를 붙이고 tail을 뺐다. tail은 입력이 끝나야 출력하므로
# 예전 구조에서는 변형이 끝나기 전까지 로그가 통째로 비어 있어 진행 상황을 볼 수
# 없었다(잡 181913에서 노드에 직접 붙어서야 단계를 알 수 있었다).

#            B   G  mini micro
spec_A=" 8   8  20  4"
spec_B=" 8  10  20  4"
spec_C="16   8  40  8"
spec_D="16  10  40  8"
spec_E="32   8  80  16"
spec_F="32  10  80  16"

TAGS=("$@")
[[ ${#TAGS[@]} -eq 0 ]] && TAGS=(A B C D E F)
echo "==== 이 잡이 돌릴 변형: ${TAGS[*]}  (노드 ${SLURMD_NODENAME:-?}) ===="
for t in "${TAGS[@]}"; do
    eval "s=\${spec_${t}:-}"
    [[ -z "${s}" ]] && { echo "알 수 없는 변형 ${t}, 건너뜀"; continue; }
    # shellcheck disable=SC2086
    run "${t}" ${s}
done
echo "==== 스윕 완료 ===="
