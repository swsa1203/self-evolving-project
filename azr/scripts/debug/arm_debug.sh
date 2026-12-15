#!/usr/bin/env bash
# arm_2b.sh 파이프라인을 sbatch 없이 그대로 돌리면서 디버거를 붙인다.
#
#   bash azr/scripts/debug/arm_debug.sh {0|1|2}
#
# 이 스크립트는 실험 설정을 스스로 갖고 있지 않다. 진짜 jobs/arm_2b.sh 를 호출하고
# 디버그용 값만 뒤에 덧붙인다. hydra 는 같은 키가 두 번 나오면 뒤에 온 것이 이기므로
# (확인함: `python t.py a=5 a=9` -> 9), arm_2b.sh 의 arm 정의를 한 줄도 베끼지 않고도
# 배치 기하만 갈아끼울 수 있다. 베껴 놓으면 나중에 arm_2b.sh 만 고쳐지고 여기가 낡아서
# "디버거로 본 것"과 "실제로 돈 것"이 조용히 달라진다.
#
# 학습 루프는 드라이버가 아니라 Ray actor(MotionTaskRunner) 안에서 돈다. 그래서 그냥
# python 을 디버깅하면 트레이너에 브레이크포인트가 안 걸린다. actor 안에서 debugpy 를
# 여는 훅이 main_video_azr.py:_maybe_start_debugpy 에 있고, 그걸 켜는 환경변수를
# arm_2b.sh 가 unset 한다(sbatch 잡이 디버거를 기다리다 멈추면 안 되니 옳은 동작이다).
# 그래서 여기서는 train.sh 의 PYLAUNCH 훅으로 마지막 python 실행 직전에 다시 주입한다.
# arm_2b.sh 는 한 줄도 건드리지 않는다.
#
# ---- 환경변수 ---------------------------------------------------------------
#   FAST=1 (기본)  1 GPU + 최소 배치로 축소한다. arm 의 "구조"(보상 단계, 클래스
#                  조건화, 클래스별 버퍼/advantage 등)는 그대로 두고 숫자만 줄인다.
#   FAST=0         arm_2b.sh 원본 기하 그대로(5 GPU, ARM2 는 160클립). 한 스텝에
#                  수백 초가 걸리므로 "재현"이 목적일 때만.
#   GPUS=1         FAST 모드에서 쓸 GPU 수. 배치는 5*GPUS 로 따라 늘어난다.
#   STEPS=2        돌 스텝 수.
#   PORT=5678      드라이버(Ray actor) 디버거 포트.
#   WAIT=1         0 이면 디버거 접속을 안 기다리고 그냥 돈다.
#   WORKER=0       1 이면 FSDP rank0 워커도 모델 로딩 직전에 멈춘다(포트 5679).
#   MEM_UTIL=0.45  vLLM 이 잡는 GPU 메모리 비율.
#
# ---- GPU 배정 ---------------------------------------------------------------
# 이 스크립트는 SLURM 을 거치지 않으므로 노드의 GPU 를 그냥 집는다. 남의 잡과 겹치지
# 않게 반드시 둘 중 하나를 한다:
#   CUDA_VISIBLE_DEVICES=6 bash azr/scripts/debug/arm_debug.sh 2
#   srun -p debug_vll -w vll6 --gres=gpu:1 --cpus-per-gpu=16 --mem=64G --pty bash
# 자세한 사용법은 doc/debugging_arm_pipeline.md.

set -uo pipefail

ARM="${1:-}"
case "${ARM}" in
  0|1|2) ;;
  *) echo "usage: bash azr/scripts/debug/arm_debug.sh {0|1|2}" >&2; exit 2 ;;
esac

VIDEOAZR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export VIDEOAZR_ROOT

FAST="${FAST:-1}"
GPUS="${GPUS:-1}"
STEPS="${STEPS:-2}"
PORT="${PORT:-5678}"
WAIT="${WAIT:-1}"
WORKER="${WORKER:-0}"
WORKER_PORT="${WORKER_PORT:-5679}"
MEM_UTIL="${MEM_UTIL:-0.45}"

# arm_2b.sh 가 unset 하는 디버그 환경변수를, train.sh 가 실제 python 을 띄우는
# 마지막 지점에서 다시 넣는다. train.sh 84행이 `${PYLAUNCH:-python} -m ...` 이고
# 따옴표가 없어 단어 분리가 되므로 `env A=1 B=1 python` 이 그대로 먹는다.
#
# DRYRUN=1 이면 python 대신 echo 를 물려서 "무엇이 실행될 뻔했는지"만 찍는다.
# GPU 도 모델도 필요 없고 1초면 끝나므로, 인자가 의도대로 조립됐는지 확인할 때 쓴다.
export PYLAUNCH="${DRYRUN:+echo [DRYRUN] python}"
export PYLAUNCH="${PYLAUNCH:-env \
VIDEOAZR_DEBUGPY=1 \
VIDEOAZR_DEBUGPY_PORT=${PORT} \
VIDEOAZR_DEBUGPY_WAIT=${WAIT} \
VIDEOAZR_DEBUGPY_WORKER=${WORKER} \
VIDEOAZR_DEBUGPY_WORKER_PORT=${WORKER_PORT} \
python}"

# 체크포인트 폴더를 arm 캠페인 것과 갈라 놓는다. NAME_SUFFIX 가 arm_2b.sh 의
# CKPTS_DIR(=checkpoints/${NAME}) 와 실험 이름에 동시에 붙으므로 이 한 줄이면
# 디버그 런이 진짜 체크포인트를 덮거나 이어받을 길이 없다.
export NAME_SUFFIX="${NAME_SUFFIX:--debug}"
export WANDB_MODE=disabled
export TOTAL_STEPS="${STEPS}"
# 디버그 폴더는 매번 다른 기하로 재사용되므로 train.sh 의 서명 가드를 끈다.
# 진짜 실험 폴더가 아니라 오염될 것이 없다.
export ALLOW_DIFFERENT_ARGS=1

DEBUG_ARGS=(
    trainer.save_freq=-1                # 디버그 런은 체크포인트를 남기지 않는다
    trainer.resume_mode=disable          # 옛 체크포인트를 이어받지 않는다
    'trainer.logger=[console]'           # wandb 없이 터미널로만
)

if [[ "${FAST}" == "1" ]]; then
    # 기하: bs=5G, mini=5G, 마이크로=1. check_batch_geometry(trainer.py:80) 의
    # 나눗셈 조건을 GPU 수와 무관하게 전부 만족한다.
    #   ARM0/1: 롤아웃 2 -> solve 10G, joint 15G  (15G % 5G = 0)
    #   ARM2  : 롤아웃 1 -> solve  5G, joint 10G  (10G % 5G = 0)
    #   클래스 조건화는 bs % 5 == 0 을 요구하는데 5G 라 항상 성립(클래스당 B=G).
    # B<16 경고가 뜨는 것은 정상이다. 통계 품질을 보려는 런이 아니다.
    DEBUG_ARGS+=(
        "trainer.n_gpus_per_node=${GPUS}"
        "data.train_batch_size=$((5 * GPUS))"
        "actor_rollout_ref.actor.ppo_mini_batch_size=$((5 * GPUS))"
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
        "actor_rollout_ref.rollout.gpu_memory_utilization=${MEM_UTIL}"
        motion.val_specs=5              # 평가 400행 -> 5행. 경로만 밟게 한다
        motion.n_val_mcq_rollouts=1
        motion.render_workers=4
    )
    # 채점/solve 롤아웃도 줄인다. ARM2 는 이미 n_mcq_rollouts=1 이라 채점 쪽만.
    if [[ "${ARM}" == "2" ]]; then
        DEBUG_ARGS+=(motion.n_score_mcq_rollouts=2)
    else
        DEBUG_ARGS+=(motion.n_mcq_rollouts=2)
    fi
    echo "[arm_debug] FAST 모드: GPU ${GPUS}장, 클립 $((5 * GPUS))개, ${STEPS}스텝."
    echo "[arm_debug] 배치 기하가 실제 잡과 다르다. 성능/수치가 아니라 배선을 보는 런이다."
else
    echo "[arm_debug] FAST=0: arm_2b.sh 원본 기하 그대로. GPU 5장이 필요하고 한 스텝이 길다."
fi

echo "[arm_debug] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-(전체)}"
echo "[arm_debug] 체크포인트/렌더 출력: ${VIDEOAZR_ROOT}/azr/checkpoints/arm${ARM}*${NAME_SUFFIX}"
echo "[arm_debug] 디버거는 actor 가 뜬 뒤 127.0.0.1:${PORT} 에서 기다린다(WAIT=${WAIT})."

exec bash "${VIDEOAZR_ROOT}/azr/scripts/jobs/arm_2b.sh" "${ARM}" "${DEBUG_ARGS[@]}"
