#!/usr/bin/bash
#SBATCH -J videoazr-arm
#SBATCH --gres=gpu:5
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=280G
#SBATCH -p batch_vll
#SBATCH --exclude=vll1
#SBATCH -t 4-00:00:00
#
# 메모리는 --mem-per-gpu=80G(=총 400G)에서 총 280G로 줄였다. 400G는 예전에 잡이 host RAM
# 부족으로 죽었을 때 올린 값이 그대로 남은 것인데, 그때는 Ray object store가 1GB라 배치가
# 거의 매번 디스크로 넘치던 시기였고 지금은 8GB다. 스윕 실측 최대는 B=32에서 182~206GB,
# 잡 전체 MaxRSS 232GB였다(2026-08-08_batch_sweep.md). 280G면 평가 패스가 겹칠 때까지
# 감당하면서 478GB 노드에 다른 잡이 들어갈 자리를 남긴다.
# --mem-per-gpu 대신 총량으로 적는다. GPU 수에 곱해지는 형태는 스크립트만 봐서 노드에
# 얼마나 부담인지 알기 어렵다.
#SBATCH -o logs/%A-%x.out
#SBATCH -e logs/%A-%x.err
#
# 실험 arm 런처 하나로 셋 다 돌린다:  sbatch arm_2b.sh {0|1|2}
#
#   ARM 0 (legacy)  리팩터 이전 수학 그대로. 뺄셈의 기준선.
#   ARM 1 (V2b)     + 보상 4단 복원. "보상만 고쳐도 정지가 돌아오는가"를 묻는다.
#   ARM 2 (V4)      + 구조 패키지(클래스 조건화·클래스별 버퍼·클래스별 advantage
#                     ·롤아웃 1회·참조에서 r_bar 제거).
#
# ARM 2 는 r_bar 경계 보상 실험을 RBAR_MODE 로 고른다 (2026-09-14 분리). 유효한 제안이
# r_bar==0(아무도 못 풂) / r_bar==1(모두 풂)일 때의 보상을 따로 정한다. 중간은 늘 1-r_bar.
#
#   RBAR_MODE=both_penalty      (기본)  r_bar=0 -> -0.5, r_bar=1 -> -0.5   AZR 공식 코드와 동일
#                                       폴더 azr/checkpoints/arm2-rbar-both_penalty
#   RBAR_MODE=easy_only_penalty         r_bar=0 ->  0.0, r_bar=1 -> -0.5   너무 쉬운 문제만 벌점
#                                       폴더 azr/checkpoints/arm2-rbar-easy_only_penalty
#   RBAR_MODE=legacy_arm2               분리 이전 ARM 2 그대로: motion.proposer_degenerate_reward=0.0
#                                       (양 끝 0.0), 폴더 arm2-structure. 기존 arm2-structure
#                                       체크포인트를 이어 돌리거나 재현할 때만 쓴다.
#
#   sbatch arm_2b.sh 2                                  # 실험 A (both_penalty)
#   RBAR_MODE=easy_only_penalty sbatch arm_2b.sh 2      # 실험 B
#
# 기본이 both_penalty 인 것은 의도적으로 기존 arm2-structure 와 폴더·인자를 다르게 해서,
# 옛 체크포인트에 resume 이 붙는 사고를 막기 위함이다. 어느 실험인지는 인자 목록
# (motion.proposer_r_bar_zero_reward / _one_reward)과 experiment_signature.txt 만 봐도 읽힌다.
# 이 값들은 yaml 기본값에 기대지 않고 항상 명시한다 -- 기본값은 서명에 남지 않기 때문이다.
# RBAR_MODE 는 ARM 0/1 에서는 의미가 없어 주면 거부한다(조용히 무시하지 않는다).
#
# 판정 기준을 헷갈리지 말 것:
#   ARM 1은 val로 판정하지 않는다. 30~50스텝으로는 val이 움직일 시간이 없다.
#   볼 것은 motion/prop_class/does_not_move가 0을 벗어나는지,
#   motion/prop_reward_mean이 음수대를 벗어나는지, r_bar_lookup_miss가 0인지.
#   ARM 2는 val/motion_mcq_acc와 클래스별 val/motion_acc/*를 보고,
#   motion/adv_degenerate_all_rejected/propose/*가 연속으로 걸려 있지 않은지 본다.
#
# lowleak 진단셋은 쓰지 않는다 (2026-08-08 제로샷 잡 181904에서 폐기 판정).
# 속도를 4%로 낮춘 그 세트에서 학습 안 한 2B가 전체 0.222(찍기 0.20)를 받았는데,
# 클래스별로 뜯어보니 does_not_move만 0.747이고 움직이는 클립 405개 중 40개(9.9%)만
# 맞혔다. 찍기의 절반이라는 건 무작위가 아니라 전부 "안 움직인다"고 답한다는 뜻이고,
# 즉 2B 눈에 4% 움직임이 아예 안 보인다. 그런 세트에서는 점수가 안 올라도
# "리팩터 실패"인지 "문제가 안 보임"인지 구분할 수 없어 판정 지표로 못 쓴다.
# 세 arm 모두 기존 eval_specs.json(40문제 x 5회전 = 200행. 2026-08-12 이전에는
# 10회전 400행이었는데 6~10회전이 1~5회전의 완전한 중복이라 값은 동일하다)으로만 판정하며,
# 이건 지금까지의 모든 런이 측정된 그 지표라 과거와 직접 비교된다.
#
# 5 GPU 기하: yaml 기본 ppo_mini_batch_size=16은 5로 안 나눠떨어져 불법이라
# 반드시 덮어쓴다. ARM 2는 클래스당 B=32 -> 총 160클립, 롤아웃 1회.
# check_batch_geometry가 시작 시 이걸 전부 검사하므로 틀리면 2초 안에 죽는다.
#
# prefix_caching은 세 arm 모두 켠다. 채점 단계에서 같은 클립을 여러 번 물어보는데 프롬프트가
# 영상 먼저 질문 나중 구조라 앞 408토큰(전체의 80%)이 그대로 반복된다. 실측 이득은 스텝의
# 3~9%로 기대(3.3배 prefill 절감)보다 훨씬 작았는데, 그건 생성 시간이 prefill이 아니라
# decode에 몰려 있다는 뜻이다. 그래도 켜는 이유는 공짜이고 출력을 바꾸지 않기 때문이다.
# 세 arm에 똑같이 적용해야 조건이 같아진다.

set -uo pipefail
# Solver CoT Python arguments (forwarded unchanged to main_video_azr):
#   NAME_SUFFIX=-cot bash azr/scripts/jobs/arm_2b.sh 2 --solver-cot=True
#   NAME_SUFFIX=-direct bash azr/scripts/jobs/arm_2b.sh 2 --solver-cot=False
# Keep motion.enable_thinking=False: solver_cot requests ordinary tagged output,
# without changing the shared model-native thinking template for the proposer.
ARM="${1:-0}"
# 저장소 루트에서 sbatch 한다(로그도 그 아래 logs/). 다른 곳이면 VIDEOAZR_ROOT 로 덮는다.
VIDEOAZR_ROOT="${VIDEOAZR_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
AZR="${VIDEOAZR_ROOT}/azr"
export PATH="${VIDEOAZR_ENV:-/data/lwi2765/anaconda3/envs/videoazr}/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset VIDEOAZR_DEBUGPY VIDEOAZR_DEBUGPY_WAIT
export PYTORCH_ALLOC_CONF=expandable_segments:True

case "${ARM}" in
  # ARM 0/1의 micro=2는 필수다. bs 10 / 5 GPU = rank당 propose 2행인데 yaml 기본
  # log_prob micro는 4라 나눠떨어지지 않는다. 잡 181806을 4시간 뒤에 죽인 그 조합이고,
  # 지금은 check_batch_geometry가 시작 2초 만에 숫자를 지목하며 거부한다.
  0) NAME=arm0-legacy
     ARM_ARGS=(
        motion.proposer_degenerate_reward=-0.5     # AZR 코드 동작 = 리팩터 이전
        data.train_batch_size=10
        actor_rollout_ref.actor.ppo_mini_batch_size=10
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
     ) ;;
  1) NAME=arm1-reward
     ARM_ARGS=(
        motion.proposer_degenerate_reward=0.0      # 논문 식 (4)+(6)
        data.train_batch_size=10
        actor_rollout_ref.actor.ppo_mini_batch_size=10
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
     ) ;;
  2) RBAR_MODE="${RBAR_MODE:-both_penalty}"
     case "${RBAR_MODE}" in
       both_penalty)
          NAME=arm2-rbar-both_penalty
          RBAR_ARGS=(motion.proposer_r_bar_zero_reward=-0.5
                     motion.proposer_r_bar_one_reward=-0.5) ;;
       easy_only_penalty)
          NAME=arm2-rbar-easy_only_penalty
          RBAR_ARGS=(motion.proposer_r_bar_zero_reward=0.0
                     motion.proposer_r_bar_one_reward=-0.5) ;;
       legacy_arm2)
          # 분리 이전 인자 목록과 바이트 단위로 같아야 arm2-structure 의 서명 가드를 통과한다.
          NAME=arm2-structure
          RBAR_ARGS=(motion.proposer_degenerate_reward=0.0) ;;
       *) echo "usage: RBAR_MODE={both_penalty|easy_only_penalty|legacy_arm2} sbatch arm_2b.sh 2 (got RBAR_MODE=${RBAR_MODE})" >&2
          exit 2 ;;
     esac
     ARM_ARGS=(
        "${RBAR_ARGS[@]}"
        motion.class_conditioned=True
        motion.per_class_buffer=True
        motion.solver_adv_mode=class_whiten
        motion.proposer_adv_mode=class_zscore
        motion.n_mcq_rollouts=1                    # AZR N Rollouts = 1
        motion.n_score_mcq_rollouts=8              # AZR N Samples = 8
        # 평가는 학습 롤아웃(1회)과 무관하게 고정한다. 10 -> 5 (2026-08-12):
        # 회전 주기가 5이고 val은 greedy(do_sample=false)라 6~10회전은 1~5회전과
        # 완전히 같은 행을 다시 만든다. 400행의 평균과 서로 다른 200행의 평균은
        # 같은 값이므로 과거 런과의 비교가 그대로 유지되면서 평가 시간만 절반이 된다.
        # 주의: 이 줄을 바꾸면 train.sh의 experiment_signature가 달라져
        # arm2-structure 폴더의 resume이 거부된다. 이어 돌릴 때는
        # ALLOW_DIFFERENT_ARGS=1 로 제출해야 한다.
        motion.n_val_mcq_rollouts=10              # 보고서: held-out 40 클립 x 10 질의
        motion.refresh_replay_r_bar=False          # 1회 0/1로 8회 추정치를 덮지 않는다
        motion.ref_show_r_bar=False                # 갱신이 없으니 낡은 값을 보여주지 않는다
        motion.n_refs=6                            # AZR K References = 6
        # B=32(총 160클립). 스윕 실측으로 정했다(2026-08-08_batch_sweep.md).
        # 렌더링 병렬화 후 스텝 402초 -> 100스텝 11.2시간이라 감당되고, B=32는 클래스
        # advantage가 통째로 0이 될 확률이 19%로 B=16의 44%보다 훨씬 안전하다. 그 축퇴는
        # 이론적 걱정이 아니라 스윕 첫 스텝에서 실제로 down 클래스에 걸렸다.
        data.train_batch_size=160
        actor_rollout_ref.actor.ppo_mini_batch_size=80
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16
     ) ;;
  *) echo "usage: sbatch arm_2b.sh {0|1|2}" >&2; exit 2 ;;
esac
if [[ "${ARM}" != 2 && -n "${RBAR_MODE:-}" ]]; then
    echo "ERROR: RBAR_MODE 는 ARM 2 전용이다. ARM ${ARM} 은 motion.proposer_degenerate_reward 로 양 끝을 고정한다." >&2
    exit 2
fi

# 모델은 환경변수로 바꿀 수 있다. 8B를 같은 arm 설정으로 돌릴 때 쓴다.
#   MODEL_PATH=..8B.. NAME_SUFFIX=-8b sbatch arm_2b.sh 2
# NAME_SUFFIX 를 반드시 같이 주어야 체크포인트 폴더가 2B 것과 안 겹친다.
#
# TOTAL_STEPS 로 목표 스텝을 늘리면 그대로 이어서 돈다 (verl resume_mode=auto 가
# latest_checkpointed_iteration.txt 를 읽고, fit 루프가 while global_steps < total 이라
# 남은 구간만 돈다). 예: TOTAL_STEPS=300 sbatch -w vll6 arm_2b.sh 2
#   NAME_SUFFIX 를 주면 안 된다 -- 체크포인트 폴더가 갈려서 이어받을 것을 못 찾는다.
#   GPU 수는 바꾸면 안 된다. 체크포인트가 model_world_size_<N>_rank_<r>.pt 로 저장되고
#   로더가 그 이름을 현재 world size 로 만들어 찾으므로(fsdp_checkpoint_manager.py:281),
#   5장으로 저장한 것을 8장으로 이어받으면 파일을 못 찾고 죽는다. GPU 수를 바꾸려면
#   처음부터 새로 돌려야 하고, 그때는 배치 기하도 같이 고쳐야 한다
#   (8장이면 log_prob_micro=20, ppo_micro=10 -- 랭크당 20행/10행을 나눠야 하므로).
MODEL_PATH="${MODEL_PATH:-/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203}"
NAME="${NAME}${NAME_SUFFIX:-}"

EXPERIMENT_NAME="${NAME}"

# wandb 는 기본 online 이다. 돌고 있는 잡을 웹에서 그대로 보려는 것이고, 계산 노드에서
# api.wandb.ai 가 열려 있는 것은 vll6 에서 확인했다(2026-08-12). offline 기록도 그대로
# 남으므로(온라인 모드도 WANDB_DIR 아래 run 폴더를 쓴다) wandb_dump.py 경로는 안 깨진다.
#
# 자격증명은 /data 에 둔다. **홈은 노드마다 따로다** -- 로그인 노드에서 `wandb login` 을
# 해도 계산 노드에는 ~/.netrc 가 아예 없다(vll6 에서 확인). wandb 는 NETRC 환경변수를
# 읽기·쓰기 양쪽에서 먼저 본다(sdk/lib/wbauth/wbnetrc.py:182). 그래서 공유되는 /data 쪽
# 경로를 가리키게 한다. 만드는 법은 한 번만:
#     NETRC=/data/lwi2765/.netrc wandb login
#
# 자격증명이 없는 채로 online 을 켜면 wandb.init 이 API 키를 물으려다 비대화형 환경에서
# UsageError 로 죽는다 -- 사흘짜리 잡이 시작 몇 초 만에 날아간다. 그래서 먼저 확인하고
# 없으면 조용히 offline 으로 되돌린다. 나중에 wandb_live_sync.sh 로 올리면 된다.
# 강제로 offline 이 필요하면 WANDB_MODE=offline sbatch ...
export NETRC="${NETRC:-/data/lwi2765/.netrc}"
if [[ -z "${WANDB_MODE:-}" ]]; then
    if [[ -n "${WANDB_API_KEY:-}" ]] || grep -qs 'api\.wandb\.ai' "${NETRC}"; then
        WANDB_MODE=online
    else
        echo "[wandb] 자격증명이 없어 offline 으로 기록한다. 'wandb login' 후 재제출하면 online." >&2
        WANDB_MODE=offline
    fi
fi
export WANDB_MODE
export WANDB_DIR="${WANDB_DIR:-${VIDEOAZR_ROOT}/logs/wandb}"
export WANDB_RUN_ID="${EXPERIMENT_NAME}-${SLURM_JOB_ID:-manual}"
mkdir -p "${WANDB_DIR}"

VIDEOAZR_ROOT="${VIDEOAZR_ROOT}" \
MODEL_PATH="${MODEL_PATH}" \
FREE_CACHE_ENGINE=False \
GPU_MEM_UTIL=0.45 \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
CKPTS_DIR="${AZR}/checkpoints/${NAME}" \
bash "${AZR}/scripts/train.sh" \
    "${ARM_ARGS[@]}" \
    trainer.n_gpus_per_node=5 \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.rollout.max_model_len=4608 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    motion.input_mode=video \
    trainer.total_training_steps="${TOTAL_STEPS:-100}" \
    trainer.save_freq=10 \
    trainer.val_before_train=True \
    "${@:2}"
