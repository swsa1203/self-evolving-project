#!/usr/bin/bash
#SBATCH -J videoazr-eval-at-step
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -p batch_vll
#SBATCH -t 4-00:00:00
#SBATCH -o /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH -e /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
#
# 학습 도중 특정 스텝의 체크포인트가 나오면 그때 병합 + 평가를 쏘는 트리거.
# GPU 안 씀 (CPU 1개 + 2G).
#
# 왜 --dependency 로 안 되는가: 의존성은 "잡이 끝나면"이지 "잡이 500스텝을
# 지나면"이 아니다. 182628 은 1000스텝까지 도는 런이라 500에서 끝나지 않고,
# 중간에 죽었다 되살아나면 잡 번호도 바뀐다. 그래서 잡을 보지 않고 체크포인트
# 디렉토리만 본다 -- 재시작으로 잡 번호가 몇 번 바뀌든 이 트리거는 무사하다.
#
# 무엇을 "저장 끝"의 신호로 쓰는가: latest_checkpointed_iteration.txt.
# verl 은 이 파일을 actor 샤드와 data.pt 를 전부 쓴 다음에야 갱신한다
# (ray_trainer.py:1049). 즉 이 값이 STEP 이상이면 그 스텝은 온전히 저장됐다.
# global_step_<STEP>/actor 의 샤드 개수도 한 번 더 세는 건 순전히 보험이다.
#
# 사용법:
#   CKPTS_DIR=.../azr/checkpoints/arm2-structure STEP=500 TAG=arm2_structure_step500_syn_eval \
#     sbatch azr/scripts/eval/eval_at_step.sh
#
# 이미 그 스텝을 지나 있으면 기다리지 않고 즉시 쏜다. 병합본이 이미 있으면
# 병합을 건너뛰고 평가만 쏜다 -- 둘 다 멱등하게 만들어 두어야 같은 트리거를
# 마음 놓고 여러 스텝에 걸어둘 수 있다.
set -uo pipefail

VIDEOAZR_ROOT="${VIDEOAZR_ROOT:-/data/lwi2765/repos/motion-understanding/videomaze}"
CKPTS_DIR="${CKPTS_DIR:?CKPTS_DIR 가 필요하다 (학습 체크포인트 루트)}"
STEP="${STEP:?STEP 이 필요하다 (기다릴 global_step 번호)}"
TAG="${TAG:-$(basename "${CKPTS_DIR}" | tr '-' '_')_step${STEP}_syn_eval}"
BENCHMARK="${BENCHMARK:-R2R_video_1500_nodelocal}"   # _nas yaml 은 2026-09-20 삭제(NAS 사본이 노드별로 달랐다)
MODEL="${MODEL:-qwen3vl_2b}"
BASE_SNAPSHOT="${BASE_SNAPSHOT:-/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203}"
INTERVAL="${INTERVAL:-300}"
OUT_DIR="${OUT_DIR:-${CKPTS_DIR}/merged_hf_step${STEP}}"

SCRIPTS="${VIDEOAZR_ROOT}/azr/scripts/eval"
LOGS="${VIDEOAZR_ROOT}/logs"
TLOG="${LOGS}/eval_at_step.log"

log() { echo "[$(date '+%m-%d %H:%M:%S')] [step${STEP}] $*" | tee -a "${TLOG}"; }

log "대기 시작: ${CKPTS_DIR} 가 ${STEP} 스텝에 닿기를 기다린다 (${INTERVAL}s 간격)"

# --- 1. 체크포인트가 나올 때까지 기다린다 --------------------------------
LATEST_FILE="${CKPTS_DIR}/latest_checkpointed_iteration.txt"
while :; do
    latest=$(cat "${LATEST_FILE}" 2>/dev/null | tr -dc '0-9')
    if [[ -n "${latest}" && "${latest}" -ge "${STEP}" ]]; then
        break
    fi
    sleep "${INTERVAL}"
done
log "latest=${latest} -> ${STEP} 도달"

ACTOR="${CKPTS_DIR}/global_step_${STEP}/actor"
if [[ ! -d "${ACTOR}" ]]; then
    log "ERROR: latest 는 ${latest} 인데 ${ACTOR} 가 없다. 이 스텝은 저장되지 않았다"
    log "  (save_freq 가 ${STEP} 을 건너뛰었을 가능성이 크다) -> 트리거 종료"
    exit 1
fi

# 샤드 개수 검사. 파일명이 world size 를 담고 있으니 그걸 읽어 기준으로 삼는다.
shard0=$(ls "${ACTOR}"/model_world_size_*_rank_0.pt 2>/dev/null | head -1)
if [[ -z "${shard0}" ]]; then
    log "ERROR: ${ACTOR} 에 model 샤드가 없다 -> 트리거 종료"; exit 1
fi
ws=$(basename "${shard0}" | sed -E 's/.*world_size_([0-9]+)_rank_0\.pt/\1/')
for kind in model optim extra_state; do
    n=$(ls "${ACTOR}/${kind}_world_size_${ws}_rank_"*.pt 2>/dev/null | wc -l)
    if [[ "${n}" -ne "${ws}" ]]; then
        log "ERROR: ${kind} 샤드가 ${n}/${ws} 개뿐이다 -> 트리거 종료"; exit 1
    fi
done
log "샤드 확인 완료 (world_size=${ws})"

# --- 2. 병합 (이미 있으면 건너뛴다) ---------------------------------------
DEP=""
if [[ -f "${OUT_DIR}/config.json" ]]; then
    log "병합본이 이미 있다: ${OUT_DIR} -> 병합 건너뜀"
else
    MERGE=$(sbatch --parsable --job-name="merge-${TAG}" \
        --output="${LOGS}/%j_merge_${TAG}.log" \
        --export=ALL,VIDEOAZR_ROOT="${VIDEOAZR_ROOT}",CKPTS_DIR="${CKPTS_DIR}",BASE_SNAPSHOT="${BASE_SNAPSHOT}",STEP="${STEP}",OUT_DIR="${OUT_DIR}" \
        "${SCRIPTS}/merge_lora_to_hf.sh" 2>&1 | tail -1)
    if [[ ! "${MERGE}" =~ ^[0-9]+$ ]]; then
        log "ERROR: 병합 제출 실패: ${MERGE}"; exit 1
    fi
    log "병합 제출: ${MERGE}"
    # afterok 인 이유: 반쯤 쓰다 만 병합본을 평가해서는 안 된다. 병합이 실패하면
    # 평가는 DependencyNeverSatisfied 로 남으니 로그를 보고 손으로 치우면 된다.
    DEP="--dependency=afterok:${MERGE}"
fi

# --- 3. 평가 --------------------------------------------------------------
EVAL=$(sbatch --parsable --job-name="eval-${TAG}" \
    --output="${LOGS}/%j_eval_${TAG}.log" \
    ${DEP} \
    --export=ALL,VIDEOAZR_ROOT="${VIDEOAZR_ROOT}",CKPT="${OUT_DIR}",RUN_TAG="${TAG}",MODEL="${MODEL}",BENCHMARK="${BENCHMARK}" \
    "${SCRIPTS}/eval_modirect.sh" 2>&1 | tail -1)
if [[ ! "${EVAL}" =~ ^[0-9]+$ ]]; then
    log "ERROR: 평가 제출 실패: ${EVAL}"; exit 1
fi
log "평가 제출: ${EVAL} (태그 ${TAG}, 벤치마크 ${BENCHMARK}) -> 트리거 종료"
