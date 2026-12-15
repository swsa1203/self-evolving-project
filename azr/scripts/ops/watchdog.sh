#!/usr/bin/bash
#SBATCH -J videoazr-watchdog
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -p batch_vll
#SBATCH -t 4-00:00:00
#SBATCH -o /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH -e /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
#
# 학습 잡 자동 재시작 감시자 (GPU 안 씀, CPU 1개 + 2G)
#
# 왜 필요한가: 잡 181751이 새벽 3시에 죽었을 때 사람이 없으면 GPU가 그대로
# 놀게 된다. 체크포인트가 25스텝마다 저장되고 resume_mode=auto라 재제출만
# 하면 마지막 체크포인트에서 이어서 도니, 그 재제출을 자동화한다.
#
# 동작: 5분마다 감시 대상 잡을 확인해서
#   - 아직 큐에 있으면(RUNNING/PENDING) 아무것도 안 함
#   - 큐에서 사라졌는데 sacct 상태가 COMPLETED면 정상 완주 -> 감시 종료
#   - 그 외(FAILED/NODE_FAIL/TIMEOUT/OOM)면 같은 스크립트를 재제출
# 안전장치: 실험당 재시작 3회까지. 그 이상은 같은 원인이 반복되는 것이므로
# 자동 대응을 멈추고 사람이 볼 수 있게 로그만 남긴다.

set -uo pipefail
VIDEOAZR_ROOT=/data/lwi2765/repos/motion-understanding/videomaze
JOBS="${VIDEOAZR_ROOT}/azr/scripts/jobs"
WLOG="${VIDEOAZR_ROOT}/logs/watchdog.log"
MAX_RESTARTS="${MAX_RESTARTS:-3}"
INTERVAL=300

# 감시 대상은 두 가지 방식으로 준다.
#
#  (가) 단일 잡 + 제출 명령 전체 (권장). 재제출을 "스크립트 경로"가 아니라 명령 문자열로
#       받으므로 TOTAL_STEPS 같은 환경변수와 hydra 덮어쓰기 인자까지 그대로 재현된다.
#       스크립트 경로만 받던 옛 방식으로는 TOTAL_STEPS=1000 짜리 런이 재시작될 때
#       기본값 100으로 되살아나 아무것도 안 하고 끝난다.
#         WATCH_JID=182428 \
#         WATCH_SUBMIT='TOTAL_STEPS=1000 sbatch --parsable -w vll6 ...arm_2b.sh 2 ...' \
#         MAX_RESTARTS=8 sbatch watchdog.sh
#
#  (나) 인자 없이 던지던 옛 2B/0.8B 쌍 감시는 2026-09-20 에 없앴다 -- 그 런처
#       (train_2b_video.sh, train_0p8b_video.sh)가 초기 세대라 삭제됐다. WATCH_JID/WATCH_SUBMIT 필수.
declare -A JOB2SCRIPT=()
if [[ -z "${WATCH_JID:-}" || -z "${WATCH_SUBMIT:-}" ]]; then
    echo "usage: WATCH_JID=<jobid> WATCH_SUBMIT='<sbatch 명령 전체>' [MAX_RESTARTS=3] sbatch watchdog.sh" >&2
    exit 2
fi
JOB2SCRIPT["${WATCH_JID}"]="${WATCH_SUBMIT}"
declare -A RESTARTS=()

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "${WLOG}"; }

log "감시 시작 (잡: ${!JOB2SCRIPT[*]})"

while [[ ${#JOB2SCRIPT[@]} -gt 0 ]]; do
    sleep "${INTERVAL}"
    for jid in "${!JOB2SCRIPT[@]}"; do
        submit="${JOB2SCRIPT[$jid]}"
        # 재시작 횟수를 세는 열쇠. 명령 문자열에서 .sh 파일 이름만 뽑는다 -- 잡번호가
        # 바뀌어도 같은 실험이면 같은 열쇠라야 3회 제한이 실제로 걸린다.
        name=$(basename "$(grep -oE '[^ ]+\.sh' <<< "${submit}" | tail -1)" .sh)
        name="${name:-watch}"

        # 큐에 아직 있으면 정상
        if squeue -j "${jid}" -h -o %T 2>/dev/null | grep -q .; then
            continue
        fi

        state=$(sacct -j "${jid}" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
        if [[ "${state}" == "COMPLETED" ]]; then
            log "${name}(${jid}) 정상 완주 -> 감시 해제"
            unset "JOB2SCRIPT[${jid}]"
            continue
        fi

        n=${RESTARTS[$name]:-0}
        if [[ ${n} -ge ${MAX_RESTARTS} ]]; then
            log "${name}(${jid}) ${state}: 재시작 ${MAX_RESTARTS}회 소진 -> 사람 확인 필요, 감시 해제"
            unset "JOB2SCRIPT[${jid}]"
            continue
        fi

        # 명령 문자열을 그대로 실행한다. 앞에 붙은 TOTAL_STEPS=... 같은 환경변수와
        # 뒤에 붙은 hydra 덮어쓰기가 원래 제출과 똑같이 재현되어야 이어서 돈다.
        newid=$(eval "${submit}" 2>&1 | tail -1)
        if [[ "${newid}" =~ ^[0-9]+$ ]]; then
            RESTARTS[$name]=$((n + 1))
            log "${name}(${jid}) ${state} -> 재제출 성공: 새 잡 ${newid} (${RESTARTS[$name]}/${MAX_RESTARTS}회째)"
            unset "JOB2SCRIPT[${jid}]"
            JOB2SCRIPT[${newid}]="${submit}"
        else
            log "${name}(${jid}) ${state} -> 재제출 실패: ${newid}"
        fi
    done
done
log "감시 대상이 모두 정리됨 -> 감시자 종료"
