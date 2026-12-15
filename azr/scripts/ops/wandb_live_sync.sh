#!/usr/bin/bash
#SBATCH -J wandb-live-sync
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -p batch_vll
#SBATCH -t 4-00:00:00
#SBATCH -o /data/sooa/project/self-evol/videomaze/logs/%A-%x.out
#SBATCH -e /data/sooa/project/self-evol/videomaze/logs/%A-%x.err
#
# 이미 offline 으로 시작해 버린 학습 잡을 웹에서 실시간으로 보게 해 주는 다리.
# (GPU 안 씀, CPU 1개 + 2G. watchdog.sh 와 같은 체급이다.)
#
# 왜 필요한가: WANDB_MODE 는 wandb.init 시점에 굳는다. 돌고 있는 잡을 중간에
# online 으로 바꿀 방법이 없다. 대신 offline 런은 트랜잭션 로그(.wandb)를 계속
# 이어 쓰고 있으므로, 그 파일을 tail 하듯 따라가며 올려 주면 결과적으로 실시간이 된다.
# 그 일을 하는 것이 `wandb beta sync --live` 다(wandb-core 의 Go 구현).
#
# 옛 `wandb sync --append` 를 반복 호출하는 방법은 쓰지 않는다. 그쪽은 매번 .wandb 를
# 처음부터 재생하면서 resume="allow" 로 붙이기 때문에(sync/sync.py:275), 두 번째 호출부터
# 이미 올린 스텝이 뒤에 다시 쌓여 히스토리가 겹친다.
#
# 사용법:
#   sbatch azr/scripts/ops/wandb_live_sync.sh                      # 가장 최근 런
#   sbatch azr/scripts/ops/wandb_live_sync.sh logs/wandb/wandb/offline-run-...-183114
#
# 앞으로 던지는 잡은 런처가 /data/sooa/.netrc 를 찾아 online 으로 시작하므로 이 스크립트가 필요 없다.
# (2026-09-26: 경로를 lwi2765 체크아웃에서 이 체크아웃으로 옮겼다. sooa 잡 3개가 offline 으로 빠졌던 날.)
# 이건 (가) 이미 offline 으로 돌고 있는 잡, (나) 과거에 쌓아 둔 offline 런을
# 뒤늦게 올릴 때 쓴다. (나)의 경우엔 --live 없이 그냥 `wandb sync <dir>` 면 된다.

set -uo pipefail
VIDEOAZR_ROOT=/data/sooa/project/self-evol/videomaze
export PATH=/data/sooa/anaconda3/envs/videoazr/bin:$PATH

RUN_DIR="${1:-${VIDEOAZR_ROOT}/logs/wandb/wandb/latest-run}"
# 심볼릭 링크(latest-run)는 실제 경로로 풀어서 찍는다. 새 잡이 뜨면 링크가 옮겨가므로
# 어느 런을 붙잡았는지 로그에 남아 있어야 나중에 대조할 수 있다.
RUN_DIR="$(readlink -f "${RUN_DIR}")"

if [[ ! -d "${RUN_DIR}" ]]; then
    echo "런 디렉토리가 없다: ${RUN_DIR}" >&2
    exit 1
fi
if ! compgen -G "${RUN_DIR}/*.wandb" > /dev/null; then
    echo "트랜잭션 로그(.wandb)가 없다: ${RUN_DIR}" >&2
    exit 1
fi
# 자격증명은 /data 에서 읽는다. 홈은 노드마다 따로라 로그인 노드에서 만든 ~/.netrc 가
# 계산 노드에는 없다. wandb 는 NETRC 환경변수를 먼저 본다(wbnetrc.py:182).
export NETRC="${NETRC:-/data/sooa/.netrc}"
if [[ -z "${WANDB_API_KEY:-}" ]] && ! grep -qs 'api\.wandb\.ai' "${NETRC}"; then
    echo "wandb 자격증명이 ${NETRC} 에 없다. 먼저 'NETRC=${NETRC} wandb login' 을 하고 다시 던져라." >&2
    exit 1
fi

echo "[$(date '+%m-%d %H:%M:%S')] live sync 시작: ${RUN_DIR}"

# --live: 아직 안 끝난 로그를 계속 다시 읽는다. 학습 잡이 깨끗하지 않게 죽으면
#         (exit 레코드를 못 남기면) 이 프로세스는 영영 기다린다. SLURM 시간 제한이
#         그 경우의 안전장치이고, 필요하면 scancel 로 끊으면 된다.
#         이미 올라간 부분은 그대로 남는다.
# --yes:  비대화형이라 확인 프롬프트를 띄우면 멈춘다.
wandb beta sync --live --yes "${RUN_DIR}"
rc=$?
echo "[$(date '+%m-%d %H:%M:%S')] live sync 종료 (rc=${rc})"
exit "${rc}"
