#!/usr/bin/env bash
# 잡 ID로 필요한 산출물을 찾아 SSH 연결 하나로 tar.gz 전송 후 로컬에 푼다.
# 서버에는 압축 파일을 만들지 않는다. 전송 실패 시 로컬 압축은 폐기하고 풀지 않는다.
# 기본 호스트: trinity (VIDEOMAZE_HOST 또는 --host로 변경).
# bash azr/scripts/ops/pull_run_artifacts.sh 216764 216768 216763 216765
# bash azr/scripts/ops/pull_run_artifacts.sh --host trinity --adapters 50,100 --frames 216764
# --dest DIR: 저장 폴더 (기본: 레포/server_artifacts, 서버 상대 경로 보존)
# --dry-run: 원격 파일 목록만 확인, 전송/압축 해제 없음
# --local: 서버 안에서 SSH 없이 실행 (REMOTE_ROOT로 원본 루트 지정 가능)
# 기존 파일은 덮어쓴다. --frames는 지정된 모든 런의 프레임을 포함한다.
set -euo pipefail

HOST="${VIDEOMAZE_HOST:-trinity}"
REMOTE_ROOT="${REMOTE_ROOT:-/data/sooa/project/self-evol/videomaze}"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/server_artifacts"   # <로컬 체크아웃 루트>/server_artifacts
ADAPTERS=""
FRAMES=0
DRY=0
JOBS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --local) HOST=""; shift ;;
        --dest) DEST="$2"; shift 2 ;;
        --adapters) ADAPTERS="$2"; shift 2 ;;          # 예: 100 또는 50,100
        --frames) FRAMES=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n 2,10p "$0"; exit 0 ;;
        *) JOBS+=("$1"); shift ;;
    esac
done
[[ ${#JOBS[@]} -gt 0 ]] || { echo "잡 번호를 하나 이상 주세요 (--help)" >&2; exit 2; }

for job in "${JOBS[@]}"; do
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "잘못된 잡 ID: $job" >&2; exit 2; }
done
[[ -z "$ADAPTERS" || "$ADAPTERS" =~ ^[0-9]+(,[0-9]+)*$ ]] || {
    echo "--adapters는 50,100 같은 숫자 목록이어야 합니다" >&2; exit 2;
}

# 명령을 인자로 보간하지 않고 bash 입력으로 전달해 경로의 공백도 보존한다.
remote_script() {
    printf 'ROOT=%q\nADAPTERS=%q\nFRAMES=%q\nDRY=%q\n' "$REMOTE_ROOT" "$ADAPTERS" "$FRAMES" "$DRY"
    printf 'JOBS=('
    printf ' %q' "${JOBS[@]}"
    printf ' )\n'
    cat <<'REMOTE'
set -euo pipefail
cd "$ROOT"
shopt -s nullglob
files=()
add() {
    [[ -e "$1" ]] || { echo "필수/요청 파일 없음: $1" >&2; exit 1; }
    files+=("$1")
    echo "   포함: $1" >&2
}
for job in "${JOBS[@]}"; do
    matches=(logs/wandb/wandb/*run-*-${job})
    if (( ${#matches[@]} != 1 )); then
        echo "잡 ${job}: wandb 경로가 ${#matches[@]}개입니다. 정확히 1개여야 합니다." >&2
        exit 1
    fi
    wdir="${matches[0]}"
    wname="${wdir##*/}"
    run=$(sed -E 's/^(offline-)?run-[0-9]{8}_[0-9]{6}-//; s/-[0-9]+$//' <<<"$wname")
    ckpt="azr/checkpoints/$run"
    echo "## ${job} -> ${run}" >&2
    for f in motion_buffer.json seed_set.json latest_checkpointed_iteration.txt experiment_signature.txt; do
        add "$ckpt/$f"
    done
    add "$wdir"
    logs=(azr/experiments/*/logs/${job}-*.out azr/experiments/*/logs/${job}-*.err)
    if (( ${#logs[@]} == 0 )); then
        echo "잡 ${job}: 잡 로그 없음" >&2; exit 1
    fi
    for f in "${logs[@]}"; do add "$f"; done
    if [[ -n "$ADAPTERS" ]]; then
        for step in ${ADAPTERS//,/ }; do
            printf -v d 'checkpoint-step-%06d' "$((10#$step))"
            add "$ckpt/adapters/$d"
        done
    fi
    if (( FRAMES )); then add "$ckpt/motion_render/persistent/frames"; fi
done
if (( DRY )); then
    echo "미리보기 완료: ${#files[@]}개 경로 (전송 없음)" >&2
else
    echo "${#files[@]}개 경로 압축 전송 중…" >&2
    tar -cf - -- "${files[@]}" | gzip -c
fi
REMOTE
}
transfer() {
    if [[ -n "$HOST" ]]; then
        # 사용자 SSH 설정에 연결 재사용이 있어도 전용 소켓은 만들지 않는다.
        remote_script | ssh -T -o ControlMaster=no -o ControlPath=none \
            -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
            "$HOST" bash -s
    else
        remote_script | bash -s
    fi
}
if (( DRY )); then
    transfer
    exit 0
fi
TMP_ARCHIVE=$(mktemp "${TMPDIR:-/tmp}/videomaze-artifacts.XXXXXX")
trap 'rm -f "$TMP_ARCHIVE"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if ! transfer > "$TMP_ARCHIVE"; then
    echo "전송 실패: 압축을 풀지 않았습니다. 기존 로컬 파일은 그대로입니다." >&2
    exit 1
fi
# 전송 성공과 압축 무결성을 모두 확인한 뒤에만 기존 산출물을 갱신한다.
gzip -t "$TMP_ARCHIVE"
tar -tzf "$TMP_ARCHIVE" > /dev/null
mkdir -p "$DEST"
echo "전송 완료. 압축 해제 중 -> $DEST/"
tar -xzf "$TMP_ARCHIVE" -C "$DEST"
echo "전체 완료: ${#JOBS[@]}개 잡 -> $DEST/"
