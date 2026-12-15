#!/usr/bin/env bash
# 서버에서 실행: 잡 ID들의 분석 산출물을 tar.gz 하나로 묶는다. SSH/SCP는 실행하지 않는다.
# bash azr/scripts/ops/pack_run_artifacts.sh 216764 216768 216763 216765
# 기본: 버퍼, seed set, checkpoint step, experiment signature, wandb 폴더, 잡 로그
# --adapters 50,100: 지정 스텝 어댑터 추가 / --frames: held-out 프레임 추가 (픽셀이 런마다 같으니 첫 잡의 것 한 번만)
# --output PATH: 압축 파일 경로 (기본 /data/sooa/packs/videomaze-runs-<잡ID들>.tar.gz — /tmp 는 노드마다 따로라
#                계산 노드에서 만들면 master 에서 scp 할 때 안 보인다)
# --root PATH: 서버 레포 루트 (기본: 이 스크립트가 있는 레포)
# --dry-run: 포함할 경로만 출력. 기존 압축 파일은 덮어쓰지 않는다.
# 상대 경로를 보존하므로 로컬에서 tar -xzf FILE -C server_artifacts 로 풀면 된다.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUTPUT=""
ADAPTERS=""
FRAMES=0
DRY=0
JOBS=()
fail() { echo "$*" >&2; exit 2; }
while (( $# )); do
    case "$1" in
        --root|--output|--adapters)
            (( $# >= 2 )) || fail "$1 값이 필요합니다"
            case "$1" in
                --root) ROOT="$2" ;;
                --output) OUTPUT="$2" ;;
                --adapters) ADAPTERS="$2" ;;
            esac
            shift 2 ;;
        --frames) FRAMES=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        --*) fail "알 수 없는 옵션: $1" ;;
        *) [[ "$1" =~ ^[0-9]+$ ]] || fail "잘못된 잡 ID: $1"
           JOBS+=("$1"); shift ;;
    esac
done
(( ${#JOBS[@]} )) || fail "잡 ID를 하나 이상 지정하세요"
[[ -z "$ADAPTERS" || "$ADAPTERS" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "--adapters 예: 50,100"
if [[ -z "$OUTPUT" ]]; then
    suffix=$(IFS=-; echo "${JOBS[*]}")
    OUTPUT="${PACK_DIR:-/data/sooa/packs}/videomaze-runs-${suffix}.tar.gz"
fi
# --output 상대 경로는 호출한 작업 디렉터리를 기준으로 한다.
[[ "$OUTPUT" == /* ]] || OUTPUT="$PWD/$OUTPUT"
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
    if (( FRAMES )) && [[ "$job" == "${JOBS[0]}" ]]; then add "$ckpt/motion_render/persistent/frames"; fi
done
if (( DRY )); then
    echo "미리보기 완료: ${#files[@]}개 경로 -> $OUTPUT"
    exit 0
fi
[[ ! -e "$OUTPUT" && ! -L "$OUTPUT" ]] || fail "이미 존재합니다. --output으로 다른 경로를 지정하세요: $OUTPUT"
mkdir -p "$(dirname "$OUTPUT")"
TEMP_ARCHIVE=$(mktemp "${OUTPUT}.partial.XXXXXX")
trap 'rm -f "$TEMP_ARCHIVE"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "압축 중: ${#files[@]}개 경로…"
# pipefail로 tar 실패(실행 중 변경된 파일 포함)가 정상 압축으로 보이지 않도록 한다.
COPYFILE_DISABLE=1 tar -cf - -- "${files[@]}" | gzip -c > "$TEMP_ARCHIVE"
gzip -t "$TEMP_ARCHIVE"
tar -tzf "$TEMP_ARCHIVE" > /dev/null
# 같은 파일시스템의 hard link로 완성본만 게시하고 기존 파일 덮어쓰기를 방지한다.
ln "$TEMP_ARCHIVE" "$OUTPUT"
echo "완료: $OUTPUT"
du -h "$OUTPUT"
