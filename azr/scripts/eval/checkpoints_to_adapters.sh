#!/usr/bin/env bash
# azr/checkpoints의 verl FSDP2 액터 체크포인트를 LoRA 어댑터로 바꾸고 원본을 지운다.
#
# 왜 이게 필요한가: 샤드 하나가 1GB × 8 rank × 스텝 수라 런 하나가 74G까지 간다.
# 학습이 base를 건드리지 않았으므로(추출 스크립트가 --verify-base-samples로 실제
# 확인) 남길 정보는 LoRA 텐서 17.4M개(35MB)뿐이고, 나머지는 base 사본과
# 옵티마이저 상태다. 8.2G -> 35MB, 약 240배.
#
# 왜 병렬인가: 측정해 보니 건당 155초 중 141초가 샤드 8GB를 NFS에서 읽는
# 시간이고, base 대조 검증은 14초, torch import는 5초다 (2026-09-17 계측).
# CPU가 아니라 순수 I/O 바운드라 워커를 늘리면 거의 선형으로 줄어든다.
#
# 삭제는 추출이 0으로 끝나고 adapter_model.bin이 실제로 생긴 뒤에만 한다.
# global_step_<N> 전체를 지우므로 그 스텝에서 resume은 더 이상 불가능하다 --
# 어댑터는 평가용이지 학습 재개용이 아니다.
#
#   bash azr/scripts/eval/checkpoints_to_adapters.sh --dry-run    # 계획만 출력
#   bash azr/scripts/eval/checkpoints_to_adapters.sh -j 8         # 워커 8개로 변환+삭제
#   bash azr/scripts/eval/checkpoints_to_adapters.sh -j 8 --keep  # 변환만, 삭제 안 함
#
# 이미 어댑터가 있는 스텝은 추출을 건너뛰고 원본만 지우므로, 중간에 끊겨도
# 같은 명령을 다시 던지면 이어진다.
#
# 멈출 때는 이 스크립트가 시작 시 찍는 PID만 kill 한다. 공유 계산 노드라
# pgrep/pkill 패턴 kill 은 남의 잡을 잡는다 -- 실제로 extract_cot_adapters.sh 의
# 자식이 같은 패턴에 걸린 적이 있다 (2026-09-17).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CKPT_ROOT="${CKPT_ROOT:-$ROOT/azr/checkpoints}"
PY="${PY:-/data/lwi2765/anaconda3/envs/videoazr/bin/python}"
EXTRACT="$ROOT/azr/scripts/eval/extract_verl_lora_adapter.py"

# base 경로가 런 계열마다 다르다. arm2-structure 계열은 mreraser 스냅샷으로,
# 그 뒤의 arm2p/pporeplay 계열은 taesoo270 사본으로 돌았다 (run_info_*.json 기준).
# 틀린 base를 주면 --verify-base-samples가 걸러내므로 조용히 섞이지는 않는다.
BASE_LEGACY="/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203"
BASE_MAIN="/data/taesoo270/project/MPU/vlm/checkpoints/Qwen3-VL-2B-Instruct"

base_for_run() {
  case "$1" in
    arm2-structure*) echo "$BASE_LEGACY" ;;
    *)               echo "$BASE_MAIN" ;;
  esac
}

# --------------------------------------------------------------------------
# 워커: 체크포인트 하나. xargs가 이 모드로 스크립트를 다시 부른다.
# --------------------------------------------------------------------------
if [[ "${1:-}" == "--one" ]]; then
  actor="$2"; keep="${3:-0}"
  step_dir="$(dirname "$actor")"
  run_dir="$(dirname "$step_dir")"
  run="$(basename "$run_dir")"
  step="$(basename "$step_dir")"; step="${step#global_step_}"
  out="$run_dir/adapters/$(printf 'checkpoint-step-%06d' "$step")"
  size="$(du -sb "$step_dir" 2>/dev/null | cut -f1)"
  human="$(numfmt --to=iec "${size:-0}")"

  if [[ -f "$out/adapter_model.bin" && -s "$out/adapter_model.bin" && -f "$out/adapter_metadata.json" ]]; then
    # 어댑터가 이미 있는데 원본이 남아 있으면 지난 실행이 삭제 전에 끊긴 것이다.
    if (( keep == 0 )); then
      rm -rf "$step_dir" && echo "[skip] $run/$step 어댑터 있음 -> 원본 삭제 ($human)"
    else
      echo "[skip] $run/$step 어댑터 있음"
    fi
    exit 0
  fi

  # 추출 스크립트가 output_dir을 직접 만들지만 그 전에 로그를 리다이렉트하므로
  # adapters/ 부모 디렉토리는 여기서 먼저 만들어야 한다 (2026-09-17 전량 실패 원인).
  mkdir -p "$out"
  if "$PY" "$EXTRACT" \
        --checkpoint-dir "$actor" \
        --output-dir "$out" \
        --base-model-path "$(base_for_run "$run")" \
        --overwrite >"$out/extract.log" 2>&1 \
     && [[ -s "$out/adapter_model.bin" ]]; then
    if (( keep == 0 )); then
      rm -rf "$step_dir"
      echo "[ ok ] $run/$step -> 어댑터, 원본 삭제 ($human)"
    else
      echo "[ ok ] $run/$step -> 어댑터 (원본 유지)"
    fi
    exit 0
  fi

  echo "[FAIL] $run/$step 추출 실패, 원본 유지. 로그: $out/extract.log"
  sed -n '$p' "$out/extract.log" 2>/dev/null | sed 's/^/       | /'
  exit 1
fi

# --------------------------------------------------------------------------
# 부모
# --------------------------------------------------------------------------
JOBS="${JOBS:-1}"
DRY_RUN=0
KEEP=0
while (( $# )); do
  case "$1" in
    -j) JOBS="$2"; shift 2 ;;
    -j*) JOBS="${1#-j}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --keep)    KEEP=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -f "$EXTRACT" ]] || { echo "missing $EXTRACT" >&2; exit 1; }
[[ -x "$PY" ]]      || { echo "missing python: $PY" >&2; exit 1; }

mapfile -t ACTORS < <(find "$CKPT_ROOT" -mindepth 3 -maxdepth 3 -type d -name actor \
                        -path '*/global_step_*/actor' | sort)

total_bytes=0
for a in "${ACTORS[@]}"; do
  total_bytes=$(( total_bytes + $(du -sb "$(dirname "$a")" 2>/dev/null | cut -f1) ))
done

echo "== 대상 ${#ACTORS[@]} 개 / $(numfmt --to=iec "$total_bytes")  (jobs=$JOBS dry_run=$DRY_RUN keep=$KEEP)"
echo "== pid=$$  중단하려면: kill $$   (패턴 kill 금지)"
echo "== 시작 $(date '+%F %T')"

if (( DRY_RUN )); then
  for a in "${ACTORS[@]}"; do
    step_dir="$(dirname "$a")"
    echo "[plan] ${step_dir#$CKPT_ROOT/}  ($(numfmt --to=iec "$(du -sb "$step_dir" | cut -f1)"))"
  done
  echo "== dry-run 종료"
  exit 0
fi

printf '%s\0' "${ACTORS[@]}" \
  | xargs -0 -P "$JOBS" -I{} bash "${BASH_SOURCE[0]}" --one {} "$KEEP"
rc=$?

remaining=$(find "$CKPT_ROOT" -mindepth 2 -maxdepth 2 -type d -name 'global_step_*' | wc -l)
adapters=$(find "$CKPT_ROOT" -path '*/adapters/*' -name adapter_model.bin | wc -l)
echo "== 종료 $(date '+%F %T')  남은 global_step=$remaining  어댑터=$adapters  xargs_rc=$rc"
(( rc == 0 ))
