#!/usr/bin/env bash
# taesoo270 님의 VLM 평가 하네스를 우리 쪽으로 미러링한다 (멱등, 로그인 노드에서 실행).
#
# 왜 심볼릭 링크가 아니라 복사인가:
#   src/evaluation/benchmark.py 가 결과 저장 경로를
#       PROJECT_ROOT = Path(__file__).resolve().parents[2]
#   로 유도한다. .resolve() 는 심링크를 풀어버리므로, 링크로 걸면 PROJECT_ROOT 가
#   다시 taesoo270 님 디렉토리가 되고 outputs/ 쓰기가 권한 오류로 죽는다.
#   진짜 복사본이어야 결과가 우리 트리에 떨어진다. src+configs+scripts 합쳐 ~4MB.
#
# 왜 우리 config 를 따로 쓰는가:
#   업스트림 benchmark YAML 의 data_root 는 /local_datasets/... 인데 이 노드-로컬
#   경로는 vll6 에만 있다. 어느 노드에서든 돌 수 있게 NAS 사본을 가리키는 벤치마크
#   YAML 을 따로 둔다 (업스트림 파일은 건드리지 않는다).
#
# 사용법:  bash azr/scripts/eval/setup_eval_harness.sh
set -euo pipefail

UPSTREAM="${UPSTREAM:-/data/taesoo270/project/MPU/vlm}"
AZR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HARNESS="${HARNESS:-${AZR}/eval/vlm_harness}"

[ -d "${UPSTREAM}/src/evaluation" ] || { echo "업스트림 하네스가 없다: ${UPSTREAM}" >&2; exit 1; }

mkdir -p "${HARNESS}"

# 업스트림 코드/설정은 매번 새로 덮어쓴다 (우리가 손대는 파일이 아니다).
# __pycache__ 는 그쪽 인터프리터로 만들어진 것이라 가져오면 혼란만 준다.
rsync -a --delete --exclude='__pycache__' \
    "${UPSTREAM}/src/" "${HARNESS}/src/"
rsync -a --delete --exclude='__pycache__' \
    "${UPSTREAM}/configs/" "${HARNESS}/configs/"
rsync -a --delete --exclude='__pycache__' \
    "${UPSTREAM}/scripts/" "${HARNESS}/scripts/"

# outputs/ 와 logs/ 는 rsync 대상 밖 — 우리 결과물이 사는 곳이다.
mkdir -p "${HARNESS}/outputs" "${HARNESS}/logs"

# 복사본은 통째로 런타임 산출물이다. 우리가 소유하는 파일(아래 벤치마크 YAML)만
# 예외로 추적한다. 화이트리스트는 아래 BENCHMARKS 표에서 생성된다.
#
# 표 한 줄 = 우리가 따로 만드는 벤치마크 하나.
#   "업스트림 YAML : 우리 이름 : <경로키>=<값> : prompt=<모드>".
# 파일명이 곧 결과 디렉토리 이름(outputs/<benchmark>/...)이 되므로 접미사가 어느 사본으로
# 돌았는지 눈으로 구분해 준다. 러너는 이름 접두사(R2R_video*, tomato*, mvbench*)로 고르므로
# 접두사는 유지해야 한다.
#
# --- 데이터가 노드별로 어디 있는지 (2026-09-17 vll2~vll7 전수 확인, vll1 은 drained) ---
#
#   TOMATO   /local_datasets/TOMATO/videos          vll4 vll6 원본, vll3 vll5 는 우리가 건
#                                                   심링크(-> /local_datasets/vlm_direction/TOMATO/videos).
#                                                   vll2 에는 아예 없다. 1,417 mp4, 표본 md5 전 노드 동일.
#   MVBench  /local_datasets/vlm_direction/mvbench  vll2 vll3 vll4 vll6 원본(노드마다 실체는
#                                                   /data2 /data3 로 다름), vll5 는 우리가 건 심링크.
#                                                   vll7 은 /local_datasets/mvbench 에만 있다.
#                                                   표본 md5 전 노드 동일.
#   R2R      /local_datasets/vlm_direction/vlm_direction_testbed/<bench>
#                                                   vll2~vll7 전 노드에 있다. R2R_video_1500 은
#                                                   24,000 mp4, metadata md5 전 노드 동일.
#
# 그래서 TOMATO 와 MVBench 는 **업스트림 YAML 을 그대로 쓴다** -- 업스트림 경로가 이미
# 위 공통 경로이고, 우리가 심링크로 구멍을 메웠기 때문이다. 우리 사본을 따로 만들면
# 업스트림 참조 수치와 결과 디렉토리가 갈리기만 한다.
#
# 노드 제약(평가 잡 제출 시): TOMATO 는 vll3,4,5,6 / MVBench 는 vll2,3,4,5,6.
# vll7 은 sm_120 커널이 없어 어차피 제외, vll1 은 drained.
#
# prompt=train : 업스트림이 2026-09-03 에 모든 벤치마크 프롬프트를 "Select the best answer ..."
#   로 바꿨다. 우리 SynBench 결과(sb_*, a2p_*)는 전부 그 이전 프롬프트 -- 학습 데이터와 같은
#   "You are a helpful assistant." + "{question}\n\nOptions:\n{options}\n\nAnswer with the
#   option letter only" -- 로 나왔으므로, 비교가 깨지지 않게 SynBench 만 옛 프롬프트를 유지한다.
#   TOMATO/MVBench 는 업스트림 참조값(base, arm2.2, videomaze-v1)이 전부 새 프롬프트로 나왔으니
#   업스트림 YAML 그대로 둔다. "프롬프트를 바꾸지 않는다"는 원칙은 같고 기준만 다르다.
BENCHMARKS=(
    "R2R_video_4way_1500_mid:R2R_video_4way_1500_mid_nas:data_root=/data/mreraser/datasets/vlm_direction/R2R_video_4way_1500_mid:prompt=train"
    "R2R_video_1500:R2R_video_1500_nodelocal:data_root=/local_datasets/vlm_direction/vlm_direction_testbed/R2R_video_1500:prompt=train"
)

{
cat <<'EOF'
/src/
/scripts/
/outputs/
/logs/
/.runs/
/configs/*
!/configs/benchmarks/
/configs/benchmarks/*
EOF
for entry in "${BENCHMARKS[@]}"; do
    IFS=: read -r _ out _ _ <<<"${entry}"
    echo "!/configs/benchmarks/${out}.yaml"
done
} > "${HARNESS}/.gitignore"

for entry in "${BENCHMARKS[@]}"; do
    IFS=: read -r bench out pathkv promptkv <<<"${entry}"
    pathkey="${pathkv%%=*}"; pathval="${pathkv#*=}"
    promptmode="${promptkv#prompt=}"
    # NAS 사본은 로그인 노드에서 보이므로 있는지 확인한다. 노드 로컬(/data2)은
    # 여기서 안 보일 수 있어 건너뛴다 -- 그건 잡이 시작 2분 안에 missing_video 로
    # 드러난다.
    if [[ "${pathval}" == /data/* ]] && [ ! -d "${pathval}" ]; then
        echo "NAS 사본이 없다: ${pathval} (rsync 로 먼저 떠야 한다)" >&2; exit 1
    fi
    python3 - "${UPSTREAM}/configs/benchmarks/${bench}.yaml" \
              "${HARNESS}/configs/benchmarks/${out}.yaml" \
              "${pathkey}" "${pathval}" "${promptmode}" <<'PYEOF'
import sys

src, dst, key, val, prompt_mode = sys.argv[1:6]

TRAIN_PROMPT = {
    "system": '"You are a helpful assistant."',
    "user_template": '"{question}\\n\\nOptions:\\n{options}\\n\\nAnswer with the option letter only (A, B, C, ...)."',
}

lines = open(src, encoding="utf-8").read().splitlines(keepends=True)
out, patched, prompt_patched = [], False, set()
in_prompt = False
for line in lines:
    stripped = line.lstrip()
    indent = line[: len(line) - len(stripped)]
    if stripped.startswith(f"{key}:"):
        out.append(f"{indent}{key}: {val}\n")
        patched = True
        continue
    if not line.startswith((" ", "\t", "#", "\n")):
        in_prompt = stripped.startswith("prompt:")
    if in_prompt and prompt_mode == "train":
        k = stripped.split(":", 1)[0]
        if k in TRAIN_PROMPT:
            out.append(f"{indent}{k}: {TRAIN_PROMPT[k]}\n")
            prompt_patched.add(k)
            continue
    out.append(line)
assert patched, f"{key} 를 못 찾았다: {src} (업스트림 스키마가 또 바뀐 듯)"
if prompt_mode == "train":
    assert prompt_patched == set(TRAIN_PROMPT), f"prompt 블록을 못 찾았다: {src}"
elif prompt_mode != "upstream":
    raise SystemExit(f"prompt 모드가 이상하다: {prompt_mode}")

header = (
    "# 자동 생성: azr/scripts/eval/setup_eval_harness.sh\n"
    f"# 원본: {src}\n"
    f"# 차이 1: dataset.{key} -> {val}. 업스트림의 /local_datasets 경로는 노드-로컬이라\n"
    "# 언제 지워질지 모르고 노드마다 내용이 같다는 보장도 없다.\n"
)
if prompt_mode == "train":
    header += (
        "# 차이 2: prompt.system / user_template 을 학습 데이터와 같은 옛 프롬프트로 고정.\n"
        "# 업스트림은 2026-09-03 에 프롬프트를 바꿨지만 우리 기존 결과는 전부 옛 것으로\n"
        "# 나왔으므로 비교를 위해 유지한다 (setup_eval_harness.sh 의 표 주석 참고).\n"
    )
open(dst, "w", encoding="utf-8").write(header + "".join(out))
print(f"wrote {dst}")
PYEOF
done

echo "하네스 준비 완료: ${HARNESS}"
