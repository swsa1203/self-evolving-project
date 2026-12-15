#!/usr/bin/env bash
# 새 서버에서 이 저장소의 conda 환경을 만든다. 멱등하지 않다 -- 이미 있으면 건너뛴다.
#
#   bash azr/scripts/ops/setup_conda_envs.sh            # 학습 환경만
#   bash azr/scripts/ops/setup_conda_envs.sh --with-eval # 평가 환경도
#
# 환경이 둘인 이유: 학습은 torch 2.10+cu128 / transformers 5.5.3 / vllm 0.18 위에서 돌고,
# 평가 하네스는 torch 2.5.1+cu121 / transformers 4.57.1 / flash_attn 위에서 돈다. 한
# 환경에 합칠 수 없다 -- 학습 환경에는 flash_attn 이 없어서 평가 설정의
# attention: flash_attention_2 가 즉사하고, 평가 환경의 낡은 transformers 는 학습이
# 저장하는 새 config 스키마(rope_parameters)를 못 읽는다.
#
# verl 은 설치하지 않는다. azr/verl/ 벤더 체크아웃을 PYTHONPATH 로 쓴다(env.sh).
# pip 로 깔면 둘이 경합해서 어느 쪽이 import 되는지 경로 순서에 달리게 된다.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENVDIR="${ROOT}/azr/env"
WITH_EVAL=0
[[ "${1:-}" == "--with-eval" ]] && WITH_EVAL=1

command -v conda >/dev/null || { echo "conda 가 PATH 에 없다" >&2; exit 1; }
eval "$(conda shell.bash hook)"

have_env() { conda env list | awk '{print $1}' | grep -qx "$1"; }

create() {  # $1=이름  $2=yml
    if have_env "$1"; then
        echo "[skip] 환경 '$1' 이 이미 있다"
        return
    fi
    echo "[create] $1  <-  $2"
    conda env create -n "$1" -f "$2"
}

create videoazr "${ENVDIR}/videoazr.conda.yml"

# CUDA 빌드 교정. conda env export 는 torch 의 로컬 버전 태그(+cu128)를 떨어뜨리므로
# 위 create 가 기본 CUDA 변종을 끌어왔을 수 있다. 이미 맞으면 pip 가 아무것도 안 한다.
echo "[fix] torch CUDA 빌드를 cu128 로 맞춘다"
conda run -n videoazr python -m pip install -q \
    torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
    --index-url https://download.pytorch.org/whl/cu128

if [[ ${WITH_EVAL} -eq 1 ]]; then
    create qwen3vl "${ENVDIR}/qwen3vl_eval.conda.yml"
    echo "[fix] 평가 환경 torch 를 cu121 로 맞춘다"
    conda run -n qwen3vl python -m pip install -q \
        torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu121
    # flash-attn 은 yml 에 두면 안 된다: sdist 의 metadata 단계가 torch 를
    # 요구하는데 env create 의 일괄 pip 에서는 그 순서가 보장되지 않아 새
    # 서버에서 생성 자체가 죽는다 (ariel 잡 409898 실측). torch 를 맞춘 뒤
    # 사전 빌드 wheel(cu12/torch2.5/cp310, cxx11abi FALSE = pip torch 와 일치)
    # 로 넣는다.
    echo "[fix] flash-attn 사전 빌드 wheel 설치"
    conda run -n qwen3vl python -m pip install -q \
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
fi

# --- 검증 -----------------------------------------------------------------
# 버전만 찍고 끝내지 않는다. 이 저장소가 실제로 하는 import 를 그대로 해 봐야
# "환경은 만들어졌는데 학습이 안 도는" 상태를 여기서 잡는다.
echo
echo "[verify] 학습 환경"
PYTHONPATH="${ROOT}/azr:${ROOT}/azr/verl:${ROOT}" conda run -n videoazr python - <<'PY'
import sys, torch, transformers, vllm, verl, video_azr, motionworld
print(f"  python       {sys.version.split()[0]}")
print(f"  torch        {torch.__version__}  (cuda {torch.version.cuda})")
print(f"  transformers {transformers.__version__}")
print(f"  vllm         {vllm.__version__}")
print(f"  verl         {verl.__file__}")
assert "azr/verl" in verl.__file__, "벤더 verl 이 아니라 다른 verl 이 import 됐다"
print("  video_azr / motionworld import OK")
PY

if [[ ${WITH_EVAL} -eq 1 ]]; then
    echo "[verify] 평가 환경"
    conda run -n qwen3vl python - <<'PY'
import torch, transformers, decord, flash_attn
print(f"  torch        {torch.__version__}")
print(f"  transformers {transformers.__version__}")
print(f"  flash_attn   {flash_attn.__version__}")
print(f"  decord       OK")
PY
fi

echo
echo "완료. 다음: conda activate videoazr && pytest"
