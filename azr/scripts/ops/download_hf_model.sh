#!/bin/bash
# HF 모델 스냅샷 다운로드 (CPU 잡, 재개 가능).
#
#   sbatch azr/scripts/ops/download_hf_model.sh [REPO_ID] [DEST_ROOT]
#   기본: Qwen/Qwen3-VL-4B-Instruct -> /data/lwi2765/ckpts/<모델명>
#
# snapshot_download는 content-addressed 재개가 되므로 중단돼도 재제출하면
# 이어받는다. HF_HUB_OFFLINE을 명시적으로 꺼야 한다 — 학습 스크립트들이
# 세션 환경에 1을 심어두는 경우가 있다.
#SBATCH -J hf_download
#SBATCH -p batch_vll
#SBATCH --exclude=vll7,vll1
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH -e /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err

set -euo pipefail
REPO_ID="${1:-Qwen/Qwen3-VL-4B-Instruct}"
DEST_ROOT="${2:-/data/lwi2765/ckpts}"
DEST="${DEST_ROOT}/$(basename "${REPO_ID}")"
mkdir -p "${DEST}"

export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
# 인증 토큰이 있으면 사용 (rate limit 완화 -> 훨씬 빠름). 홈이 노드별이라
# ~/.cache/huggingface/token 대신 /data의 파일을 읽는다.
if [[ -f /data/lwi2765/.hf_token ]]; then
    export HF_TOKEN="$(cat /data/lwi2765/.hf_token)"
    echo "[download] HF_TOKEN 사용 (authenticated)"
fi
/data/lwi2765/anaconda3/envs/videoazr/bin/python - "$REPO_ID" "$DEST" <<'EOF'
import sys
from huggingface_hub import snapshot_download

repo_id, dest = sys.argv[1], sys.argv[2]
path = snapshot_download(repo_id=repo_id, local_dir=dest,
                         max_workers=8)
print(f"downloaded {repo_id} -> {path}")
EOF

echo "== 파일 검증 =="
ls -la "${DEST}" | head -20
/data/lwi2765/anaconda3/envs/videoazr/bin/python - "$DEST" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
cfg = json.loads((d / "config.json").read_text())
n_bytes = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
print(f"model_type={cfg.get('model_type')}  총 {n_bytes/1e9:.2f} GB")
assert any(d.glob("*.safetensors")), "safetensors 가중치가 없다"
EOF
echo "DOWNLOAD_DONE ${DEST}"
