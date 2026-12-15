#!/usr/bin/bash
#SBATCH -J ub_logprob_ab
#SBATCH -p batch_vll
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH --exclude=vll1
#SBATCH -o /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH -e /data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
# 실험 2 — 실제 모델 log-prob A/B/C/D 비교 (GPU 1장). 인자는 그대로 파이썬에 전달.
set -euo pipefail
ROOT=/data/lwi2765/repos/motion-understanding/videomaze
export VIDEOAZR_ROOT="${ROOT}"
source "${ROOT}/azr/scripts/env.sh"
export PATH=/data/lwi2765/anaconda3/envs/videoazr/bin:$PATH
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python "${ROOT}/azr/scripts/debug/uniform_batch_logprob_ab.py" --rows 160 --grad --onpolicy "$@"
