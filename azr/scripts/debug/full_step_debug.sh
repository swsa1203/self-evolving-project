#!/usr/bin/env bash
# Debug the REAL full pipeline on GPU under debugpy, reusing the proven s3
# one-step overrides (no config duplication). Run this INSIDE a GPU allocation,
# then attach VS Code ("Video-AZR: full pipeline (attach :5678)").
#
#   salloc -p batch_vll -w vll7 --gres=gpu:1 --cpus-per-task=8 --mem=96G -t 2:00:00
#   bash scripts/debug/full_step_debug.sh        # waits for the debugger
#
# Breakpoint scope:
#   - DRIVER-side code (run_ppo, trainer construction, init_workers) -> hit via
#     the debugpy attach below.
#   - _motion_step / fit / _generate run inside the MotionTaskRunner *Ray actor*
#     (separate process) -> a plain attach will NOT stop there. Two ways in:
#       (a) RAY_DEBUG=1 is exported here: put breakpoint() in trainer.py and use
#           the "Ray Distributed Debugger" VS Code extension, OR
#       (b) for pure logic/wiring, use "Video-AZR: step dry-run" which runs
#           _motion_step in THIS process with the 3 GPU boundaries stubbed.
set -uo pipefail
REPO=/data/lwi2765/repos/motion-understanding/videomaze/azr
export PATH=/data/lwi2765/anaconda3/envs/videoazr/bin:$PATH
export PYTHONUNBUFFERED=1
export LORA_RANK=0                 # full-param
export FREE_CACHE_ENGINE=False     # resident vLLM (fast gen; 96GB node)
export GPU_MEM_UTIL=0.7
export RAY_DEBUG=1                  # enable Ray actor breakpoints via breakpoint()
export PYLAUNCH="python -m debugpy --listen 127.0.0.1:5678 --wait-for-client"
if [ "${CUDA_VISIBLE_DEVICES:-}" = "" ]; then
  echo "WARN: no GPU bound (CUDA_VISIBLE_DEVICES unset). Run inside 'salloc ... --gres=gpu:1'." >&2
fi
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none}  waiting for VS Code attach on :5678 ..."
cd "$REPO"
exec bash scripts/smoke/s3_one_step.sh
