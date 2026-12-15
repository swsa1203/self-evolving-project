#!/usr/bin/env bash
#SBATCH --job-name=ckpt2adapter
#SBATCH --partition=batch_vll
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --exclude=vll1
# ^ GPU 를 쓰지 않는 잡이라 --gres 없음. 병목은 NFS 읽기지 연산이 아니다
#   (건당 155초 중 141초가 샤드 8GB 읽기, 2026-09-17 계측).
#   vll1 은 drained. 그 외 노드는 /data 가 같은 NFS 라 어디든 무방하다.
#SBATCH --time=12:00:00
#SBATCH --output=/data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.out
#SBATCH --error=/data/lwi2765/repos/motion-understanding/videomaze/logs/%A-%x.err
#
# azr/checkpoints 의 verl FSDP2 체크포인트를 LoRA 어댑터로 바꾸고 원본을 지운다.
# 실제 작업은 azr/scripts/eval/checkpoints_to_adapters.sh 가 한다 -- 이 파일은 그걸
# 계산 노드에 올리는 래퍼다.
#
# 왜 SLURM 인가: 로그인 노드에서 순차로 돌리면 6 시간이 걸리고 세션이 끊기면
# 같이 죽는다. 계산 노드에서 워커 8 개로 돌리면 NFS 대역폭을 나눠 받아
# 1~2 시간이면 끝나고, 세션과 무관하게 산다.
#
#   sbatch azr/scripts/eval/ckpt_to_adapters.sh          # 변환 + 원본 삭제
#   sbatch azr/scripts/eval/ckpt_to_adapters.sh --keep   # 변환만
#   JOBS=4 sbatch azr/scripts/eval/ckpt_to_adapters.sh   # 워커 수 조절
#
# 워커 기본값이 8 인 이유: 같은 NFS 에 평가 잡과 CoT 추출 잡이 같이 붙어 있어
# 더 올리면 그쪽 처리량을 뺏는다. 다른 잡이 없을 때는 16 까지 올려도 된다.
set -euo pipefail

ROOT="/data/lwi2765/repos/motion-understanding/videomaze"
cd "$ROOT"

JOBS="${JOBS:-8}"

echo "=== node=$(hostname) job=${SLURM_JOB_ID:-none} jobs=$JOBS ==="
df -h /data | tail -1

JOBS="$JOBS" bash azr/scripts/eval/checkpoints_to_adapters.sh -j "$JOBS" "$@"
rc=$?

echo "=== 종료 rc=$rc ==="
df -h /data | tail -1
exit "$rc"
