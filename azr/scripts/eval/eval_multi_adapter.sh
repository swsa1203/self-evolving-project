#!/usr/bin/env bash
#SBATCH --job-name=videoazr-eval-multi
#SBATCH --partition=batch_vll
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=30G
#SBATCH --exclude=vll7,vll1
# ^ vll7 은 sm_120 커널이 평가 환경 torch 에 없어 첫 generate 에서 전 랭크가 죽는다
#   (eval_modirect.sh 주석 참고). vll1 은 drained (2026-09-17).
#   벤치마크별로 데이터가 없는 노드는 제출 시 --exclude 를 더 붙인다:
#     TOMATO  -> vll2 에 데이터 없음 (가용: vll3,4,5,6)
#     MVBench -> 전 노드 가용 (vll2,3,4,5,6)
#     SynBench(R2R *_nas) -> NAS 사본이라 노드 무관
#   노드별 데이터 위치 전수 조사는 setup_eval_harness.sh 의 표 주석에 있다.
#SBATCH --time=12:00:00
#SBATCH --output=logs/%A-%x.out
#SBATCH --error=logs/%A-%x.err
#
# 한 벤치마크에 여러 adapter 를 **한 잡 안에서 순서대로** 평가한다.
#
# 왜 있는가: 어댑터 N 개 × 벤치마크 M 개를 eval_modirect.sh 로 하나씩 올리면
# 큐에 N*M 줄이 서고, 같은 노드를 지정한 잡들이 4 GPU 씩 번갈아 잡으며 서로
# 기다린다 (2026-09-16, 18 줄이 서서 사용자가 "지저분하다"고 정리 요청).
# 벤치마크 하나 = 잡 하나로 묶으면 큐는 M 줄이고, 데이터셋 사본(.runs)·로그도
# 벤치마크별로 한 곳에 모인다. 단일 adapter 잡이 필요하면 eval_modirect.sh 를
# 그대로 쓰면 된다 -- 이 래퍼는 그 스크립트를 adapter 마다 자식 프로세스로
# 부르는 것뿐이라 검증·config 생성 로직은 한 곳(eval_modirect.sh)에만 있다.
#
# 사용법:
#   ADAPTERS="tagA=/path/to/adapterA tagB=/path/to/adapterB" \
#   BENCHMARK=mvbench_data2 TAG_SUFFIX=_mvb \
#   CKPT=/data/taesoo270/project/MPU/vlm/checkpoints/Qwen3-VL-2B-Instruct \
#     sbatch -w vll5 azr/scripts/eval/eval_multi_adapter.sh
#
#   - ADAPTERS  : 공백으로 나눈 "RUN_TAG=ADAPTER_DIR" 목록. RUN_TAG 는 결과
#                 디렉토리 접미사이고 TAG_SUFFIX 가 뒤에 붙는다(같은 어댑터를
#                 벤치마크마다 다른 태그로 돌리기 위해 -- eval_modirect.sh 는
#                 RUN_TAG 별 작업 사본을 rm -rf 로 새로 만들기 때문에 벤치마크가
#                 달라도 태그는 달라야 한다).
#   - CKPT      : 어댑터들이 학습된 base HF 디렉토리 (eval_modirect.sh 가
#                 adapter_metadata 의 model_path 와 대조해 다르면 거부한다).
#
# 한 adapter 가 실패해도 나머지는 계속 돌고, 마지막에 실패 목록을 찍고 1 로
# 끝난다. 40분짜리 평가 다섯 개를 한 개의 오타 때문에 통째로 날리지 않기 위해서다.
set -uo pipefail

VIDEOAZR_ROOT="${VIDEOAZR_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
CKPT="${CKPT:?CKPT (base HF dir) 가 필요하다}"
BENCHMARK="${BENCHMARK:?BENCHMARK 가 필요하다}"
ADAPTERS="${ADAPTERS:?ADAPTERS=\"tag=dir tag=dir ...\" 가 필요하다}"
MODEL="${MODEL:-qwen3vl_2b}"
TAG_SUFFIX="${TAG_SUFFIX:-}"
HARNESS="${HARNESS:-${VIDEOAZR_ROOT}/azr/eval/vlm_harness}"

echo "node=$(hostname) job=${SLURM_JOB_ID:-?} gpus=${SLURM_GPUS_ON_NODE:-?}"
echo "BENCHMARK=${BENCHMARK} MODEL=${MODEL} CKPT=${CKPT}"

failed=()
for pair in ${ADAPTERS}; do
    tag="${pair%%=*}"; adapter="${pair#*=}"
    run_tag="${tag}${TAG_SUFFIX}"
    echo
    echo "=================== [$(date '+%m-%d %H:%M:%S')] ${run_tag}"
    echo "adapter=${adapter}"
    if VIDEOAZR_ROOT="${VIDEOAZR_ROOT}" HARNESS="${HARNESS}" CKPT="${CKPT}" ADAPTER="${adapter}" \
       RUN_TAG="${run_tag}" MODEL="${MODEL}" BENCHMARK="${BENCHMARK}" \
       bash "${VIDEOAZR_ROOT}/azr/scripts/eval/eval_modirect.sh"; then
        echo "[$(date '+%m-%d %H:%M:%S')] ${run_tag}: OK"
    else
        echo "[$(date '+%m-%d %H:%M:%S')] ${run_tag}: FAILED (exit $?)"
        failed+=("${run_tag}")
    fi
    # 하네스의 eval.sh 는 자기 로그를 logs/evaluation/<bench>/<model>-<jobid>.{out,err}
    # 로 exec 리다이렉트한다. 같은 잡 안에서 다음 adapter 가 같은 이름으로 열어
    # 덮어쓰므로, 끝난 것은 run_tag 를 붙여 옮겨 둔다.
    for ext in out err; do
        f="${HARNESS}/logs/evaluation/${BENCHMARK}/${MODEL}-${SLURM_JOB_ID:-interactive}.${ext}"
        [ -f "${f}" ] && mv "${f}" "${f%.${ext}}-${run_tag}.${ext}"
    done
done

echo
if [ "${#failed[@]}" -gt 0 ]; then
    echo "FAILED: ${failed[*]}"; exit 1
fi
echo "all adapters done"
