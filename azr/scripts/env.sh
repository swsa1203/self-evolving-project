# 학습·머지 실행의 PYTHONPATH를 조립하는 유일한 장소. 사용법:
#   source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
#
# 세 개의 루트를 이 순서로 넣는다:
#   azr/       -> video_azr (트레이너 패키지)
#   azr/verl/  -> 벤더 verl 체크아웃. conda env에 설치된 editable verl(다른
#                 낡은 체크아웃을 가리킴)보다 반드시 앞에 와야 한다.
#   레포 루트   -> motionworld
#
# VIDEOAZR_ROOT 재정의: sbatch는 제출한 스크립트의 spool 복사본을 실행하므로
# BASH_SOURCE 기반 유도가 깨진다. sbatch 대상 스크립트는 체크아웃 루트를
# 환경변수로 받아야 한다(잡 스크립트가 직접 지정). 대화형 실행은 자동 유도.
# zsh 는 BASH_SOURCE 가 없고 source 시 $0 에 파일명을 둔다. 둘 중 있는 쪽을 쓴다 -- 사용자 셸이 zsh 라
# BASH_SOURCE 만 보면 dirname 이 "." 이 되어 repos/azr 같은 없는 경로가 PYTHONPATH 에 들어갔다(2026-09-20).
VIDEOAZR_ROOT="${VIDEOAZR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}"
AZR_DIR="${VIDEOAZR_ROOT}/azr"
export PYTHONPATH="${AZR_DIR}:${AZR_DIR}/verl:${VIDEOAZR_ROOT}:${PYTHONPATH:-}"
