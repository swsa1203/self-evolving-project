"""오프라인 .wandb 기록을 로그인 없이 터미널에서 표로 보는 도구.

.wandb는 protobuf 레코드 로그라 에디터로 못 연다. 이 스크립트가 history
레코드(스텝별 메트릭)를 파싱해 표 또는 CSV로 뿌린다.

사용 예 (레포 루트에서):
  python azr/scripts/ops/wandb_dump.py --list                   # 런 목록 (이름·시각)
  python azr/scripts/ops/wandb_dump.py                          # 가장 최근 런, 핵심 지표
  python azr/scripts/ops/wandb_dump.py --run main-0p8b          # 이름 일부로 런 선택
  python azr/scripts/ops/wandb_dump.py --keys val/ r_bar        # 키 부분일치 필터
  python azr/scripts/ops/wandb_dump.py --csv out.csv            # 전체 키를 CSV로

폴더명 끝의 ID는 잡 스크립트가 "실험이름-잡번호"로 지정한다 (예:
offline-run-20260807_190000-main-0p8b-181712). 그 이전의 무작위 ID 런들은
--list로 시각을 보고 구분하면 된다.
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

# 기본으로 보여줄 핵심 지표 (--keys를 주면 무시됨)
DEFAULT_KEYS = [
    "val/motion_mcq_acc", "val/motion_lift",
    "motion/solve_mcq_acc", "motion/r_bar_mean", "motion/valid_rate",
    "motion/prop_class/right", "motion/prop_class/left",
    "motion/prop_class/up", "motion/prop_class/down",
    "motion/prop_reward_mean", "motion/sol_reward_mean",
]


def read_history(run_dir: Path) -> list[dict[str, float]]:
    """run 디렉토리의 .wandb에서 스텝별 메트릭 dict 목록을 읽는다."""
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore

    wandb_files = list(run_dir.glob("*.wandb"))
    if not wandb_files:
        sys.exit(f"{run_dir} 안에 .wandb 파일이 없습니다")
    ds = datastore.DataStore()
    ds.open_for_scan(str(wandb_files[0]))
    hists: list[dict[str, float]] = []
    while True:
        try:
            data = ds.scan_data()
        except Exception:
            break
        if data is None:
            break
        rec = pb.Record()
        try:
            rec.ParseFromString(data)
        except Exception:
            continue
        if rec.WhichOneof("record_type") == "history":
            row = {}
            for item in rec.history.item:
                key = item.key or "/".join(item.nested_key)
                try:
                    row[key] = float(item.value_json)
                except ValueError:
                    pass                      # 숫자가 아닌 값은 건너뜀
            hists.append(row)
    return hists


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", help="offline-run-* 디렉토리 경로 또는 폴더명 일부 (기본: 가장 최근 런)")
    ap.add_argument("--list", action="store_true", help="런 목록만 출력")
    ap.add_argument("--keys", nargs="*", help="이 부분문자열이 들어간 키만 표시")
    ap.add_argument("--csv", help="전체 키를 이 경로에 CSV로 저장")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[3] / "logs/wandb/wandb"
    # online 런은 폴더가 run-*, offline 런은 offline-run-* 다. 2026-09-26 부터 /data/sooa/.netrc 로
    # online 이 기본이 되어 둘 다 잡는다(로컬 .wandb 기록은 online 이어도 똑같이 남는다).
    runs = sorted(glob.glob(str(root / "offline-run-*")) + glob.glob(str(root / "run-*")),
                  key=lambda d: Path(d).name.split("run-", 1)[1])

    if args.list:
        if not runs:
            sys.exit(f"{root} 아래에 offline 런이 없습니다")
        for r in runs:
            n_steps = len(read_history(Path(r)))
            print(f"{Path(r).name}  (스텝 기록 {n_steps}개)")
        return 0

    if args.run and Path(args.run).exists():
        run_dir = Path(args.run)
    elif args.run:
        matches = [r for r in runs if args.run in Path(r).name]
        if not matches:
            sys.exit(f"'{args.run}'와 일치하는 런이 없습니다 (--list로 확인)")
        run_dir = Path(matches[-1])           # 같은 이름이면 가장 최근 것
    else:
        if not runs:
            sys.exit(f"{root} 아래에 offline 런이 없습니다")
        run_dir = Path(runs[-1])
    print(f"런: {run_dir.name}\n")

    hists = read_history(run_dir)
    if not hists:
        sys.exit("history 레코드가 없습니다 (아직 스텝이 기록되지 않았을 수 있음)")

    all_keys = sorted({k for h in hists for k in h if k != "_step"})
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["_step"] + all_keys)
            for h in hists:
                w.writerow([h.get("_step")] + [h.get(k) for k in all_keys])
        print(f"{len(hists)}개 스텝 x {len(all_keys)}개 키 -> {args.csv}")
        return 0

    if args.keys:
        keys = [k for k in all_keys if any(s in k for s in args.keys)]
    else:
        keys = [k for k in DEFAULT_KEYS if k in all_keys]
    if not keys:
        print("일치하는 키가 없습니다. 사용 가능한 키:")
        for k in all_keys:
            print(" ", k)
        return 1

    short = [k.split("/")[-1][:14] for k in keys]
    print("step  " + "  ".join(f"{s:>14}" for s in short))
    for h in hists:
        cells = []
        for k in keys:
            v = h.get(k)
            cells.append(f"{v:>14.3f}" if v is not None else f"{'-':>14}")
        print(f"{int(h.get('_step', -1)):>4}  " + "  ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
