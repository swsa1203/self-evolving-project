#!/usr/bin/env python3
"""MoDirect-SynBench 결과 요약을 한 표로 모은다.

하네스는 런마다 outputs/<benchmark>/<model>_<mode>_<benchmark>_<RUN_TAG>/
아래에 qwen3vl_2b_summary.json 을 남긴다. 체크포인트별로 흩어진 그 파일들을
읽어 "스텝이 올라가면서 무엇이 좋아졌는가"를 한눈에 보이게 찍는다.

방향별(per_direction) 정확도를 같이 찍는 이유: 학습 쪽 val 에서 left 가 가장
늦게 배워졌다는 관찰이 이 벤치마크에서도 보이는지가 핵심 질문이라서다.

사용:
    python3 azr/scripts/eval/collect_r2r.py [--benchmark R2R_video_1500_nodelocal]
    python3 azr/scripts/eval/collect_r2r.py --tags base_2b_zeroshot_r2r1500 arm2_...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2] / "eval" / "vlm_harness"


def find_summaries(benchmark: str, tags: list[str] | None) -> list[tuple[str, Path]]:
    root = HARNESS / "outputs" / benchmark
    if not root.is_dir():
        return []
    prefix = f"qwen3vl_2b_vanilla_{benchmark}_"
    found = []
    for d in sorted(root.iterdir()):
        if not d.name.startswith(prefix):
            continue
        tag = d.name[len(prefix):]
        if tags and tag not in tags:
            continue
        summary = d / "qwen3vl_2b_summary.json"
        if summary.is_file():
            found.append((tag, summary))
    return found


def sort_key(tag: str):
    """base 를 맨 앞에, 나머지는 stepN 의 N 순서로."""
    import re
    m = re.search(r"step(\d+)", tag)
    return (1, int(m.group(1))) if m else (0, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="R2R_video_1500_nodelocal")
    ap.add_argument("--tags", nargs="*", default=None)
    args = ap.parse_args()

    rows = find_summaries(args.benchmark, args.tags)
    if not rows:
        print(f"결과가 아직 없다: {HARNESS / 'outputs' / args.benchmark}")
        return
    rows.sort(key=lambda r: sort_key(r[0]))

    dirs = ["right", "left", "up", "down"]
    cats = ["obj_color", "obj_place", "shape_color", "shape_place"]

    def pct(x):
        return f"{100 * x:5.1f}"

    print(f"벤치마크: {args.benchmark}  (카테고리당 6000, 총 24000)")
    print()
    head = f"{'run':<34}{'전체':>7}" + "".join(f"{d:>8}" for d in dirs) \
        + "".join(f"{c:>13}" for c in cats) + f"{'파싱실패':>9}"
    print(head)
    print("-" * len(head))
    for tag, path in rows:
        s = json.loads(path.read_text())
        line = f"{tag:<34}{pct(s['overall']['accuracy']):>7}"
        line += "".join(f"{pct(s['per_direction'][d]['accuracy']):>8}" for d in dirs)
        line += "".join(f"{pct(s['per_category'][c]['accuracy']):>13}" for c in cats)
        line += f"{s.get('parse_fail_count', 0):>9}"
        print(line)


if __name__ == "__main__":
    main()
