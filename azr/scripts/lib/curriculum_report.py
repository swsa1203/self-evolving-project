"""ARM2 curriculum 분석: 각 arm이 실제로 무엇을 만들고 무엇을 학습시켰나.

입력은 트레이너가 step마다 남기는 {run_dir}/curriculum/step_*.jsonl (기록만
하고 프롬프트로는 절대 되돌아가지 않는 사후 자료)이고, 출력은 실험 보고의
'발견 행동'과 '개선'을 분리해 읽을 수 있는 집계다:

  * step별: 유효 proposal 비율, mean r̄, class×shape 생성 수, mapping-conflict
    생성 비율, solve 배치의 seed vs proposer-생성 비율
  * 전체: 고유 spec/trajectory 수, 중복률, shape entropy, class×shape 표,
    mapping-일치 vs 충돌 문제의 r̄ 분포(0 / (0,1) / 1 비율)
  * conflict 노출: 최초 생성 step / 최초 학습 사용 step / checkpoint별 누적
  * feedback arm: 직전 step class×shape 정확도(피드백에 실제로 보인 것) ↔
    다음 step 그 셀의 생성 빈도 — '낮은 정확도 조건을 더 만들었는가'

사용:
  python azr/scripts/lib/curriculum_report.py \
      --run-dir azr/checkpoints/arm2p-find_bias \
      --v1-root /data/dataset/SE_vidllm/dataset/shapebias/v1 \
      --mapping-id 7a5735b0 [--out report.json]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def load_steps(curriculum_dir: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for p in sorted(Path(curriculum_dir).glob("step_*.jsonl")):
        step = int(p.stem.split("_")[1])
        out[step] = [json.loads(l)
                     for l in p.read_text(encoding="utf-8").splitlines()]
    return out


def _entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total)
                for c in counts.values() if c)


def _shape(row: dict) -> str | None:
    return (row.get("knobs") or {}).get("foreground")


def _is_conflict(row: dict, mapping: dict[str, str]) -> bool | None:
    cls, shape = row.get("target_class"), _shape(row)
    if cls not in mapping or shape is None:
        return None
    return shape != mapping[cls]


def aggregate(steps: dict[int, list[dict]], mapping: dict[str, str]) -> dict:
    per_step: dict[int, dict] = {}
    cls_shape = Counter()                 # scored proposal 기준
    shape_counts = Counter()
    spec_counter = Counter()              # solve에 실제 쓰인 spec_sha
    traj_shas: set[str] = set()
    rbar_by_kind = {"consistent": [], "conflict": []}
    first_gen = None
    first_trained = None
    conflict_trained_cum: dict[int, int] = {}
    cum = 0
    gen_next: Counter = Counter()         # (step, class, shape) 생성 수

    for step in sorted(steps):
        rows = steps[step]
        prop = [r for r in rows if r["kind"] == "propose"]
        solve = [r for r in rows if r["kind"] == "solve"]
        scored = [r for r in prop if r["outcome"] == "scored"]
        n_conf_gen = 0
        for r in scored:
            shape = _shape(r)
            cls = r.get("target_class")
            conf = _is_conflict(r, mapping)
            if shape:
                shape_counts[shape] += 1
                if cls:
                    cls_shape[(cls, shape)] += 1
                    gen_next[(step, cls, shape)] += 1
            if conf is True:
                n_conf_gen += 1
                if first_gen is None:
                    first_gen = step
            rb = r.get("r_bar")
            if rb is not None and conf is not None:
                rbar_by_kind["conflict" if conf else "consistent"].append(rb)
        n_conf_trained = 0
        n_seed = 0
        for r in solve:
            spec_counter[r["spec_sha"]] += 1
            if r.get("is_seed"):
                n_seed += 1
            elif _is_conflict(r, mapping):
                n_conf_trained += 1
                if first_trained is None:
                    first_trained = step
        cum += n_conf_trained
        conflict_trained_cum[step] = cum
        rbars = [r["r_bar"] for r in scored if r.get("r_bar") is not None]
        per_step[step] = {
            "n_proposals": len(prop),
            "valid_rate": len(scored) / len(prop) if prop else None,
            "mean_r_bar": (sum(rbars) / len(rbars)) if rbars else None,
            "conflict_generated_rate": (n_conf_gen / len(scored)
                                        if scored else None),
            "solve_n": len(solve),
            "solve_seed_fraction": n_seed / len(solve) if solve else None,
            "conflict_trained_n": n_conf_trained,
        }

    # trajectory 고유성: shape만 다른 spec은 같은 궤적일 수 있으나 spec_sha에
    # shape이 들어가므로 여기서는 (knobs에서 shape 뺀 튜플)로 근사한다.
    for rows in steps.values():
        for r in rows:
            if r["kind"] != "solve" or not r.get("knobs"):
                continue
            k = dict(r["knobs"]); k.pop("foreground", None)
            traj_shas.add(json.dumps(k, sort_keys=True))

    def rbar_dist(vals: list[float]) -> dict:
        n = len(vals)
        return {
            "n": n,
            "mean": (sum(vals) / n) if n else None,
            "frac_zero": (sum(1 for v in vals if v == 0.0) / n) if n else None,
            "frac_mid": (sum(1 for v in vals if 0.0 < v < 1.0) / n) if n else None,
            "frac_one": (sum(1 for v in vals if v == 1.0) / n) if n else None,
        }

    return {
        "per_step": per_step,
        "total_solve_rows": sum(spec_counter.values()),
        "unique_specs_trained": len(spec_counter),
        "unique_trajectories_trained_approx": len(traj_shas),
        "repeat_rate": (1 - len(spec_counter) / sum(spec_counter.values())
                        if spec_counter else None),
        "max_repeats_one_spec": (max(spec_counter.values())
                                 if spec_counter else 0),
        "class_x_shape_generated": {f"{c}|{s}": n
                                    for (c, s), n in sorted(cls_shape.items())},
        "shape_entropy_bits": _entropy(shape_counts),
        "r_bar_by_mapping": {k: rbar_dist(v) for k, v in rbar_by_kind.items()},
        "first_conflict_generated_step": first_gen,
        "first_conflict_trained_step": first_trained,
        "conflict_trained_cumulative_by_step": conflict_trained_cum,
    }


def feedback_response(steps: dict[int, list[dict]],
                      mapping: dict[str, str]) -> dict:
    """직전 step feedback의 (class×shape) 정확도 ↔ 다음 step 생성 빈도.

    feedback에 보인 것을 정확히 재구성할 수는 없지만(프롬프트를 저장하지
    않으므로), 직전 step의 scored proposal r̄가 곧 feedback의 내용이다
    (capture는 선별하지 않는다). 낮은 r̄ 셀의 다음 step 생성 증가가 '발견
    행동'의 신호다.
    """
    pairs = []
    ordered = sorted(steps)
    for prev, nxt in zip(ordered, ordered[1:]):
        prev_scored = [r for r in steps[prev]
                       if r["kind"] == "propose" and r["outcome"] == "scored"
                       and r.get("r_bar") is not None]
        cell_rbar: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in prev_scored:
            if r.get("target_class") and _shape(r):
                cell_rbar[(r["target_class"], _shape(r))].append(r["r_bar"])
        nxt_gen = Counter(
            (r["target_class"], _shape(r)) for r in steps[nxt]
            if r["kind"] == "propose" and r["outcome"] == "scored"
            and r.get("target_class") and _shape(r))
        for cell, rbars in cell_rbar.items():
            pairs.append({
                "step": prev, "class": cell[0], "shape": cell[1],
                "is_conflict": cell[1] != mapping.get(cell[0]),
                "mean_r_bar": sum(rbars) / len(rbars),
                "next_step_generated": nxt_gen.get(cell, 0),
            })
    # 요약: 저r̄(<0.5) 셀 vs 고r̄ 셀의 다음 step 평균 생성 수
    low = [p["next_step_generated"] for p in pairs if p["mean_r_bar"] < 0.5]
    high = [p["next_step_generated"] for p in pairs if p["mean_r_bar"] >= 0.5]
    return {
        "pairs": pairs,
        "mean_next_gen_low_rbar": (sum(low) / len(low)) if low else None,
        "mean_next_gen_high_rbar": (sum(high) / len(high)) if high else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True,
                    help="예: azr/checkpoints/arm2p-find_bias")
    ap.add_argument("--v1-root", required=True)
    ap.add_argument("--mapping-id", default="7a5735b0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    mapping = None
    for e in json.loads(
            (Path(a.v1_root) / "mappings.json").read_text())["mappings"]:
        if e["mapping_id"] == a.mapping_id:
            mapping = e["class_to_shape"]
    assert mapping is not None, a.mapping_id

    steps = load_steps(Path(a.run_dir) / "curriculum")
    if not steps:
        raise SystemExit(f"curriculum 기록이 없다: {a.run_dir}/curriculum")
    report = {
        "run_dir": str(a.run_dir),
        "mapping_id": a.mapping_id,
        "n_steps_logged": len(steps),
        "aggregate": aggregate(steps, mapping),
        "feedback_response": feedback_response(steps, mapping),
    }
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"wrote {a.out}")
    agg = report["aggregate"]
    print(json.dumps({k: agg[k] for k in (
        "total_solve_rows", "unique_specs_trained", "repeat_rate",
        "shape_entropy_bits", "first_conflict_generated_step",
        "first_conflict_trained_step", "r_bar_by_mapping")},
        indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
