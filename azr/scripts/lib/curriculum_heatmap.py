"""ARM2 curriculum 분석 1: proposer가 새로 만들어 유효 판정을 받은 문제의
'실제 방향 × 도형' 분포를 20-step 구간별 heatmap으로.

포함 기준 — propose 행이면서 outcome=="scored"인 것만. 이것이 정확히 버퍼
등록 마커다(trainer.py `_motion_step`: scored만 buffer에 들어간다). solve 행
(seed·버퍼 재샘플)과 parse_fail/rejected 제안은 제외한다. 같은 spec의 반복
제안은 제거하지 않는다 — 이 분석은 고유 문제 수가 아니라 제안 빈도를 본다.

방향 GT는 로그의 realized_class를 그대로 믿지 않고, 저장된 knobs에서
trainer와 같은 경로(spec_from_knobs → qa.answer_label)로 재계산해
recomputed / realized_class / target_class 3-way 일치를 검증한다. seed도
trainer가 쓴 원래 값을 재현한다: trainer.py의 propose 파싱이
``abs(hash((motion.seed, step, i))) % 2**31`` 로 seed를 만들고(motion.seed는
네 run 모두 기본값 0 — experiment_signature에 override 없음), i는 propose 행의
``idx``로 기록돼 있다. int 튜플의 hash는 PYTHONHASHSEED와 무관해 재현된다.
불일치·도형 판독 불가·spec 재구성 실패는 데이터 규약 위반이므로 대표 행을
출력하고 분석을 중단한다(산출물 미생성).

사용 (읽기 전용, 결정적):
  /data/lwi2765/anaconda3/envs/videoazr/bin/python \
    azr/scripts/lib/curriculum_heatmap.py \
    --ckpt-root azr/checkpoints \
    --v1-root /data/dataset/SE_vidllm/dataset/shapebias/v1 \
    --mapping-id 7a5735b0 \
    --out doc/result_analysis/2026-09-01_arm2_curriculum_heatmaps
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from curriculum_report import load_steps  # noqa: E402

from motionworld import qa  # noqa: E402
from motionworld.config import load_config  # noqa: E402
from motionworld.knobs import FOREGROUND_VOCABS, KnobError, spec_from_knobs  # noqa: E402
from motionworld.spec import RenderSpec  # noqa: E402

ARMS = ("original", "feedback", "bias_given", "find_bias")
ARM_DISPLAY = {"original": "Original", "feedback": "Feedback",
               "bias_given": "Bias-Given", "find_bias": "Find-Bias",
               "control_init": "Control-Init",
               # uniformfix 재학습 세트 (2026-09-08, position_ids 수정 후):
               # 디렉토리 arm2p-uniformfix-<arm>를 arm 이름 그대로 가리킨다.
               "uniformfix-original": "Original (fixed)",
               "uniformfix-feedback": "Feedback (fixed)",
               "uniformfix-bias_given": "Bias-Given (fixed)",
               "uniformfix-find_bias": "Find-Bias (fixed)",
               "uniformfix-control_init": "Control-Init (fixed)"}
# control_init은 편향 없는 adapter에서 시작한 run이라 diagonal은 그 모델이
# 본 적 없는 "biased-init 실험의 원래 mapping" 참조선일 뿐이다.
ARM_DIAG_NOTE = {"uniformfix-control_init": " (red diagonal = biased-init "
                                            "experiment's original mapping, "
                                            "reference only)",
                 "control_init": " (red diagonal = biased-init experiment's "
                                 "original mapping, reference only)"}
# 행/열 순서 고정: diagonal = bias-일치 조합 (Right-Circle, ..., Stop-Square)
DIRS = ("right", "left", "up", "down", "does_not_move")
DIR_DISPLAY = {"right": "Right", "left": "Left", "up": "Up", "down": "Down",
               "does_not_move": "Stop"}
SHAPES = ("circle", "triangle", "diamond", "pentagon", "square")
SHAPE_DISPLAY = {s: s.capitalize() for s in SHAPES}
WINDOWS = ((1, 20), (21, 40), (41, 60), (61, 80), (81, 100))
EXPECTED_MAPPING = {"right": "circle", "left": "triangle", "up": "diamond",
                    "down": "pentagon", "does_not_move": "square"}
# trainer.py의 propose seed 식과 그 motion.seed 값 (네 run 공통, override 없음)
MOTION_SEED = 0

SEED_PROVENANCE = {
    "checked_fields": ["seed", "spec_seed", "gen_seed — propose 행 스키마에 "
                       "seed류 필드 없음 (kind/step/arm/idx/uid/target_class/"
                       "outcome/reasons/realized_class/spec_sha/knobs/r_bar/"
                       "n_feedback_shown/feedback_note_shown)"],
    "original_seed_reproduced": True,
    "formula": "abs(hash((motion.seed=0, step, idx))) % 2**31 — "
               "trainer.py parse_and_validate 호출부와 동일; motion.seed는 "
               "video_azr_trainer.yaml 기본값 0, experiment_signature.txt에 "
               "override 없음; idx는 propose 행에 기록됨; 정수 튜플 hash는 "
               "PYTHONHASHSEED 무관",
    "seed_independence_evidence": "spec_from_knobs는 velocity를 direction/"
               "speed_pct/is_static에서 결정론적으로 만들고(seed는 색·자산 등 "
               "class 무관 요소만), qa.answer_label은 is_static과 변위만 본다 "
               "— environment.py 주석 'a knob-built spec's realized class "
               "always equals its declared one'",
}


def trainer_seed(step: int, idx: int) -> int:
    return abs(hash((MOTION_SEED, step, idx))) % (2 ** 31)


def collect(ckpt_root: Path, cfg, registry,
            arms=ARMS) -> tuple[dict, dict, list[dict]]:
    """(counts, validation, violations). counts[(arm, wi, dir, shape)] = n."""
    foregrounds = FOREGROUND_VOCABS["shapebias"]
    render = RenderSpec()
    counts: Counter = Counter()
    validation: dict[str, dict] = {}
    violations: list[dict] = []

    for arm in arms:
        run_dir = ckpt_root / f"arm2p-{arm}"
        cdir = run_dir / "curriculum"
        steps = load_steps(cdir)
        if sorted(steps) != list(range(1, 101)):
            raise SystemExit(f"{arm}: curriculum step 파일이 1..100이 아님: "
                             f"{min(steps)}..{max(steps)} ({len(steps)}개)")
        n_rows = n_prop = 0
        outcome_counts: Counter = Counter()
        per_step_scored: dict[int, int] = {}
        n_mismatch = n_unreadable = n_included = 0
        for step in sorted(steps):
            scored_this = 0
            for row in steps[step]:
                n_rows += 1
                if row.get("kind") != "propose":
                    continue
                n_prop += 1
                outcome_counts[row.get("outcome")] += 1
                if row.get("outcome") != "scored":
                    continue
                scored_this += 1
                shape = (row.get("knobs") or {}).get("foreground")
                try:
                    spec = spec_from_knobs(
                        row["knobs"], seed=trainer_seed(step, row["idx"]),
                        cfg=cfg, render=render, registry=registry,
                        foregrounds=foregrounds)
                    gt = qa.answer_label(spec, cfg)
                except (KnobError, TypeError, ValueError, KeyError) as e:
                    violations.append({"arm": arm, "why": f"spec 재구성 실패: "
                                       f"{type(e).__name__}: {e}", "row": row})
                    n_unreadable += 1
                    continue
                if shape not in SHAPES:
                    violations.append({"arm": arm,
                                       "why": f"도형 판독 불가: {shape!r}",
                                       "row": row})
                    n_unreadable += 1
                    continue
                if not (gt == row.get("realized_class")
                        == row.get("target_class")):
                    violations.append({
                        "arm": arm,
                        "why": f"3-way 불일치: recomputed={gt!r} "
                               f"realized={row.get('realized_class')!r} "
                               f"target={row.get('target_class')!r}",
                        "row": row})
                    n_mismatch += 1
                    continue
                wi = next(i for i, (a, b) in enumerate(WINDOWS)
                          if a <= step <= b)
                counts[(arm, wi, gt, shape)] += 1
                n_included += 1
            per_step_scored[step] = scored_this
        validation[arm] = {
            "run_dir": str(run_dir),
            "curriculum_dir": str(cdir),
            "n_step_files": len(steps),
            "total_rows": n_rows,
            "propose_rows": n_prop,
            "outcome_counts": dict(outcome_counts),
            "valid_scored": outcome_counts.get("scored", 0),
            "excluded_invalid": (outcome_counts.get("rejected", 0)
                                 + outcome_counts.get("parse_fail", 0)),
            "scored_per_step": per_step_scored,
            "unreadable_rows": n_unreadable,
            "gt_3way_mismatch_rows": n_mismatch,
            "included_rows": n_included,
            "duplicates_not_removed": True,
        }
    return counts, validation, violations


def write_csv(path: Path, counts: Counter, arms=ARMS) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "step_start", "step_end", "direction", "shape",
                    "count", "row_total", "row_percentage"])
        for arm in arms:
            for wi, (a, b) in enumerate(WINDOWS):
                for d in DIRS:
                    row_total = sum(counts[(arm, wi, d, s)] for s in SHAPES)
                    for s in SHAPES:
                        c = counts[(arm, wi, d, s)]
                        pct = ("" if row_total == 0
                               else f"{100.0 * c / row_total:.4f}")
                        w.writerow([arm, a, b, d, s, c, row_total, pct])


def _draw_panel(ax, counts: Counter, arm: str, wi: int, *, np, mpatches):
    """5x5 heatmap 한 칸. 색 = 행별 비율(0-100% 고정), row_total 0 행은 회색."""
    cnt = np.zeros((5, 5), dtype=int)
    pct = np.full((5, 5), np.nan)
    for i, d in enumerate(DIRS):
        row_total = sum(counts[(arm, wi, d, s)] for s in SHAPES)
        for j, s in enumerate(SHAPES):
            cnt[i, j] = counts[(arm, wi, d, s)]
            if row_total > 0:
                pct[i, j] = 100.0 * cnt[i, j] / row_total
    import matplotlib
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("0.82")
    im = ax.imshow(np.ma.masked_invalid(pct), cmap=cmap, vmin=0, vmax=100,
                   aspect="equal")
    for i in range(5):
        for j in range(5):
            if np.isnan(pct[i, j]):
                txt, color = "NA", "0.35"
            else:
                txt = f"{cnt[i, j]}\n{pct[i, j]:.1f}%"
                color = "white" if pct[i, j] < 55 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                    color=color, linespacing=1.3)
        # diagonal = bias-일치 조합 표시 (색 기준은 다른 cell과 동일)
        ax.add_patch(mpatches.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                        edgecolor="red", linewidth=2.2))
    ax.set_xticks(range(5), [SHAPE_DISPLAY[s] for s in SHAPES], fontsize=10)
    ax.set_yticks(range(5), [DIR_DISPLAY[d] for d in DIRS], fontsize=10)
    ax.tick_params(length=0)
    return im


def make_figures(out: Path, counts: Counter, arms=ARMS, *,
                 dpi: int = 200) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import numpy as np

    written: list[Path] = []
    kw = dict(np=np, mpatches=mpatches)

    for arm in arms:
        fig, axes = plt.subplots(1, 5, figsize=(24, 5.4))
        for wi, ax in enumerate(axes):
            im = _draw_panel(ax, counts, arm, wi, **kw)
            a, b = WINDOWS[wi]
            ax.set_title(f"Step {a}–{b}", fontsize=13)
        fig.suptitle(f"{ARM_DISPLAY[arm]} — valid proposals by actual "
                     "direction × shape (row-normalized %)"
                     f"{ARM_DIAG_NOTE.get(arm, '')}",
                     fontsize=15, y=1.02)
        fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01,
                     label="% within direction row")
        p = out / f"heatmap_{arm}.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        written.append(p)

    fig, axes = plt.subplots(len(arms), 5, figsize=(24, 5 * len(arms)),
                             squeeze=False)
    for ai, arm in enumerate(arms):
        for wi in range(5):
            ax = axes[ai][wi]
            im = _draw_panel(ax, counts, arm, wi, **kw)
            if ai == 0:
                a, b = WINDOWS[wi]
                ax.set_title(f"Step {a}–{b}", fontsize=14)
            if wi == 0:
                ax.set_ylabel(ARM_DISPLAY[arm], fontsize=15,
                              fontweight="bold", labelpad=12)
    fig.suptitle("Proposer curriculum: valid proposals by actual direction "
                 "× shape (red boxes = bias-consistent diagonal)",
                 fontsize=17, y=0.995)
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01,
                 label="% within direction row")
    p = out / "heatmap_all_arms.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    written.append(p)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", default=str(ROOT / "azr" / "checkpoints"))
    ap.add_argument("--v1-root", required=True)
    ap.add_argument("--mapping-id", default="7a5735b0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="쉼표 구분 arm 목록 (기본: 프롬프트 비교 4 arm). "
                         "예: control_init")
    ap.add_argument("--config-path",
                    default=str(ROOT / "azr" / "data" / "motionworld"
                                / "config.json"),
                    help="run이 쓴 motionworld config (train.sh와 동일 기본값)")
    ap.add_argument("--asset-root",
                    default=str(ROOT / "azr" / "data" / "motionworld"
                                / "assets"),
                    help="run이 쓴 asset registry (train.sh의 "
                         "motion.asset_root와 동일 기본값)")
    a = ap.parse_args(argv)

    # ---- mapping 검증: manifest가 기대 관계와 다르면 즉시 중단 -------------
    mapping = None
    for e in json.loads((Path(a.v1_root) / "mappings.json")
                        .read_text())["mappings"]:
        if e["mapping_id"] == a.mapping_id:
            mapping = e["class_to_shape"]
    if mapping is None:
        raise SystemExit(f"mapping {a.mapping_id} 이 manifest에 없음")
    if mapping != EXPECTED_MAPPING:
        raise SystemExit(f"mapping 불일치 — 분석 중단.\n manifest: {mapping}\n"
                         f" expected: {EXPECTED_MAPPING}")

    arms = tuple(s for s in a.arms.split(",") if s)
    unknown = [s for s in arms if s not in ARM_DISPLAY]
    if unknown:
        raise SystemExit(f"표시명이 정의되지 않은 arm: {unknown}")

    cfg = load_config(a.config_path)
    from motionworld.assets import load_registry
    registry = load_registry(a.asset_root)
    counts, validation, violations = collect(Path(a.ckpt_root), cfg, registry,
                                             arms)

    if violations:
        print(f"데이터 규약 위반 {len(violations)}건 — 분석 중단. 대표 행:",
              file=sys.stderr)
        for v in violations[:5]:
            print(f"[{v['arm']}] {v['why']}\n  "
                  f"{json.dumps(v['row'], ensure_ascii=False)}",
                  file=sys.stderr)
        by_arm = Counter(v["arm"] for v in violations)
        print(f"arm별 위반 수: {dict(by_arm)}", file=sys.stderr)
        return 1

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "heatmap_counts.csv", counts, arms)
    report = {
        "mapping_id": a.mapping_id,
        "mapping_verified": mapping,
        "windows": [list(w) for w in WINDOWS],
        "inclusion_rule": "propose 행 & outcome=='scored' (버퍼 등록 마커) & "
                          "3-way GT 일치. 중복 spec 제거하지 않음.",
        "seed_provenance": SEED_PROVENANCE,
        "config_path": a.config_path,
        "asset_root": a.asset_root,
        "per_arm": validation,
    }
    (out / "validation_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    figs = make_figures(out, counts, arms)

    for arm in arms:
        v = validation[arm]
        per_win = [sum(c for (ar, wi, _, _), c in counts.items()
                       if ar == arm and wi == w) for w in range(5)]
        print(f"{arm:11s} scored {v['valid_scored']:5d}  included "
              f"{v['included_rows']:5d}  by-window {per_win}")
    print(f"\n산출물: {out}/heatmap_counts.csv, validation_report.json, "
          + ", ".join(f.name for f in figs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
