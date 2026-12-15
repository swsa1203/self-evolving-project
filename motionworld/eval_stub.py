"""Evaluation stub: the position-only shortcut baseline, wired as a control metric.

Why this module exists
----------------------
In a single-direction Open-Field clip the answer ("which way did it move?") is
strongly leaked by the object's *position in a single frame*, with no motion read
at all. The cause is geometric, not a bug: a fixed direction plus a large travel
distance plus the "stay inside the margin" rule forces a right-mover to start on
the left, an up-mover to start at the bottom, and so on. Measured on the current
knob ranges, a predictor that sees only one frame's position guesses the 4-way
direction correctly ~75% of the time (chance is 25%).

For a self-evolving pipeline this is dangerous: the loop optimises exactly the
reward it is given, so if the reward is raw direction accuracy the solver climbs
to the shortcut ceiling while learning nothing about motion, and the loop's
"progress" is an illusion. The fix at the PoC stage is not to remove the leak
(single-direction clips cannot; see the reversal design for that) but to
**neutralise it in the reward**: score the solver by how far it exceeds this
baseline, so reading position earns zero credit.

This module provides:
  * ``position_shortcut_accuracy(specs)`` -- how well single-frame position alone
    predicts direction on a batch (the control number).
  * ``evaluate_solver(specs, predictions)`` -- solver accuracy, the baseline, and
    the lift (solver - baseline) that is the real learning signal.
  * ``sample_direction_batch(n)`` -- a minimal self-contained batch sampler so the
    control can be computed without the full M2 generator or any assets.

Everything downstream reads ground truth from ``state.py``; nothing here inverts
pixels. The classifier is a plain held-out histogram (numpy only, deterministic).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config, load_config
from .qa import LABELS, LABEL_VOCABS, answer_label
from .spec import (
    AppearanceSpec,
    BackgroundSpec,
    CameraSpec,
    MetaSpec,
    ObjectSpec,
    RenderSpec,
    Segment,
    Spec,
    SAMPLE_FRAME_INDICES,
    resolve_spec,
    sample_start_xy,
)
from .state import sample_screen_positions

#: Five answers, including "does_not_move". The label vocabulary lives in qa.py;
#: this module only measures how well position alone predicts it.
DIRECTIONS: tuple[str, ...] = LABELS
_DIR_VEC = {"right": (1.0, 0.0), "left": (-1.0, 0.0),
            "down": (0.0, 1.0), "up": (0.0, -1.0)}
_MOVING = tuple(_DIR_VEC)
_SHAPES = ("circle", "square", "triangle")
CHANCE = 1.0 / len(DIRECTIONS)

#: A static clip's position carries no directional information by construction, so
#: its shortcut confidence is pinned to chance rather than read off the histogram.
#: See the note in ``classify_position_shortcut`` -- this pin is conservative in the
#: wrong direction and understates the true leak.
STATIC_CONFIDENCE = CHANCE

#: Fewer reference clips than this and the histogram cannot be estimated at all;
#: callers get chance ("unknown") rather than a spuriously confident number.
MIN_REFERENCE_N = 50


def _label_index(spec: Spec, direction_vocab: str = "legacy") -> int:
    # ``direction_vocab`` selects the label set (legacy five, or Direction9's
    # nine). Defaults keep every existing caller bit-identical; the Direction9
    # ARM2 runtime must pass its vocabulary or the legacy 5-way labeller raises
    # on a diagonal displacement (found by step_dryrun --direction9).
    return LABEL_VOCABS[direction_vocab].index(
        answer_label(spec, direction_vocab=direction_vocab))


def sampled_positions(spec: Spec, object_id: str = "obj1") -> np.ndarray:
    """Screen positions at the 8 frames the model sees, shape (8, 2)."""
    return np.asarray(sample_screen_positions(spec, object_id), dtype=np.float64)


# --------------------------------------------------------- shortcut baseline


def _auto_bins(n: int) -> int:
    """Grid resolution that keeps roughly eight samples per cell.

    A fixed bin count is wrong at both ends. Too fine and almost every training
    point lands in its own cell, so held-out points fall in empty cells and take the
    majority fallback -- the baseline then reads far *below* the real leak (200
    samples over 12x12 cells scored 0.33 where a fitting grid gave 0.51). Too coarse
    and genuinely different positions get merged. Tying cells to the sample count
    keeps the estimate comparable across probe subsets of different sizes.
    """
    return max(4, min(20, int((max(n, 1) / 8.0) ** 0.5)))


class _Histogram:
    """A 2-D histogram over (x, y) that votes for the majority label in each cell.

    Shared by the batch accuracy estimate and the per-spec classifier so both read
    the same notion of "what position alone affords".
    """

    def __init__(self, feat: np.ndarray, labels: np.ndarray, bins: int):
        self.bins = bins
        self.lo = feat.min(0)
        hi = feat.max(0)
        self.span = np.where(hi > self.lo, hi - self.lo, 1.0)
        counts = np.zeros((bins, bins, len(DIRECTIONS)), dtype=np.int64)
        for (a, b), l in zip(self._cell(feat), labels):
            counts[a, b, l] += 1
        self.counts = counts
        self.majority = int(np.bincount(labels, minlength=len(DIRECTIONS)).argmax())

    def _cell(self, feat: np.ndarray) -> np.ndarray:
        z = (feat - self.lo) / self.span * self.bins
        return np.clip(z.astype(int), 0, self.bins - 1)

    def predict(self, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-row (label index, confidence). Empty cells fall back to the majority."""
        cells = self._cell(feat)
        c = self.counts[cells[:, 0], cells[:, 1]]          # (n, n_labels)
        total = c.sum(1)
        pred = np.where(total > 0, c.argmax(1), self.majority)
        conf = np.where(total > 0, c.max(1) / np.maximum(total, 1), CHANCE)
        return pred, conf.astype(np.float64)


def _split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    perm = rng.permutation(n)
    return perm[: n // 2], perm[n // 2 :]


def _heldout_histogram_accuracy(
    feat: np.ndarray, labels: np.ndarray, *, bins: int, seed: int
) -> float:
    """Best a single-frame position predictor does, estimated on held-out data.

    Fit on one half, scored on the other. Disjoint halves keep the number honest --
    fitting and scoring on the same rows would measure memorisation, not leakage.
    """
    tr, te = _split(len(labels), seed)
    hist = _Histogram(feat[tr], labels[tr], bins)
    pred, _ = hist.predict(feat[te])
    return float((pred == labels[te]).mean())


@dataclass(frozen=True)
class ShortcutReport:
    n: int
    chance: float
    first_frame_accuracy: float
    best_single_frame_accuracy: float
    best_frame_index: int
    per_frame_accuracy: tuple[float, ...]

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "chance": self.chance,
            "first_frame_accuracy": self.first_frame_accuracy,
            "best_single_frame_accuracy": self.best_single_frame_accuracy,
            "best_frame_index": self.best_frame_index,
            "per_frame_accuracy": list(self.per_frame_accuracy),
        }


def position_shortcut_accuracy(
    specs: list[Spec], *, bins: int | None = None, seed: int = 0,
    direction_vocab: str = "legacy",
) -> ShortcutReport:
    """How well single-frame position predicts direction, per sampled frame.

    ``best_single_frame_accuracy`` is the adversarial ceiling -- the strongest a
    predictor restricted to *one* frame's position can do, over the 8 frames the
    model sees. This is the number to subtract from a solver's score, because a
    solver may exploit whichever frame leaks most, not just the first.
    """
    if len(specs) < 4:
        raise ValueError("need at least a handful of specs to estimate a baseline")
    bins = _auto_bins(len(specs)) if bins is None else bins
    labels = np.array([_label_index(s, direction_vocab) for s in specs], dtype=np.int64)
    pos = np.stack([sampled_positions(s) for s in specs])  # (N, 8, 2)
    per_frame = tuple(
        _heldout_histogram_accuracy(pos[:, k, :], labels, bins=bins, seed=seed)
        for k in range(pos.shape[1])
    )
    best_k = int(np.argmax(per_frame))
    return ShortcutReport(
        n=len(specs),
        # Chance is read off the batch, not the module constant. A batch drawn with
        # ``static_fraction=0`` holds four classes, and reporting the five-way 0.2
        # against it would understate chance and overstate the leak.
        chance=1.0 / len(set(labels.tolist())),
        first_frame_accuracy=per_frame[0],
        best_single_frame_accuracy=per_frame[best_k],
        best_frame_index=SAMPLE_FRAME_INDICES[best_k],
        per_frame_accuracy=per_frame,
    )


def classify_position_shortcut(
    specs: list[Spec],
    train_specs: list[Spec] | None = None,
    *,
    frame: int = 0,
    bins: int | None = None,
    direction_vocab: str = "legacy",
) -> tuple[list[str], list[float]]:
    """Per-spec: what would a position-only predictor say, and how sure would it be?

    Returns ``(labels, confidences)`` aligned with ``specs``. The confidence is the
    majority-class share of the histogram cell the spec's position falls in, so 1.0
    means "every clip that started here had this answer" and ``CHANCE`` means the
    cell is uninformative. ``rewards.loss_weight`` uses ``1 - confidence`` to stop
    the loop paying for answers that position alone already gives away.

    ``frame`` indexes the sampled frames (0 = the first frame the model sees, the
    canonical single-frame shortcut). ``train_specs`` defaults to ``specs`` itself;
    pass a separate reference batch when classifying a small proposal batch.

    A static clip's confidence is pinned to ``STATIC_CONFIDENCE``. Note this pin is
    wrong in the *unsafe* direction: only static clips can start near the centre of
    the frame, because a moving clip needs a run-up, so a central position is in fact
    strong evidence of "does not move". Pinning it to chance therefore understates
    the leak for exactly those clips. It is kept because R0 specifies it; when the
    static fraction matters, measure it with the batch API instead.
    """
    if not specs:
        return [], []
    directions = LABEL_VOCABS[direction_vocab]
    ref = train_specs if train_specs else specs
    if len(ref) < MIN_REFERENCE_N:
        # Too few reference clips to say anything. With 16 specs over a 4x4 grid
        # every cell holds exactly one clip and so reads as "100% pure": the
        # confidence would be 1.0 everywhere and ``rewards.w_shortcut`` would
        # discount every sample to zero, so the whole batch would contribute
        # nothing. Reporting chance says "unknown" and leaves samples at full weight.
        return ([directions[_label_index(s, direction_vocab)] for s in specs],
                [CHANCE] * len(specs))
    bins = _auto_bins(len(ref)) if bins is None else bins
    ref_feat = np.stack([sampled_positions(s) for s in ref])[:, frame, :]
    ref_lab = np.array([_label_index(s, direction_vocab) for s in ref], dtype=np.int64)
    hist = _Histogram(ref_feat, ref_lab, bins)

    feat = np.stack([sampled_positions(s) for s in specs])[:, frame, :]
    pred, conf = hist.predict(feat)
    labels = [directions[i] for i in pred]
    confs = [
        STATIC_CONFIDENCE if s.meta.is_static else float(c)
        for s, c in zip(specs, conf)
    ]
    return labels, confs


# --------------------------------------------------------- solver evaluation


def _as_index(pred: str | int) -> int:
    return pred if isinstance(pred, int) else DIRECTIONS.index(pred)


def evaluate_solver(
    specs: list[Spec],
    predictions: list[str | int],
    *,
    bins: int | None = None,
    seed: int = 0,
) -> dict:
    """Score a solver against the position shortcut.

    ``predictions`` are the solver's per-clip direction guesses (name or index),
    aligned with ``specs``. The headline number is ``lift`` = solver accuracy minus
    the single-frame position baseline: the part that requires actually reading
    motion. A lift near zero means the solver is only exploiting position.
    """
    if len(predictions) != len(specs):
        raise ValueError("predictions and specs must be the same length")
    truth = np.array([_label_index(s) for s in specs], dtype=np.int64)
    pred = np.array([_as_index(p) for p in predictions], dtype=np.int64)
    solver_acc = float((pred == truth).mean())
    report = position_shortcut_accuracy(specs, bins=bins, seed=seed)
    baseline = report.best_single_frame_accuracy
    per_dir = {
        d: float((pred[truth == i] == i).mean()) if np.any(truth == i) else float("nan")
        for i, d in enumerate(DIRECTIONS)
    }
    return {
        "solver_accuracy": solver_acc,
        "shortcut_baseline": baseline,
        "lift": solver_acc - baseline,
        "chance": CHANCE,
        "per_direction_accuracy": per_dir,
        "shortcut_report": report.as_dict(),
    }


# ------------------------------------------------ minimal self-contained batch
# A stand-in for the M2 sampler: enough to compute the control without assets.


def sample_direction_batch(
    n: int,
    *,
    cfg: Config | None = None,
    render: RenderSpec | None = None,
    seed: int = 0,
    static_fraction: float = 0.0,
    directions: tuple[str, ...] | None = None,
    shapes: tuple[str, ...] = _SHAPES,
) -> list[Spec]:
    """A batch of primitive clips on a plain background; needs no assets.

    Speed and size are drawn uniformly; the start position uses the same conditional
    sampler the real generator uses, so the batch reproduces the genuine
    position/direction correlation this module exists to measure.

    ``static_fraction`` mixes in stationary clips (velocity exactly zero, tagged
    ``meta.is_static``), which is what makes the batch 5-class. A static clip's start
    is drawn from the full admissible box: with no travel to reserve room for, it is
    the one kind of clip that can begin anywhere, centre included.

    ``directions`` restricts which moving directions are drawn -- used by the probe
    builder to fill one class at a time.
    """
    cfg = cfg or load_config()
    render = render or RenderSpec()
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    pool = directions if directions else _MOVING
    specs: list[Spec] = []
    i = 0
    while len(specs) < n:
        i += 1
        is_static = float(rng.random()) < static_fraction
        shape = shapes[int(rng.integers(0, len(shapes)))]
        size = float(rng.uniform(cfg.size_px_min, cfg.size_px_max))
        if is_static:
            vel = (0.0, 0.0)
        else:
            dxu, dyu = _DIR_VEC[pool[int(rng.integers(0, len(pool)))]]
            v = render.pct_to_px_per_s(
                float(rng.uniform(cfg.speed_pct_min, cfg.speed_pct_max)))
            vel = (dxu * v, dyu * v)
        try:
            start = sample_start_xy(cfg, rng, shape, size, vel, render)
        except ValueError:
            continue  # infeasible knob corner; resample
        specs.append(resolve_spec(Spec(
            seed=seed * 1_000_003 + i,
            render=render,
            background=BackgroundSpec(type="plain", gray=120),
            meta=MetaSpec(condition="uniform", is_static=is_static),
            objects=[ObjectSpec(
                appearance=AppearanceSpec(type="primitive", shape=shape, size_px=size),
                start_xy=start,
                segments=[Segment(0.0, render.duration_s, list(vel))])],
            camera=CameraSpec(segments=[Segment(0.0, render.duration_s, [0.0, 0.0])]),
        )))
    return specs


def _main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Report the position-only shortcut baseline.")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--static-fraction", type=float, default=0.0,
                    help="mix in stationary clips, making the batch 5-class "
                         "(0.1 matches the generator's own static rate)")
    args = ap.parse_args(argv)

    specs = sample_direction_batch(
        args.n, seed=args.seed, static_fraction=args.static_fraction)
    r = position_shortcut_accuracy(specs, bins=args.bins, seed=args.seed)
    n_classes = int(round(1.0 / r.chance))
    print(f"batch size            {r.n}")
    print(f"chance ({n_classes}-way)        {r.chance * 100:5.1f}%")
    print(f"first-frame position  {r.first_frame_accuracy * 100:5.1f}%")
    print(f"best single frame     {r.best_single_frame_accuracy * 100:5.1f}%"
          f"  (frame {r.best_frame_index})")
    print("per-frame:            " +
          " ".join(f"{a * 100:4.0f}" for a in r.per_frame_accuracy))
    print()
    print("A solver's real signal is (its accuracy) - "
          f"{r.best_single_frame_accuracy * 100:.1f}%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
