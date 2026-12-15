"""Position-shortcut correction and monitoring for Video-AZR training.

This dataset leaks: a mover's start position is forced by the room it needs ahead
of it, so single-frame position predicts the five-way answer far above the 0.2
chance line (0.45 at the current 3-7% speed band, 0.73 at the retired 5-9%). An RL
loop maximises exactly the reward it is given, and the cheapest gradient toward
that reward is reading position -- which transfers to nothing. The 2B pilot showed
the failure shape precisely: train r_bar 0.51 against held-out accuracy 0.20, and
no metric that could tell the difference.

Two things live here, both built on the vendored ``motionworld`` measurements so
this module owns no geometry of its own:

  * **Correction** -- each clip's solver advantage is multiplied by
    ``1 - shortcut_confidence``: how strongly single-frame position alone predicts
    this clip's answer, judged against a rolling window of recent proposals. A clip
    whose answer position gives away contributes almost nothing; a clip that
    requires reading motion contributes fully. Static clips stay at weight 1.0
    (mirroring motionworld ``rewards.w_shortcut``). The multiplier goes on the
    ADVANTAGE, after the per-group baseline: the group mean is already subtracted,
    and every row of an instance shares one weight, so the group stays zero-mean
    and GRPO's within-group contrast is preserved -- this is a loss-contribution
    scale, which group-normalised reward scaling could not achieve.

  * **Monitoring** -- the metrics that would have caught the 2B failure:
    ``motion/shortcut_baseline`` (what position alone scores on recent proposals;
    the curve that must FALL), ``val/motion_shortcut_baseline`` and
    ``val/motion_lift`` (the part of held-out accuracy that required reading
    motion), knob entropies and buffer nearest-distances (proposer collapse), and
    MCQ answer channels (format drift as RL reshapes the output style).

Kept in one new file, with only call-site hooks in ``trainer.py``, so merging back
into the colleague's branch touches as little of their code as possible.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Any

import numpy as np

from motionworld import qa
from motionworld.eval_stub import (
    classify_position_shortcut,
    position_shortcut_accuracy,
)
from motionworld.knobs import knobs_from_spec
from motionworld.qa import answer_label


def _bin_index(value: float, lo: float, hi: float, n_bins: int) -> int:
    """Equal-width bin of ``value`` over [lo, hi], clamped to 0..n_bins-1 so an
    out-of-band value (a static clip's speed 0, a start outside [0, 1]) lands in
    the edge bin instead of a bin of its own."""
    span = hi - lo
    if span <= 0:
        return 0
    i = int((float(value) - lo) / span * n_bins)
    return min(max(i, 0), n_bins - 1)


def _entropy_bits(values: list[Any]) -> float:
    """Shannon entropy of a categorical knob; 0.0 means the proposer collapsed."""
    if not values:
        return 0.0
    counts = Counter(values)
    n = len(values)
    h = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return float(abs(h))


class ShortcutMonitor:
    """Owns the rolling proposal window, the per-clip weights, and the metrics.

    ``window`` matches motionworld loop_r0's ``--shortcut-window`` default; the
    baseline is measured over recent proposals rather than one batch because a
    histogram over ``batch_size`` clips says nothing. ``min_baseline_n`` mirrors
    ``LoopRunner.MIN_BASELINE_N``: below it the estimate is grid noise, and
    ``classify_position_shortcut``'s own fallback *returns the true labels* with
    chance confidence -- harmless for weights, catastrophic if read as a baseline
    (it grades 1.0) -- so every baseline here is gated on the window size.
    """

    def __init__(self, cfg, *, window: int = 200, min_baseline_n: int = 50,
                 enabled: bool = True, direction_vocab: str = "legacy",
                 knob_bins: int | None = None):
        self.cfg = cfg
        self.enabled = enabled
        # motion.diversity_metrics.continuous_bins: when set, step_metrics also
        # reports is_static entropy and the four continuous knobs' entropy over
        # this many equal-width bins (speed/size over the configured band,
        # start_* over [0, 1]). None (default) keeps the legacy metric set.
        self.knob_bins = int(knob_bins) if knob_bins else None
        # Label set for the position classifier: legacy five or Direction9's
        # nine. The legacy labeller raises on diagonal motion, so the
        # Direction9 runtime has to pass its vocabulary through here.
        self.direction_vocab = direction_vocab
        self.min_baseline_n = min_baseline_n
        self._window: deque = deque(maxlen=window)

    # ---------------------------------------------------------- correction

    def instance_confidences(self, instances: list[tuple]) -> dict[str, float]:
        """uid -> shortcut confidence, judged against the window of PAST proposals.

        The window deliberately excludes this step's own clips: a batch judging
        itself would let 16 clips vote on each other's cells.
        """
        specs = [spec for _, spec, _ in instances]
        refs = list(self._window) or None
        _, confs = classify_position_shortcut(
            specs, refs, direction_vocab=self.direction_vocab)
        return {uid: float(c) for (uid, _, _), c in zip(instances, confs)}

    def weight_advantages(self, adv: np.ndarray, instances: list[tuple],
                          rows: list[dict[str, Any]]) -> np.ndarray:
        """Scale solver advantages by ``1 - confidence``; static clips stay 1.0."""
        if not self.enabled:
            return adv
        conf = self.instance_confidences(instances)
        w = np.asarray([
            1.0 if row["is_static"]
            else max(0.0, 1.0 - conf.get(row["instance_uid"], 0.0))
            for row in rows
        ], dtype=np.float64)
        self._last_conf = conf                        # reused by step_metrics
        return np.asarray(adv, dtype=np.float64) * w

    # ---------------------------------------------------------- monitoring

    def step_metrics(self, env, instances: list[tuple],
                     rows: list[dict[str, Any]], responses: list[str],
                     nearest_dists: list[float] | None = None) -> dict[str, float]:
        """Per-step metrics; also feeds fresh (non-replay) specs into the window."""
        m: dict[str, float] = {}

        conf = getattr(self, "_last_conf", None) or (
            self.instance_confidences(instances) if instances else {})
        if conf:
            m["motion/shortcut_conf_mean"] = float(np.mean(list(conf.values())))

        # Window first sees this step's fresh proposals only after the weights
        # above were computed against the past.
        for _, spec, replay in instances:
            if not replay:
                self._window.append(spec)
        if len(self._window) >= self.min_baseline_n:
            rep = position_shortcut_accuracy(
                list(self._window), direction_vocab=self.direction_vocab)
            m["motion/shortcut_baseline"] = float(rep.best_single_frame_accuracy)
            m["motion/shortcut_window_n"] = float(len(self._window))

        # cfg + the configured direction vocabulary, so a Direction9 diagonal is
        # its own category here rather than being folded onto an axis label
        knobs = [knobs_from_spec(spec, self.cfg, self.direction_vocab)
                 for _, spec, _ in instances]
        for field in ("direction", "foreground", "background"):
            m[f"motion/knob_entropy_{field}"] = _entropy_bits(
                [k[field] for k in knobs])
        if self.knob_bins and knobs:
            cfg = self.cfg
            m["motion/knob_entropy_is_static"] = _entropy_bits(
                [bool(k["is_static"]) for k in knobs])
            bands = (("speed", "speed_pct", cfg.speed_pct_min, cfg.speed_pct_max),
                     ("size", "size_px", cfg.size_px_min, cfg.size_px_max),
                     ("start_along", "start_along", 0.0, 1.0),
                     ("start_across", "start_across", 0.0, 1.0))
            for name, key, lo, hi in bands:
                m[f"motion/knob_entropy_{name}_bin"] = _entropy_bits(
                    [_bin_index(k[key], lo, hi, self.knob_bins) for k in knobs])

        if nearest_dists:
            m["motion/nearest_dist_mean"] = float(np.mean(nearest_dists))
            m["motion/nearest_dist_p10"] = float(np.percentile(nearest_dists, 10))

        # Answer channels: how MCQ answers were READ, not how they scored. RL
        # reshapes output style, so a drift from bare letters toward prose -- which
        # grade() still credits -- shows up here long before parse_fail moves.
        counts: Counter = Counter()
        for row, resp in zip(rows, responses):
            if row["qtype"] != "mcq":
                continue
            mcq, _ = env.question_for(row["instance_uid"])
            # In CoT mode this is the text after <answer>, so a model that writes
            # "<answer>D. It does not move" still registers on the phrase channel.
            counts[qa.answer_channel(mcq, env.extract_solver_answer(resp, row["qtype"]),
                                     int(row["rotation"]))] += 1
        total = max(sum(counts.values()), 1)
        for channel in ("letter", "phrase", "both", "conflict", "none"):
            m[f"motion/mcq_channel_{channel}"] = counts.get(channel, 0) / total
        return m

    def val_metrics(self, specs: list, mcq_acc: float | None) -> dict[str, float]:
        """Held-out baseline and lift, judged by a grid fitted on the window.

        The eval file currently holds 40 specs -- too few for the within-set
        split-half baseline motionworld's probe uses (below ~50 the histogram has
        fewer points than cells and reads as noise). So the grid is fitted on the
        rolling proposal window instead and scored on the eval specs: "what would
        a position-only solver, trained on what the proposer has been producing,
        score on the held-out set". That baseline moves as the proposer's
        distribution moves, which is the point -- lift stays honest even if the
        proposer drifts leaky. With a bigger eval file (>= min_baseline_n) the
        within-set baseline would be preferable; noted for build_eval_specs.
        """
        m: dict[str, float] = {}
        if len(self._window) < self.min_baseline_n:
            return m                       # a fallback baseline would read 1.0
        labels, _ = classify_position_shortcut(
            specs, list(self._window), direction_vocab=self.direction_vocab)
        truth = [answer_label(s, self.cfg, direction_vocab=self.direction_vocab)
                 for s in specs]
        base = float(np.mean([p == t for p, t in zip(labels, truth)]))
        m["val/motion_shortcut_baseline"] = base
        if mcq_acc is not None:
            m["val/motion_lift"] = float(mcq_acc) - base
        return m
