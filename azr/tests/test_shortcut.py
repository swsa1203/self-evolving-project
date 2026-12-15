"""The shortcut correction behaves as the R0 measurements say it must.

CPU-only: shortcut.py deliberately imports no torch, so these run in any env that
has motionworld's deps. What is pinned here is exactly what would rot silently:
the weights' invariants, the GRPO zero-mean survival, and the gate that keeps
``classify_position_shortcut``'s truth-returning fallback from ever being read as
a baseline of 1.0.
"""

from __future__ import annotations

import numpy as np
import pytest

from motionworld.eval_stub import sample_direction_batch
from video_azr.environment import MotionEnvironment
from video_azr.shortcut import ShortcutMonitor, _entropy_bits

CONFIG = "data/motionworld/config.json"


@pytest.fixture(scope="module")
def env():
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    return MotionEnvironment(root / CONFIG, n_mcq_rollouts=4, n_open_rollouts=1)


def _instances(n, seed=0, static_fraction=0.2):
    specs = sample_direction_batch(n, seed=seed, static_fraction=static_fraction)
    return [(f"uid-{i}", s, False) for i, s in enumerate(specs)]


def _rows_for(env, instances):
    rows = []
    for uid, spec, replay in instances:
        rows.extend(env.build_solver_rows(spec, ["f.png"] * 8, uid, replay=replay))
    return rows


def test_static_clips_keep_full_weight_and_movers_are_damped(env):
    mon = ShortcutMonitor(env.cfg)
    for i in range(3):                    # a real reference window, past-only
        for _, s, _ in _instances(80, seed=10 + i):
            mon._window.append(s)
    instances = _instances(12, seed=99)
    rows = _rows_for(env, instances)
    adv = np.ones(len(rows))
    out = mon.weight_advantages(adv, instances, rows)

    by_uid = {uid: (spec.meta.is_static) for uid, spec, _ in instances}
    for row, w in zip(rows, out):
        if by_uid[row["instance_uid"]]:
            assert w == 1.0, "static clips are pinned to full weight"
        else:
            assert 0.0 <= w <= 1.0


def test_every_row_of_an_instance_shares_one_weight(env):
    """Uniform within the instance is what keeps GRPO groups zero-mean."""
    mon = ShortcutMonitor(env.cfg)
    for _, s, _ in _instances(120, seed=3):
        mon._window.append(s)
    instances = _instances(6, seed=42)
    rows = _rows_for(env, instances)
    out = mon.weight_advantages(np.ones(len(rows)), instances, rows)
    per_uid = {}
    for row, w in zip(rows, out):
        per_uid.setdefault(row["instance_uid"], set()).add(round(float(w), 12))
    assert all(len(ws) == 1 for ws in per_uid.values())


def test_weighting_preserves_group_zero_mean(env):
    from video_azr.advantage import solver_scalar_advantage

    mon = ShortcutMonitor(env.cfg)
    for _, s, _ in _instances(120, seed=5):
        mon._window.append(s)
    instances = _instances(6, seed=7)
    rows = _rows_for(env, instances)
    rng = np.random.default_rng(0)
    rewards = rng.choice([1.0, -0.5], size=len(rows))
    adv = solver_scalar_advantage(
        rewards, [r["instance_uid"] for r in rows], [r["qtype"] for r in rows],
        mode="group_mean")
    weighted = mon.weight_advantages(adv, instances, rows)
    for uid in {r["instance_uid"] for r in rows}:
        for qt in ("mcq", "open"):
            idx = [i for i, r in enumerate(rows)
                   if r["instance_uid"] == uid and r["qtype"] == qt]
            if idx:
                assert abs(weighted[idx].mean()) < 1e-9


def test_disabled_monitor_is_a_no_op(env):
    mon = ShortcutMonitor(env.cfg, enabled=False)
    instances = _instances(4, seed=1)
    rows = _rows_for(env, instances)
    adv = np.arange(len(rows), dtype=np.float64)
    assert np.array_equal(mon.weight_advantages(adv, instances, rows), adv)


def test_no_baseline_is_published_below_the_window_floor(env):
    """classify's small-reference fallback returns the TRUE labels, so an ungated
    baseline would read 1.0 and lift would look catastrophic. Below the floor the
    metric must be absent, not wrong."""
    mon = ShortcutMonitor(env.cfg, min_baseline_n=50)
    instances = _instances(10, seed=2)
    rows = _rows_for(env, instances)
    m = mon.step_metrics(env, instances, rows, ["A"] * len(rows))
    assert "motion/shortcut_baseline" not in m
    assert mon.val_metrics([s for _, s, _ in instances], 0.5) == {}


def test_baseline_appears_and_sits_above_chance_once_the_window_fills(env):
    mon = ShortcutMonitor(env.cfg, min_baseline_n=50)
    m = {}
    for i in range(4):
        instances = _instances(60, seed=20 + i)
        rows = _rows_for(env, instances)
        m = mon.step_metrics(env, instances, rows, ["A"] * len(rows))
    assert 0.2 < m["motion/shortcut_baseline"] < 1.0
    val = mon.val_metrics([s for _, s, _ in _instances(40, seed=77)], 0.5)
    assert 0.0 < val["val/motion_shortcut_baseline"] < 1.0
    assert val["val/motion_lift"] == pytest.approx(
        0.5 - val["val/motion_shortcut_baseline"])


def test_step_metrics_report_entropy_and_answer_channels(env):
    mon = ShortcutMonitor(env.cfg)
    instances = _instances(8, seed=4)
    rows = _rows_for(env, instances)
    # Letter answers for every MCQ row; open rows are ignored by the channel count.
    responses = ["B"] * len(rows)
    m = mon.step_metrics(env, instances, rows, responses)
    assert 0.0 <= m["motion/knob_entropy_direction"] <= np.log2(5) + 1e-9
    total = sum(m[f"motion/mcq_channel_{c}"]
                for c in ("letter", "phrase", "both", "conflict", "none"))
    assert total == pytest.approx(1.0)
    assert m["motion/mcq_channel_letter"] > 0.9


def test_entropy_of_a_collapsed_knob_is_zero():
    assert _entropy_bits(["right"] * 30) == 0.0
    assert _entropy_bits([]) == 0.0
