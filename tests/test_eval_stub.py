"""The position-shortcut control metric behaves as a reward correction should.

These lock the properties the self-evolving loop relies on: single-frame position
predicts the answer well above chance (the leak is real), a solver that only reads
position earns ~zero lift, and a solver that reads motion earns positive lift.

Since R0 the label space is five-way (four directions plus "does not move"), so
chance is 0.2.
"""

from __future__ import annotations

import numpy as np

from motionworld import eval_stub as E
from motionworld.qa import LABELS, answer_label


def test_label_space_is_five_way():
    assert E.DIRECTIONS == LABELS
    assert len(E.DIRECTIONS) == 5
    assert E.CHANCE == 0.2


def test_chance_is_read_off_the_batch_not_the_constant():
    # Four moving directions only: chance is 0.25, even though the label space is
    # five-way. Reporting the constant here would overstate the measured leak.
    four = E.position_shortcut_accuracy(E.sample_direction_batch(1500, seed=1))
    assert four.chance == 0.25
    five = E.position_shortcut_accuracy(
        E.sample_direction_batch(1500, seed=1, static_fraction=0.2))
    assert five.chance == 0.2


def test_baseline_is_well_above_chance():
    specs = E.sample_direction_batch(3000, seed=0)
    r = E.position_shortcut_accuracy(specs)
    assert r.chance == 0.25
    # Stated against chance, not as a fixed number: the leak's size tracks the speed
    # band, because travel distance is what forces a mover to start on the far side.
    # Measured best-frame accuracy was 0.73 at the old 5-9% band and 0.45 at 2-7%.
    # What must not change is that position beats chance by a wide margin.
    assert r.best_single_frame_accuracy > r.chance + 0.10
    assert r.first_frame_accuracy > r.chance + 0.10
    # The adversarial ceiling is at least as high as the first frame.
    assert r.best_single_frame_accuracy >= r.first_frame_accuracy - 1e-9


def test_baseline_is_deterministic():
    specs = E.sample_direction_batch(2000, seed=3)
    a = E.position_shortcut_accuracy(specs, seed=7).best_single_frame_accuracy
    b = E.position_shortcut_accuracy(specs, seed=7).best_single_frame_accuracy
    assert a == b


def test_perfect_solver_earns_positive_lift():
    specs = E.sample_direction_batch(3000, seed=2)
    truth = [answer_label(s) for s in specs]
    r = E.evaluate_solver(specs, truth)
    assert r["solver_accuracy"] == 1.0
    assert r["lift"] > 0.15  # the part that requires reading motion


def test_position_only_solver_earns_near_zero_lift():
    specs = E.sample_direction_batch(3000, seed=4)
    preds = []
    for s in specs:
        x, y = E.sampled_positions(s)[0]
        cx, cy = 224.0, 224.0
        if abs(x - cx) >= abs(y - cy):
            preds.append("right" if x < cx else "left")
        else:
            preds.append("down" if y < cy else "up")
    r = E.evaluate_solver(specs, preds)
    # A solver that only reads first-frame position beats chance but earns no lift.
    # The accuracy floor is chance-relative for the same reason as above.
    assert r["solver_accuracy"] > r["chance"] + 0.10
    assert abs(r["lift"]) < 0.08


def test_random_solver_has_negative_lift():
    specs = E.sample_direction_batch(2000, seed=5)
    rng = np.random.default_rng(0)
    preds = [E.DIRECTIONS[i] for i in rng.integers(0, len(E.DIRECTIONS), len(specs))]
    r = E.evaluate_solver(specs, preds)
    assert r["lift"] < -0.2


# ------------------------------------------------------------------ A3: per-spec API


def test_static_clips_are_produced_and_labelled():
    specs = E.sample_direction_batch(400, seed=11, static_fraction=0.5)
    statics = [s for s in specs if s.meta.is_static]
    assert 100 < len(statics) < 300               # ~half, allowing sampling noise
    assert all(answer_label(s) == "does_not_move" for s in statics)
    # A static clip carries exactly zero velocity, so is_static cannot become a
    # loophole around the speed rule.
    assert all(tuple(s.objects[0].segments[0].velocity_xy) == (0.0, 0.0)
               for s in statics)


def test_classify_returns_valid_labels_and_confidences():
    specs = E.sample_direction_batch(1500, seed=6, static_fraction=0.2)
    labels, confs = E.classify_position_shortcut(specs)
    assert len(labels) == len(confs) == len(specs)
    assert set(labels) <= set(E.DIRECTIONS)
    assert all(0.0 <= c <= 1.0 for c in confs)


def test_static_clip_confidence_is_pinned_to_chance():
    specs = E.sample_direction_batch(1500, seed=7, static_fraction=0.3)
    _, confs = E.classify_position_shortcut(specs)
    static_confs = {c for s, c in zip(specs, confs) if s.meta.is_static}
    assert static_confs == {E.STATIC_CONFIDENCE} == {0.2}


def test_classify_accepts_a_separate_reference_batch():
    train = E.sample_direction_batch(1500, seed=8)
    small = E.sample_direction_batch(20, seed=9)
    labels, confs = E.classify_position_shortcut(small, train)
    assert len(labels) == 20
    assert all(0.0 <= c <= 1.0 for c in confs)


def test_classify_on_empty_batch():
    assert E.classify_position_shortcut([]) == ([], [])
