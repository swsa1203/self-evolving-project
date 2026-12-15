"""ARM2 prompt-comparison feedback rules (video_azr/feedback.py), pure CPU.

The experiment's validity rests on rules that are easy to violate silently:
same-class-only, previous-step-only, at most 32, no backfill, no selection by
accuracy/shape, deterministic formatting, genuine 8-rollout r_bar. Each is
pinned here without Ray or a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from motionworld.config import load_config
from motionworld.knobs import knobs_from_spec, spec_from_knobs
from motionworld.spec import RenderSpec

from video_azr.experiments import feedback
from video_azr.environment import MotionProposal
from video_azr.rewards import compute_r_bar

REPO = Path(__file__).resolve().parents[2]
CFG = load_config(REPO / "azr" / "data" / "motionworld" / "config.json")
SHAPEBIAS_FG = ("circle", "square", "triangle", "diamond", "pentagon")


def _proposal(i: int, cls: str = "left", shape: str = "triangle",
              speed: float = 4.0) -> MotionProposal:
    static = cls == "does_not_move"
    knobs = {"direction": None if static else cls, "is_static": static,
             "speed_pct": speed, "size_px": 20.0,
             "start_along": 0.25 + (i % 5) * 0.1, "start_across": 0.5,
             "foreground": shape, "background": "plain"}
    spec = spec_from_knobs(knobs, seed=1000 + i, cfg=CFG, render=RenderSpec(),
                           foregrounds=SHAPEBIAS_FG)
    return MotionProposal(uid=f"u{i}", outcome="scored", knobs=knobs,
                          spec=spec, target_class=cls, realized_class=cls)


# ----------------------------------------------------------------- capture


def test_capture_groups_by_class_in_batch_order():
    props = [_proposal(0, "left"), _proposal(1, "right", "circle"),
             _proposal(2, "left"), _proposal(3, "right", "circle")]
    r_bar = {p.uid: 0.1 * (i + 1) for i, p in enumerate(props)}
    out = feedback.capture(props, r_bar, step=3)
    assert list(out) == ["left", "right"] or set(out) == {"left", "right"}
    assert [r["uid"] for r in out["left"]] == ["u0", "u2"]
    assert [r["uid"] for r in out["right"]] == ["u1", "u3"]
    # r_bar passthrough, canonical knobs, provenance step
    assert out["left"][0]["r_bar"] == pytest.approx(0.1)
    assert out["left"][0]["step"] == 3
    assert out["left"][0]["knobs"] == knobs_from_spec(props[0].spec)


def test_capture_caps_at_feedback_max_keeping_the_head():
    props = [_proposal(i, "up", "diamond") for i in range(40)]
    r_bar = {p.uid: 0.5 for p in props}
    out = feedback.capture(props, r_bar, step=1, feedback_max=32)
    assert len(out["up"]) == 32
    assert [r["uid"] for r in out["up"]] == [f"u{i}" for i in range(32)]


def test_capture_excludes_missing_r_bar_and_counts_it():
    props = [_proposal(0), _proposal(1)]
    misses: list = []
    out = feedback.capture(props, {"u0": 0.4}, step=1, miss_counter=misses)
    assert [r["uid"] for r in out["left"]] == ["u0"]
    assert misses == ["u1"]


def test_capture_r_bar_matches_the_real_8_rollout_computation():
    props = [_proposal(0)]
    rows = [{"instance_uid": "u0", "qtype": "mcq"}] * 8
    grades = ["correct"] * 3 + ["wrong"] * 4 + ["parse_fail"]
    r_bar = compute_r_bar(rows, grades)
    out = feedback.capture(props, r_bar, step=1)
    assert out["left"][0]["r_bar"] == pytest.approx(3 / 8)


# ------------------------------------------------------- subsample fallback


def test_subsample_deterministic_and_order_preserving():
    recs = [{"uid": f"u{i}", "i": i} for i in range(32)]
    a = feedback.subsample(recs, 25, seed=0, step=7, cls="left")
    b = feedback.subsample(recs, 25, seed=0, step=7, cls="left")
    assert a == b and len(a) == 25
    idx = [r["i"] for r in a]
    assert idx == sorted(idx)          # original batch order preserved
    # different (seed, step, class) -> different pick; same everything -> same
    c = feedback.subsample(recs, 25, seed=0, step=8, cls="left")
    assert [r["i"] for r in c] != idx


def test_subsample_is_arm_independent_by_construction():
    import inspect
    src = inspect.getsource(feedback.subsample)
    assert "arm" not in src.split("(")[1].split(")")[0], \
        "subsample must not take the arm -- all feedback arms sample identically"


def test_subsample_noop_when_small():
    recs = [{"i": i} for i in range(10)]
    assert feedback.subsample(recs, 25, 0, 1, "x") == recs


# ---------------------------------------------------------------- arm notes


def test_note_variants():
    # feedback arm: never a note. bias_given/find_bias: a note in BOTH
    # situations (treatment applies from step 1), different wording.
    assert feedback.note_for("original", False) is None
    assert feedback.note_for("feedback", True) is None
    for arm in ("bias_given", "find_bias"):
        with_fb = feedback.note_for(arm, True)
        without_fb = feedback.note_for(arm, False)
        assert with_fb and without_fb and with_fb != without_fb
        assert "results above" not in without_fb
    for note in (feedback.note_for("find_bias", True),
                 feedback.note_for("find_bias", False)):
        assert "shape" not in note.lower()
    for note in (feedback.note_for("bias_given", True),
                 feedback.note_for("bias_given", False)):
        assert "shape" in note
        # possibility only -- never the mapping or a recipe
        for word in ("circle", "triangle", "diamond", "pentagon", "square",
                     "counterfactual", "balanced", "equal"):
            assert word not in note.lower()


# ---------------------------------------------------------- state / resume


def test_state_roundtrip_and_stale_rejection():
    by_class = {"left": [{"uid": "u0", "r_bar": 0.4}]}
    state = feedback.state_dict(by_class, step=7, arm="feedback")
    state = json.loads(json.dumps(state))          # through the file format
    assert feedback.load_state(state, expected_step=7) == by_class
    assert feedback.load_state(state, expected_step=8) is None
    assert feedback.load_state(state, expected_step=6) is None


# ------------------------------------------------------------- should_save


def test_should_save_schedule_and_freq_parity():
    sched = [1, 2, 5, 10, 20, 40, 60, 80, 100]
    saved = [s for s in range(1, 101) if feedback.should_save(s, sched, 10)]
    assert saved == sched              # the list IS the schedule; freq ignored
    # null schedule -> exactly today's save_freq behaviour
    for s in range(1, 101):
        assert feedback.should_save(s, None, 10) == (s % 10 == 0)
    assert not feedback.should_save(50, None, 0)
    assert not feedback.should_save(50, None, -1)


# ------------------------------------------------------------- curriculum


def test_curriculum_write_is_idempotent_per_step(tmp_path):
    rows = [{"kind": "propose", "step": 3, "uid": "a"},
            {"kind": "solve", "step": 3, "instance_uid": "b"}]
    p1 = feedback.write_curriculum_step(tmp_path, 3, rows)
    p2 = feedback.write_curriculum_step(tmp_path, 3, rows)   # re-run same step
    assert p1 == p2
    lines = p1.read_text().splitlines()
    assert len(lines) == 2             # overwrite, not append
    assert json.loads(lines[0])["kind"] == "propose"
