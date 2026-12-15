"""motion.strict_knob_schema through MotionEnvironment.parse_and_validate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from motionworld.knobs import KNOB_FIELDS
from video_azr.environment import MotionEnvironment

VIDEO_AZR_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = VIDEO_AZR_ROOT / "data" / "motionworld" / "config.json"
GOOD = {"direction": "right", "speed_pct": 5.0, "size_px": 20.0,
        "start_along": 0.5, "start_across": 0.5, "foreground": "circle",
        "background": "plain", "is_static": False}


@pytest.fixture(scope="module")
def strict(tmp_path_factory):
    return MotionEnvironment(CONFIG_PATH, out_root=tmp_path_factory.mktemp("r"),
                             action_vocab="shapebias", strict_knob_schema=True)


@pytest.fixture(scope="module")
def lenient(tmp_path_factory):
    return MotionEnvironment(CONFIG_PATH, out_root=tmp_path_factory.mktemp("r"),
                             action_vocab="shapebias")


def _pv(env, knobs, cls="right"):
    return env.parse_and_validate(json.dumps(knobs), seed=1, target_class=cls)


def test_default_is_lenient(lenient):
    assert lenient.strict_knob_schema is False
    # the pre-fix contract: three keys suffice, the rest default silently
    p = _pv(lenient, {"direction": "right", "speed_pct": 5.0, "size_px": 20.0,
                      "start_along": 0.5, "start_across": 0.5})
    assert p.outcome == "scored"


def test_good_proposal_passes_strict(strict):
    p = _pv(strict, GOOD)
    assert p.outcome == "scored" and p.target_class == "right" and p.realized_class == "right"
    st = _pv(strict, {**GOOD, "direction": None, "is_static": True}, "does_not_move")
    assert st.outcome == "scored" and st.realized_class == "does_not_move"


@pytest.mark.parametrize("key", KNOB_FIELDS)
def test_each_missing_key_is_parse_fail_keeping_target_class(strict, key):
    p = _pv(strict, {k: v for k, v in GOOD.items() if k != key}, cls="left")
    assert p.outcome == "parse_fail"
    assert p.reasons[0].startswith("schema:") and key in p.reasons[0]
    assert p.target_class == "left" and p.realized_class is None and p.spec is None


def test_extra_key_is_parse_fail(strict):
    p = _pv(strict, {**GOOD, "note": "fast"})
    assert p.outcome == "parse_fail" and "unknown keys" in p.reasons[0]


@pytest.mark.parametrize("bad", ["true", "false", 0, 1])
def test_string_or_numeric_boolean_rejected(strict, bad):
    p = _pv(strict, {**GOOD, "is_static": bad})
    assert p.outcome == "parse_fail" and "is_static" in p.reasons[0]


@pytest.mark.parametrize("key", ["speed_pct", "size_px", "start_along", "start_across"])
def test_bool_in_a_numeric_slot_rejected(strict, key):
    p = _pv(strict, {**GOOD, key: True})
    assert p.outcome == "parse_fail" and key in p.reasons[0]


def test_static_with_direction_and_moving_with_bad_direction(strict):
    assert _pv(strict, {**GOOD, "is_static": True}, "does_not_move").outcome == "parse_fail"
    assert _pv(strict, {**GOOD, "direction": "northwest"}).outcome == "parse_fail"


def test_range_errors_still_go_through_the_validator(strict):
    """A well-formed but out-of-band proposal is gate B (rejected), not gate A."""
    p = _pv(strict, {**GOOD, "speed_pct": 0.5})          # below the band
    assert p.outcome == "rejected" and p.spec is not None
    off = _pv(strict, {**GOOD, "start_along": 3.0})     # off screen
    assert off.outcome == "rejected"


def test_class_mismatch_unchanged_under_strict(strict):
    p = _pv(strict, GOOD, cls="left")
    assert p.outcome == "rejected" and p.reasons[0].startswith("class_mismatch")
