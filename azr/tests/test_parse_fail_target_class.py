"""Gate-A failures keep the class they were asked for (fix of 2026-09-14).

Before: every parse failure came back with target_class=None, so under
class_zscore all of them -- from every class -- formed one None group whose
identical -1.0 rewards z-scored to advantage 0. The proposer got no gradient
against malformed output. After: the failure stays in its assigned class and is
compared with that class's other proposals.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from video_azr.advantage import proposer_scalar_advantage
from video_azr.environment import ALL_CLASSES, MotionEnvironment, MotionProposal
from video_azr.rewards import per_class_proposal_metrics, proposer_scalar_rewards

VIDEO_AZR_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = VIDEO_AZR_ROOT / "data" / "motionworld" / "config.json"
ASSET_ROOT = VIDEO_AZR_ROOT / "data" / "motionworld" / "assets"

GOOD = {"direction": "right", "speed_pct": 6.0, "size_px": 20.0,
        "start_along": 0.5, "start_across": 0.5, "foreground": "circle",
        "background": "plain", "is_static": False}

# the three gate-A paths of parse_and_validate, by the response that trips them
NO_JSON = "the object moves right"                          # P.parse_proposal
MISSING_KNOBS = json.dumps({"direction": "right"})          # required knobs absent
BAD_KNOB = json.dumps({**GOOD, "direction": "northwest"})   # spec_from_knobs raises


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    return MotionEnvironment(
        CONFIG_PATH,
        asset_root=ASSET_ROOT if ASSET_ROOT.exists() else None,
        out_root=tmp_path_factory.mktemp("render"))


@pytest.mark.parametrize("raw,reason", [
    (NO_JSON, "parse:"), (MISSING_KNOBS, "missing:"), (BAD_KNOB, "knob:")])
def test_each_gate_a_path_keeps_target_class(env, raw, reason):
    p = env.parse_and_validate(raw, seed=1, target_class="left")
    assert p.outcome == "parse_fail"
    assert p.reasons and p.reasons[0].startswith(reason)   # the intended path
    assert p.target_class == "left"
    assert p.realized_class is None                        # nothing was built
    assert p.spec is None


@pytest.mark.parametrize("raw", [NO_JSON, MISSING_KNOBS, BAD_KNOB])
def test_without_conditioning_target_class_stays_none(env, raw):
    p = env.parse_and_validate(raw, seed=1)
    assert p.outcome == "parse_fail" and p.target_class is None


def test_failures_from_different_classes_are_not_merged(env):
    ps = [env.parse_and_validate(raw, seed=i, target_class=cls)
          for i, (cls, raw) in enumerate(zip(ALL_CLASSES,
                                             [NO_JSON, MISSING_KNOBS, BAD_KNOB,
                                              NO_JSON, BAD_KNOB]))]
    assert all(p.outcome == "parse_fail" for p in ps)
    assert [p.target_class for p in ps] == list(ALL_CLASSES)
    assert None not in {p.target_class for p in ps}


def test_scored_and_rejected_paths_unchanged(env):
    ok = env.parse_and_validate(json.dumps(GOOD), seed=1, target_class="right")
    assert ok.outcome == "scored" and ok.target_class == "right"
    assert ok.realized_class == "right"
    mis = env.parse_and_validate(json.dumps(GOOD), seed=1, target_class="left")
    assert mis.outcome == "rejected" and mis.target_class == "left"
    assert mis.realized_class == "right"


# --------------------------------------------------- effect on the advantage


def _prop(outcome, cls, uid):
    return MotionProposal(uid, outcome, target_class=cls)


def _advantage(proposals, r_bar):
    rewards = proposer_scalar_rewards(
        [p.outcome for p in proposals],
        [p.uid if p.outcome == "scored" else None for p in proposals],
        r_bar, r_bar_zero_reward=-0.5, r_bar_one_reward=-0.5)
    return proposer_scalar_advantage(
        rewards, [p.outcome for p in proposals],
        classes=[p.target_class for p in proposals], mode="class_zscore")


def test_parse_failure_is_compared_within_its_class():
    """A parse failure next to scored proposals of the same class gets the
    lowest advantage of that class -- a direct push against malformed output."""
    props = [_prop("scored", "right", "a"), _prop("scored", "right", "b"),
             _prop("parse_fail", "right", "c"),
             _prop("scored", "left", "d"), _prop("rejected", "left", "e"),
             _prop("parse_fail", "left", "f")]
    adv = _advantage(props, {"a": 0.5, "b": 0.25, "d": 0.5})
    assert adv[2] < 0 and adv[2] == min(adv[:3])            # right's failure
    assert adv[5] < adv[4] < adv[3]                          # left: fail < reject < scored
    assert abs(adv[:3].sum()) < 1e-9 and abs(adv[3:].sum()) < 1e-9


def test_old_none_grouping_gave_parse_failures_zero_advantage():
    """The bug, pinned so the fix is legible: with target_class dropped, the
    failures from two classes share one group and cancel to exactly 0."""
    props = [_prop("scored", "right", "a"), _prop("scored", "right", "b"),
             _prop("parse_fail", None, "c"),                 # class lost
             _prop("scored", "left", "d"), _prop("parse_fail", None, "f")]
    adv = _advantage(props, {"a": 0.5, "b": 0.25, "d": 0.5})
    assert adv[2] == 0.0 and adv[4] == 0.0
    # the same batch with the class kept: both failures are pushed down
    fixed = [_prop("scored", "right", "a"), _prop("scored", "right", "b"),
             _prop("parse_fail", "right", "c"),
             _prop("scored", "left", "d"), _prop("parse_fail", "left", "f")]
    adv2 = _advantage(fixed, {"a": 0.5, "b": 0.25, "d": 0.5})
    assert adv2[2] < 0 and adv2[4] < 0


def test_limit_a_class_of_only_parse_failures_still_has_no_contrast():
    """Not the target_class bug: class-wise z-score has nothing to compare
    against when every row of a class carries the same -1.0."""
    props = [_prop("parse_fail", "up", "a"), _prop("parse_fail", "up", "b"),
             _prop("scored", "down", "c"), _prop("scored", "down", "d")]
    adv = _advantage(props, {"c": 0.5, "d": 0.25})
    assert adv[0] == 0.0 and adv[1] == 0.0
    assert adv[3] > 0 > adv[2]          # r_bar .25 -> reward .75 beats .5


# ------------------------------------------------------------- per-class stats


def test_per_class_metrics_count_parse_failures_in_their_class():
    props = [_prop("scored", "right", "a"), _prop("parse_fail", "right", "b"),
             _prop("scored", "right", "c"), _prop("parse_fail", "right", "d"),
             MotionProposal("e", "rejected", reasons=["class_mismatch:left->right"],
                            target_class="left", realized_class="right"),
             _prop("parse_fail", "left", "f")]
    m = per_class_proposal_metrics(props, ALL_CLASSES)
    assert m["motion/target_class/right"] == 4.0          # failures now counted
    assert m["motion/gate_a_rate/right"] == 0.5
    assert m["motion/gate_a_rate/left"] == 0.5
    # mismatch / valid rates keep their pre-fix denominator (parseable rows)
    assert m["motion/valid_rate/right"] == 1.0
    assert m["motion/class_mismatch/right"] == 0.0
    assert m["motion/class_mismatch/left"] == 1.0
    assert m["motion/class_mismatch_rate"] == pytest.approx(1 / 3)
    assert m["motion/mismatch_to/right"] == 1.0
    # a class of nothing but parse failures reports the rate and nothing else
    only = [_prop("parse_fail", "up", "x")]
    m2 = per_class_proposal_metrics(only, ALL_CLASSES)
    assert m2["motion/gate_a_rate/up"] == 1.0
    assert "motion/valid_rate/up" not in m2 and m2["motion/class_mismatch_rate"] == 0.0
