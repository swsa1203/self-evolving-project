"""r_bar-boundary proposer reward: the two experiments, the config resolver,
and the pins that keep yaml / launcher / code saying the same numbers.

Experiment A  both_penalty       r_bar=0 -> -0.5, r_bar=1 -> -0.5  (AZR reference code)
Experiment B  easy_only_penalty  r_bar=0 ->  0.0, r_bar=1 -> -0.5
Both: 0 < r_bar < 1 -> 1 - r_bar; gate A -1.0 and gate B -0.5 untouched.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from video_azr.rewards import (
    DEFAULT_R_BAR_BOUND_REWARDS,
    R_BAR_BOUND_REWARD_MODES,
    proposer_scalar_rewards,
    resolve_r_bar_bound_rewards,
)

REPO = Path(__file__).resolve().parents[2]
YAML = REPO / "azr" / "video_azr" / "configs" / "video_azr_trainer.yaml"
JOBS = REPO / "azr" / "scripts" / "jobs"
#: ARM2 변형 런처(arm2_3, arm2_nokl ...)는 2026-09-20 부터 캠페인 폴더에 있다.

OUTCOMES = ["parse_fail", "rejected", "scored", "scored", "scored", "scored"]
UIDS = [None, None, "zero", "mid", "hi", "one"]
R_BAR = {"zero": 0.0, "mid": 0.4, "hi": 0.875, "one": 1.0}


def _rewards(zero: float, one: float):
    return proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR,
                                   r_bar_zero_reward=zero,
                                   r_bar_one_reward=one).tolist()


# ------------------------------------------------------------ experiments


def test_mode_table_is_pinned():
    assert R_BAR_BOUND_REWARD_MODES == {"both_penalty": (-0.5, -0.5),
                                        "easy_only_penalty": (0.0, -0.5)}
    assert DEFAULT_R_BAR_BOUND_REWARDS == (-0.5, -0.5)


def test_experiment_a_both_penalty():
    zero, one = R_BAR_BOUND_REWARD_MODES["both_penalty"]
    r = _rewards(zero, one)
    assert r[2] == -0.5                       # r_bar = 0
    assert r[3] == pytest.approx(0.6)         # 1 - 0.4
    assert r[4] == pytest.approx(0.125)       # 1 - 0.875
    assert r[5] == -0.5                       # r_bar = 1


def test_experiment_b_easy_only_penalty():
    zero, one = R_BAR_BOUND_REWARD_MODES["easy_only_penalty"]
    r = _rewards(zero, one)
    assert r[2] == 0.0                        # r_bar = 0: no penalty
    assert r[3] == pytest.approx(0.6)
    assert r[4] == pytest.approx(0.125)
    assert r[5] == -0.5                       # r_bar = 1: the cliff stays


@pytest.mark.parametrize("mode", sorted(R_BAR_BOUND_REWARD_MODES))
def test_gate_penalties_unchanged_in_both_experiments(mode):
    r = _rewards(*R_BAR_BOUND_REWARD_MODES[mode])
    assert r[0] == -1.0                       # gate A parse failure
    assert r[1] == -0.5                       # gate B validation rejection
    # and the penalty table override still applies untouched
    r2 = proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR,
                                 {"parse_fail": -0.9, "rejected": -0.4},
                                 r_bar_zero_reward=R_BAR_BOUND_REWARD_MODES[mode][0],
                                 r_bar_one_reward=R_BAR_BOUND_REWARD_MODES[mode][1])
    assert r2.tolist()[:2] == [-0.9, -0.4]


def test_boundary_is_exact_zero_and_one_only():
    # an r_bar of 1/8 or 7/8 is a learnable clip, never the boundary reward
    r = proposer_scalar_rewards(["scored", "scored"], ["a", "b"],
                                {"a": 1 / 8, "b": 7 / 8},
                                r_bar_zero_reward=0.0, r_bar_one_reward=-0.5)
    assert r.tolist() == pytest.approx([7 / 8, 1 / 8])


# ---------------------------------------------------------- deprecated alias


def test_deprecated_alias_sets_both_ends():
    a = proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR, degenerate=-0.5).tolist()
    assert a == _rewards(-0.5, -0.5)
    b = proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR, degenerate=0.0).tolist()
    assert b == _rewards(0.0, 0.0)


def test_alias_mixed_with_explicit_keys_is_an_error():
    with pytest.raises(ValueError):
        proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR, degenerate=0.0,
                                r_bar_zero_reward=0.0)
    with pytest.raises(ValueError):
        proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR, degenerate=0.0,
                                r_bar_zero_reward=0.0, r_bar_one_reward=-0.5)


def test_missing_bounds_is_an_error_not_a_default():
    with pytest.raises(ValueError):
        proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR)
    with pytest.raises(ValueError):
        proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR, r_bar_zero_reward=0.0)
    with pytest.raises(ValueError):
        proposer_scalar_rewards(OUTCOMES, UIDS, R_BAR, r_bar_one_reward=-0.5)


# ------------------------------------------------------------- the resolver


def _cfg(**kw):
    base = {"proposer_r_bar_zero_reward": -0.5, "proposer_r_bar_one_reward": -0.5,
            "proposer_degenerate_reward": None}
    base.update(kw)
    return OmegaConf.create(base)


def test_resolver_reads_the_two_keys():
    assert resolve_r_bar_bound_rewards(_cfg()) == (-0.5, -0.5)
    assert resolve_r_bar_bound_rewards(
        _cfg(proposer_r_bar_zero_reward=0.0)) == (0.0, -0.5)
    # plain dicts work too (the dry runs build their motion_cfg by hand)
    assert resolve_r_bar_bound_rewards(
        {"proposer_r_bar_zero_reward": 0.0, "proposer_r_bar_one_reward": -0.5}
    ) == (0.0, -0.5)


def test_resolver_legacy_alias_alone_sets_both_ends(capsys):
    # the exact shape of every pre-split launcher: alias overridden, new keys at
    # their yaml default
    assert resolve_r_bar_bound_rewards(_cfg(proposer_degenerate_reward=0.0)) == (0.0, 0.0)
    assert "deprecated" in capsys.readouterr().err
    # the per-step call site silences the line (printed once at startup)
    assert resolve_r_bar_bound_rewards(
        _cfg(proposer_degenerate_reward=0.0), warn=False) == (0.0, 0.0)
    assert capsys.readouterr().err == ""
    assert resolve_r_bar_bound_rewards(_cfg(proposer_degenerate_reward=-0.5)) == (-0.5, -0.5)
    # new keys null + alias: fine as well
    assert resolve_r_bar_bound_rewards(
        {"proposer_degenerate_reward": 0.0}) == (0.0, 0.0)
    # new keys explicitly equal to the alias: not a conflict
    assert resolve_r_bar_bound_rewards(_cfg(
        proposer_degenerate_reward=0.0, proposer_r_bar_zero_reward=0.0,
        proposer_r_bar_one_reward=0.0)) == (0.0, 0.0)


def test_resolver_refuses_alias_that_disagrees_with_explicit_keys():
    with pytest.raises(ValueError, match="conflicts"):
        resolve_r_bar_bound_rewards(_cfg(proposer_degenerate_reward=0.0,
                                         proposer_r_bar_zero_reward=0.0,
                                         proposer_r_bar_one_reward=-0.5))
    with pytest.raises(ValueError, match="conflicts"):
        resolve_r_bar_bound_rewards(_cfg(proposer_degenerate_reward=0.0,
                                         proposer_r_bar_one_reward=None))


def test_resolver_refuses_missing_or_malformed_values():
    for bad in ({}, {"proposer_r_bar_zero_reward": -0.5},
                {"proposer_r_bar_one_reward": -0.5},
                _cfg(proposer_r_bar_zero_reward=None)):
        with pytest.raises(ValueError, match="must both be set"):
            resolve_r_bar_bound_rewards(bad)
    for bad in ("-0.5", True, math.nan, math.inf, -1.5, 1.5):
        with pytest.raises(ValueError):
            resolve_r_bar_bound_rewards(_cfg(proposer_r_bar_one_reward=bad))
        with pytest.raises(ValueError):
            resolve_r_bar_bound_rewards(_cfg(proposer_degenerate_reward=bad))
    # the range is inclusive: -1 (gate A) and 1 (sup of 1 - r_bar) are legal
    assert resolve_r_bar_bound_rewards(
        _cfg(proposer_r_bar_zero_reward=-1, proposer_r_bar_one_reward=1)) == (-1.0, 1.0)


# ---------------------------------------------- yaml / launcher / code pins


def test_yaml_default_is_experiment_a_and_alias_is_null():
    motion = OmegaConf.load(YAML)["motion"]
    assert (motion["proposer_r_bar_zero_reward"],
            motion["proposer_r_bar_one_reward"]) == DEFAULT_R_BAR_BOUND_REWARDS
    assert motion["proposer_degenerate_reward"] is None
    assert resolve_r_bar_bound_rewards(motion) == R_BAR_BOUND_REWARD_MODES["both_penalty"]
    # the resolver's conflict rule assumes the yaml default IS the table default
    assert DEFAULT_R_BAR_BOUND_REWARDS == R_BAR_BOUND_REWARD_MODES["both_penalty"]


def _arm2_case_block(name: str) -> str:
    script = (JOBS / "arm_2b.sh").read_text()
    body = script.split('case "${RBAR_MODE}" in', 1)[1].split("esac", 1)[0]
    block = body.split(f"{name})", 1)[1].split(";;", 1)[0]
    return block


def test_arm_2b_modes_match_the_table_and_use_distinct_folders():
    script = (JOBS / "arm_2b.sh").read_text()
    assert 'RBAR_MODE="${RBAR_MODE:-both_penalty}"' in script   # default = A
    names = {}
    for mode, (zero, one) in R_BAR_BOUND_REWARD_MODES.items():
        block = _arm2_case_block(mode)
        assert f"motion.proposer_r_bar_zero_reward={zero}" in block, (mode, block)
        assert f"motion.proposer_r_bar_one_reward={one}" in block, (mode, block)
        assert "proposer_degenerate_reward" not in block
        names[mode] = re.search(r"NAME=(\S+)", block).group(1)
    # neither experiment may land in (and auto-resume) the pre-split folder
    assert len(set(names.values())) == 2
    assert "arm2-structure" not in names.values()
    for mode, n in names.items():
        assert mode in n                      # the folder name says which one
    # the reproduction path of the old ARM 2 is explicit, not the default
    legacy = _arm2_case_block("legacy_arm2")
    assert "NAME=arm2-structure\n" in legacy
    assert "motion.proposer_degenerate_reward=0.0" in legacy
    assert "proposer_r_bar_" not in legacy


def test_zest_launcher_pins_the_report_reward():
    """The report's main run (zest.sh) uses 0 at both r_bar ends (Eq. 2). With the
    default now both_penalty it must opt into legacy_arm2 explicitly, or a rerun
    would silently be a different experiment under the same name."""
    assert "export RBAR_MODE=legacy_arm2" in (JOBS / "zest.sh").read_text()


def test_pre_split_launchers_still_pass_the_alias():
    """Checkpoint folders' experiment_signature.txt carry this exact token;
    changing the launcher would orphan the folders on resume."""
    arm = "\n".join(l for l in (JOBS / "arm_2b.sh").read_text().splitlines()
                    if not l.lstrip().startswith("#"))      # code, not comments
    assert "motion.proposer_degenerate_reward=-0.5" in arm    # ARM 0
    assert arm.count("motion.proposer_degenerate_reward=0.0") == 2  # ARM 1 + legacy_arm2


def test_trainer_resolves_at_startup_and_at_the_call_site():
    src = (REPO / "azr" / "video_azr" / "trainer.py").read_text()
    assert src.count("resolve_r_bar_bound_rewards(") >= 2
    assert "r_bar_zero_reward=rb_zero, r_bar_one_reward=rb_one" in src
    assert "proposer_degenerate_reward" not in src   # the alias lives in the resolver only


def test_driver_refuses_alias_mixed_with_split_keys_on_the_command_line():
    """The one conflict the value check cannot see (an explicit new key equal
    to the yaml default next to the alias) is caught from the raw overrides."""
    from video_azr.main_video_azr import refuse_mixed_r_bar_reward_overrides as refuse
    refuse(["motion.proposer_degenerate_reward=0.0", "data.train_batch_size=10"])
    refuse(["motion.proposer_r_bar_zero_reward=0.0",
            "motion.proposer_r_bar_one_reward=-0.5"])
    refuse([])
    for mixed in (["motion.proposer_degenerate_reward=0.0",
                   "motion.proposer_r_bar_one_reward=-0.5"],
                  ["+motion.proposer_r_bar_zero_reward=0.0",
                   "motion.proposer_degenerate_reward=0.0"]):
        with pytest.raises(ValueError, match="deprecated"):
            refuse(mixed)
