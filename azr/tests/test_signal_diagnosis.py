"""proposer_signal_diagnosis의 reward/advantage 재구성이 실제 학습 함수와
일치하는지 — 합성 사례로 검증 (2026-09-09).

진단 스크립트는 rewards.proposer_scalar_rewards / advantage.
proposer_scalar_advantage를 직접 호출하므로, 여기서는 (a) 그 호출이
trainer.py:610-622와 같은 인자 규약인지, (b) 손계산 z-score와 일치하는지,
(c) "reward 0 ≠ advantage 0" 핵심 사례를 고정한다.
"""
from __future__ import annotations

import numpy as np

from video_azr.advantage import proposer_scalar_advantage
from video_azr.rewards import proposer_scalar_rewards


def _reconstruct(outcomes, r_bars, classes):
    r_bar = {f"u{i}": rb for i, (o, rb) in enumerate(zip(outcomes, r_bars))
             if o == "scored" and rb is not None}
    uids = [f"u{i}" if o == "scored" else None
            for i, o in enumerate(outcomes)]
    rewards = proposer_scalar_rewards(outcomes, uids, r_bar, degenerate=0.0)
    adv = proposer_scalar_advantage(rewards, outcomes, classes=classes,
                                    mode="class_zscore")
    return rewards, adv


def test_reward_tiers():
    rewards, _ = _reconstruct(
        ["scored", "scored", "scored", "rejected", "parse_fail"],
        [1.0, 0.0, 0.25, None, None],
        ["right"] * 5)
    assert list(rewards) == [0.0, 0.0, 0.75, -0.5, -1.0]


def test_zero_reward_is_not_zero_advantage_when_mixed():
    """r̄=1(보상 0) 행도 같은 class에 양의 보상이 섞이면 음의 advantage."""
    rewards, adv = _reconstruct(
        ["scored", "scored"], [1.0, 0.5], ["up", "up"])
    mu, sd = rewards.mean(), rewards.std()
    assert np.allclose(adv, (rewards - mu) / (sd + 1e-6))
    assert adv[0] < 0 < adv[1]


def test_all_equal_rewards_give_zero_advantage():
    _, adv = _reconstruct(["scored"] * 3, [1.0, 1.0, 1.0], ["down"] * 3)
    assert np.allclose(adv, 0.0)


def test_penalty_rows_can_make_rbar1_positive():
    """find_bias에서 관측된 역유인: 거부 벌점이 섞이면 r̄=1(보상 0)이 class
    평균(-쪽)보다 높아져 양의 advantage를 받는다."""
    rewards, adv = _reconstruct(
        ["scored", "rejected", "rejected"], [1.0, None, None], ["left"] * 3)
    assert rewards[0] == 0.0 and adv[0] > 0


def test_class_zscore_sums_to_zero_per_class():
    outcomes = ["scored", "scored", "rejected", "scored", "parse_fail"]
    classes = ["a", "a", "a", "b", "b"]
    _, adv = _reconstruct(outcomes, [1.0, 0.25, None, 0.5, None], classes)
    for c in ("a", "b"):
        assert abs(sum(a for a, cc in zip(adv, classes) if cc == c)) < 1e-9
