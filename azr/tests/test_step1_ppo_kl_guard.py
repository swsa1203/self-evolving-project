"""첫 joint update의 ppo_kl 시작 가드 (2026-09-07 수정안 2).

실측 배경: 균일 solve 배치의 position_ids 파손 시 step-1 ppo_kl ≈ −4.2,
정상 ≈ −0.002 (doc/result_analysis/2026-09-07_uniform_batch_position_ids_ab.md §5).
"""
from types import SimpleNamespace

import pytest

from video_azr.updates import check_step1_ppo_kl


class _Cfg(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


def trainer(**motion):
    return SimpleNamespace(motion_cfg=_Cfg(**motion))


def test_broken_kl_refused_once():
    t = trainer()
    with pytest.raises(RuntimeError, match="ppo_kl=-4.2486"):
        check_step1_ppo_kl(t, {"actor/ppo_kl": -4.2486})


def test_healthy_kl_passes_and_later_updates_unchecked():
    t = trainer()
    check_step1_ppo_kl(t, {"actor/ppo_kl": -0.0021})
    # 이후 update는 정책이 움직였으므로 kl이 커져도 정상 — 다시 검사하지 않는다.
    check_step1_ppo_kl(t, {"actor/ppo_kl": -4.0})


def test_guard_can_be_disabled_for_ab_control():
    t = trainer(step1_ppo_kl_guard=False)
    check_step1_ppo_kl(t, {"actor/ppo_kl": -4.25})


def test_missing_metric_is_skipped():
    check_step1_ppo_kl(trainer(), {})  # dryrun 스텁 경로


def test_boundary():
    check_step1_ppo_kl(trainer(), {"actor/ppo_kl": 0.09})
    with pytest.raises(RuntimeError):
        check_step1_ppo_kl(trainer(), {"actor/ppo_kl": 0.11})
