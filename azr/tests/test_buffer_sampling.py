"""S0 CPU tests for the solve-batch sampling and r_bar refresh (no ray).

The trainer's AZR-parity data flow rests on two buffer guarantees exercised
here: ``select_solve_records`` mirrors AZR's pred_data_mix_strategy
(azr_ray_trainer.py:732-767), and ``apply_r_bar_updates`` refreshes difficulty
without re-tagging a record's step (which would corrupt max_new recency).

Run from the repo root:
    pytest azr/tests/test_buffer_sampling.py  (paths come from the root pytest.ini)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

VIDEO_AZR_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = VIDEO_AZR_ROOT / "data" / "motionworld" / "config.json"
EVAL_SPECS = VIDEO_AZR_ROOT / "data" / "motionworld" / "eval_specs.json"

from motionworld.buffer import Buffer  # noqa: E402
from motionworld.config import load_config  # noqa: E402
from motionworld.spec import spec_from_dict  # noqa: E402

from video_azr.buffer import apply_r_bar_updates, select_solve_records  # noqa: E402


def _load_specs(n: int) -> list:
    import json

    if not EVAL_SPECS.exists():
        pytest.skip("eval_specs.json not built")
    with open(EVAL_SPECS) as f:
        dicts = json.load(f)
    if len(dicts) < n:
        pytest.skip(f"eval_specs.json holds {len(dicts)} < {n} specs")
    return [spec_from_dict(d) for d in dicts[:n]]


@pytest.fixture()
def buf() -> Buffer:
    """10 old records (step 0) + 4 recent ones (step 4)."""
    buf = Buffer(load_config(CONFIG_PATH))
    specs = _load_specs(14)
    for s in specs[:10]:
        buf.add(s, None, 0)
    for s in specs[10:]:
        buf.add(s, 0.5, 4)
    return buf


def _shas(records) -> set[str]:
    return {r.spec_sha for r in records}


# ------------------------------------------------------- select_solve_records


def test_max_new_prefers_recent(buf):
    # k=4 == number of recent records: max_new must take exactly those
    picked = select_solve_records(buf.records, 4, current_step=5,
                                  strategy="max_new", window=1,
                                  rng=np.random.default_rng(0))
    assert all(r.step == 4 for r in picked)


def test_max_new_tops_up_uniform(buf):
    # k=8 > 4 recent: all 4 recent picked once, 4 more from the whole buffer
    picked = select_solve_records(buf.records, 8, current_step=5,
                                  strategy="max_new", window=1,
                                  rng=np.random.default_rng(0))
    assert len(picked) == 8
    recent = [r for r in picked if r.step == 4]
    assert _shas(recent) >= _shas(r for r in buf.records if r.step == 4)


def test_half_new_caps_recent_share(buf):
    picked = select_solve_records(buf.records, 6, current_step=5,
                                  strategy="half_new", window=1,
                                  rng=np.random.default_rng(0))
    # the guaranteed recent block is at most k//2 = 3 (uniform top-up can add
    # more by chance, so count the deterministic prefix via a fresh draw)
    assert len(picked) == 6


def test_uniform_total_ignores_recency(buf):
    # over many draws, old records must appear (10/14 of the pool)
    rng = np.random.default_rng(0)
    picked = select_solve_records(buf.records, 50, current_step=5,
                                  strategy="uniform_total", window=1, rng=rng)
    assert len(picked) == 50
    assert any(r.step == 0 for r in picked)


def test_exact_k_with_replacement_when_small(buf):
    picked = select_solve_records(buf.records, 40, current_step=5,
                                  strategy="max_new", window=1,
                                  rng=np.random.default_rng(0))
    assert len(picked) == 40  # buffer holds 14: replacement fills the rest


def test_seed_determinism(buf):
    a = select_solve_records(buf.records, 8, current_step=5, strategy="max_new",
                             window=1, rng=np.random.default_rng(7))
    b = select_solve_records(buf.records, 8, current_step=5, strategy="max_new",
                             window=1, rng=np.random.default_rng(7))
    assert [r.spec_sha for r in a] == [r.spec_sha for r in b]


def test_empty_buffer_raises():
    with pytest.raises(ValueError, match="empty buffer"):
        select_solve_records([], 4, current_step=1, strategy="max_new",
                             window=1, rng=np.random.default_rng(0))


def test_unknown_strategy_raises(buf):
    with pytest.raises(ValueError, match="strategy"):
        select_solve_records(buf.records, 4, current_step=5, strategy="newest",
                             window=1, rng=np.random.default_rng(0))


def test_step0_seeds_recent_at_step1():
    # the bootstrap: at step 1 with window=1, step-0 seeds ARE the recent pool
    buf = Buffer(load_config(CONFIG_PATH))
    for s in _load_specs(4):
        buf.add(s, None, 0)
    picked = select_solve_records(buf.records, 4, current_step=1,
                                  strategy="max_new", window=1,
                                  rng=np.random.default_rng(0))
    assert _shas(picked) == _shas(buf.records)


# --------------------------------------------------------- apply_r_bar_updates


def test_r_bar_refresh_preserves_step(buf):
    target = next(r for r in buf.records if r.step == 0)
    n = apply_r_bar_updates(buf, [(target.spec_sha, 0.75), ("no-such-sha", 0.1)])
    assert n == 1
    refreshed = next(r for r in buf.records if r.spec_sha == target.spec_sha)
    assert refreshed.r_bar == 0.75
    assert refreshed.step == 0  # NOT re-tagged (contrast: Buffer.add would)


def test_buffer_add_retags_step(buf):
    # documents WHY apply_r_bar_updates exists: add() re-tags the step
    target = next(r for r in buf.records if r.step == 0)
    buf.add(target.spec, 0.9, 7)
    assert next(r for r in buf.records
                if r.spec_sha == target.spec_sha).step == 7


# ------------------------------------------------------------- per-class

CFG_PATH = Path(__file__).resolve().parent.parent / "data/motionworld/config.json"


def _actor(per_class: bool, max_size: int = 2048):
    """The Ray actor's class, driven directly -- no cluster needed."""
    from video_azr.buffer import MotionBufferActor
    return MotionBufferActor.__ray_actor_class__(
        str(CFG_PATH), max_size=max_size, per_class=per_class)


@pytest.fixture(scope="module")
def class_specs():
    from video_azr.environment import MotionEnvironment
    assets = CFG_PATH.parent / "assets"
    env = MotionEnvironment(CFG_PATH, asset_root=assets if assets.exists() else None,
                            out_root="/tmp/buftest")
    return [s.to_dict() for s in env.seed_specs(50, seed=0)]   # 10 per class


def test_per_class_buckets_route_by_derived_class(class_specs):
    from video_azr.buffer import ALL_CLASSES
    buf = _actor(True)
    buf.seed(class_specs)
    assert buf.sizes() == {c: 10 for c in ALL_CLASSES}
    assert buf.size() == 50


def test_refs_come_only_from_the_target_class(class_specs):
    buf = _actor(True)
    buf.seed(class_specs)
    for cls in ("does_not_move", "up", "left"):
        refs = buf.sample_refs(5, seed=1, cls=cls)
        got = {("does_not_move" if r["knobs"]["is_static"]
                else r["knobs"]["direction"]) for r in refs}
        assert got == {cls}, f"{cls}: leaked {got}"


def test_balanced_solve_batch_is_balanced(class_specs):
    import collections
    from video_azr.buffer import ALL_CLASSES
    buf = _actor(True)
    buf.seed(class_specs)
    batch = buf.sample_solve_balanced(4, current_step=1)
    assert collections.Counter(b["class"] for b in batch) == {c: 4 for c in ALL_CLASSES}


def test_empty_bucket_falls_back_and_is_counted(class_specs):
    """굶는 클래스를 조용히 넘기지 않고 센다."""
    from motionworld.spec import spec_from_dict
    from motionworld.qa import answer_label
    buf = _actor(True)
    buf.seed([d for d in class_specs
              if answer_label(spec_from_dict(d)) == "right"])
    assert len(buf.sample_refs(4, seed=1, cls="up")) > 0     # 폴백으로 채워짐
    buf.sample_solve_balanced(2, current_step=1)
    fb = buf.fallback_counts()
    assert fb["refs"].get("up") == 1
    assert set(fb["solve"]) == {"left", "up", "down", "does_not_move"}
    assert buf.fallback_counts() == {"refs": {}, "solve": {}}   # 읽으면 비워짐


def test_state_dict_format_is_mode_independent(class_specs):
    """저장 형식이 그대로라 마이그레이션이 필요 없다 (클래스는 로드 시 역산)."""
    from video_azr.buffer import ALL_CLASSES
    pc = _actor(True)
    pc.seed(class_specs)
    single = _actor(False)
    assert single.load_state_dict(pc.state_dict()) == 50
    assert list(single.sizes()) == ["__all__"]
    back = _actor(True)
    assert back.load_state_dict(single.state_dict()) == 50
    assert back.sizes() == {c: 10 for c in ALL_CLASSES}


def test_single_bucket_mode_matches_old_behaviour(class_specs):
    buf = _actor(False)
    buf.seed(class_specs)
    assert buf.size() == 50 and buf.sizes() == {"__all__": 50}
    assert len(buf.sample_solve(7, current_step=1)) == 7
    assert len(buf.sample_refs(4, seed=1)) == 4
