"""S0 CPU test: parallel rendering must be indistinguishable from the serial loop.

Rendering was 51% of a training step while running on one core (job 181920 step 3
on vll6: render_score 179.3s + render 8.5s of 368.7s, with 80 CPUs allocated and
a load average of 4.8). ``MotionRayPPOTrainer._render_many`` now spreads it over
a thread pool, which is safe only because ``env.render`` is a pure
spec -> frame-paths mapping and ``ThreadPoolExecutor.map`` preserves order.

Both of those are assumptions about code that lives elsewhere, so pin them here:
if someone later moves per-clip RNG or ordering-dependent work into render, this
test fails instead of the run silently producing different questions than the
same seed used to.

Run from the repo root:
    pytest azr/tests/test_render_parallel.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

VIDEO_AZR_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = VIDEO_AZR_ROOT / "data" / "motionworld" / "config.json"
ASSET_ROOT = VIDEO_AZR_ROOT / "data" / "motionworld" / "assets"

from video_azr.environment import MotionEnvironment  # noqa: E402
from video_azr.trainer import MotionRayPPOTrainer  # noqa: E402


class _StubTrainer:
    """Just enough of the trainer for _render_many: an env and a motion config."""

    def __init__(self, env, workers):
        self.env = env
        self.motion_cfg = {"render_workers": workers}

    _render_many = MotionRayPPOTrainer._render_many


def _env(tmp: Path) -> MotionEnvironment:
    return MotionEnvironment(config_path=str(CONFIG_PATH),
                             asset_root=str(ASSET_ROOT),
                             out_root=str(tmp),
                             write_video=False)


@pytest.mark.parametrize("workers", [4, 8])
def test_render_parallel_matches_serial(workers):
    """Same specs, same order, same frame paths -- serial vs threaded."""
    with tempfile.TemporaryDirectory() as d:
        env = _env(Path(d))
        specs = env.seed_specs(12, seed=4242)
        instances = [(f"u{i}", s, False) for i, s in enumerate(specs)]

        serial = _StubTrainer(_env(Path(d) / "a"), 1)._render_many(instances, step=0)
        par = _StubTrainer(_env(Path(d) / "b"), workers)._render_many(instances, step=0)

    # Frame paths are content-addressed by spec sha, so equal specs render to
    # equal basenames. Compare those rather than the temp-dir prefixes.
    assert [[Path(p).name for p in f] for f in serial] == \
           [[Path(p).name for p in f] for f in par]
    assert len(serial) == len(instances)


def test_render_many_preserves_order_under_uneven_work():
    """Order must follow the input list, not completion order.

    Clips differ in cost (background, foreground, speed), so a pool that yielded
    results as they finished would reorder them. build_solver_rows assigns answer
    letters by position, so a reorder would silently change which clip gets which
    letter -- exactly the bias the letter balancing exists to remove.
    """
    with tempfile.TemporaryDirectory() as d:
        env = _env(Path(d))
        specs = env.seed_specs(10, seed=7)
        instances = [(f"u{i}", s, False) for i, s in enumerate(specs)]
        out = _StubTrainer(env, 8)._render_many(instances, step=0)

        # rendering the same spec alone must give the same paths as its slot did
        for i, (_, spec, _) in enumerate(instances):
            assert out[i] == env.render(spec, 0)


def test_render_workers_one_is_the_serial_path():
    """render_workers=1 must fall back to the plain loop (a kill switch)."""
    with tempfile.TemporaryDirectory() as d:
        env = _env(Path(d))
        specs = env.seed_specs(3, seed=11)
        instances = [(f"u{i}", s, False) for i, s in enumerate(specs)]
        assert _StubTrainer(env, 1)._render_many(instances, step=0) == \
               [env.render(s, 0) for _, s, _ in instances]


# ------------------------------------------------------------------ 2026-09-26
# Persistent render root for the held-out set (motion.val_render_cache).

def test_persistent_render_survives_cleanup_and_matches_step_render():
    """Same spec -> same frame basenames whether rendered per-step or persistent;
    the persistent folder is untouched by cleanup_renders while step folders go."""
    with tempfile.TemporaryDirectory() as d:
        env = _env(Path(d))
        specs = env.seed_specs(4, seed=7)
        step_frames = [env.render(s, step=0) for s in specs]
        env._frame_cache.clear()                     # force a fresh render
        pers = _StubTrainer(env, 4)._render_many(
            [(f"v{i}", s, False) for i, s in enumerate(specs)], step=0, persistent=True)
        assert [[Path(p).name for p in f] for f in step_frames] == \
               [[Path(p).name for p in f] for f in pers]
        assert all(Path(p).parent.parent.name == "persistent" or "persistent" in p
                   for f in pers for p in f)
        # pixel-identical, not just same names
        for a, b in zip(step_frames, pers):
            for pa, pb in zip(a, b):
                assert Path(pa).read_bytes() == Path(pb).read_bytes()
        env.cleanup_renders(current_step=50, keep_last_steps=4)
        assert not (Path(d) / "step0000").exists()
        assert all(Path(p).exists() for f in pers for p in f)
        # the cache now hits: no re-render, same paths back
        again = _StubTrainer(env, 4)._render_many(
            [(f"v{i}", s, False) for i, s in enumerate(specs)], step=0, persistent=True)
        assert again == pers
