"""Tests 4 and 5 -- the sampling grid, and canonicalization equivariance."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from conftest import build_spec
from motionworld import geometry as G
from motionworld import render as R
from motionworld import spec as S
from motionworld.canonicalize import canonicalize
from motionworld.state import sample_gap_displacements_pct

# ------------------------------------------------------------------- test 4


def test_sample_indices_are_the_documented_ones():
    assert S.SAMPLE_FRAME_INDICES == (2, 7, 12, 17, 22, 27, 32, 37)


def test_sample_grid_is_uniform_and_half_a_second():
    spec = build_spec()
    times = [i / spec.render.fps for i in S.SAMPLE_FRAME_INDICES]
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert times[0] == pytest.approx(0.2) and times[-1] == pytest.approx(3.7)
    assert all(g == pytest.approx(0.5) for g in gaps)
    assert spec.render.sample_dt_s == pytest.approx(0.5)
    assert len(gaps) == 7, "eight samples bound seven gaps"


def test_speed_conversion_matches_the_convention():
    """pct -> px/s must be pct * 8.96 at the documented geometry, and round-trip."""
    r = S.RenderSpec()
    assert r.pct_to_px_per_s(1.0) == pytest.approx(8.96)
    for pct in (5.0, 6.47, 9.0):
        assert r.px_per_s_to_pct(r.pct_to_px_per_s(pct)) == pytest.approx(pct)
    # The doc's own example clip.
    assert r.px_per_s_to_pct(58.0) == pytest.approx(6.47, abs=0.005)


def test_written_pngs_are_exactly_the_sampled_frames(spec_plain, registry, tmp_path):
    frames = R.render_frames(spec_plain, registry=registry)
    paths = R.write_sample_pngs(frames, tmp_path / "f")
    assert [p.name for p in paths] == [f"f{i:02d}.png" for i in S.SAMPLE_FRAME_INDICES]
    assert sorted(p.name for p in (tmp_path / "f").iterdir()) == sorted(p.name for p in paths)
    for idx, p in zip(S.SAMPLE_FRAME_INDICES, paths):
        assert np.array_equal(np.array(Image.open(p)), frames[idx])


def test_frame_count(spec_plain):
    assert spec_plain.render.n_frames == 40
    assert R.render_frames(spec_plain).shape[0] == 40


def test_speed_band_is_measured_on_real_frames():
    """A spec authored at the band edges must measure there on the sampled grid."""
    r = S.RenderSpec()
    for pct in (5.0, 9.0):
        spec = build_spec(velocity=(r.pct_to_px_per_s(pct), 0.0),
                          start=(448.0 - r.pct_to_px_per_s(pct) * 2.0, 448.0))
        for got in sample_gap_displacements_pct(spec):
            assert got == pytest.approx(pct, abs=1e-6)


# ------------------------------------------------------------------- test 5


@pytest.mark.parametrize("transform", list(G.CANONICAL_TRANSFORMS))
@pytest.mark.parametrize("shape", list(G.SHAPES))
def test_canonicalize_matches_pixel_transform(transform, shape):
    """The doc asks for flip_h on one case; that case can detect none of the bugs.

    A circle on flat gray is invariant under everything, and an apex-up triangle is
    symmetric under flip_h specifically -- so a renderer that ignored orientation
    entirely would still pass. Sweeping all six transforms with a triangle on a
    directional (striped) background is what actually exercises it.
    """
    base_spec = build_spec(shape=shape, bg_type="texture", texture_kind="stripes",
                           velocity=(58.0, 20.0), start=(300.0, 430.0))
    base = R.render_frames(base_spec)
    got = R.render_frames(canonicalize(
        build_spec(shape=shape, bg_type="texture", texture_kind="stripes",
                   velocity=(58.0, 20.0), start=(300.0, 430.0)), transform))
    want = np.stack([G.d4_array(f, transform) for f in base])
    assert np.array_equal(got, want)


def test_canonicalize_composes():
    spec = build_spec(shape="triangle")
    twice = canonicalize(canonicalize(spec, "flip_h"), "flip_h")
    assert twice.meta.canonicalize == ["flip_h", "flip_h"]
    assert np.array_equal(R.render_frames(spec), R.render_frames(twice))


def test_canonicalize_preserves_seed_and_speed():
    """A transformed clip is the same clip seen differently, not a new sample."""
    spec = build_spec()
    for t in G.CANONICAL_TRANSFORMS:
        out = canonicalize(spec, t)
        assert out.seed == spec.seed
        assert sample_gap_displacements_pct(out) == pytest.approx(
            sample_gap_displacements_pct(spec))


def test_d4_group_is_closed_and_invertible():
    """The six exposed transforms are 6 of D4's 8; composition can leave the set."""
    closure = {G.d4_compose(a, b) for a in G.D4_TRANSFORMS for b in G.D4_TRANSFORMS}
    assert closure == set(G.D4_TRANSFORMS) and len(closure) == 8
    for t in G.D4_TRANSFORMS:
        assert G.d4_compose(t, G.d4_inverse(t)) == "identity"
    assert G.d4_compose("flip_h", "rot90") not in G.CANONICAL_TRANSFORMS
