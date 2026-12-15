"""Test 2 -- rendered object centres must match state() within 2px.

Detection runs on the **raw frame array**, never on a decoded mp4: even the
lossless profile aside, any YUV path would shift the saturated object colours and
bias a colour-keyed centroid. ``render_frames`` being a pure function is what makes
this test possible at all.

The assertion is deliberately made with **no per-shape offset**. That is the real
check on the anchoring convention: circle, axis-aligned square and equilateral
triangle all have circumcentre == centroid, so if the renderer anchored a triangle
anywhere else (its base midpoint, say) this test would fail for triangles only.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import build_spec
from motionworld import render as R
from motionworld import spec as S
from motionworld.state import state_at_frame
from motionworld.validate import delta_e76, srgb_to_lab

DIRECTIONS = {
    "right": (1.0, 0.0), "left": (-1.0, 0.0),
    "down": (0.0, 1.0), "up": (0.0, -1.0),
}


def _colour_centroid(frame: np.ndarray, color) -> tuple[float, float]:
    """Intensity-weighted centroid of pixels near ``color`` in CIELAB."""
    lab = srgb_to_lab(frame)
    d = delta_e76(lab, srgb_to_lab(np.array(color, dtype=np.float64)))
    w = np.clip(1.0 - d / 25.0, 0.0, 1.0)   # soft key, so the AA fringe contributes
    if w.sum() <= 0:
        raise AssertionError("object colour not found in frame")
    ys, xs = np.mgrid[0:frame.shape[0], 0:frame.shape[1]]
    return ((w * (xs + 0.5)).sum() / w.sum(), (w * (ys + 0.5)).sum() / w.sum())


@pytest.mark.parametrize("shape", [
    "circle", "square", "triangle", "diamond", "pentagon",
    "oval", "cross", "star", "heart",
])
@pytest.mark.parametrize("direction", list(DIRECTIONS))
@pytest.mark.parametrize("pct", [5.5, 8.5])
def test_centroid_matches_state(shape, direction, pct):
    r = S.RenderSpec()
    v = r.pct_to_px_per_s(pct)
    dx, dy = DIRECTIONS[direction]
    spec = build_spec(shape=shape, size_px=20.0, velocity=(dx * v, dy * v),
                      start=(448.0 - dx * v * 2.0, 448.0 - dy * v * 2.0))
    frames = R.render_frames(spec)
    for idx in S.SAMPLE_FRAME_INDICES:
        got = _colour_centroid(frames[idx], spec.objects[0].appearance.color)
        want = state_at_frame(spec, idx).by_id("obj1").center_screen
        err = np.hypot(got[0] - want[0], got[1] - want[1])
        assert err <= 2.0, f"{shape}/{direction} frame {idx}: {err:.2f}px off"


@pytest.mark.parametrize("shape", [
    "circle", "square", "triangle", "diamond", "pentagon",
    "oval", "cross", "star", "heart",
])
def test_rendered_area_matches_size_px(shape):
    """size_px is the equal-area radius, so all shapes cover ~pi*size_px^2."""
    spec = build_spec(shape=shape, size_px=24.0)
    frame = R.render_frames(spec)[S.SAMPLE_FRAME_INDICES[0]]
    lab = srgb_to_lab(frame)
    d = delta_e76(lab, srgb_to_lab(np.array(spec.objects[0].appearance.color, float)))
    area = np.clip(1.0 - d / 25.0, 0.0, 1.0).sum()
    expected = np.pi * 24.0 ** 2
    assert abs(area - expected) / expected < 0.10


def test_cutout_centroid_matches_state(registry):
    """Cutouts are located by alpha-weighted correlation, not colour keying."""
    spec = build_spec(
        app_type="cutout", fg_asset=registry.list("fg_cutout", "train")[0],
        size_px=26.0, bg_type="plain",
    )
    frames = R.render_frames(spec, registry=registry)
    bg = np.full_like(frames[0], spec.background.gray)
    for idx in S.SAMPLE_FRAME_INDICES:
        diff = np.abs(frames[idx].astype(int) - bg.astype(int)).sum(-1)
        w = (diff > 20).astype(float)
        ys, xs = np.mgrid[0:frames.shape[1], 0:frames.shape[2]]
        got = ((w * (xs + 0.5)).sum() / w.sum(), (w * (ys + 0.5)).sum() / w.sum())
        want = state_at_frame(spec, idx).by_id("obj1").center_screen
        assert np.hypot(got[0] - want[0], got[1] - want[1]) <= 2.0
