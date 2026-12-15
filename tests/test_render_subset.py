"""The subset fast path must be pixel/byte-identical to the full render.

``render_clip(write_video=False)`` — the training loop's per-step path — now
renders only the eight sampled frames. That is only legitimate if the produced
PNGs are byte-identical to what the full 40-frame render wrote before, since
those bytes are the model input and the run-to-run comparison premise.
"""

from __future__ import annotations

import numpy as np
import pytest

from motionworld import render as R
from motionworld.spec import SAMPLE_FRAME_INDICES


@pytest.mark.parametrize("which", ["plain", "texture", "photo"])
def test_subset_render_matches_full_slice(which, registry, request):
    spec = request.getfixturevalue(f"spec_{which}")
    subset = R.render_frames(spec, registry=registry, indices=SAMPLE_FRAME_INDICES)
    full = R.render_frames(spec, registry=registry)
    assert np.array_equal(subset, full[list(SAMPLE_FRAME_INDICES)])


def test_render_clip_fast_path_pngs_byte_identical(spec_texture, tmp_path):
    """write_video=False output must equal the pre-change full-render output."""
    fast = R.render_clip(spec_texture, tmp_path / "fast", "clip", write_video=False)
    full_frames = R.render_frames(spec_texture)
    full_paths = R.write_sample_pngs(full_frames, tmp_path / "full")
    assert [p.name for p in fast.frame_paths] == [p.name for p in full_paths]
    for a, b in zip(fast.frame_paths, full_paths):
        assert a.read_bytes() == b.read_bytes()
    assert fast.video_path is None
    assert fast.n_frames == spec_texture.render.n_frames


def test_already_sampled_length_guard(spec_plain, tmp_path):
    frames = R.render_frames(spec_plain, indices=SAMPLE_FRAME_INDICES)
    with pytest.raises(ValueError):
        R.write_sample_pngs(frames[:5], tmp_path, already_sampled=True)
