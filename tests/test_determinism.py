"""Test 1 -- determinism: the same spec renders to identical pixels.

PNG bytes are compared exactly. mp4 is compared on **decoded frames**, not file
bytes: byte-identity of an mp4 depends on the linked x264 build and container
metadata, which no amount of care in this repo can pin. The doc's wording ("mp4
프레임과 PNG 전부 픽셀 동일") asks about frames, so this is compliant rather than a
relaxation.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from conftest import build_spec
from motionworld import render as R
from motionworld import spec as S


@pytest.mark.parametrize("which", ["plain", "texture", "photo"])
def test_frames_identical_across_renders(which, registry, request):
    spec = request.getfixturevalue(f"spec_{which}")
    a = R.render_frames(spec, registry=registry)
    b = R.render_frames(spec, registry=registry)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("which", ["plain", "texture", "photo"])
def test_json_roundtrip_preserves_pixels(which, registry, request):
    """Serialisation must not lose precision that reaches the pixels."""
    spec = request.getfixturevalue(f"spec_{which}")
    again = S.resolve_spec(S.spec_from_json(S.spec_to_json(spec)))
    assert np.array_equal(
        R.render_frames(spec, registry=registry),
        R.render_frames(again, registry=registry),
    )


def test_resolve_spec_is_idempotent(spec_texture):
    once = S.resolve_spec(spec_texture)
    twice = S.resolve_spec(once)
    assert S.spec_sha256(once) == S.spec_sha256(twice)


def test_png_bytes_identical(spec_plain, registry, tmp_path):
    frames = R.render_frames(spec_plain, registry=registry)
    h1 = [hashlib.sha256(p.read_bytes()).hexdigest()
          for p in R.write_sample_pngs(frames, tmp_path / "a")]
    h2 = [hashlib.sha256(p.read_bytes()).hexdigest()
          for p in R.write_sample_pngs(frames, tmp_path / "b")]
    assert h1 == h2


def test_mp4_decodes_to_source_frames(spec_plain, registry, tmp_path):
    """The lossless_rgb profile must survive encode/decode bit-for-bit.

    This is stronger than "twice gives the same file": it proves the mp4 carries
    the true pixels, so a human inspecting the video sees what the PNGs contain.
    """
    imageio = pytest.importorskip("imageio.v2")
    frames = R.render_frames(spec_plain, registry=registry)
    path = R.write_mp4(frames, tmp_path / "clip.mp4", spec_plain.render.fps)
    # Read by explicit index rather than iterating: ffmpeg reports nframes as inf
    # for these streams, and an unbounded iterator can run past EOF and exhaust
    # memory. Asking for exactly the frames we wrote also asserts the count.
    reader = imageio.get_reader(path)
    try:
        decoded = np.stack([reader.get_data(i) for i in range(len(frames))])
    finally:
        reader.close()
    assert decoded.shape == frames.shape
    assert np.array_equal(decoded, frames)


def test_determinism_across_processes(spec_plain, tmp_path):
    """A fresh interpreter must produce the same pixels.

    Catches leaks that survive within a process -- dict iteration order, cached
    module state, environment-dependent defaults.
    """
    spec_path = tmp_path / "spec.json"
    S.save_spec(spec_plain, spec_path)
    script = textwrap.dedent(f"""
        import hashlib, sys
        sys.path.insert(0, {str(spec_path.parent.parent.parent)!r})
        from motionworld import spec as S, render as R
        f = R.render_frames(S.resolve_spec(S.load_spec({str(spec_path)!r})))
        print(hashlib.sha256(f.tobytes()).hexdigest())
    """)
    digests = set()
    for _ in range(2):
        out = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            env={"PYTHONHASHSEED": "random", "PATH": "/usr/bin:/bin"},
        )
        assert out.returncode == 0, out.stderr
        digests.add(out.stdout.strip())
    local = hashlib.sha256(R.render_frames(spec_plain).tobytes()).hexdigest()
    assert digests == {local}
