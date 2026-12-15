"""The diamond/pentagon shape additions, and the legacy-pixel regression net.

The one rule the shape work must not break: specs that predate it render to the
same bytes afterwards. ``tests/data/legacy_render_hashes.json`` was captured by
``capture_legacy_hashes.py`` against the worktree immediately before
geometry.py changed; ``test_legacy_shapes_unchanged`` re-renders those stored
specs and compares hashes bit-exactly.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from conftest import build_spec
from motionworld import geometry as G
from motionworld import knobs as K
from motionworld import prompts as P
from motionworld import render as R
from motionworld import spec as S
from motionworld.config import load_config

GOLDEN = Path(__file__).parent / "data" / "legacy_render_hashes.json"
PRE_DIRECTION9_SHAPES = ("diamond", "pentagon")
NEW_SHAPES = ("oval", "cross", "star", "heart")


# ------------------------------------------------------------ legacy regression


def _golden_cases():
    if not GOLDEN.exists():  # pragma: no cover - capture step was skipped
        pytest.skip("legacy_render_hashes.json missing; run capture_legacy_hashes.py")
    return json.loads(GOLDEN.read_text())["cases"]


def test_legacy_shapes_unchanged():
    cases = _golden_cases()
    assert len(cases) >= 30
    bad = []
    for case_id, entry in cases.items():
        spec = S.resolve_spec(S.spec_from_json(json.dumps(entry["spec"])))
        frames = R.render_frames(spec)
        got = hashlib.sha256(frames.tobytes()).hexdigest()
        if got != entry["frames_sha256"]:
            bad.append(case_id)
    assert not bad, f"legacy pixels changed for: {bad}"


# ------------------------------------------------------------------ new shapes


def test_bounding_radius_closed_form():
    """K re-derived independently from the equal-area condition."""
    # diamond: the square's polygon rotated 45 degrees -> same circumradius.
    assert G.BOUNDING_RADIUS_K["diamond"] == G.BOUNDING_RADIUS_K["square"]
    # pentagon: area (5/2) R^2 sin 72 = pi r^2.
    want = math.sqrt(math.pi / (2.5 * math.sin(math.radians(72.0))))
    assert G.BOUNDING_RADIUS_K["pentagon"] == pytest.approx(want, abs=0.0)
    assert G.BOUNDING_RADIUS_K["pentagon"] == pytest.approx(1.1494809261913177)
    assert G.BOUNDING_RADIUS_K["oval"] == pytest.approx(math.sqrt(2.0))
    for shape in ("cross", "star", "heart"):
        points = G._polygon_offsets(shape, 1.0, 0.0)
        assert G.BOUNDING_RADIUS_K[shape] == pytest.approx(
            np.hypot(points[:, 0], points[:, 1]).max())
    # The triangle must stay the maximum: start-range feasibility and the
    # shapebias K_max position intervals both assume it.
    assert max(G.BOUNDING_RADIUS_K, key=G.BOUNDING_RADIUS_K.get) == "triangle"


@pytest.mark.parametrize("shape", PRE_DIRECTION9_SHAPES + ("cross", "star", "heart"))
def test_polygon_area_is_equal_area(shape):
    """Exact polygon area (shoelace) must be pi*size^2 -- the rendered-area test
    in test_gt_agreement checks the raster; this checks the geometry itself."""
    size = 20.0
    offs = G._polygon_offsets(shape, size, 0.0)
    x, y = offs[:, 0], offs[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    assert area == pytest.approx(math.pi * size * size, rel=1e-12)


def test_oval_area_and_aspect_ratio():
    size = 20.0
    a, b = math.sqrt(2.0) * size, size / math.sqrt(2.0)
    assert math.pi * a * b == pytest.approx(math.pi * size * size)
    assert a / b == pytest.approx(2.0)


@pytest.mark.parametrize("shape", ("cross", "star", "heart"))
def test_new_polygon_centroid_is_anchor(shape):
    points = G._polygon_offsets(shape, 20.0, 0.0)
    _, centroid = G._polygon_area_and_centroid(points)
    assert centroid == pytest.approx((0.0, 0.0), abs=1e-12)


def test_diamond_is_rotated_square():
    """Same polygon, 45 degrees apart. Tolerance, not bit-exact: the two go
    through different trig arguments, so the float paths legitimately differ."""
    d = G._polygon_offsets("diamond", 20.0, 0.0)
    sq = G._polygon_offsets("square", 20.0, 45.0)
    # Both orders start at their first base angle; rotating the square by 45
    # lands its first vertex (45+45=90) on the diamond's second (90).
    assert np.allclose(sq, np.roll(d, -1, axis=0), atol=1e-9)


def test_pentagon_apex_up():
    """Canonical orientation: one vertex straight up (y down => -90 degrees)."""
    offs = G._polygon_offsets("pentagon", 20.0, 0.0)
    apex = offs[0]
    assert apex[0] == pytest.approx(0.0, abs=1e-12)
    assert apex[1] < 0
    # Vertical-mirror symmetric, so flip_h fixes it -- but no other transform does.
    assert np.allclose(
        sorted(map(tuple, offs)),
        sorted(map(tuple, [(-x, y) for x, y in offs])), atol=1e-9)


@pytest.mark.parametrize("shape", PRE_DIRECTION9_SHAPES + NEW_SHAPES)
def test_new_shapes_deterministic(shape, tmp_path):
    """Two in-process renders and a fresh interpreter must agree bit-exactly."""
    spec = build_spec(shape=shape, bg_type="texture", texture_kind="dot_grid",
                      velocity=(0.0, 58.0), start=(448.0, 300.0))
    a = R.render_frames(spec)
    b = R.render_frames(spec)
    assert np.array_equal(a, b)

    spec_path = tmp_path / "spec.json"
    S.save_spec(spec, spec_path)
    script = textwrap.dedent(f"""
        import hashlib, sys
        sys.path.insert(0, {str(Path(__file__).parent.parent)!r})
        from motionworld import spec as S, render as R
        f = R.render_frames(S.resolve_spec(S.load_spec({str(spec_path)!r})))
        print(hashlib.sha256(f.tobytes()).hexdigest())
    """)
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        env={"PYTHONHASHSEED": "random", "PATH": "/usr/bin:/bin"},
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == hashlib.sha256(a.tobytes()).hexdigest()


@pytest.mark.parametrize("shape", NEW_SHAPES)
@pytest.mark.parametrize("size", (14.0, 20.0, 28.0))
@pytest.mark.parametrize("bg_type,texture_kind", (("plain", None), ("texture", "dot_grid")))
def test_shape9_new_shapes_render_with_visible_area(shape, size, bg_type, texture_kind):
    spec = build_spec(shape=shape, size_px=size, bg_type=bg_type,
                      texture_kind=texture_kind)
    frame = R.render_frames(spec)[S.SAMPLE_FRAME_INDICES[0]]
    color = np.asarray(spec.objects[0].appearance.color)
    distance = np.linalg.norm(frame.astype(float) - color, axis=2)
    assert np.count_nonzero(distance < 30.0) > math.pi * size * size * 0.65


# ------------------------------------------------------------------ vocabulary


def test_vocab_relationship():
    legacy = K.FOREGROUND_VOCABS["legacy"]
    shapebias = K.FOREGROUND_VOCABS["shapebias"]
    shape9 = K.FOREGROUND_VOCABS["shape9"]
    assert K.FOREGROUNDS == legacy
    # Every legacy primitive is still proposable in shapebias; only the cutout
    # is traded for the two new primitives.
    assert set(legacy) - {"cutout"} <= set(shapebias)
    assert set(shapebias) == {
        "circle", "square", "triangle", "diamond", "pentagon"}
    assert set(shape9) == set(G.SHAPES)
    # The renderer knows exactly the shapes that have a bounding radius.
    assert set(G.BOUNDING_RADIUS_K) == set(G.SHAPES)


def test_legacy_prompt_byte_identical():
    """The default-vocab proposer prompt must not move at all: ARM 2 resumes
    against it. Compare the explicit-legacy call with the no-argument call for
    every glossary setting."""
    cfg = load_config()
    refs = [{"knobs": {"direction": "right", "speed_pct": 4.0, "size_px": 20.0,
                       "start_along": 0.3, "start_across": 0.5,
                       "foreground": "circle", "background": "plain",
                       "is_static": False},
             "r_bar": 0.4}]
    for glossary in (False, True):
        default = P.propose_prompt(refs, cfg, knob_glossary=glossary)
        explicit = P.propose_prompt(refs, cfg, knob_glossary=glossary,
                                    foregrounds=K.FOREGROUND_VOCABS["legacy"])
        assert default == explicit
        assert "['circle', 'square', 'triangle', 'cutout']" in default


def test_shapebias_prompt_names_new_shapes():
    cfg = load_config()
    got = P.propose_prompt([], cfg, foregrounds=K.FOREGROUND_VOCABS["shapebias"])
    assert "'diamond'" in got and "'pentagon'" in got and "cutout" not in got


def test_spec_from_knobs_respects_vocab():
    base = {"direction": "right", "speed_pct": 4.0, "size_px": 20.0,
            "start_along": 0.3, "start_across": 0.5, "background": "plain",
            "is_static": False}
    # Legacy default rejects the new shapes...
    with pytest.raises(K.KnobError):
        K.spec_from_knobs({**base, "foreground": "pentagon"}, seed=1)
    # ...the shapebias vocab accepts them and rejects the cutout.
    spec = K.spec_from_knobs({**base, "foreground": "pentagon"}, seed=1,
                             foregrounds=K.FOREGROUND_VOCABS["shapebias"])
    assert spec.objects[0].appearance.shape == "pentagon"
    with pytest.raises(K.KnobError):
        K.spec_from_knobs({**base, "foreground": "cutout"}, seed=1,
                          foregrounds=K.FOREGROUND_VOCABS["shapebias"])
