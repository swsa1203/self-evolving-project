"""Capture golden frame hashes of the legacy shapes BEFORE the renderer changes.

Run once from the repo root, against the worktree that predates the
diamond/pentagon shape additions:

    python tests/capture_legacy_hashes.py

Writes ``tests/data/legacy_render_hashes.json``. Each entry stores the fully
resolved spec JSON alongside the sha256 of the rendered frame array, so the
regression test (``test_legacy_shapes_unchanged``) re-renders from the stored
spec — not from any builder code that may itself have changed — and compares
hashes bit-exactly.

Why the worktree and not HEAD: the working tree carries uncommitted changes
(knobs.py, prompts.py among others), and the pixels we must preserve are the
ones this tree produces. The capture records the commit hash and dirty state so
a future reader can reconstruct the provenance.

Coverage: the 3 legacy primitive shapes x {right,left,up,down,static} x
{plain, texture} (30 specs), plus each shape under the 5 non-identity canonical
D4 transforms (15 specs), plus size extremes 14/28 px (6 specs). Cutout is
excluded: it needs the asset registry and is untouched by the shape work.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from motionworld import render as R  # noqa: E402
from motionworld import spec as S  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "data" / "legacy_render_hashes.json"

LEGACY_SHAPES = ("circle", "square", "triangle")
TEXTURE_KINDS = ("checkerboard", "stripes", "dot_grid", "gradient")

# start/velocity pairs keeping the object inside the 448-px viewport
# (world 896x896, camera at world centre) for the full 4 s.
MOTIONS = {
    "right": ((300.0, 448.0), (58.0, 0.0)),
    "left": ((596.0, 448.0), (-58.0, 0.0)),
    "up": ((448.0, 596.0), (0.0, -58.0)),
    "down": ((448.0, 300.0), (0.0, 58.0)),
    "static": ((448.0, 448.0), (0.0, 0.0)),
}

COLORS = {
    "circle": [255, 220, 0],
    "square": [60, 200, 255],
    "triangle": [255, 80, 120],
}


def _build(*, shape, motion, bg_type, texture_kind=None, canonicalize=(),
           size_px=22.0, seed):
    start, velocity = MOTIONS[motion]
    return S.resolve_spec(S.Spec(
        seed=seed,
        meta=S.MetaSpec(
            condition="uniform",
            canonicalize=list(canonicalize),
            is_static=(motion == "static"),
        ),
        background=S.BackgroundSpec(type=bg_type, texture_kind=texture_kind),
        objects=[S.ObjectSpec(
            appearance=S.AppearanceSpec(
                type="primitive", shape=shape,
                size_px=size_px, color=COLORS[shape]),
            start_xy=list(start),
            segments=[S.Segment(0.0, 4.0, list(velocity))],
        )],
        camera=S.CameraSpec(segments=[S.Segment(0.0, 4.0, [0.0, 0.0])]),
    ))


def build_capture_specs():
    """Deterministic list of (case_id, resolved Spec)."""
    cases = []
    idx = 0

    # Grid: 3 shapes x 5 motions x 2 backgrounds.
    for shape in LEGACY_SHAPES:
        for motion in MOTIONS:
            for bg in ("plain", "texture"):
                kind = TEXTURE_KINDS[idx % len(TEXTURE_KINDS)] if bg == "texture" else None
                cases.append((
                    f"{shape}_{motion}_{bg}" + (f"_{kind}" if kind else ""),
                    _build(shape=shape, motion=motion, bg_type=bg,
                           texture_kind=kind, seed=10_000 + idx),
                ))
                idx += 1

    # D4: each shape under every non-identity canonical transform, on texture.
    for shape in LEGACY_SHAPES:
        for tf in ("flip_h", "flip_v", "rot90", "rot180", "rot270"):
            cases.append((
                f"{shape}_d4_{tf}",
                _build(shape=shape, motion="right", bg_type="texture",
                       texture_kind="stripes", canonicalize=[tf],
                       size_px=26.0, seed=20_000 + idx),
            ))
            idx += 1

    # Size extremes at the generator band edges.
    for shape in LEGACY_SHAPES:
        for size in (14.0, 28.0):
            cases.append((
                f"{shape}_size{int(size)}",
                _build(shape=shape, motion="down", bg_type="plain",
                       size_px=size, seed=30_000 + idx),
            ))
            idx += 1

    ids = [c[0] for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    return cases


def frames_sha256(frames: np.ndarray) -> str:
    assert frames.dtype == np.uint8
    return hashlib.sha256(frames.tobytes()).hexdigest()


def _git(*args) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()


def main() -> None:
    cases = build_capture_specs()
    entries = {}
    for case_id, spec in cases:
        frames = R.render_frames(spec)
        entries[case_id] = {
            "spec": json.loads(S.spec_to_json(spec)),
            "frames_sha256": frames_sha256(frames),
            "frames_shape": list(frames.shape),
        }
        print(f"{case_id:40s} {entries[case_id]['frames_sha256'][:16]}")

    payload = {
        "purpose": (
            "golden pixel hashes of the legacy shapes, captured immediately "
            "before the diamond/pentagon renderer change"
        ),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "numpy_version": np.__version__,
        "n_cases": len(entries),
        "cases": entries,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=1, sort_keys=True))
    print(f"\nwrote {len(entries)} cases -> {OUT_PATH}")


if __name__ == "__main__":
    main()
