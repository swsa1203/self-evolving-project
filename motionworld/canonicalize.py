"""Spec-level canonicalization augmentation.

``canonicalize(spec, transform)`` rewrites coordinates and velocities so that the
ground truth follows automatically. Transforming pixels instead would leave the
spec describing a clip that no longer exists -- which is why the doc forbids it.

Asset- and texture-backed content is transformed **as an array at render time**
rather than re-parameterised. Re-parameterisation looks tempting but is a bug farm:
``stripes.angle_deg`` and the Perlin permutation table are not closed under D4, so
each generator would need its own proof of equivariance.
"""

from __future__ import annotations

from copy import deepcopy

from .geometry import CANONICAL_TRANSFORMS, d4_point, d4_vector
from .spec import Spec


def canonicalize(spec: Spec, transform: str) -> Spec:
    """Return a new spec viewed under ``transform``.

    ``seed`` is deliberately unchanged: this is the same clip seen differently, not
    a new sample. ``meta.canonicalize`` accumulates the applied transforms as a
    list rather than a single composed label, because the six transforms the doc
    exposes are not closed under composition (e.g. flip_h then rot90 is a diagonal
    reflection, which has no name in that set).
    """
    if transform not in CANONICAL_TRANSFORMS:
        raise ValueError(
            f"unknown transform {transform!r}; expected one of {CANONICAL_TRANSFORMS}"
        )
    out = deepcopy(spec)
    if transform == "identity":
        return out

    w, h = float(spec.render.world_w), float(spec.render.world_h)
    if w != h:
        raise NotImplementedError(
            "canonicalize assumes a square world; axis-swapping transforms would "
            "change the world dimensions otherwise"
        )

    for obj in out.objects:
        obj.start_xy = list(d4_point((obj.start_xy[0], obj.start_xy[1]), w, h, transform))
        for seg in obj.segments:
            seg.velocity_xy = list(
                d4_vector((seg.velocity_xy[0], seg.velocity_xy[1]), transform)
            )

    if out.camera.start_center_xy is not None:
        out.camera.start_center_xy = list(
            d4_point(
                (out.camera.start_center_xy[0], out.camera.start_center_xy[1]),
                w, h, transform,
            )
        )
    for seg in out.camera.segments:
        seg.velocity_xy = list(
            d4_vector((seg.velocity_xy[0], seg.velocity_xy[1]), transform)
        )

    for occ in out.occluders:
        # Static axis-aligned rects: map both corners, then re-normalise.
        x0, y0 = d4_point((occ["x"], occ["y"]), w, h, transform)
        x1, y1 = d4_point((occ["x"] + occ["w"], occ["y"] + occ["h"]), w, h, transform)
        occ["x"], occ["w"] = min(x0, x1), abs(x1 - x0)
        occ["y"], occ["h"] = min(y0, y1), abs(y1 - y0)

    out.meta.canonicalize = list(out.meta.canonicalize) + [transform]
    return out
