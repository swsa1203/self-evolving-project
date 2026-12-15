"""Shape conventions, the D4 symmetry group, and an analytic anti-aliased rasteriser.

Coordinate convention (used everywhere in this package)
------------------------------------------------------
Screen and world coordinates are ``(x, y)`` with **x to the right and y downward**,
matching image array indexing ``arr[y, x]``. Angles increase clockwise on screen,
with 0 degrees pointing along +x.

Why the rasteriser is analytic rather than ``PIL.ImageDraw``
-----------------------------------------------------------
1. It keeps Pillow out of the determinism-critical path entirely (Pillow becomes
   I/O only), so pixel-identical output does not depend on Pillow's rasteriser
   internals changing between releases.
2. It gives better edge quality than 2x supersampling alone, which matters at the
   14px object size the calibration procedure will scrutinise.
3. It is what makes the canonicalize test pass *exactly* rather than within a
   tolerance -- see ``coverage`` and the D4 exactness note below.

size_px semantics
-----------------
``size_px`` is the **radius of the equal-area circle**. All shapes are sized to
area ``pi * size_px**2`` so they carry comparable visual salience. The doc's knob
text says "반지름 14~28px" while the field is named ``size_px``; the example value
22 lies inside [14, 28], which settles it as a radius. The name is kept because the
schema is additive-only after freeze.

Every shape is anchored at its **circumcentre**, which for a circle, an
axis-aligned square, and an equilateral triangle coincides with the centroid. That
coincidence is load-bearing: it is why the GT test can compare a colour-weighted
pixel centroid against ``state()`` with no per-shape offset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SHAPES = (
    "circle", "square", "triangle", "diamond", "pentagon",
    "oval", "cross", "star", "heart",
)

# Bounding (circum)radius as a multiple of size_px, for equal-area shapes.
#   square:   side = sqrt(pi) * r      -> circumradius = side * sqrt(2)/2
#   triangle: equilateral of area pi*r^2 -> circumradius = sqrt(4*pi / (3*sqrt(3))) * r
#   diamond:  the same square rotated 45 degrees -> identical circumradius
#   pentagon: regular, area = (5/2) R^2 sin(72) = pi*r^2 -> R = sqrt(pi / (2.5*sin72)) * r
# The triangle must remain the maximum: start-range feasibility (spec.py:133) and
# the shape-independent position intervals in shapebias both clear the boundary
# with K_max = the triangle's K. A new shape with a larger K would silently
# invalidate both.
_SQRT_PI = math.sqrt(math.pi)

# New Shape9 silhouettes are defined in centroid-centred unit coordinates and
# then scaled to area pi.  Keeping the source polygons here makes their equal-area
# scale and bounding radius come from exactly the same geometry the rasteriser
# uses, rather than from duplicated hand-maintained constants.
_CROSS_HALF_THICKNESS = 0.28
_CROSS_UNIT = np.array([
    [-_CROSS_HALF_THICKNESS, -1.0], [_CROSS_HALF_THICKNESS, -1.0],
    [_CROSS_HALF_THICKNESS, -_CROSS_HALF_THICKNESS],
    [1.0, -_CROSS_HALF_THICKNESS], [1.0, _CROSS_HALF_THICKNESS],
    [_CROSS_HALF_THICKNESS, _CROSS_HALF_THICKNESS],
    [_CROSS_HALF_THICKNESS, 1.0], [-_CROSS_HALF_THICKNESS, 1.0],
    [-_CROSS_HALF_THICKNESS, _CROSS_HALF_THICKNESS],
    [-1.0, _CROSS_HALF_THICKNESS], [-1.0, -_CROSS_HALF_THICKNESS],
    [-_CROSS_HALF_THICKNESS, -_CROSS_HALF_THICKNESS],
], dtype=np.float64)

_STAR_INNER_RATIO = 0.45
_STAR_ANGLES = np.deg2rad(np.arange(10, dtype=np.float64) * 36.0 - 90.0)
_STAR_RADII = np.where(np.arange(10) % 2 == 0, 1.0, _STAR_INNER_RATIO)
_STAR_UNIT = np.stack(
    [_STAR_RADII * np.cos(_STAR_ANGLES), _STAR_RADII * np.sin(_STAR_ANGLES)],
    axis=1,
)

_HEART_RAW = np.array([
    [0.0, -0.20], [-0.45, -0.65], [-0.90, -0.55], [-1.0, -0.10],
    [-0.80, 0.35], [0.0, 1.0], [0.80, 0.35], [1.0, -0.10],
    [0.90, -0.55], [0.45, -0.65],
], dtype=np.float64)


def _polygon_area_and_centroid(points: np.ndarray) -> tuple[float, np.ndarray]:
    x, y = points[:, 0], points[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    signed_area = 0.5 * float(cross.sum())
    centroid = np.array([
        float(((x + np.roll(x, -1)) * cross).sum() / (6.0 * signed_area)),
        float(((y + np.roll(y, -1)) * cross).sum() / (6.0 * signed_area)),
    ])
    return abs(signed_area), centroid


def _equal_area_polygon(points: np.ndarray) -> np.ndarray:
    area, centroid = _polygon_area_and_centroid(points)
    return (points - centroid) * math.sqrt(math.pi / area)


_EQUAL_AREA_POLYGONS = {
    "cross": _equal_area_polygon(_CROSS_UNIT),
    "star": _equal_area_polygon(_STAR_UNIT),
    "heart": _equal_area_polygon(_HEART_RAW),
}

BOUNDING_RADIUS_K: dict[str, float] = {
    "circle": 1.0,
    "square": _SQRT_PI * math.sqrt(2.0) / 2.0,          # ~1.25331
    "triangle": math.sqrt(4.0 * math.pi / (3.0 * math.sqrt(3.0))),  # ~1.55512
    "diamond": _SQRT_PI * math.sqrt(2.0) / 2.0,         # ~1.25331 (= square)
    "pentagon": math.sqrt(math.pi / (2.5 * math.sin(math.radians(72.0)))),  # ~1.14948
    # ellipse semi-axes sqrt(2)r and r/sqrt(2): 2:1, area pi*r^2
    "oval": math.sqrt(2.0),
    **{
        shape: float(np.hypot(poly[:, 0], poly[:, 1]).max())
        for shape, poly in _EQUAL_AREA_POLYGONS.items()
    },
}


def bounding_radius(shape: str, size_px: float) -> float:
    """Radius of the smallest circle centred on the anchor containing the shape.

    Boundary checks must use *this*, never ``size_px`` directly. Using ``size_px``
    lets a triangle extend ~56% further than the check believes and silently clip
    against the viewport edge while passing validation.
    """
    try:
        return BOUNDING_RADIUS_K[shape] * float(size_px)
    except KeyError:
        raise ValueError(f"unknown shape {shape!r}; known: {SHAPES}") from None


# --------------------------------------------------------------------------- D4

# The doc names six transforms. Those six are *not closed under composition* --
# they are 6 of D4's 8 elements, missing the two diagonal reflections. Composition
# can land on a diagonal reflection (e.g. flip_h then rot90), so the full group is
# represented here and `meta.canonicalize` stores the applied list rather than a
# single composed label.
D4_TRANSFORMS = (
    "identity",
    "flip_h",
    "flip_v",
    "rot90",
    "rot180",
    "rot270",
    "transpose",
    "anti_transpose",
)

#: Transforms the doc exposes to callers of ``canonicalize``.
CANONICAL_TRANSFORMS = (
    "identity",
    "flip_h",
    "flip_v",
    "rot90",
    "rot180",
    "rot270",
)

# Each transform as an affine map on normalised coords (u, v) in [0,1]^2:
#   (u, v) -> (m00*u + m01*v + b0,  m10*u + m11*v + b1)
# rot90 is a clockwise quarter turn on screen.
_D4_AFFINE: dict[str, tuple[int, int, int, int, int, int]] = {
    #                 m00 m01 m10 m11  b0 b1
    "identity":       (1,  0,  0,  1,  0, 0),
    "flip_h":         (-1, 0,  0,  1,  1, 0),
    "flip_v":         (1,  0,  0, -1,  0, 1),
    "rot90":          (0, -1,  1,  0,  1, 0),
    "rot180":         (-1, 0,  0, -1,  1, 1),
    "rot270":         (0,  1, -1,  0,  0, 1),
    "transpose":      (0,  1,  1,  0,  0, 0),
    "anti_transpose": (0, -1, -1, 0,   1, 1),
}
_AFFINE_TO_NAME = {v: k for k, v in _D4_AFFINE.items()}


def _check(transform: str) -> None:
    if transform not in _D4_AFFINE:
        raise ValueError(
            f"unknown transform {transform!r}; known: {D4_TRANSFORMS}"
        )


def swaps_axes(transform: str) -> bool:
    """True when the transform exchanges the x and y axes (image w/h swap)."""
    _check(transform)
    m00, _, _, _, _, _ = _D4_AFFINE[transform]
    return m00 == 0


def d4_point(
    p: tuple[float, float], w: float, h: float, transform: str
) -> tuple[float, float]:
    """Map a point in a ``w x h`` box. Returns coords in the transformed box."""
    _check(transform)
    m00, m01, m10, m11, b0, b1 = _D4_AFFINE[transform]
    x, y = float(p[0]), float(p[1])
    # Work in normalised space so the affine table is dimension-agnostic, then
    # scale back by the *output* box, whose axes may be swapped.
    u, v = x / w, y / h
    nu = m00 * u + m01 * v + b0
    nv = m10 * u + m11 * v + b1
    ow, oh = (h, w) if swaps_axes(transform) else (w, h)
    return (nu * ow, nv * oh)


def d4_vector(v: tuple[float, float], transform: str) -> tuple[float, float]:
    """Map a displacement/velocity. Translation-free, so only the linear part."""
    _check(transform)
    m00, m01, m10, m11, _, _ = _D4_AFFINE[transform]
    vx, vy = float(v[0]), float(v[1])
    return (m00 * vx + m01 * vy, m10 * vx + m11 * vy)


def d4_compose(first: str, second: str) -> str:
    """Name of the transform equal to applying ``first`` then ``second``."""
    _check(first)
    _check(second)
    a00, a01, a10, a11, ab0, ab1 = _D4_AFFINE[first]
    b00, b01, b10, b11, bb0, bb1 = _D4_AFFINE[second]
    m00 = b00 * a00 + b01 * a10
    m01 = b00 * a01 + b01 * a11
    m10 = b10 * a00 + b11 * a10
    m11 = b10 * a01 + b11 * a11
    c0 = b00 * ab0 + b01 * ab1 + bb0
    c1 = b10 * ab0 + b11 * ab1 + bb1
    return _AFFINE_TO_NAME[(m00, m01, m10, m11, c0, c1)]


def d4_compose_all(transforms) -> str:
    out = "identity"
    for t in transforms:
        out = d4_compose(out, t)
    return out


def d4_inverse(transform: str) -> str:
    for candidate in D4_TRANSFORMS:
        if d4_compose(transform, candidate) == "identity":
            return candidate
    raise AssertionError(f"no inverse for {transform!r}")  # pragma: no cover


def d4_array(arr: np.ndarray, transform: str) -> np.ndarray:
    """Apply the transform to an image array indexed ``arr[y, x, ...]``.

    Pure index manipulation -- exact, no interpolation, no dtype change.
    """
    _check(transform)
    if transform == "identity":
        return arr
    if transform == "flip_h":
        out = arr[:, ::-1]
    elif transform == "flip_v":
        out = arr[::-1, :]
    elif transform == "rot90":            # clockwise
        out = np.rot90(arr, k=-1)
    elif transform == "rot180":
        out = np.rot90(arr, k=2)
    elif transform == "rot270":           # counter-clockwise
        out = np.rot90(arr, k=1)
    elif transform == "transpose":
        out = np.swapaxes(arr, 0, 1)
    else:  # anti_transpose
        out = np.rot90(np.swapaxes(arr, 0, 1), k=2)
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------- rasterisation


def _polygon_offsets(shape: str, size_px: float, angle_deg: float) -> np.ndarray:
    """Vertex offsets from the anchor, in screen coords (x right, y down)."""
    r = bounding_radius(shape, size_px)
    if shape == "square":
        # Axis-aligned in canonical orientation: vertices on the diagonals.
        base = np.array([45.0, 135.0, 225.0, 315.0])
    elif shape == "triangle":
        # Apex up in canonical orientation. y is down, so "up" is -90 degrees.
        base = np.array([-90.0, 30.0, 150.0])
    elif shape == "diamond":
        # The square with vertices on the axes: same polygon rotated 45 degrees.
        # Invariant under all of D4, like the axis-aligned square.
        base = np.array([0.0, 90.0, 180.0, 270.0])
    elif shape == "pentagon":
        # Apex up in canonical orientation (y is down). NOT D4-invariant: only
        # the vertical mirror (flip_h) fixes it, so like the triangle it must be
        # oriented via ``transform`` in coverage() -- the canonicalize
        # pixel-equivalence test is what catches getting this wrong.
        base = np.array([-90.0, -18.0, 54.0, 126.0, 198.0])
    elif shape in _EQUAL_AREA_POLYGONS:
        points = _EQUAL_AREA_POLYGONS[shape] * float(size_px)
        theta = math.radians(float(angle_deg))
        c, s = math.cos(theta), math.sin(theta)
        return points @ np.array([[c, s], [-s, c]], dtype=np.float64)
    else:  # pragma: no cover - circle has no polygon form
        raise ValueError(shape)
    ang = np.deg2rad(base + float(angle_deg))
    return np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)


@dataclass(frozen=True)
class CoveragePatch:
    """Sub-rectangle of per-pixel coverage in [0, 1], plus its origin."""

    values: np.ndarray  # float64, shape (ph, pw)
    y0: int
    x0: int

    @property
    def shape_hw(self) -> tuple[int, int]:
        return self.values.shape  # type: ignore[return-value]


def coverage(
    shape: str,
    center: tuple[float, float],
    size_px: float,
    angle_deg: float,
    transform: str,
    canvas_hw: tuple[int, int],
) -> CoveragePatch:
    """Anti-aliased coverage of a shape, evaluated at pixel centres.

    ``transform`` orients the shape itself, so that rendering a canonicalized spec
    equals the D4 transform of the original render. A circle and an axis-aligned
    square are invariant under all of D4, but an **equilateral triangle is not**:
    under ``rot90`` an apex-up triangle must become apex-right. Drawing it always
    apex-up is a bug that ``flip_h`` alone cannot detect, since an apex-up triangle
    *is* symmetric under horizontal mirroring.

    Exactness note: coverage is sampled at pixel centres ``(i + 0.5)``, and every D4
    element maps a pixel-centre grid onto itself while negating/swapping the offsets
    ``(dx, dy)``. Negation and swapping are exact in floating point, so
    ``coverage(T(center), T(shape))`` equals ``d4_array(coverage(center, shape), T)``
    bit-for-bit rather than approximately.
    """
    _check(transform)
    h, w = int(canvas_hw[0]), int(canvas_hw[1])
    cx, cy = float(center[0]), float(center[1])
    br = bounding_radius(shape, size_px)

    # Evaluate only inside the shape's bounding box (+2px so the anti-aliased
    # fringe is never clipped). Full-canvas evaluation would be ~100x slower.
    x0 = max(0, int(math.floor(cx - br)) - 2)
    x1 = min(w, int(math.ceil(cx + br)) + 2)
    y0 = max(0, int(math.floor(cy - br)) - 2)
    y1 = min(h, int(math.ceil(cy + br)) + 2)
    if x1 <= x0 or y1 <= y0:
        return CoveragePatch(np.zeros((0, 0), dtype=np.float64), 0, 0)

    xs = np.arange(x0, x1, dtype=np.float64) + 0.5 - cx
    ys = np.arange(y0, y1, dtype=np.float64) + 0.5 - cy
    dx = xs[None, :]
    dy = ys[:, None]

    if shape == "circle":
        sd = np.hypot(dx, dy) - float(size_px)
    elif shape == "oval":
        # Evaluate in the canonical local frame so D4 canonicalisation rotates
        # the horizontal major axis along with the rendered object.
        inv = d4_inverse(transform)
        m00, m01, m10, m11, _, _ = _D4_AFFINE[inv]
        tx = m00 * dx + m01 * dy
        ty = m10 * dx + m11 * dy
        theta = math.radians(float(angle_deg))
        c, s = math.cos(theta), math.sin(theta)
        lx, ly = c * tx + s * ty, -s * tx + c * ty
        a = math.sqrt(2.0) * float(size_px)
        b = float(size_px) / math.sqrt(2.0)
        # This is an ellipse-aware radial distance approximation.  Its zero set
        # is exact; only the sub-pixel antialiasing ramp is approximate.
        norm = np.sqrt((lx / a) ** 2 + (ly / b) ** 2)
        sd = (norm - 1.0) * np.minimum(a, b)
    else:
        offs = _polygon_offsets(shape, size_px, angle_deg)
        # Orient the shape by transforming its vertex offsets. Circle and square
        # are invariant under this; only the triangle actually moves.
        offs = np.array(
            [d4_vector((float(ox), float(oy)), transform) for ox, oy in offs],
            dtype=np.float64,
        )
        n = len(offs)
        if shape in _EQUAL_AREA_POLYGONS:
            # Exact even/odd membership plus distance to the nearest segment.
            # Unlike the legacy half-plane path, this represents concavities.
            inside = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            distance = np.full(inside.shape, np.inf, dtype=np.float64)
            for i in range(n):
                ax, ay = offs[i]
                bx, by = offs[(i + 1) % n]
                ex, ey = bx - ax, by - ay
                denom = ex * ex + ey * ey
                u = np.clip(((dx - ax) * ex + (dy - ay) * ey) / denom, 0.0, 1.0)
                distance = np.minimum(
                    distance, np.hypot(dx - (ax + u * ex), dy - (ay + u * ey)))
                y_delta = by - ay
                x_cross = np.full(inside.shape, np.inf, dtype=np.float64)
                if y_delta != 0.0:
                    x_cross = (bx - ax) * (dy - ay) / y_delta + ax
                crosses = ((ay > dy) != (by > dy)) & (dx < x_cross)
                inside ^= crosses
            sd = np.where(inside, -distance, distance)
        else:
            # Preserve the original convex-polygon pixel path byte-for-byte.
            sd = np.full((y1 - y0, x1 - x0), -np.inf, dtype=np.float64)
            for i in range(n):
                ax, ay = offs[i]
                bx, by = offs[(i + 1) % n]
                ex, ey = bx - ax, by - ay
                length = math.hypot(ex, ey)
                nx, ny = ey / length, -ex / length
                if nx * ax + ny * ay < 0.0:
                    nx, ny = -nx, -ny
                sd = np.maximum(sd, nx * (dx - ax) + ny * (dy - ay))

    cov = np.clip(0.5 - sd, 0.0, 1.0)
    return CoveragePatch(cov, y0, x0)


def composite(
    canvas: np.ndarray, patch: CoveragePatch, color: tuple[int, int, int]
) -> None:
    """Alpha-composite a flat colour onto ``canvas`` (uint8, HxWx3) in place."""
    if patch.values.size == 0:
        return
    ph, pw = patch.shape_hw
    sl = (slice(patch.y0, patch.y0 + ph), slice(patch.x0, patch.x0 + pw))
    a = patch.values[:, :, None]
    base = canvas[sl].astype(np.float64)
    col = np.asarray(color, dtype=np.float64)[None, None, :]
    canvas[sl] = np.rint(base * (1.0 - a) + col * a).astype(np.uint8)
