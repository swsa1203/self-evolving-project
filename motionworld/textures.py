"""Deterministic procedural backgrounds, numpy only.

Two properties are load-bearing:

**Resolution invariance.** Every spatial parameter is expressed in *world* pixels
and scaled internally by ``w / world_w``. Generating at the 2x supersampled size
therefore yields the same texture at higher resolution rather than a different
texture, which is what makes supersampling a pure quality knob.

**Reproducibility owned by us, not by NumPy.** The Perlin permutation table is built
with an explicit Fisher-Yates loop driven by ``rng.integers`` rather than
``rng.permutation``. NumPy documents the ``PCG64`` bit stream and ``integers`` as
stable across releases; the internal algorithm of ``permutation`` is an
implementation detail it does not promise. Eight lines buys version independence.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: The kinds a spec may select. Perlin is implemented below but not offered: it
#: costs 4.7s to raster at the supersampled size against 0.2s for every other kind,
#: 5.5s of a 6.7s clip render, and with five kinds drawn uniformly that put roughly
#: two Perlin clips in every batch of sixteen -- about 15 seconds a step for one
#: background texture among five. The other four are visually distinct enough that
#: losing it costs the dataset little. The implementation stays so the decision can
#: be revisited from a measurement rather than from a rewrite.
TEXTURE_KINDS = ("checkerboard", "stripes", "dot_grid", "gradient")
_RETIRED_KINDS = ("perlin",)

WORLD_REF_PX = 896  # the world width all `*_px` params are expressed against


def _rand_color(rng: np.random.Generator) -> list[int]:
    return [int(v) for v in rng.integers(0, 256, size=3)]


def derive_texture_params(kind: str, rng: np.random.Generator) -> dict[str, Any]:
    """Sample the parameters for a texture kind; recorded into the spec verbatim."""
    if kind == "checkerboard":
        return {
            "cell_px": int(rng.integers(32, 129)),
            "phase_xy": [float(rng.uniform(0, 128)), float(rng.uniform(0, 128))],
            "color_a": _rand_color(rng),
            "color_b": _rand_color(rng),
        }
    if kind == "stripes":
        return {
            "period_px": int(rng.integers(24, 97)),
            "angle_deg": float(rng.uniform(0, 180)),
            "duty": float(rng.uniform(0.35, 0.65)),
            "color_a": _rand_color(rng),
            "color_b": _rand_color(rng),
        }
    if kind == "dot_grid":
        pitch = int(rng.integers(48, 129))
        return {
            "pitch_px": pitch,
            "dot_r_px": float(rng.uniform(0.12, 0.30) * pitch),
            "phase_xy": [float(rng.uniform(0, pitch)), float(rng.uniform(0, pitch))],
            "bg": _rand_color(rng),
            "fg": _rand_color(rng),
        }
    if kind == "gradient":
        return {
            "angle_deg": float(rng.uniform(0, 360)),
            "gamma": float(rng.uniform(0.7, 1.4)),
            "color_a": _rand_color(rng),
            "color_b": _rand_color(rng),
        }
    if kind == "perlin":
        return {
            "base_period_px": int(rng.integers(96, 257)),
            "octaves": int(rng.integers(3, 6)),
            "persistence": float(rng.uniform(0.4, 0.6)),
            "lacunarity": 2.0,
            "perm_seed": int(rng.integers(0, 2**31 - 1)),
            "color_a": _rand_color(rng),
            "color_b": _rand_color(rng),
        }
    raise ValueError(f"unknown texture kind {kind!r}; known: {TEXTURE_KINDS}")


def _grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre coordinates, in units of the *output* canvas."""
    xs = np.arange(w, dtype=np.float64) + 0.5
    ys = np.arange(h, dtype=np.float64) + 0.5
    return xs[None, :], ys[:, None]


def _mix(mask: np.ndarray, a, b) -> np.ndarray:
    """Blend two colours by a [0,1] mask -> uint8 HxWx3."""
    ca = np.asarray(a, dtype=np.float64)[None, None, :]
    cb = np.asarray(b, dtype=np.float64)[None, None, :]
    m = mask[:, :, None]
    return np.rint(np.clip(ca * (1.0 - m) + cb * m, 0, 255)).astype(np.uint8)


# ------------------------------------------------------------------ Perlin noise


def _perm_table(perm_seed: int) -> np.ndarray:
    """256-entry permutation, doubled. Explicit Fisher-Yates (see module docstring)."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy=int(perm_seed)))
    p = np.arange(256, dtype=np.int64)
    for i in range(255, 0, -1):
        j = int(rng.integers(0, i + 1))
        p[i], p[j] = p[j], p[i]
    return np.concatenate([p, p])


# Eight unit gradients at 45-degree steps. A fixed set avoids the floating-point
# noise of randomly drawn gradients and keeps octaves comparable.
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_GRADS = np.array(
    [
        (1.0, 0.0), (_INV_SQRT2, _INV_SQRT2), (0.0, 1.0), (-_INV_SQRT2, _INV_SQRT2),
        (-1.0, 0.0), (-_INV_SQRT2, -_INV_SQRT2), (0.0, -1.0), (_INV_SQRT2, -_INV_SQRT2),
    ],
    dtype=np.float64,
)


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _perlin_octave(x: np.ndarray, y: np.ndarray, perm: np.ndarray) -> np.ndarray:
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    xf = x - xi
    yf = y - yi
    xi &= 255
    yi &= 255

    def grad(ix, iy, dx, dy):
        g = _GRADS[perm[perm[ix] + iy] & 7]
        return g[..., 0] * dx + g[..., 1] * dy

    n00 = grad(xi, yi, xf, yf)
    n10 = grad(xi + 1, yi, xf - 1.0, yf)
    n01 = grad(xi, yi + 1, xf, yf - 1.0)
    n11 = grad(xi + 1, yi + 1, xf - 1.0, yf - 1.0)

    u, v = _fade(xf), _fade(yf)
    return (n00 * (1 - u) + n10 * u) * (1 - v) + (n01 * (1 - u) + n11 * u) * v


def _perlin_fbm(w: int, h: int, params: dict, scale: float) -> np.ndarray:
    period = params["base_period_px"] * scale
    octaves = int(params["octaves"])
    persistence = float(params["persistence"])
    lacunarity = float(params["lacunarity"])
    perm = _perm_table(params["perm_seed"])

    xs, ys = _grid(w, h)
    total = np.zeros((h, w), dtype=np.float64)
    amp, freq, max_amp = 1.0, 1.0, 0.0
    for _ in range(octaves):
        total += amp * _perlin_octave(
            np.broadcast_to(xs, (h, w)) * freq / period,
            np.broadcast_to(ys, (h, w)) * freq / period,
            perm,
        )
        max_amp += amp
        amp *= persistence
        freq *= lacunarity
    # Normalise by the *analytic* amplitude sum, not observed min/max -- the latter
    # would make output depend on the sampled resolution and break the resolution
    # invariance the module guarantees.
    return np.clip(total / max_amp * 0.5 + 0.5, 0.0, 1.0)


# ------------------------------------------------------------------- dispatchers


def render_texture(kind: str, params: dict, w: int, h: int) -> np.ndarray:
    """Render a texture at ``w x h``. Scales world-pixel params to this canvas."""
    scale = w / WORLD_REF_PX
    xs, ys = _grid(w, h)

    if kind == "checkerboard":
        cell = params["cell_px"] * scale
        px, py = (v * scale for v in params["phase_xy"])
        m = (np.floor((xs + px) / cell).astype(np.int64)
             + np.floor((ys + py) / cell).astype(np.int64)) & 1
        return _mix(np.broadcast_to(m, (h, w)).astype(np.float64),
                    params["color_a"], params["color_b"])

    if kind == "stripes":
        period = params["period_px"] * scale
        th = math.radians(params["angle_deg"])
        proj = xs * math.cos(th) + ys * math.sin(th)
        phase = np.mod(proj / period, 1.0)
        m = (phase < float(params["duty"])).astype(np.float64)
        return _mix(np.broadcast_to(m, (h, w)), params["color_a"], params["color_b"])

    if kind == "dot_grid":
        pitch = params["pitch_px"] * scale
        r = params["dot_r_px"] * scale
        px, py = (v * scale for v in params["phase_xy"])
        dx = np.mod(xs + px, pitch) - pitch / 2.0
        dy = np.mod(ys + py, pitch) - pitch / 2.0
        # Anti-aliased disc edge, consistent with geometry.coverage.
        m = np.clip(0.5 - (np.hypot(dx, dy) - r), 0.0, 1.0)
        return _mix(np.broadcast_to(m, (h, w)), params["bg"], params["fg"])

    if kind == "gradient":
        th = math.radians(params["angle_deg"])
        proj = xs * math.cos(th) + ys * math.sin(th)
        lo, hi = proj.min(), proj.max()
        m = (proj - lo) / (hi - lo) if hi > lo else np.zeros_like(proj)
        m = np.power(np.broadcast_to(m, (h, w)), float(params["gamma"]))
        return _mix(m, params["color_a"], params["color_b"])

    if kind == "perlin":
        m = _perlin_fbm(w, h, params, scale)
        return _mix(m, params["color_a"], params["color_b"])

    raise ValueError(f"unknown texture kind {kind!r}; known: {TEXTURE_KINDS}")
