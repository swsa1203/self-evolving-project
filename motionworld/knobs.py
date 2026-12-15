"""The knob view of a spec -- what the proposer is allowed to choose.

A full spec is too large and too structural for a model to emit reliably, and most
of it is locked anyway. The proposer therefore works in a small flat dictionary of
seven knobs, and this module expands that into a real, resolved spec. Everything the
proposer cannot set (camera, segment layout, canonicalisation, colour, concrete
asset ids) is derived from the seed, so a knob dictionary plus a seed still
determines the pixels exactly.

Start position is expressed as a **position within the legal interval** -- two
numbers in 0..1, one along the axis of travel and one across it -- not as a pixel.
The interval is derived here from direction, speed, size and shape, so the proposer
never has to know that screen y grows downward or that a mover has to begin on the
far side. Everything else is in the units the README documents.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import Config, load_config
from .spec import (
    AppearanceSpec,
    BackgroundSpec,
    CameraSpec,
    MetaSpec,
    ObjectSpec,
    RenderSpec,
    Segment,
    Spec,
    derive_rng,
    resolve_spec,
)

KNOB_FIELDS: tuple[str, ...] = (
    "direction", "speed_pct", "size_px", "start_along", "start_across",
    "foreground", "background", "is_static",
)
#: The semantic identity of a proposal: the eight canonical knobs, in a fixed
#: order, as ``knobs_from_spec`` recovers them from the spec. Deliberately NOT the
#: renderer seed and nothing the seed derives (colour, texture kind, asset id):
#: two specs that differ only there are the same *design* and must count once
#: when the proposer's diversity is measured or its references are drawn.
SEMANTIC_SIGNATURE_FIELDS: tuple[str, ...] = (
    "is_static", "direction", "speed_pct", "size_px", "start_along",
    "start_across", "foreground", "background",
)
_NUMERIC_KNOBS: tuple[str, ...] = ("speed_pct", "size_px", "start_along", "start_across")

DIRECTIONS: tuple[str, ...] = ("right", "left", "up", "down")
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
DIRECTION_VOCABS: dict[str, tuple[str, ...]] = {
    "legacy": DIRECTIONS,
    "direction9": (
        "right", "up_right", "up", "up_left", "left",
        "down_left", "down", "down_right",
    ),
}
_DIR_VEC = {
    "right": (1.0, 0.0), "up_right": (_INV_SQRT2, -_INV_SQRT2),
    "up": (0.0, -1.0), "up_left": (-_INV_SQRT2, -_INV_SQRT2),
    "left": (-1.0, 0.0), "down_left": (-_INV_SQRT2, _INV_SQRT2),
    "down": (0.0, 1.0), "down_right": (_INV_SQRT2, _INV_SQRT2),
}
# The proposer's action vocabulary is configurable so an experiment can widen the
# shape set without touching the running arms: "legacy" is byte-for-byte the
# vocabulary every existing run (ARM 0/1/2) was trained against, and stays the
# default everywhere; "shapebias" trades the cutout for the two new primitives so
# the shape-shortcut discovery PoC's proposer can actually propose them. The
# renderer itself (geometry.SHAPES) always knows all five.
FOREGROUND_VOCABS: dict[str, tuple[str, ...]] = {
    "legacy": ("circle", "square", "triangle", "cutout"),
    "shapebias": ("circle", "square", "triangle", "diamond", "pentagon"),
    "shape9": (
        "circle", "square", "triangle", "diamond", "pentagon",
        "oval", "cross", "star", "heart",
    ),
}
SHAPES: tuple[str, ...] = ("circle", "square", "triangle")
FOREGROUNDS: tuple[str, ...] = FOREGROUND_VOCABS["legacy"]
BACKGROUNDS: tuple[str, ...] = ("plain", "texture", "real_crop")
#: Imported rather than restated: this module had its own copy, so retiring a kind
#: in textures.py would have left the proposer still selecting it.
from .textures import TEXTURE_KINDS  # noqa: E402  (re-exported for callers)


class KnobError(ValueError):
    """A knob dictionary that cannot be turned into a spec at all."""


# --------------------------------------------------------- where a clip may start


def _shape_for(foreground: str) -> str:
    """The shape a foreground rasterises as -- cutouts are anchored like circles."""
    return "circle" if foreground == "cutout" else foreground


def start_ranges(
    direction: str | None, speed_pct: float, size_px: float, foreground: str,
    is_static: bool, cfg: Config, render: RenderSpec,
    direction_vocab: str = "legacy",
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The screen-pixel interval each axis may start in, as ``(along, across)``.

    Recomputed from the same quantities the validator checks against, so a start
    inside these intervals cannot breach the margin: clearance is
    ``margin_px + bounding_radius(shape, size_px)`` exactly, not the ``30 + 1.6 x
    size_px`` the prompt quoted as a workable approximation, and travel is over the
    whole clip because ``_check_bounds`` walks all n_frames + 1 times, not the eight
    sampled ones.

    ``along`` is the axis of travel and ``across`` the other one; for a static clip
    both are the full clearance-to-clearance span, which is why a stationary object
    is the only kind that can begin in the middle.

    **The interval can be empty.** A fast, large object may have no legal start at
    all -- at 9% with a median size the span is about -2 px. That is a real error in
    the proposer's speed and size choice, so the caller still maps into the inverted
    interval and lets the validator reject it with a reason, rather than repairing a
    combination the proposer needs to learn is impossible.
    """
    from .geometry import bounding_radius

    if direction_vocab == "direction9":
        # A Direction9 base is accepted only when all nine shape variants are
        # legal. A shared worst-case clearance makes their trajectory identical;
        # shape-specific intervals would move the start when only shape changes.
        from .geometry import BOUNDING_RADIUS_K
        clear = float(cfg.margin_px) + max(BOUNDING_RADIUS_K.values()) * float(size_px)
    else:
        clear = float(cfg.margin_px) + bounding_radius(_shape_for(foreground), size_px)
    w, h = float(render.out_w), float(render.out_h)
    if is_static or direction is None:
        return (clear, w - clear), (clear, h - clear)

    travel = render.pct_to_px_per_s(float(speed_pct)) * render.duration_s
    dxu, dyu = _DIR_VEC[direction]
    if direction_vocab == "direction9":
        total_dx, total_dy = travel * dxu, travel * dyu
        return (
            (clear - min(total_dx, 0.0), w - clear - max(total_dx, 0.0)),
            (clear - min(total_dy, 0.0), h - clear - max(total_dy, 0.0)),
        )
    if direction_vocab != "legacy":
        raise ValueError(f"unknown direction vocabulary {direction_vocab!r}")
    extent = w if dxu else h
    # Room has to be AHEAD, so a forward mover starts low and a backward mover high.
    forward = (dxu > 0) or (dyu > 0)
    along = (clear, extent - clear - travel) if forward else (clear + travel, extent - clear)
    cross_extent = h if dxu else w
    return along, (clear, cross_extent - clear)


def _fraction_to_px(frac: float, lo: float, hi: float) -> float:
    """Position within an interval. Degenerate intervals collapse to ``lo``."""
    return lo if abs(hi - lo) < 1e-9 else lo + float(frac) * (hi - lo)


def _px_to_fraction(px: float, lo: float, hi: float) -> float:
    """Inverse of :func:`_fraction_to_px`; 0.0 for a degenerate interval."""
    return 0.0 if abs(hi - lo) < 1e-9 else (float(px) - lo) / (hi - lo)


# ------------------------------------------------------------------ spec -> knobs


def knobs_from_spec(spec: Spec, cfg: Config | None = None,
                    direction_vocab: str = "legacy") -> dict[str, Any]:
    """The knob view of an existing spec, for buffer summaries and proposer refs."""
    cfg = cfg or load_config()
    obj = spec.objects[0]
    vx, vy = obj.segments[0].velocity_xy
    render = spec.render
    pct = render.px_per_s_to_pct(math.hypot(vx, vy))
    if spec.meta.is_static or (vx == 0.0 and vy == 0.0):
        direction = None
    elif direction_vocab == "direction9":
        from .qa import direction_label_9
        direction = direction_label_9(vx, vy, 0.0)
    elif abs(vx) >= abs(vy):
        direction = "right" if vx > 0 else "left"
    else:
        direction = "down" if vy > 0 else "up"

    app = obj.appearance
    foreground = "cutout" if app.type == "cutout" else app.shape
    is_static = bool(spec.meta.is_static)
    ox = render.world_w / 2.0 - render.out_w / 2.0
    oy = render.world_h / 2.0 - render.out_h / 2.0
    sx, sy = obj.start_xy[0] - ox, obj.start_xy[1] - oy

    along_rng, across_rng = start_ranges(
        direction, pct, float(app.size_px), foreground, is_static, cfg, render,
        direction_vocab)
    # Which pixel axis is "along" depends on the direction; static clips have no
    # travel axis, so x is treated as along to keep the mapping single-valued.
    along_px, across_px = (sx, sy) if direction_vocab == "direction9" else (
        (sy, sx) if direction in ("up", "down") else (sx, sy))
    return {
        "direction": direction,
        "speed_pct": round(float(pct), 4),
        "size_px": round(float(app.size_px), 3),
        "start_along": round(_px_to_fraction(along_px, *along_rng), 4),
        "start_across": round(_px_to_fraction(across_px, *across_rng), 4),
        "foreground": foreground,
        "background": spec.background.type,
        "is_static": is_static,
    }


def start_xy_of(spec: Spec) -> list[float]:
    """The screen-pixel start, for logs and diagnosis. Not a knob."""
    render = spec.render
    ox = render.world_w / 2.0 - render.out_w / 2.0
    oy = render.world_h / 2.0 - render.out_h / 2.0
    return [round(spec.objects[0].start_xy[0] - ox, 2),
            round(spec.objects[0].start_xy[1] - oy, 2)]


# ------------------------------------------------------------------ knobs -> spec


def _require(knobs: dict, key: str):
    if key not in knobs:
        raise KnobError(f"missing knob {key!r}")
    return knobs[key]

    
def spec_from_knobs(
    knobs: dict[str, Any],
    *,
    seed: int,
    cfg: Config | None = None,
    render: RenderSpec | None = None,
    registry=None,
    condition: str = "selfplay",
    foregrounds: tuple[str, ...] = FOREGROUNDS,
    direction_vocab: str = "legacy",
) -> Spec:
    """Expand a knob dictionary into a resolved spec.

    Raises :class:`KnobError` for anything structurally unusable (unknown direction,
    non-numeric speed, a cutout requested with no asset registry). Values that are
    merely *bad* -- out of band, off screen, low contrast -- are deliberately left
    alone so the validator judges them and the rejection is reported with a reason;
    silently clamping here would hide exactly the signal the proposer needs.

    ``condition`` also picks which side of ``splits.json`` the cutout and
    real_crop images come from, because validate._check_assets already rules that
    an eval asset is only legal in a "heldout" spec -- drawing the two
    independently could only ever produce specs that rule rejects. The draw used
    to be hard-coded to the train split for both kinds, so the frozen held-out
    sets (built through this same function, and never marked "heldout") were
    rendered on the very images training draws from: 35% of
    eval_specs_indist.json's backgrounds and 55% of its cutouts were already in
    arm2's seed buffer before a single proposal. The eval side -- 219 backgrounds
    and 35 cutouts -- was allocated and then read by nothing.
    """
    cfg = cfg or load_config()
    render = render or RenderSpec()
    rng = derive_rng(seed, "sampler")
    # see the docstring: the asset pool follows the condition, so a held-out spec
    # can never be rendered on an image the training clips also use.
    asset_split = "eval" if condition == "heldout" else "train"

    is_static = bool(knobs.get("is_static", False))
    direction = knobs.get("direction")
    try:
        directions = DIRECTION_VOCABS[direction_vocab]
    except KeyError:
        raise KnobError(
            f"direction_vocab must be one of {tuple(DIRECTION_VOCABS)}, "
            f"got {direction_vocab!r}") from None
    if not is_static:
        if direction not in directions:
            raise KnobError(
                f"direction must be one of {directions} for a moving clip, got {direction!r}")
        try:
            pct = float(_require(knobs, "speed_pct"))
        except (TypeError, ValueError) as e:
            raise KnobError(f"speed_pct must be a number: {e}") from None
        dxu, dyu = _DIR_VEC[direction]
        v = render.pct_to_px_per_s(pct)
        velocity = (dxu * v, dyu * v)
    else:
        pct = 0.0
        velocity = (0.0, 0.0)

    try:
        size_px = float(_require(knobs, "size_px"))
    except (TypeError, ValueError) as e:
        raise KnobError(f"size_px must be a number: {e}") from None
    if not math.isfinite(size_px) or size_px <= 0:
        raise KnobError(f"size_px must be positive and finite, got {size_px!r}")

    foreground = knobs.get("foreground", "circle")
    if foreground not in foregrounds:
        raise KnobError(f"foreground must be one of {foregrounds}, got {foreground!r}")

    # Start is given as a position *within the legal interval*, not as a pixel. The
    # proposer had to derive that interval itself before, which meant knowing that
    # screen y grows downward and that a mover starts on the far side -- neither of
    # which has anything to do with how hard the clip is. It got the x axis right and
    # the y axis backwards, so 199 of 200 "up" proposals breached the margin; told to
    # start "near the edge" instead, it hugged the edge and acceptance halved. Here
    # the code owns the geometry and the proposer owns only where in the range to sit.
    try:
        f_along = float(_require(knobs, "start_along"))
        f_across = float(_require(knobs, "start_across"))
    except (TypeError, ValueError) as e:
        raise KnobError(f"start_along/start_across must be numbers: {e}") from None
    if not (math.isfinite(f_along) and math.isfinite(f_across)):
        raise KnobError("start_along/start_across must be finite")
    # Values outside [0, 1] are NOT clamped: they land outside the legal interval and
    # the validator rejects them with a reason, the same contract every other
    # bad-but-structured knob gets.
    along_rng, across_rng = start_ranges(
        None if is_static else direction, pct, size_px, foreground,
        is_static, cfg, render, direction_vocab)
    along_px = _fraction_to_px(f_along, *along_rng)
    across_px = _fraction_to_px(f_across, *across_rng)
    sx, sy = (along_px, across_px) if direction_vocab == "direction9" else (
        (across_px, along_px) if direction in ("up", "down") and not is_static
        else (along_px, across_px))
    ox = render.world_w / 2.0 - render.out_w / 2.0
    oy = render.world_h / 2.0 - render.out_h / 2.0
    background = knobs.get("background", "plain")
    if background not in BACKGROUNDS:
        raise KnobError(f"background must be one of {BACKGROUNDS}, got {background!r}")

    # Everything below is seed-derived: the proposer does not pick it, but the spec
    # still records it, so the clip stays reproducible from the file alone.
    palette = sorted(cfg.palette)
    colour = list(cfg.color(palette[int(rng.integers(0, len(palette)))])) if palette \
        else [255, 220, 0]

    if foreground == "cutout":
        if registry is None:
            raise KnobError("foreground 'cutout' needs an asset registry")
        ids = registry.list("fg_cutout", asset_split)
        if not ids:
            raise KnobError(f"no {asset_split}-split cutout assets available")
        appearance = AppearanceSpec(
            type="cutout", shape="circle", color=colour, size_px=size_px,
            asset_id=ids[int(rng.integers(0, len(ids)))])
    else:
        appearance = AppearanceSpec(
            type="primitive", shape=foreground, color=colour, size_px=size_px)

    bg_kwargs: dict[str, Any] = {"type": background}
    if background == "texture":
        bg_kwargs["texture_kind"] = TEXTURE_KINDS[int(rng.integers(0, len(TEXTURE_KINDS)))]
    elif background == "real_crop":
        if registry is None:
            raise KnobError("background 'real_crop' needs an asset registry")
        ids = registry.list("bg_real", asset_split)
        if not ids:
            raise KnobError(f"no {asset_split}-split background assets available")
        bg_kwargs["asset_id"] = ids[int(rng.integers(0, len(ids)))]
    else:
        bg_kwargs["gray"] = 120

    return resolve_spec(Spec(
        seed=seed,
        render=render,
        background=BackgroundSpec(**bg_kwargs),
        meta=MetaSpec(condition=condition, is_static=is_static),
        objects=[ObjectSpec(
            appearance=appearance,
            start_xy=[sx + ox, sy + oy],
            segments=[Segment(0.0, render.duration_s, list(velocity))])],
        camera=CameraSpec(segments=[Segment(0.0, render.duration_s, [0.0, 0.0])]),
    ))


# ---------------------------------------------------------------- knob distance


def knob_vector(
    spec: Spec, cfg: Config | None = None,
    foregrounds: tuple[str, ...] = FOREGROUNDS,
    direction_vocab: str = "legacy",
) -> np.ndarray:
    """A normalised vector for measuring how alike two proposals are.

    Continuous knobs are scaled to roughly [0, 1] over their legal band and
    categorical ones are one-hot, so a Euclidean distance over the result treats "a
    bit faster" and "a different shape" on comparable footing. Used to watch for a
    proposer that has collapsed onto one corner of the space.
    """
    cfg = cfg or load_config()
    k = knobs_from_spec(spec, cfg, direction_vocab)

    span_speed = max(cfg.speed_pct_max - cfg.speed_pct_min, 1e-9)
    span_size = max(cfg.size_px_max - cfg.size_px_min, 1e-9)
    parts = [
        (k["speed_pct"] - cfg.speed_pct_min) / span_speed,
        (k["size_px"] - cfg.size_px_min) / span_size,
        # Already 0..1 by construction, so no further scaling.
        k["start_along"],
        k["start_across"],
    ]
    parts += [1.0 if k["direction"] == d else 0.0
              for d in DIRECTION_VOCABS[direction_vocab]]
    parts += [1.0 if k["foreground"] == f else 0.0 for f in foregrounds]
    parts += [1.0 if k["background"] == b else 0.0 for b in BACKGROUNDS]
    parts.append(1.0 if k["is_static"] else 0.0)
    return np.asarray(parts, dtype=np.float64)


def knob_distance(
    a: Spec, b: Spec, cfg: Config | None = None,
    foregrounds: tuple[str, ...] = FOREGROUNDS,
    direction_vocab: str = "legacy",
) -> float:
    cfg = cfg or load_config()
    return float(np.linalg.norm(
        knob_vector(a, cfg, foregrounds, direction_vocab)
        - knob_vector(b, cfg, foregrounds, direction_vocab)))


# ------------------------------------------------------------- strict schema


def check_knob_schema(knobs: Any, direction_vocab: str = "legacy") -> list[str]:
    """Structural check of a proposer's knob object; ``[]`` means it conforms.

    This is the contract the prompt states -- exactly the eight ``KNOB_FIELDS``
    keys with JSON-typed values -- and nothing more. Range questions (speed band,
    size band, start inside the legal interval, contrast) stay with the
    validator, which rejects with a reason the proposer can learn from; turning
    them into parse failures here would collapse gate B into gate A.

    Rules, all of which the lenient path (``spec_from_knobs`` with its
    ``knobs.get(..., default)`` fallbacks) does not enforce:
      * every key in KNOB_FIELDS present, no other key present
      * ``is_static`` is a JSON boolean -- not ``"true"``, not ``1``
      * the four numeric knobs are int or float (bool is not a number) and finite
      * ``is_static: true``  -> ``direction`` must be null
      * ``is_static: false`` -> ``direction`` in the configured vocabulary
      * ``foreground`` / ``background`` are strings (membership is
        ``spec_from_knobs``'s call, whose KnobError is already gate A)
    Returns every violation found, so a log line can name all of them at once.
    """
    if not isinstance(knobs, dict):
        return [f"knobs must be a JSON object, got {type(knobs).__name__}"]
    errors: list[str] = []
    missing = [k for k in KNOB_FIELDS if k not in knobs]
    if missing:
        errors.append(f"missing keys {missing}")
    extra = sorted(k for k in knobs if k not in KNOB_FIELDS)
    if extra:
        errors.append(f"unknown keys {extra}")
    for key in _NUMERIC_KNOBS:
        if key not in knobs:
            continue
        v = knobs[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"{key} must be a number, got {v!r}")
        elif not math.isfinite(float(v)):
            errors.append(f"{key} must be finite, got {v!r}")
    for key in ("foreground", "background"):
        if key in knobs and not isinstance(knobs[key], str):
            errors.append(f"{key} must be a string, got {knobs[key]!r}")
    is_static = knobs.get("is_static")
    if "is_static" in knobs and not isinstance(is_static, bool):
        errors.append(f"is_static must be a JSON boolean, got {is_static!r}")
        is_static = None
    if "direction" in knobs and isinstance(is_static, bool):
        direction = knobs["direction"]
        if is_static and direction is not None:
            errors.append(f"direction must be null when is_static is true, got {direction!r}")
        elif not is_static:
            vocab = DIRECTION_VOCABS.get(direction_vocab)
            if vocab is None:
                errors.append(f"unknown direction_vocab {direction_vocab!r}")
            elif direction not in vocab:
                errors.append(f"direction must be one of {vocab} for a moving clip, got {direction!r}")
    return errors


# --------------------------------------------------------- semantic signature


def signature_from_knobs(knobs: dict[str, Any]) -> tuple:
    """``SEMANTIC_SIGNATURE_FIELDS`` of a *canonical* knob dict, as a hashable
    tuple. Feed it ``knobs_from_spec`` output, never the model's raw JSON: the
    canonical view has already dropped a static clip's direction and speed and
    applied the module's rounding, which is what makes two raw encodings of the
    same design compare equal."""
    return tuple(knobs[k] for k in SEMANTIC_SIGNATURE_FIELDS)


def semantic_signature(spec: Spec, cfg: Config | None = None,
                       direction_vocab: str = "legacy") -> tuple:
    """The design identity of ``spec`` -- see SEMANTIC_SIGNATURE_FIELDS.

    Same eight canonical knobs -> same signature, whatever the renderer seed
    chose for colour, texture or asset. ``spec_sha256`` stays the identity of the
    concrete clip; this is the identity of what the proposer decided.
    """
    return signature_from_knobs(knobs_from_spec(spec, cfg, direction_vocab))
