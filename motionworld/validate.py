"""Pure rule code returning typed rejection reasons.

Every judgement is arithmetic over ``state()`` or over the *background* layer --
never over a rendered object. Recovering anything about the object from pixels
would be the ground-truth inversion the doc forbids.

Codes: ``PARSE_FAIL`` for schema violations, ``CONTENT_REJECT`` with a ``rule`` of
``bound`` / ``speed`` / ``contrast`` / ``asset``. ``detail`` stays machine-readable
so the sampler can histogram rejections by reason, which is what tells you whether
a knob range is mis-set rather than merely unlucky.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import Config, load_config
from .geometry import CANONICAL_TRANSFORMS, SHAPES
from .spec import SAMPLE_FRAME_INDICES, Spec, SpecParseError
from .state import state_at_frame
from .textures import TEXTURE_KINDS

BACKGROUND_TYPES = ("plain", "texture", "real_crop")
APPEARANCE_TYPES = ("primitive", "cutout")
CONDITIONS = ("selfplay", "uniform", "heldout")


@dataclass(frozen=True)
class Rejection:
    code: str
    rule: str
    detail: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.code}/{self.rule} {self.detail}"


# ------------------------------------------------------------------ colour maths


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255, any leading shape) -> CIELAB under D65."""
    a = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    m = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ m.T
    white = np.array([0.95047, 1.00000, 1.08883])
    t = xyz / white
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)


def delta_e76(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    return np.sqrt(((np.asarray(lab_a) - np.asarray(lab_b)) ** 2).sum(axis=-1))


# ------------------------------------------------------------------ schema rules


def validate_schema(spec: Spec, cfg: Config | None = None) -> list[Rejection]:
    """Schema and PoC-lock violations. All PARSE_FAIL."""
    cfg = cfg or load_config()
    out: list[Rejection] = []

    def bad(field_path: str, why: str, **extra):
        out.append(Rejection("PARSE_FAIL", "schema",
                             {"field": field_path, "why": why, **extra}))

    if spec.env_tag != "E1":
        bad("env_tag", "PoC supports E1 only", got=spec.env_tag)
    if spec.level_tag != "L0":
        bad("level_tag", "PoC supports L0 only", got=spec.level_tag)
    if spec.background.type not in BACKGROUND_TYPES:
        bad("background.type", "unknown", got=spec.background.type)
    if spec.background.type == "texture" and spec.background.texture_kind not in TEXTURE_KINDS:
        bad("background.texture_kind", "unknown or missing", got=spec.background.texture_kind)
    if spec.background.type != "texture" and spec.background.texture_kind is not None:
        bad("background.texture_kind", "set for a non-texture background")
    if (spec.background.type == "real_crop") != (spec.background.asset_id is not None):
        bad("background.asset_id", "must be set iff type == 'real_crop'")

    if spec.meta.condition not in CONDITIONS:
        bad("meta.condition", "unknown", got=spec.meta.condition)
    for t in spec.meta.canonicalize:
        if t not in CANONICAL_TRANSFORMS:
            bad("meta.canonicalize", "unknown transform", got=t)

    # --- PoC locks. Fields stay in the schema; only their values are constrained.
    if len(spec.objects) != 1:
        bad("objects", "PoC locks to exactly one object", got=len(spec.objects))
    if spec.occluders:
        bad("occluders", "PoC locks to an empty list", got=len(spec.occluders))
    if spec.maze is not None:
        bad("maze", "PoC locks to null")

    for i, o in enumerate(spec.objects):
        p = f"objects[{i}]"
        if o.appearance.type not in APPEARANCE_TYPES:
            bad(f"{p}.appearance.type", "unknown", got=o.appearance.type)
        if o.appearance.type == "primitive" and o.appearance.shape not in SHAPES:
            bad(f"{p}.appearance.shape", "unknown", got=o.appearance.shape)
        if (o.appearance.type == "cutout") != (o.appearance.asset_id is not None):
            bad(f"{p}.appearance.asset_id", "must be set iff type == 'cutout'")
        if o.angular_velocity != 0.0:
            bad(f"{p}.angular_velocity", "PoC locks to 0", got=o.angular_velocity)
        if o.radius_rate != 0.0:
            bad(f"{p}.radius_rate", "PoC locks to 0", got=o.radius_rate)
        if len(o.segments) != 1:
            bad(f"{p}.segments", "PoC locks to exactly one segment", got=len(o.segments))
        for j, s in enumerate(o.segments):
            if s.t0 != 0.0 or abs(s.t1 - spec.render.duration_s) > 1e-9:
                bad(f"{p}.segments[{j}]", "must span the whole clip",
                    t0=s.t0, t1=s.t1, duration_s=spec.render.duration_s)

    for j, s in enumerate(spec.camera.segments):
        if s.velocity_xy[0] != 0.0 or s.velocity_xy[1] != 0.0:
            bad(f"camera.segments[{j}].velocity_xy", "PoC locks the camera to static",
                got=list(s.velocity_xy))
    if spec.camera.start_center_xy is not None:
        want = [spec.render.world_w / 2.0, spec.render.world_h / 2.0]
        if list(spec.camera.start_center_xy) != want:
            bad("camera.start_center_xy", "PoC locks the camera to the world centre",
                got=list(spec.camera.start_center_xy), want=want)

    # is_static must not become a loophole around the speed rule.
    if spec.meta.is_static:
        for i, o in enumerate(spec.objects):
            for j, s in enumerate(o.segments):
                if s.velocity_xy[0] != 0.0 or s.velocity_xy[1] != 0.0:
                    bad(f"objects[{i}].segments[{j}].velocity_xy",
                        "meta.is_static requires exactly zero velocity",
                        got=list(s.velocity_xy))
    return out


# ----------------------------------------------------------------- content rules


def _check_bounds(spec: Spec, cfg: Config) -> list[Rejection]:
    """(a) Trajectory must respect the margin at every rendered frame.

    Checked at all ``n_frames + 1`` times rather than the 8 sampled ones: constant
    velocity makes the endpoints sufficient today, but the dense check is cheap and
    survives the multi-segment unlock. Uses ``bounding_radius``, not ``size_px`` --
    a triangle extends ~56% further than its ``size_px`` suggests.
    """
    out: list[Rejection] = []
    m = cfg.margin_px
    w, h = spec.render.out_w, spec.render.out_h
    for idx in range(spec.render.n_frames + 1):
        t_idx = min(idx, spec.render.n_frames)
        st = state_at_frame(spec, t_idx)
        for o in st.objects:
            r = o.bounding_radius
            x, y = o.center_screen
            if x - r < m or x + r > w - m or y - r < m or y + r > h - m:
                out.append(Rejection("CONTENT_REJECT", "bound", {
                    "object": o.id, "frame": t_idx,
                    "center_screen": [round(x, 2), round(y, 2)],
                    "bounding_radius": round(r, 2), "margin_px": m,
                }))
                return out  # first violation is enough to reject
    return out


def _check_speed(spec: Spec, cfg: Config) -> list[Rejection]:
    """(b) Per-gap displacement must sit in the speed band.

    Exempt when ``meta.is_static``; the schema check separately pins velocity to
    exactly zero so the exemption cannot be abused.
    """
    if spec.meta.is_static:
        return []
    from .state import sample_gap_displacements_pct

    out: list[Rejection] = []
    eps = 1e-6
    for o in spec.objects:
        pcts = sample_gap_displacements_pct(spec, o.id)
        for k, pct in enumerate(pcts):
            if pct < cfg.speed_pct_min - eps or pct > cfg.speed_pct_max + eps:
                out.append(Rejection("CONTENT_REJECT", "speed", {
                    "object": o.id, "gap": k, "pct": round(pct, 4),
                    "band": [cfg.speed_pct_min, cfg.speed_pct_max],
                }))
                break
    return out


def _check_contrast(spec: Spec, cfg: Config, registry) -> list[Rejection]:
    """(c) The object must stay distinguishable from what surrounds it.

    Two thresholds, because a mean alone is defeated by high-variance backgrounds:
    a black-and-white checkerboard averages to mid-gray, which reads as far from
    yellow, yet the yellow object is invisible over the white squares. The 5th
    percentile of per-pixel dE is what actually catches textures and photographs.

    The object's colour comes from the spec (primitive) or the asset manifest
    (cutout) -- never from rendered object pixels. Only the *background* layer is
    sampled, which is legitimate: a photograph has no closed form.
    """
    from .render import _background_ss

    # Sample the background at 1x, not at the supersampled size. Contrast is a
    # statistic over a region, so the extra resolution changes nothing -- but the
    # sampler calls validate() on every rejection-sampled draw, and rendering
    # 1792^2 per call instead of 896^2 makes that loop 4x more expensive for no gain.
    bg = _background_ss(spec, registry, 1)

    out: list[Rejection] = []
    for obj_spec in spec.objects:
        app = obj_spec.appearance
        if app.type == "primitive":
            obj_rgb = np.array(app.color, dtype=np.float64)
        else:
            if registry is None:
                raise ValueError("cutout contrast check requires an asset registry")
            obj_rgb = np.array(registry.get(app.asset_id).mean_rgb, dtype=np.float64)
        obj_lab = srgb_to_lab(obj_rgb)

        worst_mean = np.inf
        worst_p5 = np.inf
        for idx in SAMPLE_FRAME_INDICES:
            st = state_at_frame(spec, idx).by_id(obj_spec.id)
            cx, cy = st.center_world
            r_in = st.bounding_radius
            r_out = r_in * cfg.contrast_annulus_outer_factor
            # Only the annulus is read, so only the annulus is built. Converting the
            # whole 896x896 frame to CIELAB and laying a distance grid over it costs
            # 167 of the check's 204 ms to produce ~30k useful pixels out of 803k --
            # and the check runs on every proposal that gets past the cheaper rules,
            # which is now all of them. Cropping first is 29x on a plain background
            # and 3.6x on a texture, for identical verdicts: the same pixels are
            # selected in the same row-major order, so even the float sums match.
            h, w = bg.shape[:2]
            x0, x1 = max(int(cx - r_out) - 1, 0), min(int(cx + r_out) + 2, w)
            y0, y1 = max(int(cy - r_out) - 1, 0), min(int(cy + r_out) + 2, h)
            if x1 <= x0 or y1 <= y0:
                continue
            ys, xs = np.mgrid[y0:y1, x0:x1]
            d2 = (xs + 0.5 - cx) ** 2 + (ys + 0.5 - cy) ** 2
            ring = (d2 >= r_in * r_in) & (d2 <= r_out * r_out)
            if not ring.any():
                continue
            patch = bg[y0:y1, x0:x1][ring]
            per_px = delta_e76(srgb_to_lab(patch), obj_lab)
            mean_de = float(delta_e76(srgb_to_lab(patch.mean(axis=0)), obj_lab))
            worst_mean = min(worst_mean, mean_de)
            worst_p5 = min(worst_p5, float(np.percentile(per_px, 5)))

        # The worst sampled frame governs: an object invisible for even one sample
        # breaks the task.
        if worst_mean < cfg.contrast_mean_delta_e_min:
            out.append(Rejection("CONTENT_REJECT", "contrast", {
                "object": obj_spec.id, "metric": "mean_delta_e76",
                "value": round(worst_mean, 2), "min": cfg.contrast_mean_delta_e_min,
            }))
        elif worst_p5 < cfg.contrast_p5_delta_e_min:
            out.append(Rejection("CONTENT_REJECT", "contrast", {
                "object": obj_spec.id, "metric": "p5_delta_e76",
                "value": round(worst_p5, 2), "min": cfg.contrast_p5_delta_e_min,
            }))
    return out


def _check_assets(spec: Spec, registry) -> list[Rejection]:
    """(d) Asset must exist, and eval assets may only appear in held-out specs."""
    out: list[Rejection] = []
    ids = [(spec.background.asset_id, "background")]
    ids += [(o.appearance.asset_id, f"objects[{i}]") for i, o in enumerate(spec.objects)]
    for asset_id, where in ids:
        if asset_id is None:
            continue
        if registry is None:
            out.append(Rejection("CONTENT_REJECT", "asset",
                                 {"where": where, "asset_id": asset_id,
                                  "why": "no registry available"}))
            continue
        try:
            split = registry.split_of(asset_id)
        except KeyError:
            out.append(Rejection("CONTENT_REJECT", "asset",
                                 {"where": where, "asset_id": asset_id,
                                  "why": "unknown asset"}))
            continue
        if split == "eval" and spec.meta.condition != "heldout":
            out.append(Rejection("CONTENT_REJECT", "asset", {
                "where": where, "asset_id": asset_id, "why": "eval asset in train spec",
                "condition": spec.meta.condition,
            }))
    return out


def check_transitions(spec: Spec, cfg: Config | None = None) -> list[Rejection]:
    """(e) Segment transitions must fall inside the grading window.

    The model sees frames 2..37, i.e. t=0.2s..3.7s. Motion in the head [0, 0.2s] and
    tail [3.7s, 4.0s] is invisible, and the speed rule cannot see it either -- that
    rule only measures the seven gaps *between* sampled frames. A spec could
    therefore hide a large move in the head and read as moving one way on screen
    while the arithmetic says the other. This seals that route at the schema level:
    every transition (a segment boundary that is neither the clip start nor its end)
    must sit within ``cfg.transition_window``, one sample gap inside each edge.

    Public rather than private because ``validate`` returns early on schema failure,
    and the PoC schema locks specs to one segment -- so the only way to exercise this
    rule independently of that lock is to call it directly.
    """
    cfg = cfg or load_config()
    lo, hi = cfg.transition_window
    duration = spec.render.duration_s
    eps = 1e-9
    out: list[Rejection] = []

    def scan(label: str, segments) -> None:
        for j, s in enumerate(segments):
            for edge, t in (("t0", s.t0), ("t1", s.t1)):
                if abs(t) <= eps or abs(t - duration) <= eps:
                    continue  # clip start / end, not a transition
                if not (lo - eps <= t <= hi + eps):
                    out.append(Rejection("CONTENT_REJECT", "transition_outside_window", {
                        "where": f"{label}.segments[{j}].{edge}",
                        "t": round(float(t), 6),
                        "window": [lo, hi],
                    }))

    for i, o in enumerate(spec.objects):
        scan(f"objects[{i}]", o.segments)
    scan("camera", spec.camera.segments)
    return out


def validate(
    spec: Spec, *, registry=None, cfg: Config | None = None,
    check_contrast: bool = True,
) -> list[Rejection]:
    """Full validation. Empty list means the spec passes."""
    cfg = cfg or load_config()
    out = validate_schema(spec, cfg)
    if out:
        return out  # content rules assume a well-formed spec
    out += _check_bounds(spec, cfg)
    out += _check_speed(spec, cfg)
    out += check_transitions(spec, cfg)
    out += _check_assets(spec, registry)
    if check_contrast and not out:
        out += _check_contrast(spec, cfg, registry)
    return out


def validate_dict(d: dict, **kw) -> list[Rejection]:
    """Validate raw JSON, mapping parse errors onto PARSE_FAIL."""
    from .spec import resolve_spec, spec_from_dict

    try:
        spec = resolve_spec(spec_from_dict(d))
    except SpecParseError as e:
        return [Rejection("PARSE_FAIL", "schema",
                          {"field": e.field_path, "why": str(e)})]
    return validate(spec, **kw)
