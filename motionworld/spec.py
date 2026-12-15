"""The world spec (spec_version "0.3") -- dataclasses plus JSON round-trip.

The spec is the single authored artifact: everything downstream (pixels, ground
truth, questions, validation) is a pure function of it. Two consequences shape this
module:

* **Serialisation must be canonical.** Field order is explicit rather than derived
  from ``dataclasses.asdict`` reflection, and JSON is emitted with sorted keys, so a
  spec hashes reproducibly and freeze manifests mean something.
* **Nothing derived may stay implicit.** ``resolve_spec`` fills in every value that
  affects pixels but was left unstated (texture parameters, camera centre), and the
  renderer refuses to run on an unresolved spec. Otherwise "same spec -> same
  pixels" would silently depend on generator internals rather than on the file.

PoC locks (single segment, static camera, no rotation/growth, no occluders, no
maze) are enforced by ``validate.py``, **not** by deleting fields. The schema is
additive-only after freeze, so locked fields stay present for later milestones.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import SPEC_VERSION
from .config import Config

SAMPLE_FRAME_INDICES: tuple[int, ...] = (2, 7, 12, 17, 22, 27, 32, 37)
"""The frames a model actually sees. Fixed by the doc; everything numeric keys off it.

40 frames at 10fps = 4.0s. These eight indices are spaced exactly 5 frames = 0.5s
apart, giving 7 inter-sample gaps. The speed convention is defined per gap, so
``v_px_per_s = pct * out_w / 100 / 0.5``; at out_w=448 that is ``pct * 8.96``.
"""


class SpecParseError(ValueError):
    """Schema violation. Maps to the validator's PARSE_FAIL code."""

    def __init__(self, message: str, field_path: str = ""):
        super().__init__(f"{field_path}: {message}" if field_path else message)
        self.field_path = field_path


# ------------------------------------------------------------------ RNG streams

_PURPOSE_IDS = {
    "texture": 1,
    "sampler": 2,
    "qa": 3,
    "asset": 4,
    "direction9_options": 5,
}


def derive_rng(seed: int, purpose: str) -> np.random.Generator:
    """Independent, reproducible substream per purpose.

    Keeps texture generation from accidentally coupling to, say, MCQ option
    shuffling in M2 -- a class of bug that only shows up as a mysterious
    correlation much later.
    """
    try:
        pid = _PURPOSE_IDS[purpose]
    except KeyError:
        raise ValueError(
            f"unknown rng purpose {purpose!r}; known: {sorted(_PURPOSE_IDS)}"
        ) from None
    return np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=(pid,)))


# --------------------------------------------------------------------- schema


@dataclass
class RenderSpec:
    out_w: int = 448
    out_h: int = 448
    world_w: int = 896
    world_h: int = 896
    fps: int = 10
    duration_s: float = 4.0
    frames_sampled: int = 8

    @property
    def n_frames(self) -> int:
        return int(round(self.duration_s * self.fps))

    @property
    def sample_dt_s(self) -> float:
        """Seconds between adjacent sampled frames (5 frames at 10fps = 0.5s)."""
        gap = SAMPLE_FRAME_INDICES[1] - SAMPLE_FRAME_INDICES[0]
        return gap / self.fps

    def pct_to_px_per_s(self, pct: float) -> float:
        """Speed knob (% of viewport width per sample gap) -> px/s."""
        return (float(pct) / 100.0) * self.out_w / self.sample_dt_s

    def px_per_s_to_pct(self, v: float) -> float:
        return float(v) * self.sample_dt_s / self.out_w * 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_w": self.out_w, "out_h": self.out_h,
            "world_w": self.world_w, "world_h": self.world_h,
            "fps": self.fps, "duration_s": self.duration_s,
            "frames_sampled": self.frames_sampled,
        }


@dataclass
class BackgroundSpec:
    type: str = "plain"                      # plain | texture | real_crop
    asset_id: str | None = None
    gray: int = 120                          # ignored unless type == "plain"
    texture_kind: str | None = None
    texture_params: dict[str, Any] | None = None  # ADDITIVE (see module docstring)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type, "asset_id": self.asset_id, "gray": self.gray,
            "texture_kind": self.texture_kind, "texture_params": self.texture_params,
        }


@dataclass
class AppearanceSpec:
    type: str = "primitive"                  # primitive | cutout
    shape: str = "circle"                    # circle | square | triangle
    color: list[int] = field(default_factory=lambda: [255, 220, 0])
    asset_id: str | None = None
    size_px: float = 22.0                    # radius of the equal-area circle

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type, "shape": self.shape, "color": list(self.color),
            "asset_id": self.asset_id, "size_px": self.size_px,
        }


@dataclass
class Segment:
    t0: float
    t1: float
    velocity_xy: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {"t0": self.t0, "t1": self.t1, "velocity_xy": list(self.velocity_xy)}


@dataclass
class ObjectSpec:
    id: str = "obj1"
    appearance: AppearanceSpec = field(default_factory=AppearanceSpec)
    start_xy: list[float] = field(default_factory=lambda: [448.0, 448.0])
    segments: list[Segment] = field(default_factory=list)
    angular_velocity: float = 0.0            # locked to 0 in the PoC
    radius_rate: float = 0.0                 # locked to 0 in the PoC

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "appearance": self.appearance.to_dict(),
            "start_xy": list(self.start_xy),
            "segments": [s.to_dict() for s in self.segments],
            "angular_velocity": self.angular_velocity,
            "radius_rate": self.radius_rate,
        }


@dataclass
class CameraSpec:
    segments: list[Segment] = field(default_factory=list)
    start_center_xy: list[float] | None = None   # ADDITIVE; None -> world centre

    def to_dict(self) -> dict[str, Any]:
        return {
            "segments": [s.to_dict() for s in self.segments],
            "start_center_xy": (
                list(self.start_center_xy) if self.start_center_xy is not None else None
            ),
        }


@dataclass
class MetaSpec:
    condition: str = "uniform"               # selfplay | uniform | heldout
    canonicalize: list[str] = field(default_factory=list)  # applied transforms, in order
    is_static: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "canonicalize": list(self.canonicalize),
            "is_static": self.is_static,
        }


@dataclass
class Spec:
    seed: int
    env_tag: str = "E1"
    level_tag: str = "L0"
    primitive_tag: str | None = "translation"
    render: RenderSpec = field(default_factory=RenderSpec)
    background: BackgroundSpec = field(default_factory=BackgroundSpec)
    objects: list[ObjectSpec] = field(default_factory=list)
    camera: CameraSpec = field(default_factory=CameraSpec)
    occluders: list[dict[str, Any]] = field(default_factory=list)
    maze: dict[str, Any] | None = None
    meta: MetaSpec = field(default_factory=MetaSpec)
    spec_version: str = SPEC_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_version": self.spec_version,
            "seed": self.seed,
            "env_tag": self.env_tag,
            "level_tag": self.level_tag,
            "primitive_tag": self.primitive_tag,
            "render": self.render.to_dict(),
            "background": self.background.to_dict(),
            "objects": [o.to_dict() for o in self.objects],
            "camera": self.camera.to_dict(),
            "occluders": list(self.occluders),
            "maze": self.maze,
            "meta": self.meta.to_dict(),
        }

    @property
    def is_resolved(self) -> bool:
        if self.camera.start_center_xy is None:
            return False
        if self.background.type == "texture" and self.background.texture_params is None:
            return False
        return True


# ------------------------------------------------------------ (de)serialisation


def _need(d: dict, key: str, path: str):
    if key not in d:
        raise SpecParseError(f"missing required field {key!r}", path)
    return d[key]


def _as_xy(v: Any, path: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise SpecParseError(f"expected [x, y], got {v!r}", path)
    try:
        return [float(v[0]), float(v[1])]
    except (TypeError, ValueError):
        raise SpecParseError(f"non-numeric coordinates {v!r}", path) from None


def _segment_from_dict(d: dict, path: str) -> Segment:
    if not isinstance(d, dict):
        raise SpecParseError(f"expected object, got {type(d).__name__}", path)
    return Segment(
        t0=float(_need(d, "t0", path)),
        t1=float(_need(d, "t1", path)),
        velocity_xy=_as_xy(_need(d, "velocity_xy", path), f"{path}.velocity_xy"),
    )


def spec_from_dict(d: dict[str, Any]) -> Spec:
    if not isinstance(d, dict):
        raise SpecParseError(f"expected object, got {type(d).__name__}", "$")

    version = d.get("spec_version")
    if version != SPEC_VERSION:
        raise SpecParseError(
            f"unsupported spec_version {version!r}, expected {SPEC_VERSION!r}",
            "$.spec_version",
        )

    r = d.get("render", {})
    render = RenderSpec(
        out_w=int(r.get("out_w", 448)), out_h=int(r.get("out_h", 448)),
        world_w=int(r.get("world_w", 896)), world_h=int(r.get("world_h", 896)),
        fps=int(r.get("fps", 10)), duration_s=float(r.get("duration_s", 4.0)),
        frames_sampled=int(r.get("frames_sampled", 8)),
    )

    b = d.get("background", {})
    background = BackgroundSpec(
        type=str(b.get("type", "plain")),
        asset_id=b.get("asset_id"),
        gray=int(b.get("gray", 120)),
        texture_kind=b.get("texture_kind"),
        texture_params=b.get("texture_params"),
    )

    objects: list[ObjectSpec] = []
    for i, o in enumerate(d.get("objects", [])):
        p = f"$.objects[{i}]"
        if not isinstance(o, dict):
            raise SpecParseError(f"expected object, got {type(o).__name__}", p)
        a = o.get("appearance", {})
        appearance = AppearanceSpec(
            type=str(a.get("type", "primitive")),
            shape=str(a.get("shape", "circle")),
            color=[int(c) for c in a.get("color", [255, 220, 0])],
            asset_id=a.get("asset_id"),
            size_px=float(a.get("size_px", 22.0)),
        )
        objects.append(
            ObjectSpec(
                id=str(o.get("id", f"obj{i + 1}")),
                appearance=appearance,
                start_xy=_as_xy(_need(o, "start_xy", p), f"{p}.start_xy"),
                segments=[
                    _segment_from_dict(s, f"{p}.segments[{j}]")
                    for j, s in enumerate(o.get("segments", []))
                ],
                angular_velocity=float(o.get("angular_velocity", 0.0)),
                radius_rate=float(o.get("radius_rate", 0.0)),
            )
        )

    c = d.get("camera", {})
    cam_center = c.get("start_center_xy")
    camera = CameraSpec(
        segments=[
            _segment_from_dict(s, f"$.camera.segments[{j}]")
            for j, s in enumerate(c.get("segments", []))
        ],
        start_center_xy=(
            _as_xy(cam_center, "$.camera.start_center_xy")
            if cam_center is not None else None
        ),
    )

    m = d.get("meta", {})
    raw_canon = m.get("canonicalize", [])
    if isinstance(raw_canon, str):
        # Tolerate the doc's scalar form on input; we always emit a list.
        raw_canon = [] if raw_canon == "identity" else [raw_canon]
    meta = MetaSpec(
        condition=str(m.get("condition", "uniform")),
        canonicalize=[str(t) for t in raw_canon],
        is_static=bool(m.get("is_static", False)),
    )

    return Spec(
        seed=int(_need(d, "seed", "$")),
        env_tag=str(d.get("env_tag", "E1")),
        level_tag=str(d.get("level_tag", "L0")),
        primitive_tag=d.get("primitive_tag"),
        render=render,
        background=background,
        objects=objects,
        camera=camera,
        occluders=list(d.get("occluders", [])),
        maze=d.get("maze"),
        meta=meta,
    )


def spec_to_json(spec: Spec, *, indent: int | None = 2) -> str:
    return json.dumps(
        spec.to_dict(), sort_keys=True, indent=indent, ensure_ascii=False
    )


def spec_from_json(s: str) -> Spec:
    try:
        return spec_from_dict(json.loads(s))
    except json.JSONDecodeError as e:
        raise SpecParseError(f"invalid JSON: {e}", "$") from None


def save_spec(spec: Spec, path: Path | str) -> None:
    path = Path(path)
    # Create parents, matching render.write_mp4 / write_sample_pngs.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec_to_json(spec) + "\n", encoding="utf-8")


def load_spec(path: Path | str) -> Spec:
    return spec_from_json(Path(path).read_text(encoding="utf-8"))


def spec_sha256(spec: Spec) -> str:
    """Hash of the canonical serialisation. The freeze token for a single clip."""
    canonical = json.dumps(
        spec.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------- resolution


def resolve_spec(spec: Spec) -> Spec:
    """Fill every derived-but-pixel-affecting field, deterministically from the seed.

    After this, the on-disk spec fully determines the output. ``render`` asserts
    resolution and never invents a parameter of its own.
    """
    from . import textures  # local import: textures imports nothing from spec

    out = replace(spec)

    if out.camera.start_center_xy is None:
        out.camera = replace(
            out.camera,
            start_center_xy=[out.render.world_w / 2.0, out.render.world_h / 2.0],
        )

    if out.background.type == "texture" and out.background.texture_params is None:
        kind = out.background.texture_kind
        if kind is None:
            raise SpecParseError(
                "background.type == 'texture' requires texture_kind",
                "$.background.texture_kind",
            )
        params = textures.derive_texture_params(kind, derive_rng(out.seed, "texture"))
        out.background = replace(out.background, texture_params=params)

    return out


# ------------------------------------------------------- authoring helpers


def total_travel_px(spec: Spec, obj_index: int = 0) -> float:
    """Path length over the whole clip. Drives the boundary feasibility check."""
    obj = spec.objects[obj_index]
    return sum(
        float(np.hypot(*s.velocity_xy)) * (s.t1 - s.t0) for s in obj.segments
    )


def sample_start_xy(
    cfg: Config,
    rng: np.random.Generator,
    shape: str,
    size_px: float,
    velocity_xy: tuple[float, float],
    render: RenderSpec,
) -> list[float]:
    """Pick a start position that keeps the whole trajectory inside the margin.

    Sampling ``start_xy`` independently of speed and size -- the naive reading of
    "six knobs, each uniform" -- rejects ~72.5% of draws, because at the fast/large
    corner the usable centre span (``388 - 2*bounding_radius``) barely exceeds the
    322.6px travelled at 9%. Conditioning the along-axis coordinate on the actual
    displacement drops rejection to ~1.3% while leaving the marginals of direction,
    speed and size exactly uniform; only ``start_xy`` becomes conditionally uniform,
    which is strictly better for coverage.

    Returns world coordinates. Raises ValueError when the combination cannot fit at
    any start position (a genuinely infeasible cell, not a resampling case).
    """
    from .geometry import bounding_radius

    br = bounding_radius(shape, size_px)
    duration = render.duration_s
    dx = float(velocity_xy[0]) * duration
    dy = float(velocity_xy[1]) * duration

    # Viewport in world coords, with the camera at the world centre.
    cam_cx, cam_cy = render.world_w / 2.0, render.world_h / 2.0
    vp_x0, vp_y0 = cam_cx - render.out_w / 2.0, cam_cy - render.out_h / 2.0

    out: list[float] = []
    for disp, vp_lo, extent in (
        (dx, vp_x0, render.out_w),
        (dy, vp_y0, render.out_h),
    ):
        lo = vp_lo + cfg.margin_px + br
        hi = vp_lo + extent - cfg.margin_px - br
        # Shrink the admissible interval by the displacement, on the side the
        # object travels towards.
        lo_eff = lo - min(disp, 0.0)
        hi_eff = hi - max(disp, 0.0)
        if hi_eff < lo_eff:
            raise ValueError(
                f"infeasible: shape={shape} size_px={size_px:.1f} "
                f"(bounding_radius={br:.1f}) displacement={disp:.1f} leaves no "
                f"admissible start (span {hi - lo:.1f}px < |displacement|)"
            )
        out.append(float(rng.uniform(lo_eff, hi_eff)))
    return out
