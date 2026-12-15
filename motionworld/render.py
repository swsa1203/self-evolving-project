"""Frame rendering and clip output.

Pipeline per frame, per the doc: ``state()`` -> background -> object -> viewport
crop, with 2x supersampling of the world canvas.

Determinism rules observed throughout (each has bitten someone before):

* No ``float32``. Geometry is float64; ``uint8`` appears only at the boundary.
* Downsampling is **integer** box averaging, never ``PIL.Image.resize`` or
  ``np.mean``. Pillow's BOX/LANCZOS kernels have changed numerically between
  releases and accumulate in float; ``np.mean``'s reduction order is unspecified.
* No Python ``round()`` (banker's rounding); ``np.rint`` or explicit integer maths.
* The only Pillow call on the pixel path is cutout resizing, which is cached and
  runs against a pinned Pillow version.

Output artifacts: the eight sampled frames as lossless PNG (the primary training
and evaluation input), plus an mp4 for inspection.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config, load_config
from .geometry import composite, coverage, d4_array, d4_compose_all, d4_vector
from .spec import SAMPLE_FRAME_INDICES, Spec
from .state import state_at_frame
from .textures import render_texture


class UnresolvedSpecError(RuntimeError):
    """Raised when rendering a spec whose derived fields were never filled in."""


@dataclass(frozen=True)
class RenderResult:
    clip_id: str
    frame_paths: tuple[Path, ...]
    video_path: Path | None
    n_frames: int


# ----------------------------------------------------------------- background


def _background_ss(spec: Spec, registry, ss: int) -> np.ndarray:
    """World-sized background at supersampled resolution, D4-transformed.

    Built once per clip. That is only correct while the camera is static, which the
    PoC locks -- the assertion below makes unlocking the camera in a later milestone
    fail loudly rather than silently reuse a stale background.
    """
    for seg in spec.camera.segments:
        if seg.velocity_xy[0] != 0.0 or seg.velocity_xy[1] != 0.0:
            raise NotImplementedError(
                "background caching assumes a static camera; a moving camera needs "
                "per-frame background sampling (unlock in M3)"
            )

    w = spec.render.world_w * ss
    h = spec.render.world_h * ss
    bg = spec.background

    if bg.type == "plain":
        arr = np.full((h, w, 3), bg.gray, dtype=np.uint8)
    elif bg.type == "texture":
        if bg.texture_params is None:
            raise UnresolvedSpecError("background.texture_params is None")
        arr = render_texture(bg.texture_kind, bg.texture_params, w, h)
    elif bg.type == "real_crop":
        if registry is None:
            raise ValueError("background.type == 'real_crop' requires an asset registry")
        arr = registry.load_bg_rgb(bg.asset_id, w)
    else:
        raise ValueError(f"unknown background.type {bg.type!r}")

    transform = d4_compose_all(spec.meta.canonicalize)
    return d4_array(arr, transform)


# --------------------------------------------------------------------- frames


def render_frame(
    spec: Spec, frame_idx: int, *, registry=None, cfg: Config | None = None,
    _bg_ss: np.ndarray | None = None,
) -> np.ndarray:
    cfg = cfg or load_config()
    if not spec.is_resolved:
        raise UnresolvedSpecError(
            "render requires a resolved spec; call spec.resolve_spec() first. "
            "Unresolved specs would make pixels depend on generator internals "
            "rather than on the file."
        )
    ss = cfg.supersample
    bg_ss = _bg_ss if _bg_ss is not None else _background_ss(spec, registry, ss)
    canvas = bg_ss.copy()

    transform = d4_compose_all(spec.meta.canonicalize)
    st = state_at_frame(spec, frame_idx)
    h_ss, w_ss = canvas.shape[:2]

    for obj_state, obj_spec in zip(st.objects, spec.objects):
        cx = obj_state.center_world[0] * ss
        cy = obj_state.center_world[1] * ss
        app = obj_spec.appearance
        if app.type == "primitive":
            patch = coverage(
                app.shape, (cx, cy), obj_state.size_px * ss,
                obj_state.angle_deg, transform, (h_ss, w_ss),
            )
            composite(canvas, patch, tuple(app.color))
        elif app.type == "cutout":
            if registry is None:
                raise ValueError("appearance.type == 'cutout' requires an asset registry")
            target = int(round(obj_state.bounding_radius * ss * 2))
            sticker = registry.load_cutout_rgba(app.asset_id, target)
            # Anchor on the alpha centroid, matching how primitives are anchored,
            # so state() reports where the object visibly is. The offset is
            # measured pre-transform, so rotate it with the sticker.
            ox, oy = registry.cutout_anchor_offset(app.asset_id, target)
            ox, oy = d4_vector((ox, oy), transform)
            _alpha_composite(canvas, d4_array(sticker, transform), cx - ox, cy - oy)
        else:
            raise ValueError(f"unknown appearance.type {app.type!r}")

    # Viewport crop in supersampled space. With a static, world-centred camera this
    # lands on an exact integer boundary; assert rather than silently rounding.
    cam = st.camera_center_world
    x0f = (cam[0] - spec.render.out_w / 2.0) * ss
    y0f = (cam[1] - spec.render.out_h / 2.0) * ss
    if abs(x0f - round(x0f)) > 1e-9 or abs(y0f - round(y0f)) > 1e-9:
        raise ValueError(f"viewport origin not integral at ss={ss}: ({x0f}, {y0f})")
    x0, y0 = int(round(x0f)), int(round(y0f))
    crop = canvas[y0:y0 + spec.render.out_h * ss, x0:x0 + spec.render.out_w * ss]

    # Exact integer box average; round-half-up, bit-identical everywhere.
    oh, ow = spec.render.out_h, spec.render.out_w
    s = crop.astype(np.uint16).reshape(oh, ss, ow, ss, 3).sum(axis=(1, 3))
    return ((s + ss * ss // 2) // (ss * ss)).astype(np.uint8)


def _alpha_composite(canvas: np.ndarray, rgba: np.ndarray, cx: float, cy: float) -> None:
    sh, sw = rgba.shape[:2]
    x0 = int(np.floor(cx - sw / 2.0 + 0.5))
    y0 = int(np.floor(cy - sh / 2.0 + 0.5))
    x1, y1 = x0 + sw, y0 + sh
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(canvas.shape[1], x1), min(canvas.shape[0], y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub = rgba[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    a = sub[:, :, 3:4].astype(np.float64) / 255.0
    base = canvas[cy0:cy1, cx0:cx1].astype(np.float64)
    canvas[cy0:cy1, cx0:cx1] = np.rint(
        base * (1.0 - a) + sub[:, :, :3].astype(np.float64) * a
    ).astype(np.uint8)


def render_frames(spec: Spec, *, registry=None, cfg: Config | None = None,
                  indices: tuple[int, ...] | None = None) -> np.ndarray:
    """Frames as ``(T, H, W, 3)`` uint8. Pure -- no I/O.

    ``indices`` restricts the render to those frame numbers (row order follows
    the argument). Each frame is an independent pure function of the spec, and
    the background supersample is built once either way, so a subset render is
    pixel-identical to slicing the full one -- that identity is what licenses
    skipping the frames nothing consumes (the training loop reads only the
    eight sampled frames of a 40-frame clip).
    """
    cfg = cfg or load_config()
    bg_ss = _background_ss(spec, registry, cfg.supersample)
    return np.stack([
        render_frame(spec, i, registry=registry, cfg=cfg, _bg_ss=bg_ss)
        for i in (range(spec.render.n_frames) if indices is None else indices)
    ])


# --------------------------------------------------------------------- output


def write_sample_pngs(frames: np.ndarray, out_dir: Path | str, *,
                      already_sampled: bool = False) -> tuple[Path, ...]:
    """Write the eight sampled frames losslessly.

    Filenames carry the **real frame index** (f02, f07, ... f37) rather than 0-7, so
    an off-by-one in the sampling grid is visible on disk instead of silent.

    ``already_sampled=True`` says ``frames`` holds exactly the eight sampled
    frames in SAMPLE_FRAME_INDICES order (the subset fast path) instead of the
    full clip. Explicit rather than inferred from ``len(frames)`` so a short
    clip can never be silently mistaken for a pre-sampled one.
    """
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if already_sampled:
        if len(frames) != len(SAMPLE_FRAME_INDICES):
            raise ValueError(f"already_sampled expects {len(SAMPLE_FRAME_INDICES)} "
                             f"frames, got {len(frames)}")
        rows = dict(zip(SAMPLE_FRAME_INDICES, frames))
    else:
        rows = {idx: frames[idx] for idx in SAMPLE_FRAME_INDICES}
    paths = []
    for idx, frame in rows.items():
        p = out_dir / f"f{idx:02d}.png"
        # optimize=False: its heuristics have changed across Pillow releases, and
        # no pnginfo, so the bytes are a pure function of the pixels.
        Image.fromarray(frame).save(p, format="PNG", optimize=False, compress_level=6)
        paths.append(p)
    return tuple(paths)


def write_mp4(frames: np.ndarray, path: Path | str, fps: int, profile: str = "lossless_rgb") -> Path:
    """Write an inspection mp4.

    Byte-level reproducibility of mp4 is **not** claimed: it depends on the linked
    x264 build and on container metadata. The bitexact flags below remove what can
    be removed, and the determinism test compares *decoded frames*, which is what
    the doc's wording actually requires.

    ``lossless_rgb`` avoids YUV 4:2:0 chroma subsampling, which would otherwise
    smear the edges of saturated object colours -- a real fidelity problem for a
    benchmark that asks about colour and shape.
    """
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bitexact = ["-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1"]
    if profile == "lossless_rgb":
        codec, pixfmt = "libx264rgb", "rgb24"
        params = ["-crf", "0", "-preset", "veryfast", *bitexact]
    elif profile == "compat":
        codec, pixfmt = "libx264", "yuv420p"
        params = ["-crf", "18", "-preset", "medium", *bitexact, "-movflags", "+faststart"]
    else:
        raise ValueError(f"unknown mp4 profile {profile!r}")

    writer = imageio.get_writer(
        path, format="FFMPEG", mode="I", fps=fps, codec=codec,
        pixelformat=pixfmt, macro_block_size=1, ffmpeg_log_level="error",
        output_params=params,
    )
    try:
        for f in frames:
            writer.append_data(f)
    finally:
        writer.close()
    return path


def render_clip(
    spec: Spec, out_root: Path | str, clip_id: str, *,
    registry=None, cfg: Config | None = None, write_video: bool = True,
) -> RenderResult:
    """Render a spec to ``frames/{clip_id}/f*.png`` and ``clips/{clip_id}.mp4``."""
    cfg = cfg or load_config()
    out_root = Path(out_root)
    if write_video:
        frames = render_frames(spec, registry=registry, cfg=cfg)
        frame_paths = write_sample_pngs(frames, out_root / "frames" / clip_id)
        video_path = write_mp4(
            frames, out_root / "clips" / f"{clip_id}.mp4",
            spec.render.fps, cfg.mp4_profile,
        )
    else:
        # Nothing but the eight sampled PNGs is consumed without an mp4 (the
        # training loop runs here every step), so the other 32 frames of the
        # clip are never rendered -- measured ~5x less render CPU, and
        # pixel-identical to the full render (see render_frames docstring and
        # tests/test_render_subset.py).
        frames = render_frames(spec, registry=registry, cfg=cfg,
                               indices=SAMPLE_FRAME_INDICES)
        frame_paths = write_sample_pngs(frames, out_root / "frames" / clip_id,
                                        already_sampled=True)
        video_path = None
    return RenderResult(clip_id, frame_paths, video_path, spec.render.n_frames)
