"""Asset registry: cutout foregrounds and photographic backgrounds.

Assets are imported once by ``tools/import_assets.py`` into ``assets/``, together
with ``manifest.json`` (per-asset sha256, provenance, licence) and ``splits.json``.

The train/eval split is **read from splits.json, never re-derived**. Re-deriving it
at load time would silently reshuffle if the asset count ever changed, quietly
leaking held-out assets into training -- the kind of bug that invalidates results
months later without ever raising an error.
"""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSET_ROOT = _REPO_ROOT / "assets"


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    kind: str                       # "fg_cutout" | "bg_real"
    path: Path
    sha256: str
    split: str                      # "train" | "eval"
    mean_rgb: tuple[int, int, int]
    px: tuple[int, int]
    source: dict[str, Any]
    geometry: dict[str, Any]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Registry:
    """Immutable view over an imported asset directory."""

    def __init__(self, root: Path, manifest: dict, splits: dict):
        self.root = root
        self.manifest = manifest
        self._splits = splits
        by_id: dict[str, AssetRecord] = {}
        split_of = {}
        for kind, group in splits.items():
            if kind.startswith("_"):
                continue
            for s in ("train", "eval"):
                for aid in group.get(s, []):
                    split_of[aid] = s
        for rec in manifest["assets"]:
            aid = rec["asset_id"]
            by_id[aid] = AssetRecord(
                asset_id=aid, kind=rec["kind"], path=root / rec["path"],
                sha256=rec["sha256"], split=split_of.get(aid, "train"),
                mean_rgb=tuple(rec["mean_rgb"]), px=tuple(rec["px"]),
                source=rec.get("source", {}), geometry=rec.get("geometry", {}),
            )
        self._by_id = by_id

    # ------------------------------------------------------------------ lookup

    def get(self, asset_id: str) -> AssetRecord:
        try:
            return self._by_id[asset_id]
        except KeyError:
            raise KeyError(f"unknown asset_id {asset_id!r}") from None

    def list(self, kind: str, split: str | None = None) -> tuple[str, ...]:
        return tuple(sorted(
            a.asset_id for a in self._by_id.values()
            if a.kind == kind and (split is None or a.split == split)
        ))

    def split_of(self, asset_id: str) -> str:
        return self.get(asset_id).split

    def verify(self) -> list[str]:
        """Recompute every sha256. Returns the ids that no longer match."""
        return [
            a.asset_id for a in self._by_id.values()
            if not a.path.exists() or sha256_file(a.path) != a.sha256
        ]

    # ------------------------------------------------------------------ loading

    @functools.lru_cache(maxsize=64)
    def _cutout_native(self, asset_id: str) -> np.ndarray:
        from PIL import Image
        return np.array(Image.open(self.get(asset_id).path).convert("RGBA"))

    def load_cutout_rgba(self, asset_id: str, target_bounding_px: int) -> np.ndarray:
        """Sticker resized so its longest side equals ``target_bounding_px``.

        Cached per (asset, size): this is the only Pillow call on the pixel path, so
        it runs once per clip rather than 40 times, and against a pinned Pillow.
        """
        return self._load_cutout_cached(asset_id, int(target_bounding_px))

    def cutout_anchor_offset(self, asset_id: str, target_bounding_px: int) -> tuple[float, float]:
        """Offset from the sticker's bbox centre to its alpha centroid, in px.

        Primitives are anchored at their centroid, and cutouts must match or
        ``state()`` would report a position that is not where the object visibly
        is. For an irregular silhouette -- a banana, a bench -- the alpha centroid
        can sit far from the bounding-box centre, so anchoring on the bbox would
        put ground truth several pixels off the object's perceived location and
        make position questions subtly wrong.
        """
        rgba = self._load_cutout_cached(asset_id, int(target_bounding_px))
        a = rgba[:, :, 3].astype(np.float64)
        total = a.sum()
        if total <= 0:
            return (0.0, 0.0)
        h, w = a.shape
        ys, xs = np.mgrid[0:h, 0:w]
        cx = (a * (xs + 0.5)).sum() / total
        cy = (a * (ys + 0.5)).sum() / total
        return (cx - w / 2.0, cy - h / 2.0)

    @functools.lru_cache(maxsize=256)
    def _load_cutout_cached(self, asset_id: str, target: int) -> np.ndarray:
        from PIL import Image
        rec = self.get(asset_id)
        im = Image.open(rec.path).convert("RGBA")
        w, h = im.size
        scale = target / max(w, h)
        out = im.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
        return np.array(out)

    def load_bg_rgb(self, asset_id: str, world_px: int) -> np.ndarray:
        """Background covering the world canvas at ``world_px`` square.

        The asset is scaled to cover the **viewport**, not the whole world canvas,
        and edge-extended outward. Only the viewport is ever visible while the
        camera is static (a PoC lock the renderer asserts), and covering the full
        896 world instead would throw away half the source resolution: a 256px
        Places365 image would reach the screen as a 3.5x upscale rather than 1.75x.

        When the camera is unlocked in M3 this must change to genuinely cover the
        world; ``render._background_ss`` raises on a moving camera, so that
        transition cannot happen silently.
        """
        return self._load_bg_cached(asset_id, int(world_px))

    @functools.lru_cache(maxsize=32)
    def _load_bg_cached(self, asset_id: str, world_px: int) -> np.ndarray:
        from PIL import Image
        rec = self.get(asset_id)
        # Viewport is half the world canvas (448 of 896) in the PoC geometry.
        view_px = world_px // 2
        im = Image.open(rec.path).convert("RGB").resize(
            (view_px, view_px), Image.Resampling.LANCZOS
        )
        view = np.array(im)
        pad = (world_px - view_px) // 2
        return np.pad(view, ((pad, world_px - view_px - pad),
                             (pad, world_px - view_px - pad), (0, 0)), mode="edge")


def load_registry(root: Path | str | None = None) -> Registry:
    root = Path(root) if root is not None else DEFAULT_ASSET_ROOT
    manifest_path = root / "manifest.json"
    splits_path = root / "splits.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"no asset manifest at {manifest_path}. Run tools/import_assets.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    return Registry(root, manifest, splits)
