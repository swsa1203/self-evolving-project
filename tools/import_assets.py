#!/usr/bin/env python
"""Import foreground cutouts and photographic backgrounds into assets/.

Sources are the team's existing extracted sets under /data/dataset -- no download
is needed, and reusing them keeps this generator comparable with the earlier
direction benchmarks built from the same assets.

  fg_cutout  <- coco_cutouts.tar   (transparent PNGs, organised by COCO class)
  bg_real    <- place365_val.tar   (Places365 val, organised by scene category)

Run once; the result is what gets committed and hashed.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from motionworld.assets import sha256_file  # noqa: E402

CUTOUT_TAR = Path("/data/dataset/vlm_direction/coco_cutouts.tar")
PLACES_TAR = Path("/data/dataset/vlm_direction/place365_val.tar")
COCO_ANN = Path("/data/dataset/coco2017/annotations/instances_val2017.json")

# CC-BY family only. NonCommercial is excluded, and NoDerivs (ids 3, 6) is excluded
# because cutting an object out and compositing it is unambiguously a derivative
# work. Public-domain-only (ids 7, 8) would yield 8 cutouts in total, so the doc's
# "PD/CC0 only" wording is unachievable from this source; see README "Licensing".
ALLOWED_LICENSES = {4, 5, 7, 8}

CUTOUT_LONG_SIDE = 256
BG_PX = 256  # == the Places365 source size; storing larger adds bytes, not information


def _fisher_yates(items: list[str], seed: int) -> list[str]:
    """Explicit shuffle, so the split does not depend on NumPy internals."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy=seed))
    out = list(items)
    for i in range(len(out) - 1, 0, -1):
        j = int(rng.integers(0, i + 1))
        out[i], out[j] = out[j], out[i]
    return out


def _license_lookup() -> tuple[dict[int, int], dict[int, dict]]:
    """ann_id -> license_id, plus the licence table, from the local COCO annotations.

    Every cutout filename is a COCO annotation id, so provenance is fully
    recoverable rather than guessed. See tools/trace_licenses.py.
    """
    import json
    d = json.loads(COCO_ANN.read_text())
    licenses = {lic["id"]: lic for lic in d["licenses"]}
    img_license = {img["id"]: img["license"] for img in d["images"]}
    img_flickr = {img["id"]: img.get("flickr_url", "") for img in d["images"]}
    ann_license = {
        a["id"]: (img_license[a["image_id"]], a["image_id"])
        for a in d["annotations"]
    }
    return ann_license, {"licenses": licenses, "flickr": img_flickr}


def import_cutouts(
    out_dir: Path, per_class: int, min_side: int, allowed_licenses: set[int]
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    per_class_count: dict[str, int] = defaultdict(int)
    ann_license, tables = _license_lookup()
    licenses, flickr = tables["licenses"], tables["flickr"]
    skipped_license = 0

    with tarfile.open(CUTOUT_TAR) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".png")]
        members.sort(key=lambda m: m.name)  # deterministic order

        for m in members:
            parts = m.name.split("/")
            if len(parts) < 3:
                continue
            category = parts[1]
            if per_class_count[category] >= per_class:
                continue

            # Licence gate first: no point processing an image we cannot use.
            ann_id = int(Path(m.name).stem)
            entry = ann_license.get(ann_id)
            if entry is None:
                skipped_license += 1
                continue
            license_id, image_id = entry
            if license_id not in allowed_licenses:
                skipped_license += 1
                continue

            data = tar.extractfile(m).read()
            im = Image.open(io.BytesIO(data)).convert("RGBA")
            w, h = im.size
            if min(w, h) < min_side:
                continue
            ar = w / h
            if not (0.5 <= ar <= 2.0):
                continue

            a = np.array(im)
            alpha = a[:, :, 3]
            mask = alpha > 128
            if not mask.any():
                continue
            # Solidity: how much of the bounding box the object actually fills.
            # Thin or scattered instances (a bicycle's frame, a fence) turn to mush
            # once scaled down to a 14-28px object, so drop them at import time.
            solidity = float(mask.sum()) / float(mask.size)
            if solidity < 0.35:
                continue

            ys, xs = np.where(mask)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            im = im.crop((int(x0), int(y0), int(x1), int(y1)))
            w, h = im.size
            scale = CUTOUT_LONG_SIDE / max(w, h)
            im = im.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )

            arr = np.array(im)
            sel = arr[:, :, 3] > 128
            if not sel.any():
                continue
            mean_rgb = [int(v) for v in arr[:, :, :3][sel].mean(axis=0).round()]

            asset_id = f"fg_{category.replace(' ', '_')}_{Path(m.name).stem}"
            rel = Path("fg_cutout") / f"{asset_id}.png"
            im.save(out_dir.parent / rel, format="PNG", optimize=False, compress_level=6)
            per_class_count[category] += 1
            kept.append({
                "asset_id": asset_id, "kind": "fg_cutout", "path": str(rel),
                "mean_rgb": mean_rgb, "px": list(im.size),
                "source": {
                    "dataset": "coco_cutouts (derived from COCO val2017)",
                    "category": category, "orig_name": m.name,
                    "coco_ann_id": ann_id, "coco_image_id": image_id,
                    "license_id": license_id,
                    "license": licenses[license_id]["name"],
                    "license_url": licenses[license_id].get("url", ""),
                    "flickr_url": flickr.get(image_id, ""),
                },
                "geometry": {"solidity": round(solidity, 4), "aspect": round(ar, 3)},
            })
    print(f"  skipped {skipped_license} cutouts on licence grounds")
    return kept


def import_backgrounds(out_dir: Path, per_category: int, min_std: float) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    per_cat: dict[str, int] = defaultdict(int)

    with tarfile.open(PLACES_TAR) as tar:
        members = [
            m for m in tar.getmembers()
            if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg"))
        ]
        members.sort(key=lambda m: m.name)

        for m in members:
            parts = m.name.split("/")
            if len(parts) < 4:
                continue
            category = parts[2]
            if per_cat[category] >= per_category:
                continue

            data = tar.extractfile(m).read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            w, h = im.size
            side = min(w, h)
            im = im.crop(((w - side) // 2, (h - side) // 2,
                          (w - side) // 2 + side, (h - side) // 2 + side))
            arr = np.array(im)
            # Featureless sky/wall crops would fail the contrast rule at render
            # time anyway; excluding them here keeps the rejection histogram honest.
            if float(arr.std()) < min_std:
                continue

            asset_id = f"bg_{category}_{Path(m.name).stem.split('_')[-1]}"
            # Places365 val images are already 256x256, so the centre crop and the
            # resize are both no-ops. Re-encoding a JPEG as lossless PNG in that
            # case inflates it ~7x and double-encodes for nothing, so copy the
            # source bytes verbatim instead -- smaller and bit-identical to source.
            noop = (w == h == BG_PX)
            if noop:
                rel = Path("bg_real") / f"{asset_id}{Path(m.name).suffix.lower()}"
                (out_dir.parent / rel).write_bytes(data)
            else:
                im = im.resize((BG_PX, BG_PX), Image.Resampling.LANCZOS)
                rel = Path("bg_real") / f"{asset_id}.png"
                im.save(out_dir.parent / rel, format="PNG", optimize=False, compress_level=6)
            per_cat[category] += 1
            arr = np.array(im)
            kept.append({
                "asset_id": asset_id, "kind": "bg_real", "path": str(rel),
                "mean_rgb": [int(v) for v in arr.reshape(-1, 3).mean(0).round()],
                "px": [BG_PX, BG_PX],
                "source": {
                    "dataset": "places365_val", "category": category,
                    "orig_name": m.name,
                    # Places365 is released for NON-COMMERCIAL RESEARCH use. This
                    # departs from the doc's "public domain / CC0 only" wording and
                    # is recorded explicitly rather than glossed over.
                    "license": "Places365 terms (non-commercial research)",
                },
                "geometry": {"src_px": [w, h], "std": round(float(arr.std()), 2)},
            })
    return kept


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "assets")
    ap.add_argument("--per-class", type=int, default=4,
                    help="max cutouts per COCO category; without a cap the set is "
                         "~40%% 'person' and the cutout condition collapses to one class")
    ap.add_argument("--per-category", type=int, default=2, help="max backgrounds per scene category")
    ap.add_argument("--min-side", type=int, default=64, help="min cutout source side, px")
    ap.add_argument("--min-std", type=float, default=25.0, help="min background pixel std")
    ap.add_argument("--allowed-licenses", type=int, nargs="+", default=sorted(ALLOWED_LICENSES),
                    help="COCO licence ids permitted for cutouts")
    ap.add_argument("--split-seed", type=int, default=20260721)
    ap.add_argument("--train-frac", type=float, default=0.70)
    args = ap.parse_args()

    for p in (CUTOUT_TAR, PLACES_TAR):
        if not p.exists():
            print(f"ERROR: missing source archive {p}", file=sys.stderr)
            return 2

    (args.out / "fg_cutout").mkdir(parents=True, exist_ok=True)
    (args.out / "bg_real").mkdir(parents=True, exist_ok=True)

    print("importing cutouts ...", flush=True)
    fg = import_cutouts(args.out / "fg_cutout", args.per_class, args.min_side,
                        set(args.allowed_licenses))
    print(f"  kept {len(fg)} cutouts across "
          f"{len({a['source']['category'] for a in fg})} categories")

    print("importing backgrounds ...", flush=True)
    bg = import_backgrounds(args.out / "bg_real", args.per_category, args.min_std)
    print(f"  kept {len(bg)} backgrounds across "
          f"{len({a['source']['category'] for a in bg})} categories")

    assets = fg + bg
    for rec in assets:
        rec["sha256"] = sha256_file(args.out / rec["path"])

    # Split, fixed at file-list level and written once.
    splits: dict = {"_split_seed": args.split_seed,
                    "_created_utc": datetime.now(timezone.utc).isoformat()}
    for kind, group in (("fg_cutout", fg), ("bg_real", bg)):
        ids = _fisher_yates(sorted(a["asset_id"] for a in group), args.split_seed)
        n_train = int(round(len(ids) * args.train_frac))
        splits[kind] = {"train": sorted(ids[:n_train]), "eval": sorted(ids[n_train:])}
        print(f"  {kind}: {n_train} train / {len(ids) - n_train} eval")

    agg = __import__("hashlib").sha256(
        "".join(f"{a['asset_id']}:{a['sha256']}" for a in sorted(
            assets, key=lambda r: r["asset_id"])).encode()
    ).hexdigest()

    import numpy as _np
    import PIL
    manifest = {
        "manifest_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "filter_params": {
            "allowed_licenses": sorted(args.allowed_licenses),
            "per_class": args.per_class, "per_category": args.per_category,
            "min_side": args.min_side, "min_std": args.min_std,
            "cutout_long_side": CUTOUT_LONG_SIDE, "bg_px": BG_PX,
        },
        "tool_versions": {"numpy": _np.__version__, "Pillow": PIL.__version__},
        "assets": sorted(assets, key=lambda r: r["asset_id"]),
        "aggregate_sha256": agg,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.out / "splits.json").write_text(
        json.dumps(splits, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\naggregate_sha256 = {agg}")
    print(f"wrote {args.out}/manifest.json and splits.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
