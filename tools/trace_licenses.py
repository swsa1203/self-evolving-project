#!/usr/bin/env python
"""Recover per-cutout licence provenance from the COCO annotations.

The extracted cutouts carry no provenance beyond their filename, but every
filename is a COCO *annotation id*, so ``ann_id -> image_id -> license`` is fully
recoverable from the local ``instances_val2017.json``. Nothing here is guessed: an
id that fails to resolve is recorded as unknown rather than assumed permissive.

Run with no arguments for the distribution report; run with ``--apply`` to write the
recovered licence into ``assets/manifest.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import tarfile
from pathlib import Path

COCO_ANN = Path("/data/dataset/coco2017/annotations/instances_val2017.json")
CUTOUT_TAR = Path("/data/dataset/vlm_direction/coco_cutouts.tar")

# Ids 3 and 6 are NoDerivs. Cutting an object out of a photograph and compositing
# it onto a synthetic background is unambiguously a derivative work, so they are
# unusable here regardless of how many images they cover.
NODERIVS = {3, 6}
NONCOMMERCIAL = {1, 2, 3}
PERMISSIVE = {4, 5, 7, 8}


def load_coco():
    d = json.loads(COCO_ANN.read_text())
    licenses = {lic["id"]: lic for lic in d["licenses"]}
    img_license = {img["id"]: img["license"] for img in d["images"]}
    img_flickr = {img["id"]: img.get("flickr_url", "") for img in d["images"]}
    ann_to_img = {a["id"]: a["image_id"] for a in d["annotations"]}
    return licenses, img_license, img_flickr, ann_to_img


def cutout_ann_ids() -> dict[str, int]:
    out = {}
    with tarfile.open(CUTOUT_TAR) as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".png"):
                out[m.name] = int(Path(m.name).stem)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", type=Path, default=None,
                    help="path to assets/manifest.json to annotate in place")
    args = ap.parse_args()

    if not COCO_ANN.exists():
        print(f"ERROR: {COCO_ANN} not found", file=sys.stderr)
        return 2

    licenses, img_license, img_flickr, ann_to_img = load_coco()
    names = cutout_ann_ids()

    counts = collections.Counter()
    unresolved = 0
    for _, ann_id in names.items():
        img_id = ann_to_img.get(ann_id)
        if img_id is None:
            unresolved += 1
            continue
        counts[img_license[img_id]] += 1

    total = sum(counts.values()) + unresolved
    print(f"cutouts in archive: {total}   resolved: {total - unresolved}   "
          f"unresolved: {unresolved}\n")
    print(f"{'id':>3}  {'licence':<46} {'count':>6} {'share':>7}  usable?")
    for lid in sorted(licenses):
        n = counts.get(lid, 0)
        flags = []
        if lid in NONCOMMERCIAL:
            flags.append("non-commercial")
        if lid in NODERIVS:
            flags.append("NO DERIVS")
        verdict = "yes" if lid in PERMISSIVE else ("NO — " + ", ".join(flags))
        print(f"{lid:>3}  {licenses[lid]['name']:<46} {n:>6} {n / total:>6.1%}  {verdict}")

    perm = sum(counts.get(i, 0) for i in PERMISSIVE)
    strict = sum(counts.get(i, 0) for i in (7, 8))
    print(f"\npermissive (4,5,7,8): {perm:>5} ({perm / total:.1%})")
    print(f"public-domain only (7,8): {strict:>5} ({strict / total:.1%})")

    if args.apply:
        manifest = json.loads(args.apply.read_text())
        n_set = 0
        for rec in manifest["assets"]:
            if rec["kind"] != "fg_cutout":
                continue
            ann_id = int(rec["source"]["orig_name"].split("/")[-1][:-4])
            img_id = ann_to_img.get(ann_id)
            if img_id is None:
                continue
            lid = img_license[img_id]
            rec["source"].update({
                "coco_ann_id": ann_id, "coco_image_id": img_id,
                "license_id": lid, "license": licenses[lid]["name"],
                "license_url": licenses[lid].get("url", ""),
                "flickr_url": img_flickr.get(img_id, ""),
            })
            n_set += 1
        args.apply.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"\nannotated {n_set} cutout records in {args.apply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
