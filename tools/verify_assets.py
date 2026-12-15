#!/usr/bin/env python
"""Re-verify asset integrity, splits, and licensing.

Run after import and before any freeze. Checks that every file still hashes to what
the manifest claims, that train and eval do not overlap, and that no cutout carries
a licence outside the allowed set.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from motionworld.assets import load_registry  # noqa: E402

ALLOWED_LICENSES = {4, 5, 7, 8}


def main() -> int:
    reg = load_registry()
    problems: list[str] = []

    bad = reg.verify()
    print(f"sha256: {len(reg.manifest['assets']) - len(bad)}/"
          f"{len(reg.manifest['assets'])} assets verified")
    if bad:
        problems.append(f"{len(bad)} assets failed sha256: {bad[:5]}")

    for kind in ("fg_cutout", "bg_real"):
        tr, ev = set(reg.list(kind, "train")), set(reg.list(kind, "eval"))
        overlap = tr & ev
        total = len(tr) + len(ev)
        print(f"{kind}: {len(tr)} train / {len(ev)} eval "
              f"({len(tr) / total:.0%} train), overlap={len(overlap)}")
        if overlap:
            problems.append(f"{kind}: train/eval overlap {sorted(overlap)[:5]}")

    lic = collections.Counter()
    for rec in reg.manifest["assets"]:
        if rec["kind"] != "fg_cutout":
            continue
        lid = rec["source"].get("license_id")
        lic[lid] += 1
        if lid not in ALLOWED_LICENSES:
            problems.append(f"{rec['asset_id']}: licence {lid} not permitted")
    print(f"cutout licences: {dict(sorted(lic.items(), key=lambda kv: (kv[0] is None, kv[0])))}")

    cats = collections.Counter(
        r["source"].get("category") for r in reg.manifest["assets"] if r["kind"] == "fg_cutout")
    print(f"cutout categories: {len(cats)}, max per category: {max(cats.values())}")

    print(f"\naggregate_sha256 = {reg.manifest['aggregate_sha256']}")
    if problems:
        print("\nPROBLEMS:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
