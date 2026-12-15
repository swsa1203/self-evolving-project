"""ONE-TIME builder for the fixed held-out eval spec set (eval_specs.json).

Analogue of AZR's process_data.py test parquet: a balanced, frozen eval set the
solver is measured on across training, independent of both our seeding and the
(changing) proposer. Coordinate/knob logic lives HERE (run once), never at
runtime -- _validate_motion just loads the JSON. Balanced across the 5 answer
classes (R/L/U/D/static) x backgrounds.

Run against the videomaze motionworld:
  PYTHONPATH=/data/lwi2765/repos/motion-understanding/videomaze \
    python build_eval_specs.py \
      --config .../data/motionworld/config.json \
      --assets .../data/motionworld/assets \
      --out    .../data/motionworld/eval_specs.json --n 40
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from motionworld.assets import load_registry
from motionworld.config import load_config
from motionworld.knobs import BACKGROUNDS, FOREGROUNDS, KnobError, spec_from_knobs
from motionworld.spec import RenderSpec, derive_rng
from motionworld.validate import validate

DIRS = ["right", "left", "up", "down", None]  # None -> static (5-class balance)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=123456)
    ap.add_argument("--speed-max", type=float, default=None,
                    help="cap speed_pct below cfg.speed_pct_max. Travel distance is "
                         "what makes the starting position predict the class (a mover "
                         "needs room ahead, so its legal start interval is shifted), "
                         "so a low cap buys a low-leak diagnostic set: measured "
                         "single-frame position accuracy 0.39 at the full 3-7% band "
                         "vs 0.29 at 3-4%, against a 0.20 chance line.")
    a = ap.parse_args()

    cfg = load_config(a.config)
    registry = load_registry(a.assets)
    render = RenderSpec()
    rng = derive_rng(a.seed, "sampler")
    fgs = [f for f in FOREGROUNDS if f != "cutout" or registry is not None]
    bgs = [b for b in BACKGROUNDS if b != "real_crop" or registry is not None]

    out: list[dict] = []
    # i is the SLOT index and advances only on success. It used to advance on
    # every attempt, so a rejected draw silently ate that slot's class -- the
    # cycle moved on and nothing replaced it. Rejections are not spread evenly:
    # 14 of the 16 that built the 200-spec set were cutouts, whose contrast pass
    # rate is 61% against ~99% for primitives, so whichever classes happened to
    # land on a cutout slot came out short (left 37 where right had 41, on a set
    # that should be 40 each). Holding the slot and redrawing speed/size/position
    # keeps class = i % len(DIRS) exact by construction: n accepted specs means i
    # covers 0..n-1, so a multiple of 5 gives perfectly equal classes.
    SLOT_GIVE_UP = 50
    i = attempts = tries = 0
    while len(out) < a.n and attempts < a.n * 40:
        attempts += 1
        tries += 1
        d = DIRS[i % len(DIRS)]
        is_static = d is None
        knobs = {
            "direction": d,
            "speed_pct": round(float(rng.uniform(
                cfg.speed_pct_min, a.speed_max or cfg.speed_pct_max)), 3),
            "size_px": round(float(rng.uniform(cfg.size_px_min, cfg.size_px_max)), 2),
            "start_along": round(float(rng.uniform(0.0, 1.0)), 4),
            "start_across": round(float(rng.uniform(0.0, 1.0)), 4),
            "foreground": fgs[i % len(fgs)],
            "background": bgs[(i // len(fgs)) % len(bgs)],
            "is_static": is_static,
        }
        try:
            # condition="heldout" is not a label, it selects the asset pool
            # (knobs.spec_from_knobs) and is what validate._check_assets requires
            # before an eval-split image is legal. Without it this script built
            # its "held-out" sets on the same photographs the training clips draw
            # from -- eval_specs.json and eval_specs_indist.json both did.
            spec = spec_from_knobs(knobs, seed=int(rng.integers(0, 2**31)),
                                   cfg=cfg, render=render, registry=registry,
                                   condition="heldout")
        except KnobError:
            spec = None
        if spec is None or validate(spec, registry=registry, cfg=cfg):
            # a slot that cannot be filled at all must not spin to the attempt
            # cap and starve every slot after it. Skipping is loud on purpose:
            # it is the only thing that can break the class balance above.
            if tries >= SLOT_GIVE_UP:
                print(f"WARNING: slot {i} ({d or 'static'}/{knobs['foreground']}"
                      f"/{knobs['background']}) unfilled after {tries} draws; skipping")
                i += 1
                tries = 0
            continue
        out.append(spec.to_dict())
        i += 1
        tries = 0

    Path(a.out).write_text(json.dumps(out, indent=1))
    classes = {}
    for d in out:
        classes[d["meta"]["is_static"]] = classes.get(d["meta"]["is_static"], 0) + 1
    print(f"wrote {len(out)} eval specs -> {a.out}  (static/moving split: {classes})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
