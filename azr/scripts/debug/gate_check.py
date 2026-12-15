"""Debug entrypoint: drive the REAL gate A/B on hand-crafted proposer outputs.

Like ``render_spec.py`` this is a thin launcher, not a reimplementation: it builds
the same ``MotionEnvironment`` the trainer uses and calls the real
``parse_and_validate`` on a table of raw proposer strings, so every breakpoint in
``video_azr/environment.py`` and the vendored ``motionworld`` validate chain is on
the actual training code path.

The cases are chosen to hit every branch of the gate map exactly once:

  gate A (parse_fail, -1)
    no_json          no '{' at all                 -> parse_proposal ValueError
    unterminated     '{' never closes              -> parse_proposal ValueError
    missing_start    valid JSON, no start_xy        -> missing-knob check
    knob_bad_dir     direction 'north', moving      -> spec_from_knobs KnobError
    knob_bad_size    size_px = -5                    -> spec_from_knobs KnobError

  gate B (rejected, -0.5)
    speed_too_slow   speed_pct below the band        -> validate() rule 'speed'
    off_screen       starts too far right            -> validate() rule 'bound'

  scored (valid; the proposer picks its own class -- no target assignment)
    valid_right      in-band                         -> render+solve
    valid_fenced     same, wrapped in ```json fence  -> tolerant parser still OK
    valid_static     is_static=true                  -> scored

Run from VS Code via "Video-AZR: gate check", or:
  python azr/scripts/debug/gate_check.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

VIDEO_AZR = Path(__file__).resolve().parents[2]
import _bootstrap  # noqa: E402,F401  (inserts azr/ AND the repo root)

from video_azr.environment import MotionEnvironment

def j(**knobs) -> str:
    """A well-formed proposer emission: the JSON object on its own line."""
    return json.dumps(knobs)


# Each case: (name, raw_text, seed, expect_outcome, reason_substr|None)
# reason_substr, when set, must appear in at least one MotionProposal.reasons entry.
CASES = [
    # ---- gate A: parse / schema ------------------------------------------
    ("no_json",
     "I think the object drifts to the right across the frames.",
     1, "parse_fail", "parse:"),
    ("unterminated",
     '{"direction": "right", "speed_pct": 7',
     2, "parse_fail", "parse:"),
    ("missing_start",
     j(direction="right", speed_pct=7, size_px=20,
       foreground="circle", background="plain", is_static=False),
     3, "parse_fail", "missing:"),
    ("knob_bad_dir",
     j(direction="north", speed_pct=7, size_px=20, start_along=0.25, start_across=0.5,
       foreground="circle", background="plain", is_static=False),
     4, "parse_fail", "knob:"),
    ("knob_bad_size",
     j(direction="right", speed_pct=7, size_px=-5, start_along=0.25, start_across=0.5,
       foreground="circle", background="plain", is_static=False),
     5, "parse_fail", "knob:"),

    # ---- gate B: motionworld validator -----------------------------------
    ("speed_too_slow",
     j(direction="right", speed_pct=1.0, size_px=20, start_along=0.25, start_across=0.5,
       foreground="circle", background="plain", is_static=False),
     7, "rejected", "speed"),
    ("off_screen",
     j(direction="right", speed_pct=7, size_px=20, start_along=1.6, start_across=0.5,
       foreground="circle", background="plain", is_static=False),
     8, "rejected", "bound"),

    # ---- scored: valid --------------------------------------------------
    ("valid_right",
     j(direction="right", speed_pct=7, size_px=22, start_along=0.25, start_across=0.5,
       foreground="circle", background="plain", is_static=False),
     9, "scored", None),
    ("valid_fenced",
     "Here is the video:\n```json\n" + j(
         direction="right", speed_pct=7, size_px=22, start_along=0.25, start_across=0.5,
         foreground="circle", background="plain", is_static=False) + "\n```\n",
     10, "scored", None),
    ("valid_static",
     j(direction=None, speed_pct=0, size_px=20, start_along=0.25, start_across=0.5,
       foreground="circle", background="plain", is_static=True),
     11, "scored", None),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(VIDEO_AZR / "data/motionworld/config.json"))
    ap.add_argument("--assets", default=str(VIDEO_AZR / "data/motionworld/assets"),
                    help="asset root (only needed if a case uses cutout/real_crop)")
    args = ap.parse_args()

    env = MotionEnvironment(args.config, asset_root=args.assets or None)

    print(f"{'case':<16} {'outcome':<11} {'exp':<11} ok  reasons")
    print("-" * 80)
    n_ok = 0
    for name, raw, seed, expect, reason_sub in CASES:
        prop = env.parse_and_validate(raw, seed)
        outcome_ok = prop.outcome == expect
        reason_ok = reason_sub is None or any(reason_sub in r for r in prop.reasons)
        ok = outcome_ok and reason_ok
        n_ok += ok
        mark = "OK " if ok else "XX "
        print(f"{name:<16} {prop.outcome:<11} {expect:<11} {mark} "
              f"{prop.reasons}")

    print("-" * 80)
    print(f"{n_ok}/{len(CASES)} cases matched expectation")
    return 0 if n_ok == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
