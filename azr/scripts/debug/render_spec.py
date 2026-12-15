"""Debug entrypoint: drive the REAL MotionEnvironment on a spec.json.

This is a thin launcher, not a reimplementation: it constructs the same
``MotionEnvironment`` the trainer uses and calls its real methods, so every
breakpoint in ``video_azr/environment.py`` and ``motionworld/*`` is on the
actual training code path (only Ray/vLLM/the model are skipped).

What it exercises, in order:
  env.render(spec, step)            -> the 8 PNG frames (+ mp4 with --video)
  env.build_solver_rows(...)        -> the 11 QA rows (10 MCQ + 1 open)
  env.grade_row(row, <gt answer>)   -> sanity: feeding the GT label grades correct

Writes under --out/<name>/: frames/<clip_id>/f*.png, clips/<clip_id>.mp4, montage.png.

Run from VS Code via the "Video-AZR: render spec.json" launch config, or:
  python azr/scripts/debug/render_spec.py \
      --spec azr/scripts/debug/spec_template.json --out /tmp/vazr_dbg --video
"""
from __future__ import annotations

import argparse
from pathlib import Path

# Make `video_azr` and `motionworld` importable no matter the cwd.
VIDEO_AZR = Path(__file__).resolve().parents[2]
import _bootstrap  # noqa: E402,F401  (inserts azr/ AND the repo root)

import numpy as np
from PIL import Image

from motionworld.knobs import knobs_from_spec
from motionworld.spec import SAMPLE_FRAME_INDICES, load_spec, spec_sha256
from video_azr.environment import MotionEnvironment


def montage_from_paths(frame_paths: list[str]) -> Image.Image:
    """Stitch the 8 saved PNG frames left-to-right with a 2px white gutter.

    Reads the files env.render() actually wrote, so the montage reflects what a
    solver would receive (not a separate in-memory render).
    """
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in frame_paths]
    h, w = imgs[0].shape[:2]
    gut = 2
    canvas = np.full((h, w * len(imgs) + gut * (len(imgs) - 1), 3), 255, dtype=np.uint8)
    for j, f in enumerate(imgs):
        canvas[:, j * (w + gut):j * (w + gut) + w] = f
    return Image.fromarray(canvas)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", required=True, help="path to a spec.json")
    ap.add_argument("--out", default=str(VIDEO_AZR / "outputs/debug/render_spec"))
    ap.add_argument("--config", default=str(VIDEO_AZR / "data/motionworld/config.json"))
    ap.add_argument("--assets", default=str(VIDEO_AZR / "data/motionworld/assets"),
                    help="asset root (needed for cutout / real_crop)")
    ap.add_argument("--video", action="store_true", help="also write an mp4")
    args = ap.parse_args()

    spec_path = Path(args.spec)
    spec = load_spec(spec_path)                     # JSON is the source of truth
    name = spec_path.parent.name if spec_path.name == "spec.json" else spec_path.stem
    out_root = Path(args.out) / name

    # The exact object the trainer builds (trainer.py:61).
    env = MotionEnvironment(
        args.config, asset_root=args.assets or None,
        out_root=out_root, write_video=args.video,
    )

    # --- real render path: MotionEnvironment.render -> motionworld.render_clip ---
    frame_paths = env.render(spec, step=0)

    # --- real QA path: build the 11 rows, then grade one MCQ with the GT answer ---
    rows = env.build_solver_rows(spec, frame_paths, instance_uid="dbg-0")
    mcq0 = rows[0]
    gt = mcq0["answer_label"]
    self_grade = env.grade_row(mcq0, gt)            # feeding GT must grade 'correct'

    Image.fromarray(np.asarray(montage_from_paths(frame_paths))).save(out_root / "montage.png")

    print(f"spec        : {spec_path}")
    print(f"sha256      : {spec_sha256(spec)}")
    print(f"knobs       : {knobs_from_spec(spec)}")
    print(f"frames      : {Path(frame_paths[0]).parent}  ({len(frame_paths)} PNG)")
    print(f"rows        : {len(rows)}  (mcq={sum(r['qtype']=='mcq' for r in rows)}, "
          f"open={sum(r['qtype']=='open' for r in rows)})")
    print(f"gt answer   : {gt!r}  -> grade_row(GT)={self_grade!r}  "
          f"{'OK' if self_grade == 'correct' else 'MISMATCH!'}")
    print(f"montage     : {out_root / 'montage.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
