"""Tunable constants, loaded from config.json.

Everything the human-eye calibration procedure is expected to move lives here, so
calibration is a data edit rather than a code change. See README "Calibration".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config.json"


@dataclass(frozen=True)
class Config:
    margin_px: int = 30

    speed_pct_min: float = 5.0
    speed_pct_max: float = 9.0

    size_px_min: float = 14.0
    size_px_max: float = 28.0

    static_clip_fraction: float = 0.10

    supersample: int = 2

    contrast_mean_delta_e_min: float = 25.0
    contrast_p5_delta_e_min: float = 12.0
    contrast_annulus_outer_factor: float = 2.0

    mp4_profile: str = "lossless_rgb"

    # --- R0: question answering, grading and the self-play loop -----------------
    # Motion below this many pixels across the sampled window reads as "no movement".
    static_threshold: float = 1.0
    # Segment transitions may only occur inside this window, so an event can never
    # hide in the head/tail the model does not see. See validate.check_transitions.
    transition_window: tuple[float, float] = (0.7, 3.2)
    # Loss-contribution weights per question type (NOT raw reward; see rewards.py).
    w_qtype: dict[str, float] = field(default_factory=lambda: {"mcq": 1.0, "open": 0.7})
    # Share of the learnability signal taken from open-ended questions. Gated off
    # until the probe shows parse_fail < 5%.
    open_blend: float = 0.0
    batch_size: int = 16
    n_rollouts: int = 10

    palette: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    def color(self, name: str) -> tuple[int, int, int]:
        try:
            return self.palette[name]
        except KeyError:
            raise KeyError(
                f"unknown palette colour {name!r}; known: {sorted(self.palette)}"
            ) from None


def load_config(path: Path | str | None = None) -> Config:
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))

    # config.json carries `_comment` / `_*_comment` keys for the humans editing it.
    known = {f.name for f in Config.__dataclass_fields__.values()}
    kwargs = {k: v for k, v in raw.items() if k in known}

    palette_raw = kwargs.get("palette", {})
    kwargs["palette"] = {
        k: tuple(v) for k, v in palette_raw.items() if not k.startswith("_")
    }
    if "transition_window" in kwargs:
        lo, hi = kwargs["transition_window"]
        kwargs["transition_window"] = (float(lo), float(hi))
    if "w_qtype" in kwargs:
        kwargs["w_qtype"] = {
            k: float(v) for k, v in kwargs["w_qtype"].items() if not k.startswith("_")
        }
    return Config(**kwargs)
