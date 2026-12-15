"""motion.parse_workers: the threaded proposal parse must equal the serial one.

parse_and_validate gets an explicit seed per row, the registry's image loads are
functools.lru_cache (locked), and ThreadPoolExecutor.map preserves order -- so
outcome, reasons, knobs, spec and classes must be identical row for row. uids are
uuid4 and differ either way.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from video_azr.environment import MotionEnvironment

VIDEO_AZR_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = VIDEO_AZR_ROOT / "data" / "motionworld" / "config.json"
ASSET_ROOT = VIDEO_AZR_ROOT / "data" / "motionworld" / "assets"


def _raws(n: int) -> list[str]:
    good = {"direction": "right", "speed_pct": 6.0, "size_px": 20.0,
            "start_along": 0.5, "start_across": 0.5, "foreground": "circle",
            "background": "plain", "is_static": False}
    out = []
    for i in range(n):
        k = dict(good)
        k["direction"] = ["right", "left", "up", "down"][i % 4]
        k["speed_pct"] = 3.0 + (i % 5)
        k["start_along"] = 0.2 + 0.1 * (i % 6)
        if i % 7 == 3:
            k["background"] = "texture"
        if i % 9 == 4:
            out.append("no json here")             # gate-A failure
            continue
        if i % 11 == 5:
            k["direction"] = "northwest"            # bad knob
        out.append(json.dumps(k))
    return out


def _key(p):
    return (p.outcome, tuple(p.reasons or []), p.target_class, p.realized_class,
            json.dumps(p.knobs, sort_keys=True) if p.knobs else None,
            json.dumps(p.spec.to_dict(), sort_keys=True) if p.spec is not None else None)


@pytest.mark.parametrize("workers", [4, 16])
def test_parallel_parse_matches_serial(tmp_path, workers):
    env = MotionEnvironment(CONFIG_PATH,
                            asset_root=ASSET_ROOT if ASSET_ROOT.exists() else None,
                            out_root=tmp_path)
    raws = _raws(40)
    targets = [["right", "left", "up", "down", "does_not_move"][i % 5] for i in range(40)]

    def one(i_raw):
        i, raw = i_raw
        return env.parse_and_validate(raw, seed=abs(hash((0, 3, i))) % (2**31),
                                      target_class=targets[i])

    serial = [one(t) for t in enumerate(raws)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        par = list(ex.map(one, enumerate(raws)))
    assert [_key(p) for p in serial] == [_key(p) for p in par]
    assert any(p.outcome == "scored" for p in serial)
    assert any(p.outcome != "scored" for p in serial)
