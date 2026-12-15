"""Test 3 -- boundary and speed conventions hold across a sampled batch.

Two things are checked, and the second is the one that matters long-term:

1. Every spec the validator **passes** genuinely satisfies the rules, re-derived
   independently here rather than by calling the same helper.
2. The overall rejection rate stays low. Sampling ``start_xy`` independently of
   speed and size -- the naive reading of "six knobs, each uniform" -- rejects over
   80% of draws, because at the fast/large corner the usable centre span barely
   exceeds the distance travelled. That is not rejection sampling, it is a broken
   sampler, and this assertion is what stops someone quietly reintroducing it.
"""

from __future__ import annotations

import collections

import numpy as np
import pytest

from motionworld import spec as S
from motionworld import validate as V
from motionworld.config import load_config
from motionworld.geometry import bounding_radius
from motionworld.state import sample_gap_displacements_pct, state_at_frame

N_SAMPLES = 500
SHAPES = ("circle", "square", "triangle", "diamond", "pentagon")


def _sample_specs(n, conditional=True):
    cfg = load_config()
    rng = np.random.default_rng(np.random.SeedSequence(entropy=7))
    render = S.RenderSpec()
    specs, infeasible = [], 0
    for i in range(n):
        shape = SHAPES[i % len(SHAPES)]
        size = float(rng.uniform(cfg.size_px_min, cfg.size_px_max))
        pct = float(rng.uniform(cfg.speed_pct_min, cfg.speed_pct_max))
        v = render.pct_to_px_per_s(pct)
        vel = [(v, 0.0), (-v, 0.0), (0.0, v), (0.0, -v)][i % 4]
        srng = S.derive_rng(1000 + i, "sampler")
        if conditional:
            try:
                start = S.sample_start_xy(cfg, srng, shape, size, vel, render)
            except ValueError:
                infeasible += 1
                continue
        else:
            lo, hi = 224 + cfg.margin_px, 672 - cfg.margin_px
            start = [float(srng.uniform(lo, hi)), float(srng.uniform(lo, hi))]
        specs.append(S.resolve_spec(S.Spec(
            seed=1000 + i, render=render,
            objects=[S.ObjectSpec(
                appearance=S.AppearanceSpec(shape=shape, size_px=size),
                start_xy=start, segments=[S.Segment(0.0, 4.0, list(vel))])],
            camera=S.CameraSpec(segments=[S.Segment(0.0, 4.0, [0.0, 0.0])]),
        )))
    return specs, infeasible


def test_passing_specs_really_satisfy_the_rules():
    cfg = load_config()
    specs, _ = _sample_specs(N_SAMPLES)
    checked = 0
    for spec in specs:
        if V.validate(spec, check_contrast=False):
            continue
        checked += 1
        obj = spec.objects[0]
        br = bounding_radius(obj.appearance.shape, obj.appearance.size_px)
        for idx in range(spec.render.n_frames + 1):
            c = state_at_frame(spec, min(idx, spec.render.n_frames)).by_id("obj1")
            x, y = c.center_screen
            assert x - br >= cfg.margin_px - 1e-6
            assert x + br <= spec.render.out_w - cfg.margin_px + 1e-6
            assert y - br >= cfg.margin_px - 1e-6
            assert y + br <= spec.render.out_h - cfg.margin_px + 1e-6
        for pct in sample_gap_displacements_pct(spec):
            assert cfg.speed_pct_min - 1e-6 <= pct <= cfg.speed_pct_max + 1e-6
    assert checked > N_SAMPLES * 0.9


def test_conditional_sampling_keeps_rejection_low():
    specs, infeasible = _sample_specs(N_SAMPLES)
    rejected = sum(1 for s in specs if V.validate(s, check_contrast=False))
    rate = (rejected + infeasible) / N_SAMPLES
    assert rate < 0.05, f"rejection rate {rate:.1%} -- is start_xy still conditional?"


def test_unconditional_sampling_would_be_much_worse():
    """Documents *why* the conditional sampler exists, with a live number."""
    specs, _ = _sample_specs(N_SAMPLES, conditional=False)
    rejected = sum(1 for s in specs if V.validate(s, check_contrast=False))
    assert rejected / len(specs) > 0.5


def test_rejections_carry_a_known_rule():
    specs, _ = _sample_specs(N_SAMPLES, conditional=False)
    seen = collections.Counter()
    for s in specs:
        for r in V.validate(s, check_contrast=False):
            assert r.code in ("PARSE_FAIL", "CONTENT_REJECT")
            assert r.rule in ("schema", "bound", "speed", "contrast", "asset")
            seen[r.rule] += 1
    assert seen["bound"] > 0


# --- PoC locks and loopholes -------------------------------------------------


def _legal():
    from conftest import build_spec
    return build_spec()


@pytest.mark.parametrize("mutate,field", [
    (lambda s: setattr(s.objects[0], "angular_velocity", 30.0), "angular_velocity"),
    (lambda s: setattr(s.objects[0], "radius_rate", 5.0), "radius_rate"),
    (lambda s: s.occluders.append({"x": 0, "y": 0, "w": 10, "h": 10}), "occluders"),
    (lambda s: setattr(s.camera, "segments", [S.Segment(0.0, 4.0, [10.0, 0.0])]), "camera"),
    (lambda s: s.objects[0].segments.append(S.Segment(4.0, 5.0, [0.0, 0.0])), "segments"),
])
def test_poc_locks_are_enforced(mutate, field):
    spec = _legal()
    mutate(spec)
    rej = V.validate(spec, check_contrast=False)
    assert any(r.code == "PARSE_FAIL" for r in rej), f"{field} lock not enforced"


def test_is_static_is_not_a_speed_loophole():
    """A non-zero velocity tagged is_static must fail, not skip the speed rule."""
    from conftest import build_spec
    spec = build_spec(is_static=True, velocity=(3.0, 0.0))  # too slow for the band
    rej = V.validate(spec, check_contrast=False)
    assert any(r.code == "PARSE_FAIL" for r in rej)


def test_genuine_static_clip_is_accepted():
    from conftest import build_spec
    spec = build_spec(is_static=True, velocity=(0.0, 0.0))
    assert not V.validate(spec, check_contrast=False)


def test_low_contrast_is_rejected():
    """An object the same colour as a plain background must be caught."""
    from conftest import build_spec
    spec = build_spec(color=(120, 120, 120))  # exactly the default background gray
    rej = V.validate(spec)
    assert any(r.rule == "contrast" for r in rej)


def test_retired_texture_kinds_are_not_selectable():
    """Perlin is implemented but not offered; knobs must not be able to pick it.

    It rasters in 4.7s at the supersampled size against 0.2s for every other kind --
    5.5s of a 6.7s clip render, roughly two clips per batch, about 15 seconds a step.
    knobs.py used to keep its own copy of the list, so retiring a kind in textures.py
    would have left the proposer selecting it anyway; this pins them to one source.
    """
    from motionworld.textures import TEXTURE_KINDS, _RETIRED_KINDS
    from motionworld import knobs as K

    assert K.TEXTURE_KINDS is TEXTURE_KINDS
    for retired in _RETIRED_KINDS:
        assert retired not in TEXTURE_KINDS
    # The validator rejects a spec that names one, so an old buffer cannot smuggle
    # it back in.
    from conftest import build_spec
    from motionworld import validate as V
    spec = build_spec(bg_type="texture", texture_kind=_RETIRED_KINDS[0])
    assert any(r.rule == "schema" for r in V.validate(spec, check_contrast=False))
