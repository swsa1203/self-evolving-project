"""Strict knob schema (knobs.check_knob_schema) and the semantic signature
(knobs.semantic_signature) -- motionworld level, no ray."""

from __future__ import annotations

import math

import pytest

from motionworld import knobs as K
from motionworld.config import load_config
from motionworld.spec import spec_sha256

CFG = load_config("azr/data/motionworld/config.json")
GOOD = {"direction": "right", "speed_pct": 5.0, "size_px": 20.0,
        "start_along": 0.5, "start_across": 0.5, "foreground": "circle",
        "background": "plain", "is_static": False}
STATIC = {**GOOD, "direction": None, "is_static": True}


def test_knob_fields_is_the_single_source_of_truth():
    assert set(K.KNOB_FIELDS) == set(GOOD) and len(K.KNOB_FIELDS) == 8
    assert set(K.SEMANTIC_SIGNATURE_FIELDS) == set(K.KNOB_FIELDS)


def test_conforming_proposals_pass():
    assert K.check_knob_schema(GOOD) == []
    assert K.check_knob_schema(STATIC) == []
    assert K.check_knob_schema({**GOOD, "speed_pct": 5, "size_px": 20}) == []  # ints ok


@pytest.mark.parametrize("key", K.KNOB_FIELDS)
def test_each_missing_key_is_a_schema_error(key):
    k = {kk: v for kk, v in GOOD.items() if kk != key}
    errs = K.check_knob_schema(k)
    assert errs and any("missing" in e and key in e for e in errs)


def test_unknown_extra_key_is_a_schema_error():
    errs = K.check_knob_schema({**GOOD, "colour": "red"})
    assert any("unknown keys ['colour']" in e for e in errs)


@pytest.mark.parametrize("bad", ["true", "false", 0, 1, "yes", None])
def test_is_static_must_be_a_json_boolean(bad):
    errs = K.check_knob_schema({**GOOD, "is_static": bad})
    assert any("is_static must be a JSON boolean" in e for e in errs)


@pytest.mark.parametrize("key", ["speed_pct", "size_px", "start_along", "start_across"])
def test_bool_is_not_a_number(key):
    errs = K.check_knob_schema({**GOOD, key: True})
    assert any(f"{key} must be a number" in e for e in errs)
    errs = K.check_knob_schema({**GOOD, key: "5"})
    assert any(f"{key} must be a number" in e for e in errs)


@pytest.mark.parametrize("val", [math.inf, -math.inf, math.nan])
def test_numbers_must_be_finite(val):
    errs = K.check_knob_schema({**GOOD, "speed_pct": val})
    assert any("must be finite" in e for e in errs)


def test_static_requires_null_direction_and_moving_requires_vocab_direction():
    assert any("direction must be null" in e
               for e in K.check_knob_schema({**STATIC, "direction": "right"}))
    assert any("direction must be one of" in e
               for e in K.check_knob_schema({**GOOD, "direction": "northwest"}))
    assert any("direction must be one of" in e
               for e in K.check_knob_schema({**GOOD, "direction": None}))
    # Direction9 vocabulary accepts a diagonal, legacy does not
    assert K.check_knob_schema({**GOOD, "direction": "up_right"}, "direction9") == []
    assert K.check_knob_schema({**GOOD, "direction": "up_right"}, "legacy")


def test_schema_does_not_judge_ranges():
    """Out-of-band values are the validator's business (gate B), not gate A."""
    assert K.check_knob_schema({**GOOD, "speed_pct": 99.0, "size_px": 1000.0,
                                "start_along": 7.0, "start_across": -3.0}) == []


def test_non_object_is_reported():
    assert K.check_knob_schema([1, 2, 3])


# ----------------------------------------------------------- semantic signature


def _sig(knobs, seed, vocab="legacy"):
    spec = K.spec_from_knobs(knobs, seed=seed, cfg=CFG, direction_vocab=vocab,
                             foregrounds=K.FOREGROUND_VOCABS["shapebias"])
    return spec, K.semantic_signature(spec, CFG, vocab)


def test_same_knobs_different_renderer_seed_share_a_signature():
    a, sa = _sig(GOOD, 1)
    b, sb = _sig(GOOD, 2)
    assert spec_sha256(a) != spec_sha256(b)        # different clips ...
    assert sa == sb                                 # ... same design
    assert sa[0] is False and sa[1] == "right"


def test_raw_numeric_encoding_does_not_matter_once_canonical():
    a, sa = _sig({**GOOD, "speed_pct": 5, "size_px": 20}, 1)        # ints
    b, sb = _sig({**GOOD, "speed_pct": 5.0, "size_px": 20.0000001}, 1)
    assert sa == sb


def test_static_ignores_raw_direction_and_speed():
    a, sa = _sig({**STATIC, "direction": None, "speed_pct": 5.0}, 1)
    # the lenient path accepts a static clip with a stray direction/speed; the
    # canonical view drops both, so the signature is identical
    b, sb = _sig({**STATIC, "direction": "left", "speed_pct": 9.0}, 3)
    assert sa == sb
    assert sa[1] is None and sa[2] == 0.0           # direction None, speed 0


def test_seed_derived_colour_texture_asset_are_not_in_the_signature():
    tex = {**GOOD, "background": "texture"}
    a, sa = _sig(tex, 11)
    b, sb = _sig(tex, 12)
    assert a.objects[0].appearance.color != b.objects[0].appearance.color or \
        a.background.texture_kind != b.background.texture_kind or spec_sha256(a) != spec_sha256(b)
    assert sa == sb
    assert not any(isinstance(x, list) for x in sa)  # no colour triple leaked in


def test_signature_uses_knobs_from_spec_rounding():
    spec, sig = _sig(GOOD, 1)
    k = K.knobs_from_spec(spec, CFG)
    assert sig == tuple(k[f] for f in K.SEMANTIC_SIGNATURE_FIELDS)
    assert K.signature_from_knobs(k) == sig


def test_direction9_signature_keeps_the_diagonal():
    spec, sig = _sig({**GOOD, "direction": "up_right"}, 1, vocab="direction9")
    assert sig[1] == "up_right"
    # the legacy vocabulary would have folded it onto an axis -- the buffer must
    # therefore be handed the configured vocabulary (test_semantic_buffer.py)
    assert K.semantic_signature(spec, CFG, "legacy")[1] in ("right", "up")
