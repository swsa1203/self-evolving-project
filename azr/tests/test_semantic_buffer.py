"""Semantic (design-level) buffer: vocab-aware vectors, signature index,
signature-uniform reference sampling, r_bar aggregation, class isolation,
checkpoint compatibility and the capacity check. No ray: the actor is driven
through its undecorated class (MotionBufferActor.__ray_actor_class__), which is
the same method code the Ray actor runs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from motionworld import knobs as K
from motionworld.buffer import Buffer, aggregate_r_bar
from motionworld.config import load_config
from motionworld.spec import spec_sha256

from video_azr.buffer import (
    ALL_CLASSES,
    MotionBufferActor,
    check_buffer_capacity,
    resolve_reference_sampling,
    select_solve_records,
    semantic_batch_metrics,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "azr" / "data" / "motionworld" / "config.json"
CFG = load_config(CONFIG_PATH)
SB = K.FOREGROUND_VOCABS["shapebias"]
Actor = MotionBufferActor.__ray_actor_class__

BASE = {"direction": "right", "speed_pct": 5.0, "size_px": 20.0,
        "start_along": 0.5, "start_across": 0.5, "foreground": "circle",
        "background": "plain", "is_static": False}
CLASS_KNOBS = {
    "right": {**BASE, "direction": "right"},
    "left": {**BASE, "direction": "left"},
    "up": {**BASE, "direction": "up"},
    "down": {**BASE, "direction": "down"},
    "does_not_move": {**BASE, "direction": None, "is_static": True},
}


def mk(knobs, seed, vocab="legacy", fgs=SB):
    return K.spec_from_knobs(knobs, seed=seed, cfg=CFG, foregrounds=fgs,
                             direction_vocab=vocab)


def sb_buffer(**kw) -> Buffer:
    return Buffer(CFG, foregrounds=SB, **kw)


# ------------------------------------------------------------ vocab vectors


def test_diamond_and_pentagon_are_distinct_one_hots_under_shapebias():
    buf = sb_buffer()
    va = buf._vector_of(mk({**BASE, "foreground": "diamond"}, 1))
    vb = buf._vector_of(mk({**BASE, "foreground": "pentagon"}, 1))
    assert not np.allclose(va, vb)
    # and under the LEGACY vocab (the pre-fix behaviour) they were the same point
    legacy = Buffer(CFG)
    assert np.allclose(legacy._vector_of(mk({**BASE, "foreground": "diamond"}, 1)),
                       legacy._vector_of(mk({**BASE, "foreground": "pentagon"}, 1)))


def test_legacy_default_vector_is_unchanged():
    buf = Buffer(CFG)
    spec = mk(BASE, 1)
    assert np.allclose(buf._vector_of(spec), K.knob_vector(spec, CFG))


def test_direction9_directions_are_distinct():
    buf = Buffer(CFG, foregrounds=K.FOREGROUND_VOCABS["shape9"], direction_vocab="direction9")
    vecs = [buf._vector_of(mk({**BASE, "direction": d}, 1, vocab="direction9",
                              fgs=K.FOREGROUND_VOCABS["shape9"]))
            for d in K.DIRECTION_VOCABS["direction9"]]
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            assert not np.allclose(vecs[i], vecs[j]), (i, j)
    # stored knobs keep the diagonal too
    rec = buf.add(mk({**BASE, "direction": "up_right"}, 1, vocab="direction9",
                     fgs=K.FOREGROUND_VOCABS["shape9"]), None, 0)
    assert rec.knobs["direction"] == "up_right"


def test_same_vocab_vector_after_add_load_extend(tmp_path):
    buf = sb_buffer()
    specs = [mk({**BASE, "foreground": f}, 1) for f in ("diamond", "pentagon", "circle")]
    for s in specs:
        buf.add(s, 0.5, 1)
    added = {sha: v.copy() for sha, v in buf._vectors.items()}
    path = buf.save(tmp_path / "b.json")
    loaded = Buffer.load(path, CFG, foregrounds=SB)
    assert all(np.allclose(loaded._vectors[k], v) for k, v in added.items())
    ext = sb_buffer()
    ext.extend(buf.records)
    assert all(np.allclose(ext._vectors[k], v) for k, v in added.items())
    # vectors are consistent with nearest_distance on the same vocab
    assert loaded.nearest_distance(specs[0]) == pytest.approx(min(
        float(np.linalg.norm(added[spec_sha256(specs[0])] - added[spec_sha256(s)]))
        for s in specs[1:]))


# --------------------------------------------------------- semantic index


def test_index_groups_seeds_of_one_design_and_survives_eviction():
    buf = sb_buffer()
    for seed in range(5):
        buf.add(mk(BASE, seed), 0.5, 1)
    buf.add(mk({**BASE, "foreground": "diamond"}, 1), 0.25, 1)
    assert len(buf) == 6 and buf.n_signatures == 2
    sig = buf.signature_of(mk(BASE, 99))
    assert buf.has_signature(sig) and buf.signature_multiplicities()[sig] == 5
    buf.MAX_RECORDS = 2
    buf.add(mk({**BASE, "foreground": "pentagon"}, 1), 0.1, 2)   # evicts 5 oldest
    assert len(buf) == 2
    assert buf.n_signatures == 2 and not buf.has_signature(sig)


def test_index_rebuilt_on_load_of_a_legacy_checkpoint(tmp_path):
    """A buffer written before the index existed: flat records, no signature
    data, knobs possibly absent -- loads, and the index is derived."""
    specs = [mk(BASE, s) for s in range(3)] + [mk({**BASE, "foreground": "diamond"}, 1)]
    payload = {"buffer_version": 1, "records": [
        {"spec_sha": spec_sha256(s), "spec": s.to_dict(), "r_bar": None, "step": 0}
        for s in specs]}                       # no 'knobs' key at all
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(payload))
    buf = Buffer.load(p, CFG, foregrounds=SB)
    assert len(buf) == 4 and buf.n_signatures == 2
    assert buf.signature_multiplicities()[buf.signature_of(specs[0])] == 3


# --------------------------------------------------- semantic sampling


def test_record_count_does_not_dominate_signature_choice():
    buf = sb_buffer()
    for seed in range(100):
        buf.add(mk(BASE, seed), 1.0, 1)                 # design A x100
    buf.add(mk({**BASE, "foreground": "diamond"}, 1), 0.5, 1)   # design B x1
    picks = Counter()
    for s in range(400):
        refs = buf.sample_refs_semantic(1, np.random.default_rng(s))
        picks[refs[0]["knobs"]["foreground"]] += 1
    assert 150 < picks["circle"] < 250 and 150 < picks["diamond"] < 250, picks
    # record-uniform (legacy) is dominated by the 100 copies -- the contrast
    legacy = Counter(buf.sample_refs(1, np.random.default_rng(s))[0]["knobs"]["foreground"]
                     for s in range(400))
    assert legacy["circle"] > 380


def test_without_replacement_and_no_padding():
    buf = sb_buffer()
    for f in ("circle", "diamond", "pentagon"):
        for seed in range(3):
            buf.add(mk({**BASE, "foreground": f}, seed), 0.5, 1)
    for s in range(20):
        refs = buf.sample_refs_semantic(3, np.random.default_rng(s))
        sigs = [tuple(r["semantic_signature"]) for r in refs]
        assert len(sigs) == 3 and len(set(sigs)) == 3         # without replacement
    refs = buf.sample_refs_semantic(6, np.random.default_rng(0))
    assert len(refs) == 3                                     # 3 designs -> 3, not 6
    assert len({tuple(r["semantic_signature"]) for r in refs}) == 3
    assert all(r["variant_count"] == 3 for r in refs)


def test_r_bar_aggregation_skips_seeds_and_is_none_when_all_seeds():
    assert aggregate_r_bar([None, 0.5, 1.0]) == pytest.approx(0.75)
    assert aggregate_r_bar([None, None]) is None
    assert aggregate_r_bar([]) is None
    buf = sb_buffer()
    buf.add(mk(BASE, 0), None, 0)       # seed
    buf.add(mk(BASE, 1), 0.25, 1)
    buf.add(mk(BASE, 2), 0.75, 2)
    [ref] = buf.sample_refs_semantic(1, np.random.default_rng(0))
    assert ref["r_bar"] == pytest.approx(0.5) and ref["variant_count"] == 3
    only_seeds = sb_buffer()
    only_seeds.add(mk(BASE, 0), None, 0)
    only_seeds.add(mk(BASE, 1), None, 0)
    assert only_seeds.sample_refs_semantic(1, np.random.default_rng(0))[0]["r_bar"] is None


def test_reference_is_canonical_knobs_with_a_deterministic_representative_sha():
    buf = sb_buffer()
    specs = [mk(BASE, s) for s in range(4)]
    for s in specs:
        buf.add(s, 0.5, 1)
    [ref] = buf.sample_refs_semantic(1, np.random.default_rng(0))
    assert ref["knobs"] == K.knobs_from_spec(specs[0], CFG)
    assert ref["spec_sha"] == min(spec_sha256(s) for s in specs)
    assert set(ref) == {"spec_sha", "knobs", "r_bar", "variant_count", "semantic_signature"}
    # what the prompt renders is knobs + r_bar only (variant_count never appears)
    from motionworld.prompts import _format_refs
    txt = _format_refs([ref])
    assert "variant" not in txt and "signature" not in txt


# ------------------------------------------------------------ the actor


def _seeded_actor(**kw):
    a = Actor(str(CONFIG_PATH), max_size=20480, per_class=True, classes=ALL_CLASSES,
              foregrounds=SB, **kw)
    a.seed([mk(k, s).to_dict() for k in CLASS_KNOBS.values() for s in range(2)])
    return a


def test_actor_semantic_refs_stay_in_class_and_never_cross_class_fallback():
    a = _seeded_actor(ref_strategy="semantic_uniform", cross_class_fallback=False)
    for cls in ALL_CLASSES:
        refs = a.sample_refs(6, seed=1, cls=cls)
        assert len(refs) == 1                     # one design per class in the seed set
        k = refs[0]["knobs"]
        assert ("does_not_move" if k["is_static"] else k["direction"]) == cls
        assert refs[0]["variant_count"] == 2 and refs[0]["r_bar"] is None
    # empty class bucket -> error, not another class's references
    empty = Actor(str(CONFIG_PATH), max_size=20480, per_class=True, classes=ALL_CLASSES,
                  foregrounds=SB, ref_strategy="semantic_uniform", cross_class_fallback=False)
    empty.seed([mk(CLASS_KNOBS["right"], 0).to_dict()])
    with pytest.raises(RuntimeError, match="bucket for class 'up' is empty"):
        empty.sample_refs(6, seed=1, cls="up")
    assert empty.fallback_counts()["refs"] == {}


def test_actor_legacy_fallback_still_borrows_and_counts():
    a = Actor(str(CONFIG_PATH), max_size=2048, per_class=True, classes=ALL_CLASSES)
    a.seed([mk(CLASS_KNOBS["right"], 0).to_dict()])
    refs = a.sample_refs(2, seed=1, cls="up")          # record_uniform + fallback
    assert len(refs) == 1
    assert a.fallback_counts()["refs"] == {"up": 1}


def test_actor_checkpoint_round_trip_rebuilds_index_and_vectors():
    a = _seeded_actor(ref_strategy="semantic_uniform", cross_class_fallback=False)
    a.add_batch([(mk({**CLASS_KNOBS["right"], "foreground": "diamond"}, 7).to_dict(), 0.5, 3)])
    state = json.loads(json.dumps(a.state_dict()))      # what motion_buffer.json holds
    assert set(state) == {"records"}                    # format unchanged
    b = Actor(str(CONFIG_PATH), max_size=20480, per_class=True, classes=ALL_CLASSES,
              foregrounds=SB, ref_strategy="semantic_uniform", cross_class_fallback=False)
    assert b.load_state_dict(state) == a.size()
    assert b.n_signatures() == a.n_signatures()
    assert b.n_signatures()["right"] == 2
    assert sorted(b.nearest_distances()) == pytest.approx(sorted(a.nearest_distances()))
    # legacy-format state (no knobs, written by the pre-index actor) loads too
    for d in state["records"]:
        d.pop("knobs", None)
    c = Actor(str(CONFIG_PATH), max_size=20480, per_class=True, classes=ALL_CLASSES)
    assert c.load_state_dict(state) == a.size()


def test_actor_batch_stats():
    a = _seeded_actor(ref_strategy="semantic_uniform", cross_class_fallback=False)
    batch = [mk(CLASS_KNOBS["right"], 50).to_dict(),                       # repeat design
             mk({**CLASS_KNOBS["right"], "foreground": "diamond"}, 1).to_dict(),
             mk({**CLASS_KNOBS["right"], "foreground": "diamond"}, 2).to_dict()]
    st = a.semantic_batch_stats(batch)
    assert st == {"n": 3, "unique_count": 2, "repeat_count": 1, "seen_before_count": 1}
    sm = a.signature_multiplicities(batch)
    assert sm == {"n": 3, "unique_count": 2, "max_multiplicity": 2}
    assert a.semantic_batch_stats([]) == {"n": 0, "unique_count": 0, "repeat_count": 0,
                                          "seen_before_count": 0}
    assert semantic_batch_metrics(a.semantic_batch_stats([])) == {
        "motion/semantic_unique_count": 0.0, "motion/semantic_unique_ratio": 0.0,
        "motion/semantic_repeat_ratio": 0.0, "motion/semantic_seen_before_ratio": 0.0}


def test_metric_1_new_design_repeated_32_times_is_within_batch_repeat_not_seen_before():
    a = _seeded_actor(ref_strategy="semantic_uniform", cross_class_fallback=False)
    new_design = {**CLASS_KNOBS["right"], "foreground": "pentagon", "size_px": 22.0}
    batch = [mk(new_design, 500 + i).to_dict() for i in range(32)]   # 32 seeds, one design
    st = a.semantic_batch_stats(batch)
    assert st == {"n": 32, "unique_count": 1, "repeat_count": 31, "seen_before_count": 0}
    m = semantic_batch_metrics(st)
    assert m["motion/semantic_unique_ratio"] == pytest.approx(1 / 32)
    assert m["motion/semantic_repeat_ratio"] == pytest.approx(31 / 32)
    assert m["motion/semantic_seen_before_ratio"] == 0.0


def test_metric_2_seen_before_design_twice_plus_new_design():
    a = _seeded_actor(ref_strategy="semantic_uniform", cross_class_fallback=False)
    seen_a = CLASS_KNOBS["right"]                                   # already seeded
    new_b = {**CLASS_KNOBS["right"], "foreground": "diamond"}
    batch = [mk(seen_a, 900).to_dict(), mk(seen_a, 901).to_dict(), mk(new_b, 1).to_dict()]
    st = a.semantic_batch_stats(batch)
    assert st == {"n": 3, "unique_count": 2, "repeat_count": 1, "seen_before_count": 2}
    m = semantic_batch_metrics(st)
    assert m["motion/semantic_unique_ratio"] == pytest.approx(2 / 3)
    assert m["motion/semantic_repeat_ratio"] == pytest.approx(1 / 3)
    assert m["motion/semantic_seen_before_ratio"] == pytest.approx(2 / 3)
    assert set(m) == {"motion/semantic_unique_count", "motion/semantic_unique_ratio",
                      "motion/semantic_repeat_ratio", "motion/semantic_seen_before_ratio"}


# --------------------------------- Direction9 checkpoint written under legacy knobs


D9 = K.FOREGROUND_VOCABS["shape9"]


def _legacy_knobs_record(spec, r_bar=None, step=0):
    """What a pre-fix (legacy-vocab) actor would have stored for this spec."""
    legacy = K.knobs_from_spec(spec, CFG, "legacy")          # diagonal folded onto an axis
    assert legacy["direction"] in ("right", "up")
    return {"spec_sha": spec_sha256(spec), "spec": spec.to_dict(), "r_bar": r_bar,
            "step": step, "knobs": legacy}


def test_direction9_reference_knobs_are_canonicalized_on_load(tmp_path):
    specs = [mk({**BASE, "direction": "up_right"}, s, vocab="direction9", fgs=D9)
             for s in range(3)]
    payload = {"buffer_version": 1,
               "records": [_legacy_knobs_record(sp, r_bar=0.5) for sp in specs]}
    path = tmp_path / "old_d9.json"
    path.write_text(json.dumps(payload))
    buf = Buffer.load(path, CFG, foregrounds=D9, direction_vocab="direction9")
    assert len(buf) == 3 and buf.n_signatures == 1
    sig = buf.signature_of(specs[0])
    assert sig[1] == "up_right"
    [ref] = buf.sample_refs_semantic(1, np.random.default_rng(0))
    assert ref["knobs"]["direction"] == "up_right"                 # not the stored 'right'/'up'
    assert K.signature_from_knobs(ref["knobs"]) == tuple(ref["semantic_signature"])
    assert ref["variant_count"] == 3 and ref["r_bar"] == pytest.approx(0.5)
    # the stored record itself is untouched and the on-disk format is the same
    assert buf.records[0].knobs["direction"] in ("right", "up")
    assert json.loads(path.read_text()).keys() == {"buffer_version", "records"}
    assert set(buf.records[0].to_dict()) == {"spec_sha", "spec", "r_bar", "step", "knobs"}


def test_direction9_union_fallback_reference_is_canonical_too():
    """The counted cross-class fallback path builds references from the merged
    pool; it must canonicalize under the current vocab as well."""
    d9_classes = tuple(K.DIRECTION_VOCABS["direction9"]) + ("does_not_move",)
    a = Actor(str(CONFIG_PATH), max_size=20480, per_class=True, classes=d9_classes,
              direction_vocab="direction9", foregrounds=D9,
              ref_strategy="semantic_uniform", cross_class_fallback=True)
    specs = [mk({**BASE, "direction": "up_right"}, s, vocab="direction9", fgs=D9)
             for s in range(2)]
    a.load_state_dict({"records": [_legacy_knobs_record(sp) for sp in specs]})
    refs = a.sample_refs(3, seed=0, cls="down_left")     # empty bucket -> union fallback
    assert len(refs) == 1
    assert refs[0]["knobs"]["direction"] == "up_right"
    assert K.signature_from_knobs(refs[0]["knobs"]) == tuple(refs[0]["semantic_signature"])
    assert a.fallback_counts()["refs"] == {"down_left": 1}
    # and every reference from the in-class path satisfies the same invariant
    for r in a.sample_refs(3, seed=1, cls="up_right"):
        assert K.signature_from_knobs(r["knobs"]) == tuple(r["semantic_signature"])


# ------------------------------------------------------------- capacity


def test_quota_and_expected_records_for_the_corrected_preset():
    cap = check_buffer_capacity(20480, 5, n_seed_total=640, proposals_per_step=160,
                                total_steps=100)
    assert cap["quota_per_bucket"] == 4096
    assert cap["expected_per_bucket"] == 128 + 32 * 100 == 3328
    assert cap["ok"]
    small = check_buffer_capacity(2048, 5, 640, 160, 100)
    assert small["quota_per_bucket"] == 409 and not small["ok"]


def test_hundred_step_history_fits_without_eviction():
    a = Actor(str(CONFIG_PATH), max_size=20480, per_class=True, classes=ALL_CLASSES,
              foregrounds=SB, ref_strategy="semantic_uniform", cross_class_fallback=False)
    # 128 seeds + 32 x 100 proposals for ONE class, all distinct clips
    k = CLASS_KNOBS["right"]
    a.seed([mk(k, s).to_dict() for s in range(128)])
    for step in range(1, 101):
        a.add_batch([(mk(k, 1000 + step * 32 + i).to_dict(), 1.0, step) for i in range(32)])
    assert a.sizes()["right"] == 3328
    # the oldest records (the seeds) are still there
    assert sum(1 for r in a._buffers["right"].records if r.step == 0) == 128


def test_solver_max_new_unchanged_by_the_new_buffer():
    buf = sb_buffer()
    for s in range(10):
        buf.add(mk(BASE, s), None, 0)
    for s in range(4):
        buf.add(mk({**BASE, "foreground": "diamond"}, s), 0.5, 4)
    picked = select_solve_records(buf.records, 4, current_step=5, strategy="max_new",
                                  window=1, rng=np.random.default_rng(0))
    assert all(r.step == 4 for r in picked)


# ------------------------------------------------------------- config pins


def test_reference_sampling_resolver_defaults_and_validation():
    assert resolve_reference_sampling(OmegaConf.create({})) == {
        "strategy": "record_uniform", "aggregate_r_bar": "mean",
        "sample_without_replacement": True, "cross_class_fallback": True}
    cfg = OmegaConf.load(REPO / "azr/video_azr/configs/video_azr_trainer.yaml")["motion"]
    assert resolve_reference_sampling(cfg)["strategy"] == "record_uniform"   # yaml default = legacy
    assert cfg["strict_knob_schema"] is False
    assert dict(cfg["diversity_metrics"]) == {"vocab_aware": False, "semantic_signature": False,
                                              "continuous_bins": None,
                                              "log_solver_batch_signatures": False}
    for bad in ({"reference_sampling": {"strategy": "uniform"}},
                {"reference_sampling": {"aggregate_r_bar": "max"}},
                {"reference_sampling": {"sample_without_replacement": False}},
                {"reference_sampling": {"cross_class_fallback": "no"}},
                {"reference_sampling": {"strateg": "semantic_uniform"}}):
        with pytest.raises(ValueError):
            resolve_reference_sampling(OmegaConf.create(bad))
