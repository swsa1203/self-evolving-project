"""solver_samples: stratified, deterministic, off at zero, dense on the schedule."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_azr import samples
from video_azr.environment import MotionEnvironment

CONFIG_PATH = Path(__file__).resolve().parent.parent / "data" / "motionworld" / "config.json"
KNOBS = {"direction": "right", "speed_pct": 6.0, "size_px": 20.0, "start_along": 0.5,
         "start_across": 0.5, "foreground": "circle", "background": "plain", "is_static": False}


def _trainer(tmp_path, cot=True, **motion):
    env = MotionEnvironment(CONFIG_PATH, out_root=tmp_path / "render", solver_cot=cot)
    cfg = {"sample_responses": 8, "sample_responses_dense": 64, "sample_dense_every": 10, "seed": 0}
    cfg.update(motion)
    return SimpleNamespace(env=env, motion_cfg=cfg,
                           config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path))))


def _rows(env, n=40):
    p = env.parse_and_validate(json.dumps(KNOBS), seed=21)
    return env.build_solver_rows(p.spec, [], "u", n_mcq=n)


def test_stratified_indices_cover_every_grade_and_are_deterministic():
    grades = ["correct"] * 90 + ["wrong"] * 9 + ["parse_fail"] * 1
    idx = samples.stratified_indices(grades, 8, seed=3)
    assert len(idx) == 8 and len(set(idx)) == 8
    picked = {grades[i] for i in idx}
    assert picked == {"correct", "wrong", "parse_fail"}      # a 1%-rate failure is still shown
    assert idx == samples.stratified_indices(grades, 8, seed=3)
    assert idx != samples.stratified_indices(grades, 8, seed=4)
    assert samples.stratified_indices(grades, 0, seed=3) == []
    assert samples.stratified_indices([], 8, seed=3) == []
    assert len(samples.stratified_indices(["wrong"] * 3, 8, seed=1)) == 3   # never more than exist


def test_sample_size_follows_the_dense_schedule():
    cfg = {"sample_responses": 8, "sample_responses_dense": 64, "sample_dense_every": 10}
    assert samples.sample_size(cfg, 7) == 8
    assert samples.sample_size(cfg, 10) == 64
    assert samples.sample_size(cfg, 0) == 64                  # val_before_train step
    assert samples.sample_size({"sample_responses": 0}, 10) == 0
    assert samples.sample_size({"sample_responses": 8}, 10) == 8      # no schedule -> flat


def test_dump_writes_jsonl_with_reconstructable_records(tmp_path):
    tr = _trainer(tmp_path)
    rows = _rows(tr.env, 12)
    L = [r["answer_letter"] for r in rows]
    responses = [f"Left in frame 1; x grows.\n<answer>{L[i]}" if i % 3 else "no tag here"
                 for i in range(12)]
    grades = [tr.env.grade_row(r, s) for r, s in zip(rows, responses)]
    path = samples.dump(tr, "solve", 7, rows, responses, grades)
    assert path == tmp_path / "solver_samples" / "step0007.jsonl"
    recs = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(recs) == 8
    assert {r["grade"] for r in recs} >= {"correct", "parse_fail"}
    r = recs[0]
    assert r["stage"] == "solve" and r["step"] == 7 and r["qtype"] == "mcq"
    assert r["spec_sha"] and r["rotation"] is not None and r["response"]
    assert r["format"] in ("ok", "no_answer_tag")
    # val goes to its own file; a second dump appends rather than overwrites
    vpath = samples.dump(tr, "val", 0, rows, responses, grades)
    assert vpath.name == "val_step0000.jsonl"
    samples.dump(tr, "score", 7, rows, responses, grades)
    assert len(path.read_text().splitlines()) == 16


def test_dump_is_a_no_op_at_zero_and_in_direct_mode_still_records(tmp_path):
    tr = _trainer(tmp_path, sample_responses=0)
    rows = _rows(tr.env, 4)
    assert samples.dump(tr, "solve", 1, rows, ["A"] * 4, ["wrong"] * 4) is None
    assert not (tmp_path / "solver_samples").exists()
    tr = _trainer(tmp_path / "d", cot=False)
    rows = _rows(tr.env, 4)
    path = samples.dump(tr, "solve", 1, rows, [r["answer_letter"] for r in rows], ["correct"] * 4)
    rec = json.loads(path.read_text().splitlines()[0])
    assert rec["format"] == "n/a" and rec["extracted"] == rec["answer_letter"]
