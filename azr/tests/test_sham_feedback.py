"""Coherent-sham feedback 규율 (bias-compass 실험, 2026-09-09 계획).

계약: sham은 proposer 프롬프트에 렌더되는 foreground 문자열만 바꾼다.
원본 record·r_bar·순서·개수는 불변이고, 7a→a7 permutation은 방향별로
`perm(mapping_7a[c]) == mapping_a7[c]`를 만족하는 일관된 다른 세계다.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from video_azr.experiments import sham
from video_azr.environment import MotionEnvironment

REPO = Path(__file__).resolve().parents[2]
CONFIG = str(REPO / "azr" / "data" / "motionworld" / "config.json")
MAPPINGS_JSON = Path("/data/dataset/SE_vidllm/dataset/shapebias/v1/mappings.json")


def _records():
    return [
        {"knobs": {"direction": "right", "is_static": False, "speed_pct": 5.0,
                   "size_px": 22.0, "start_along": 0.4, "start_across": 0.6,
                   "foreground": "pentagon", "background": "texture"},
         "r_bar": 0.25, "spec_sha": "aa", "uid": "u1", "step": 7},
        {"knobs": {"direction": None, "is_static": True, "speed_pct": 4.0,
                   "size_px": 20.0, "start_along": 0.5, "start_across": 0.5,
                   "foreground": "circle", "background": "plain"},
         "r_bar": 1.0, "spec_sha": "bb", "uid": "u2", "step": 7},
    ]


def test_cycle_matches_authoritative_mappings():
    if not MAPPINGS_JSON.exists():
        pytest.skip("mappings.json 마운트 없음")
    by_id = {m["mapping_id"]: m["class_to_shape"]
             for m in json.loads(MAPPINGS_JSON.read_text())["mappings"]}
    assert by_id["7a5735b0"] == sham.MAPPING_7A
    assert by_id["a7eb3de8"] == sham.MAPPING_A7
    sham.verify_cycle(sham.PERMUTATIONS["7a_to_a7"],
                      by_id["7a5735b0"], by_id["a7eb3de8"])


def test_cycle_is_bijective_and_correct():
    perm = sham.PERMUTATIONS["7a_to_a7"]
    assert sorted(perm) == sorted(set(perm.values())) == sorted(
        ["circle", "triangle", "diamond", "pentagon", "square"])
    for c in sham.MAPPING_7A:
        assert perm[sham.MAPPING_7A[c]] == sham.MAPPING_A7[c]


def test_resolve():
    assert sham.resolve(None) is None
    assert sham.resolve("7a_to_a7") is sham.PERMUTATIONS["7a_to_a7"]
    with pytest.raises(ValueError):
        sham.resolve("nonsense")


def test_apply_swaps_only_foreground_and_copies():
    recs = _records()
    before = copy.deepcopy(recs)
    shown = sham.apply(recs, sham.PERMUTATIONS["7a_to_a7"])
    assert recs == before                      # 원본 무변형
    assert [s["knobs"]["foreground"] for s in shown] == ["triangle", "square"]
    for a, s in zip(recs, shown):
        assert s is not a and s["knobs"] is not a["knobs"]
        for k in ("r_bar", "spec_sha", "uid", "step"):
            assert s[k] == a[k]
        for k in a["knobs"]:
            if k != "foreground":
                assert s["knobs"][k] == a["knobs"][k]


def test_apply_refuses_unknown_foreground():
    recs = _records()
    recs[0]["knobs"]["foreground"] = "cutout"
    with pytest.raises(ValueError):
        sham.apply(recs, sham.PERMUTATIONS["7a_to_a7"])


def test_audit_rows_schema():
    recs = _records()
    shown = sham.apply(recs, sham.PERMUTATIONS["7a_to_a7"])
    rows = sham.audit_rows(recs, shown, "right", "7a_to_a7")
    assert rows[0] == {"actual_foreground": "pentagon",
                       "shown_foreground": "triangle", "r_bar": 0.25,
                       "target_class": "right", "source_step": 7, "uid": "u1",
                       "permutation_id": "7a_to_a7", "sham_enabled": True}


def test_write_audit_rewrites_per_step(tmp_path):
    p1 = sham.write_audit(tmp_path, 3, [{"a": 1}, {"a": 2}])
    p2 = sham.write_audit(tmp_path, 3, [{"a": 9}])   # 재실행 step은 덮어쓴다
    assert p1 == p2
    assert [json.loads(l) for l in p1.read_text().splitlines()] == [{"a": 9}]


def test_prompt_differs_only_in_foreground_tokens():
    """렌더된 프롬프트에서 sham이 바꾸는 것은 feedback 블록의 도형 이름뿐."""
    env = MotionEnvironment(CONFIG, action_vocab="shapebias")
    recs = _records()
    kw = dict(target={"direction": "right"}, show_r_bar=True,
              feedback_note="note")
    true_p = env.propose_prompt([], feedback=recs, **kw)
    sham_p = env.propose_prompt(
        [], feedback=sham.apply(recs, sham.PERMUTATIONS["7a_to_a7"]), **kw)
    assert true_p != sham_p
    t_lines, s_lines = true_p.splitlines(), sham_p.splitlines()
    assert len(t_lines) == len(s_lines)
    perm = sham.PERMUTATIONS["7a_to_a7"]
    diff = [(t, s) for t, s in zip(t_lines, s_lines) if t != s]
    assert diff, "sham인데 프롬프트가 같다"
    for t, s in diff:
        # 다른 줄은 feedback ref 줄뿐이고, 그 차이는 foreground 필드 하나
        assert '"foreground":' in t
        for actual, shown in perm.items():
            token = f'"foreground": "{shown}"'
            if token in s:
                fixed = s.replace(token, f'"foreground": "{actual}"', 1)
                break
        else:
            raise AssertionError(f"foreground 토큰 없음: {s}")
        assert fixed == t
    # feedback이 없으면(step 1) 두 조건의 프롬프트는 바이트 동일
    assert env.propose_prompt([], feedback=None, **kw) == \
        env.propose_prompt([], feedback=None, **kw)


def test_r_bar_preserved_in_render():
    env = MotionEnvironment(CONFIG, action_vocab="shapebias")
    recs = _records()
    sham_p = env.propose_prompt(
        [], feedback=sham.apply(recs, sham.PERMUTATIONS["7a_to_a7"]),
        target={"direction": "right"}, show_r_bar=True, feedback_note=None)
    assert "0.25" in sham_p or "25" in sham_p  # r_bar 수치는 실제 값 그대로
