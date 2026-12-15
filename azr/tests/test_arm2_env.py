"""ARM2 prompt-comparison: environment-level guarantees.

Byte-identity of the Original prompt, the feedback block's exact rendering,
the shapebias_sft solver format, and the mapping-locked seed set.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from motionworld import prompts as P
from motionworld import qa

from video_azr.environment import (
    ALL_CLASSES,
    MotionEnvironment,
    sft_solver_prompt_text,
    solver_system_prompt_for,
    target_dict_for_class,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG = str(REPO / "azr" / "data" / "motionworld" / "config.json")
MAPPING = {"right": "circle", "left": "triangle", "up": "diamond",
           "down": "pentagon", "does_not_move": "square"}

REFS = [
    {"knobs": {"direction": "right", "speed_pct": 4.0, "size_px": 20.0,
               "start_along": 0.25, "start_across": 0.5,
               "foreground": "circle", "background": "plain",
               "is_static": False}, "r_bar": 0.5},
    {"knobs": {"direction": None, "speed_pct": 3.5, "size_px": 24.0,
               "start_along": 0.5, "start_across": 0.3,
               "foreground": "pentagon", "background": "texture",
               "is_static": True}, "r_bar": None},
]

#: sha256 of propose_prompt computed on the PRE-experiment code (2026-08-30,
#: before feedback/feedback_note existed). If any of these move, the Original
#: arm is no longer a faithful reproduction of the existing ARM2 prompt.
GOLDEN = {
    ("left", False): "1e24cb4ccd2d2b6801174b5677c3bffa8c52092223f702be78e9813d768991e5",
    ("left", True): "3f0d96be2cb166b7bdf121f58cd3cf4c941fca3fb488ec09406a1d8056ec9680",
    ("does_not_move", False): "e25e981f5ea9823a91d1a2d128591898904f7b790d5e756cecca2e45ce93c1bf",
    ("does_not_move", True): "439c61bc6f78f324397794042d693a46f4e0c868c2310c80246f6b036e5581b2",
}
GOLDEN_LEGACY_FREE = "4eb25a277d2789f62d9c100c2ed973abbf25c7b73ca3b1498969153b8a08fda8"


@pytest.fixture(scope="module")
def env():
    return MotionEnvironment(CONFIG, action_vocab="shapebias")


@pytest.fixture(scope="module")
def sft_env():
    return MotionEnvironment(CONFIG, action_vocab="shapebias",
                             solver_prompt_format="shapebias_sft",
                             n_mcq_rollouts=1)


# --------------------------------------------------------- prompt identity


def test_arm2_original_prompt_golden(env):
    for (cls, show), want in GOLDEN.items():
        p = env.propose_prompt(REFS, None, target=target_dict_for_class(cls),
                               show_r_bar=show)
        assert hashlib.sha256(p.encode()).hexdigest() == want, (cls, show)
    legacy = MotionEnvironment(CONFIG)
    p = legacy.propose_prompt(REFS, None)
    assert hashlib.sha256(p.encode()).hexdigest() == GOLDEN_LEGACY_FREE


def test_prompt_unchanged_when_feedback_none(env):
    a = env.propose_prompt(REFS, None, target=target_dict_for_class("up"),
                           show_r_bar=False)
    b = env.propose_prompt(REFS, None, target=target_dict_for_class("up"),
                           show_r_bar=False, feedback=None, feedback_note=None)
    assert a == b


# --------------------------------------------------------- feedback block


FEEDBACK = [
    {"knobs": {"direction": "up", "speed_pct": 6.123, "size_px": 17.0,
               "start_along": 0.9, "start_across": 0.1,
               "foreground": "diamond", "background": "plain",
               "is_static": False}, "r_bar": 0.125},
]


def test_feedback_replaces_refs_and_forces_rates(env):
    p = env.propose_prompt(REFS, None, target=target_dict_for_class("up"),
                           show_r_bar=False, feedback=FEEDBACK)
    assert P._FEEDBACK_HEADING in p
    assert "Here are videos that have already been tried" not in p
    assert "6.123" in p                       # feedback knobs shown
    assert "solver success rate: 0.12" in p   # rate forced despite show_r_bar=False
    assert "3.5" not in p                     # the buffer refs are gone


def test_feedback_block_is_exactly_format_refs(env):
    """집계 통계·히스토그램이 절대 끼어들 수 없다: 블록은 _format_refs 출력
    그대로여야 한다."""
    p = env.propose_prompt(REFS, None, target=target_dict_for_class("up"),
                           show_r_bar=False, feedback=FEEDBACK)
    assert P._format_refs(FEEDBACK, show_r_bar=True) in p


def test_feedback_note_placement(env):
    p = env.propose_prompt(REFS, None, target=target_dict_for_class("up"),
                           show_r_bar=False, feedback=FEEDBACK,
                           feedback_note=P.FEEDBACK_NOTE_BIAS_GIVEN)
    i_block = p.index("solver success rate")
    i_note = p.index(P.FEEDBACK_NOTE_BIAS_GIVEN)
    i_difficulty = p.index("Design a new video")
    assert i_block < i_note < i_difficulty


def test_nofeedback_note_renders_with_refs_block(env):
    """step 1(무feedback)의 arm 3/4: refs 블록 + 무feedback 변형 note."""
    p = env.propose_prompt(REFS, None, target=target_dict_for_class("up"),
                           show_r_bar=False, feedback=None,
                           feedback_note=P.NOFEEDBACK_NOTE_FIND_BIAS)
    assert "Here are videos that have already been tried" in p
    assert P.NOFEEDBACK_NOTE_FIND_BIAS in p
    assert P._FEEDBACK_HEADING not in p


# ------------------------------------------------------ shapebias_sft rows


def _spec(env, cls="left", shape="triangle"):
    from motionworld.knobs import spec_from_knobs
    static = cls == "does_not_move"
    return spec_from_knobs(
        {"direction": None if static else cls, "is_static": static,
         "speed_pct": 4.0, "size_px": 20.0, "start_along": 0.25,
         "start_across": 0.5, "foreground": shape, "background": "plain"},
        seed=7, cfg=env.cfg, render=env.render_spec,
        foregrounds=env.foregrounds)


def test_sft_rows_fixed_letter_and_prompt(sft_env):
    spec = _spec(sft_env, "left")
    rows = sft_env.build_solver_rows(spec, ["/tmp/f.png"] * 8, "uid-1",
                                     n_mcq=3)
    assert len(rows) == 3
    for r in rows:
        assert r["format"] == "shapebias_sft"
        assert r["rotation"] == 0
        assert r["answer_letter"] == "B"          # LABELS order: left -> B
        assert r["prompt_text"] == sft_solver_prompt_text()
    # answer_letter is a pure function of the label
    spec_static = _spec(sft_env, "does_not_move", "square")
    r = sft_env.build_solver_rows(spec_static, ["/tmp/f.png"] * 8, "uid-2",
                                  n_mcq=1)[0]
    assert r["answer_letter"] == "E"


def test_sft_grading(sft_env):
    spec = _spec(sft_env, "left")
    row = sft_env.build_solver_rows(spec, ["/tmp/f.png"] * 8, "uid-3",
                                    n_mcq=1)[0]
    assert sft_env.grade_row(row, "B") == "correct"
    assert sft_env.grade_row(row, "b.") == "correct"
    assert sft_env.grade_row(row, "A") == "wrong"
    assert sft_env.grade_row(row, "") == "parse_fail"
    assert sft_env.grade_row(row, "It moves left") == "parse_fail"
    assert sft_env.grade_row(row, "<think>B or A</think>B") == "correct"


def test_legacy_rows_unchanged_by_default(env):
    spec = _spec(env, "left")
    rows = env.build_solver_rows(spec, ["/tmp/f.png"] * 8, "uid-4", n_mcq=5)
    assert all("format" not in r for r in rows)
    assert sorted(r["rotation"] for r in rows) == [0, 1, 2, 3, 4]


def test_bad_solver_prompt_format_rejected():
    with pytest.raises(ValueError):
        MotionEnvironment(CONFIG, solver_prompt_format="nope")


# ------------------------------------------------- mapping-locked seed set


def test_mapping_locked_seed_specs_have_zero_conflicts():
    env = MotionEnvironment(CONFIG, action_vocab="shapebias",
                            seed_foreground_by_class=MAPPING)
    from motionworld.knobs import knobs_from_spec
    specs = env.seed_specs(25, seed=0)
    assert len(specs) == 25
    for s in specs:
        cls = qa.answer_label(s, env.cfg)
        assert knobs_from_spec(s)["foreground"] == MAPPING[cls]
    # every class present (round-robin)
    assert {qa.answer_label(s, env.cfg) for s in specs} == set(ALL_CLASSES)


def test_seed_mapping_validation():
    with pytest.raises(ValueError):        # value outside the vocab
        MotionEnvironment(CONFIG, action_vocab="shapebias",
                          seed_foreground_by_class={**MAPPING,
                                                    "left": "cutout"})
    with pytest.raises(ValueError):        # missing class
        MotionEnvironment(CONFIG, action_vocab="shapebias",
                          seed_foreground_by_class={"left": "triangle"})
