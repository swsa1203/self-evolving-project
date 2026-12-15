"""S0 CPU tests for the MotionEnvironment adapter (no GPU, no ray, no verl).

Run from the repo root:
    pytest azr/tests/test_motion_env.py  (paths come from the root pytest.ini)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

VIDEO_AZR_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = VIDEO_AZR_ROOT / "data" / "motionworld" / "config.json"
ASSET_ROOT = VIDEO_AZR_ROOT / "data" / "motionworld" / "assets"
EVAL_SPECS = VIDEO_AZR_ROOT / "data" / "motionworld" / "eval_specs.json"

import motionworld.prompts as P                                        # noqa: E402
from video_azr.environment import MotionEnvironment, MotionProposal    # noqa: E402
from video_azr.generation import messages_for_solver_row               # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    return MotionEnvironment(
        CONFIG_PATH,
        asset_root=ASSET_ROOT if ASSET_ROOT.exists() else None,
        out_root=tmp_path_factory.mktemp("render"),
    )


# motionworld coord system: start_along/start_across are fractions in [0,1]
# mapped into the legal on-screen interval (a value outside [0,1] runs off-screen).
GOOD_KNOBS = {"direction": "right", "speed_pct": 6.0, "size_px": 20.0,
              "start_along": 0.5, "start_across": 0.5, "foreground": "circle",
              "background": "plain", "is_static": False}


def _raw(knobs: dict) -> str:
    return json.dumps(knobs)


# ---------------------------------------------------------------- gate A/B


def test_gate_a_no_json(env):
    p = env.parse_and_validate("the object moves right", seed=1)
    assert p.outcome == "parse_fail"


def test_gate_a_missing_knobs(env):
    p = env.parse_and_validate('{"direction": "right"}', seed=1)
    assert p.outcome == "parse_fail"


def test_gate_a_bad_direction(env):
    bad = {**GOOD_KNOBS, "direction": "northwest"}
    p = env.parse_and_validate(_raw(bad), seed=1)
    assert p.outcome == "parse_fail"


@pytest.mark.parametrize("bad_value", [
    {"x": 1, "y": 0},            # dict: 실측 크래시 원인 (잡 181770, unhashable)
    ["right"],                   # list
    123,                         # 숫자
])
def test_gate_a_wrong_type_never_crashes(env, bad_value):
    """스키마와 타입이 다른 값도 gate A로 떨어질 뿐, 예외로 런을 죽이지 않는다.

    0.8B가 direction을 dict로 내보내 knobs.py의 `direction not in _DIR_VEC`가
    TypeError로 터지면서 학습 런 전체가 죽었다 (2026-08-08). 제안 하나의
    형식 오류는 반드시 -1.0 보상으로 흡수되어야 한다.
    """
    bad = {**GOOD_KNOBS, "direction": bad_value}
    p = env.parse_and_validate(_raw(bad), seed=1)
    assert p.outcome == "parse_fail"


def test_gate_a_wrong_type_numeric_knob(env):
    """숫자여야 할 knob이 dict여도 마찬가지."""
    bad = {**GOOD_KNOBS, "speed_pct": {"value": 5}}
    p = env.parse_and_validate(_raw(bad), seed=1)
    assert p.outcome == "parse_fail"


def test_gate_b_out_of_bounds(env):
    # a start fraction outside [0,1] is deliberately not clamped -> off-screen
    bad = {**GOOD_KNOBS, "start_along": 1.6}
    p = env.parse_and_validate(_raw(bad), seed=1)
    assert p.outcome == "rejected"
    assert "bound" in p.reasons


def test_gate_b_speed(env):
    bad = {**GOOD_KNOBS, "speed_pct": 20.0}  # above the 3-7% band
    p = env.parse_and_validate(_raw(bad), seed=1)
    assert p.outcome == "rejected"
    assert "speed" in p.reasons or "bound" in p.reasons


def test_scored_moving_and_static(env):
    # the proposer picks its own class: both a mover and a static clip score
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=1)
    assert p.outcome == "scored" and p.spec is not None
    static = {**GOOD_KNOBS, "direction": None, "is_static": True}
    p2 = env.parse_and_validate(_raw(static), seed=2)
    assert p2.outcome == "scored"


# ------------------------------------------------------------------ render


def test_render_deterministic(env):
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=7)
    assert p.outcome == "scored"
    paths_a = env.render(p.spec, step=1)
    assert len(paths_a) == 8
    blobs_a = [Path(fp).read_bytes() for fp in paths_a]
    env.cleanup_renders(current_step=100, keep_last_steps=1)  # wipe step 1
    paths_b = env.render(p.spec, step=2)
    blobs_b = [Path(fp).read_bytes() for fp in paths_b]
    assert blobs_a == blobs_b  # byte-identical re-render


def test_render_frame_cache(env):
    # same spec rendered again -> cached paths, no new step directory
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=13)
    paths_a = env.render(p.spec, step=6)
    paths_b = env.render(p.spec, step=7)          # cache hit: step-6 paths
    assert paths_a == paths_b
    assert not (env.out_root / "step0007").exists()
    # stale cache (files deleted) falls back to a fresh render
    env.cleanup_renders(current_step=100, keep_last_steps=1)
    paths_c = env.render(p.spec, step=8)
    assert paths_c != paths_a
    assert all(Path(fp).exists() for fp in paths_c)


# ----------------------------------------------------------- rows + grading


def test_solver_rows_and_grading(env):
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=9)
    frames = env.render(p.spec, step=3)
    rows = env.build_solver_rows(p.spec, frames, "uid-1", n_open=1)
    assert len(rows) == 11                       # 10 MCQ + 1 explicit open
    assert sum(1 for r in rows if r["qtype"] == "mcq") == 10
    rotations = [r["rotation"] for r in rows if r["qtype"] == "mcq"]
    assert sorted(set(rotations)) == [0, 1, 2, 3, 4]  # all 5 rotations covered
    assert all(r["answer_label"] == "right" for r in rows)

    mcq_row = rows[0]
    # the correct letter for this rotation is embedded in the prompt options
    from motionworld import qa
    mcq_q, open_q = env._questions["uid-1"]
    letter = mcq_q.answer_letter(mcq_row["rotation"])
    assert env.grade_row(mcq_row, letter) == "correct"
    wrong_letter = "A" if letter != "A" else "B"
    assert env.grade_row(mcq_row, wrong_letter) == "wrong"
    assert env.grade_row(mcq_row, "no idea, sorry!") == "parse_fail"

    open_row = rows[-1]
    assert env.grade_row(open_row, "It moves to the right.") == "correct"
    assert env.grade_row(open_row, "It moves to the left.") == "wrong"


def test_solver_rows_count_override(env):
    # the proposer-scoring pass may run fewer rollouts than training
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=15)
    frames = env.render(p.spec, step=9)
    rows = env.build_solver_rows(p.spec, frames, "uid-ovr", n_mcq=8, n_open=2)
    assert len(rows) == 10
    assert sum(1 for r in rows if r["qtype"] == "mcq") == 8
    # None -> environment defaults (10 MCQ + 0 open: open-ended is parked)
    rows_default = env.build_solver_rows(p.spec, frames, "uid-ovr2",
                                         n_mcq=None, n_open=None)
    assert len(rows_default) == env.n_mcq_rollouts + env.n_open_rollouts
    assert env.n_open_rollouts == 0


def test_circular_rotation_letters_differ(env):
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=11)
    frames = env.render(p.spec, step=4)
    env.build_solver_rows(p.spec, frames, "uid-2")
    mcq_q, _ = env._questions["uid-2"]
    letters = {mcq_q.answer_letter(rot) for rot in range(5)}
    assert len(letters) == 5  # circular rotation moves the answer through A..E


# ----------------------------------------------------------------- seeding


def test_zero_spec(env):
    # cold-start canonical clip; construction delegated to motionworld
    z = env.zero_spec()
    assert z is not None and not z.meta.is_static
    assert len(env.render(z, step=0)) == 8


def test_load_eval_specs(env):
    # fixed held-out set (built once by scripts/build_eval_specs.py)
    if not EVAL_SPECS.exists():
        pytest.skip("eval_specs.json not built")
    specs = env.load_eval_specs(EVAL_SPECS)
    assert len(specs) >= 1
    from collections import Counter
    from motionworld.knobs import knobs_from_spec
    ks = [knobs_from_spec(s) for s in specs]
    dirs = Counter("static" if k["is_static"] else k["direction"] for k in ks)
    assert set(dirs) >= {"right", "left", "up", "down"}  # class coverage
    assert env.render(specs[0], step=0)  # renders


# ------------------------------------------------------------------ buffer


def test_buffer_roundtrip_no_ray(env):
    """Exercise the underlying Buffer logic the actor wraps (no ray needed)."""
    from motionworld.buffer import Buffer
    from motionworld.config import load_config
    from motionworld.spec import spec_from_dict
    import numpy as np

    buf = Buffer(load_config(CONFIG_PATH))
    specs = env.load_eval_specs(EVAL_SPECS)[:4]  # 4 distinct specs (sha-dedup safe)
    for s in specs:
        buf.add(s, None, 0)
    assert len(buf) == 4
    refs = buf.sample_refs(2, np.random.default_rng(0))
    assert len(refs) == 2 and all("knobs" in r for r in refs)
    # dict round-trip (what crosses the Ray boundary)
    d = specs[0].to_dict()
    s2 = spec_from_dict(d)
    from motionworld.spec import spec_sha256
    assert spec_sha256(s2) == spec_sha256(specs[0])


# --------------------------------------------------------------- think strip


def test_strip_think(env):
    s = MotionEnvironment.strip_think
    assert s("<think>left? no, right</think>\nB") == "\nB"
    assert s("<think>never closed, mentions left and right") == ""
    assert s("plain answer right") == "plain answer right"


def test_grade_after_think(env):
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=21)
    frames = env.render(p.spec, step=5)
    rows = env.build_solver_rows(p.spec, frames, "uid-think", n_open=1)
    open_row = rows[-1]
    resp = "<think>It could be left... but no, it moves right.</think>\nIt moves right."
    assert env.grade_row(open_row, resp) == "correct"
    # without stripping this would be 'wrong' (multi-direction rule)


# ------------------------------------------------------- diversity nudge


def test_diversity_note_silent_without_history():
    """짧은 이력으로는 분포를 판단하지 않는다 (섣부른 개입 방지)."""
    from video_azr.environment import DIVERSITY_MIN_HISTORY, diversity_note_for
    assert diversity_note_for([]) is None
    assert diversity_note_for(["right"] * (DIVERSITY_MIN_HISTORY - 1)) is None


def test_diversity_note_silent_when_balanced():
    from video_azr.environment import ALL_CLASSES, diversity_note_for
    assert diversity_note_for(list(ALL_CLASSES) * 8) is None


def test_diversity_note_names_missing_classes():
    """right로 붕괴한 실제 패턴(잡 181697/181795)에서 부족한 클래스를 짚어준다."""
    from video_azr.environment import diversity_note_for
    note = diversity_note_for(["right"] * 38 + ["left", "left"])
    assert note is not None
    assert "'right'" in note                      # 과잉 클래스 지목
    for scarce in ("'up'", "'down'", "'does_not_move'"):
        assert scarce in note
    assert "unless the difficulty target rules it out" in note   # 강제가 아님


def test_diversity_note_reaches_the_prompt(env):
    """note가 실제 proposer 프롬프트에 들어가고, 없으면 프롬프트가 그대로다."""
    refs = [{"knobs": GOOD_KNOBS, "r_bar": 0.4}]
    plain = env.propose_prompt(refs)
    nudged = env.propose_prompt(refs, "Coverage note: TESTMARK")
    assert "TESTMARK" not in plain
    assert "TESTMARK" in nudged
    assert env.propose_prompt(refs, None) == plain


def test_zero_specs_cover_every_class(env):
    """콜드 스타트 시드가 5개 클래스를 모두 보여준다.

    시드가 right 클립 하나뿐이면 proposer가 그걸 베껴 seeding 단계에서
    이미 73~80% right / 정지 0개가 된다 (잡 181697·181795 buffer 실측).
    """
    from motionworld.knobs import knobs_from_spec
    from video_azr.environment import ALL_CLASSES
    specs = env.zero_specs()
    seen = {"does_not_move" if s.meta.is_static
            else knobs_from_spec(s).get("direction") for s in specs}
    assert seen == set(ALL_CLASSES)
    for s in specs:                       # 시드는 전부 규칙을 통과해야 한다
        from motionworld.validate import validate
        assert not validate(s, registry=env.registry, cfg=env.cfg)
    assert env.zero_spec() is not None    # 단수 API도 유지


def test_seed_specs_balanced_and_valid(env):
    """시드 세트가 5개 클래스에 균등하고, 전부 규칙을 통과한다."""
    import collections
    from motionworld.knobs import knobs_from_spec
    from motionworld.validate import validate
    from video_azr.environment import ALL_CLASSES
    specs = env.seed_specs(40, seed=0)
    assert len(specs) == 40
    counts = collections.Counter(
        "does_not_move" if s.meta.is_static else knobs_from_spec(s)["direction"]
        for s in specs)
    assert set(counts) == set(ALL_CLASSES)
    assert set(counts.values()) == {8}          # 40 / 5 클래스
    for s in specs:
        assert not validate(s, registry=env.registry, cfg=env.cfg)


def test_seed_specs_appearance_not_tied_to_class(env):
    """클래스별로 배경/모양 분포가 갈리면 solver가 움직임 대신 그걸 읽는다."""
    from motionworld.knobs import knobs_from_spec
    specs = env.seed_specs(100, seed=3)
    by_class = {}
    for s in specs:
        k = knobs_from_spec(s)
        cls = "does_not_move" if s.meta.is_static else k["direction"]
        by_class.setdefault(cls, []).append(k["background"])
    # 어떤 클래스도 배경 한 종류로만 이루어져 있으면 안 된다
    for cls, backgrounds in by_class.items():
        assert len(set(backgrounds)) > 1, f"{cls}의 배경이 한 종류뿐"


def test_seed_specs_deterministic(env):
    """같은 seed면 같은 세트 (런 비교 가능성)."""
    from motionworld.spec import spec_sha256
    a = [spec_sha256(s) for s in env.seed_specs(15, seed=7)]
    b = [spec_sha256(s) for s in env.seed_specs(15, seed=7)]
    c = [spec_sha256(s) for s in env.seed_specs(15, seed=8)]
    assert a == b and a != c


def test_seed_specs_position_not_tied_to_class(env):
    """시작 위치가 클래스를 알려주면 solver가 움직임 대신 그걸 읽는다.

    정지만 start_along=0.5(화면 중앙)로 두던 시절, 잡 181808에서 시드 정지 클립은
    100%를 맞히는데 평가셋 정지는 11%였다. 정지의 x 분포가 다른 클래스들과
    겹치는지 확인한다.
    """
    from motionworld.knobs import knobs_from_spec, start_xy_of
    specs = env.seed_specs(150, seed=1)
    xs = {}
    for s in specs:
        cls = ("does_not_move" if s.meta.is_static
               else knobs_from_spec(s)["direction"])
        xs.setdefault(cls, []).append(start_xy_of(s)[0])
    static = xs["does_not_move"]
    assert max(static) - min(static) > 100, "정지 클립이 한 점에 몰려 있음"
    for cls in ("right", "left", "up", "down"):
        lo, hi = min(xs[cls]), max(xs[cls])
        overlap = min(hi, max(static)) - max(lo, min(static))
        assert overlap > 0, f"정지와 {cls}의 시작 x 범위가 겹치지 않음"


def test_seed_specs_shortcut_leak_bounded(env):
    """시드셋의 위치 누출이 수정 전 수준(80%)으로 돌아가지 않는지 지킨다.

    position_shortcut_accuracy는 단일 프레임 위치만 쓴다(8프레임 각각 재서 최댓값).
    수정 전 80.4% -> 수정 후 37.3% (찍기 20%, 5개 시드 평균). 남은 몫은 mover가 앞에
    갈 공간이 필요해서 생기는 구조적인 것이라 분포로는 못 줄인다. 측정 노이즈가
    시드마다 ±0.05라 임계값은 여유 있게 잡는다.
    """
    from motionworld.eval_stub import position_shortcut_accuracy
    r = position_shortcut_accuracy(env.seed_specs(300, seed=5), seed=0)
    assert r.best_single_frame_accuracy < 0.50, (
        f"시드 위치 누출이 {r.best_single_frame_accuracy:.3f}로 회귀했다")


# ------------------------------------------------------ class conditioning


def test_assign_target_classes_exact():
    """라운드로빈이라 확률이 아니라 개수가 보장된다."""
    import collections
    from video_azr.environment import ALL_CLASSES, assign_target_classes
    assert collections.Counter(assign_target_classes(80)) == {c: 16 for c in ALL_CLASSES}
    # offset은 어느 클래스가 먼저 오는지만 바꾼다
    assert assign_target_classes(5, offset=2)[0] == ALL_CLASSES[2]
    assert (collections.Counter(assign_target_classes(80, offset=3))
            == {c: 16 for c in ALL_CLASSES})


def test_target_reaches_the_prompt(env):
    """지시가 실제 프롬프트 본문에 들어가고, 끄면 안 들어간다."""
    from video_azr.environment import target_dict_for_class
    refs = [{"knobs": GOOD_KNOBS, "r_bar": 0.4}]
    assert "DOES NOT MOVE" in env.propose_prompt(
        refs, target=target_dict_for_class("does_not_move"))
    assert "must move up" in env.propose_prompt(
        refs, target=target_dict_for_class("up"))
    assert "must move" not in env.propose_prompt(refs)


def test_class_mismatch_gate(env):
    """정지를 지시받고 움직이는 클립을 내면 -0.5 기각, 사유는 파싱 가능한 형태."""
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=1,
                               target_class="does_not_move")
    assert p.outcome == "rejected"
    assert p.reasons[0] == "class_mismatch:does_not_move->right"
    assert p.reasons[0].split(":")[0] == "class_mismatch"   # 로깅 키가 됨
    assert p.target_class == "does_not_move" and p.realized_class == "right"


def test_class_gate_passes_when_obeyed(env):
    from video_azr.environment import ALL_CLASSES
    static = {**GOOD_KNOBS, "direction": None, "is_static": True}
    p = env.parse_and_validate(_raw(static), seed=2, target_class="does_not_move")
    assert p.outcome == "scored" and p.realized_class == "does_not_move"
    for cls in ("right", "left", "up", "down"):
        k = {**GOOD_KNOBS, "direction": cls, "is_static": False}
        q = env.parse_and_validate(_raw(k), seed=3, target_class=cls)
        assert q.outcome == "scored", f"{cls}: {q.reasons}"
        assert q.realized_class == cls


def test_class_gate_off_by_default(env):
    """target_class 없이 부르면 예전 동작 그대로."""
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=1)
    assert p.outcome == "scored"
    assert p.target_class is None and p.realized_class is None


# --------------------------------------------- one rollout / letter balance


def test_answer_letter_selects_the_rotation(env):
    """정답을 원하는 글자에 놓는 회전이 실제로 골라지는지."""
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=31)
    frames = env.render(p.spec, step=1)
    for L, letter in enumerate("ABCDE"):
        rows = env.build_solver_rows(p.spec, frames, f"uid-L{L}",
                                     n_mcq=1, answer_letter=L)
        assert rows[0]["answer_letter"] == letter
        mcq, _ = env._questions[f"uid-L{L}"]
        assert mcq.answer_letter(rows[0]["rotation"]) == letter


def test_answer_letter_none_keeps_the_rotation_cycle(env):
    """인자를 안 주면 예전 동작(회전 순환) 그대로."""
    p = env.parse_and_validate(_raw(GOOD_KNOBS), seed=33)
    frames = env.render(p.spec, step=1)
    rows = env.build_solver_rows(p.spec, frames, "uid-cyc")
    assert [r["rotation"] for r in rows] == [i % 5 for i in range(10)]


def test_ref_r_bar_can_be_hidden(env):
    """r_bar를 빼면 숫자 목표 문구도 같이 사라져야 한다 (한 결정)."""
    refs = [{"knobs": GOOD_KNOBS, "r_bar": 0.4}]
    shown = env.propose_prompt(refs)
    hidden = env.propose_prompt(refs, show_r_bar=False)
    assert "solver success rate" in shown and "0.2 and 0.5" in shown
    assert "solver success rate" not in hidden and "0.2 and 0.5" not in hidden
    assert "challenging but still solvable" in hidden
    assert json.dumps(GOOD_KNOBS, sort_keys=True) in hidden   # 예시 자체는 남음


@pytest.fixture
def cot_env(tmp_path):
    return MotionEnvironment(CONFIG_PATH, out_root=tmp_path, solver_cot=True)


TAG = P.SOLVER_ANSWER_TAG


def _cot(answer_text, thought="Left in frame 1; its x grows by frame 8."):
    """A CoT reply in the contract's shape: explanation, newline, <answer>, answer."""
    return f"{thought}\n{TAG}{answer_text}"


def _one_row(env, uid, **kw):
    spec = env.parse_and_validate(_raw(GOOD_KNOBS), seed=21).spec
    return env.build_solver_rows(spec, [], uid, n_mcq=1, **kw)[0]


def test_solver_cot_prompt_and_rotation_grading(cot_env, env):
    """Same video/rotations and outcomes; only WHERE the grader looks changes."""
    proposal = cot_env.parse_and_validate(_raw(GOOD_KNOBS), seed=21)
    cot_rows = cot_env.build_solver_rows(proposal.spec, [], "cot", n_mcq=8)
    direct_rows = env.build_solver_rows(proposal.spec, [], "direct", n_mcq=8)
    for cot, direct in zip(cot_rows, direct_rows):
        assert cot["answer_letter"] == direct["answer_letter"]
        assert "spatial cue" in cot["prompt_text"]
        assert "temporal cue" in cot["prompt_text"]
        assert "1–3 sentence" in cot["prompt_text"]
        assert TAG in cot["prompt_text"] and "<think>" not in cot["prompt_text"]
        assert "and nothing else" not in cot["prompt_text"]
        assert TAG not in direct["prompt_text"]
        for letter in "ABCDE":
            # Directions and letters named in the explanation cannot affect grading.
            response = _cot(letter, "A, B, left and right are considered.")
            assert cot_env.grade_row(cot, response) == env.grade_row(direct, letter)
    assert cot_env.propose_prompt([]) == env.propose_prompt([])


def test_solver_cot_sends_a_single_user_turn(cot_env, env):
    """No assistant prefill: the contract asks for the tag in the response only."""
    for e, uid in ((cot_env, "c"), (env, "d")):
        row = _one_row(e, uid)
        row["images"] = ["/tmp/f.png"]
        assert [m["role"] for m in messages_for_solver_row(row, "video")] == ["user"]
        assert "assistant_prefill" not in row


def test_solver_cot_applies_the_direct_mode_grader_after_the_tag(cot_env, env):
    """The documented MCQ table, verbatim, once the text sits behind <answer>.

    Direct mode already reads letters, "(C)", "Answer: C", bare phrases and
    letter+phrase pairs, rejects a letter that contradicts its phrase, two options,
    and lowercase alone. CoT mode must give the identical verdict on the same text;
    it only moves the window to what follows the tag.
    """
    cot_row = _one_row(cot_env, "table")
    direct_row = _one_row(env, "table-direct")
    mcq, _ = cot_env.question_for("table")
    opts = mcq.option_texts(int(cot_row["rotation"]))
    letter_of = {opts[i]: "ABCDE"[i] for i in range(5)}
    left, right = letter_of["It moves to the left"], letter_of["It moves to the right"]
    for answer_text in (left, f"Answer: {left}", f"({left})", "It moves to the left.",
                        f"{left}. It moves to the left.",
                        f"{left}. It moves to the right.",       # letter vs phrase -> conflict
                        f"{left} or {right}",                    # two options -> conflict
                        left.lower()):                           # lowercase alone -> none
        assert cot_env.grade_row(cot_row, _cot(answer_text)) == \
            env.grade_row(direct_row, answer_text), answer_text
    # and the two conflict/none rows really are parse_fail, not silently "wrong"
    assert cot_env.grade_row(cot_row, _cot(f"{left}. It moves to the right.")) == "parse_fail"
    assert cot_env.grade_row(cot_row, _cot(left.lower())) == "parse_fail"


def test_solver_cot_reads_only_up_to_the_closing_tag_or_newline(cot_env):
    """Text the model keeps writing after the letter must not reach the grader.

    Job 213257: a trailing paragraph mentioning another direction turned a readable
    answer into a conflict when the whole tail was graded. The closing tag is used
    when present and never required; a newline is the fallback boundary.
    """
    row = _one_row(cot_env, "cut")
    L = row["answer_letter"]
    other = "It moves to the left" if row["answer_label"] != "left" else "It moves up"
    tail = f"\nThe object then... {other}. Or right. Or up."
    assert cot_env.extract_solver_answer(_cot(f"{L}</answer>{tail}")) == L
    assert cot_env.extract_solver_answer(_cot(f"{L}{tail}")) == L
    assert cot_env.extract_solver_answer(_cot(f"{L}. It does not move")) == \
        f"{L}. It does not move"                     # same line stays; grader decides
    assert cot_env.grade_row(row, _cot(f"{L}</answer>{tail}")) == "correct"
    assert cot_env.grade_row(row, _cot(f"{L}{tail}")) == "correct"


def test_solver_cot_uses_the_last_tag_and_requires_an_explanation(cot_env):
    row = _one_row(cot_env, "last")
    L = row["answer_letter"]
    W = next(c for c in "ABCDE" if c != L)
    # a corrected answer: the final decision counts
    assert cot_env.grade_row(row, f"Hmm.\n{TAG}{W}\nActually no.\n{TAG}{L}") == "correct"
    # a bare answer with no thought is not CoT and is refused, not credited
    for bare in (f"{TAG}{L}", f"  \n{TAG}{L}", f"{TAG}{L}</answer>"):
        assert cot_env.extract_solver_answer(bare) == ""
        assert cot_env.grade_row(row, bare) == "parse_fail"
        assert cot_env.cot_format_reason(row, bare) == "empty_thought"


@pytest.mark.parametrize("response, reason, grade", [
    (None, "empty", "parse_fail"),
    ("", "empty", "parse_fail"),
    ("It moves to the left. The object drifts.", "no_answer_tag", "parse_fail"),
    ("<think>looks left</think> C", "no_answer_tag", "parse_fail"),
    (f"{TAG}C", "empty_thought", "parse_fail"),
    (f"Evidence.\n{TAG}C or E", "conflict", "parse_fail"),
    (f"Evidence.\n{TAG}c", "none", "parse_fail"),
    (f"Evidence.\n{TAG}maybe", "none", "parse_fail"),
])
def test_solver_cot_format_reason_ladder(cot_env, response, reason, grade):
    """parse_fail is one bucket; the log says WHICH failure, in qa.py's own words."""
    row = _one_row(cot_env, "why")
    assert cot_env.cot_format_reason(row, response) == reason
    assert cot_env.grade_row(row, response) == grade


def test_solver_cot_ok_reason_covers_all_readable_channels(cot_env):
    row = _one_row(cot_env, "ok")
    L = row["answer_letter"]
    phrase = {"right": "It moves to the right", "left": "It moves to the left",
              "up": "It moves up", "down": "It moves down",
              "does_not_move": "It does not move"}[row["answer_label"]]
    for text in (L, phrase, f"{L}. {phrase}", f"({L})"):
        assert cot_env.cot_format_reason(row, _cot(text)) == "ok", text
        assert cot_env.grade_row(row, _cot(text)) == "correct", text


def test_solver_cot_open_questions_are_unchanged(cot_env):
    assert cot_env.extract_solver_answer("It moves right.", "open") == "It moves right."
    assert cot_env.extract_solver_answer(f"x\n{TAG}C", "open") == f"x\n{TAG}C"


def test_cot_format_metrics(env, cot_env):
    spec = cot_env.parse_and_validate(_raw(GOOD_KNOBS), seed=21).spec
    off_rows = env.build_solver_rows(spec, [], "off", n_mcq=1)
    assert env.cot_format_metrics(off_rows, ["A"], "val") == {}
    on_rows = cot_env.build_solver_rows(spec, [], "on", n_mcq=2)
    m = cot_env.cot_format_metrics(
        on_rows, [_cot(on_rows[0]["answer_letter"]), "no tag here"], "val")
    assert m["val/cot_format/ok"] == 0.5
    assert m["val/cot_format/no_answer_tag"] == 0.5
