"""S0 tests for reward + advantage math (plan.md §3, §6.1, §6.2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from video_azr.advantage import (
    broadcast_to_tokens,
    proposer_scalar_advantage,
    solver_scalar_advantage,
)
from video_azr.rewards import (
    compute_r_bar,
    make_sparse_reward_tensor,
    proposer_scalar_rewards,
    solver_scalar_rewards,
)


def _rows(uid: str, n_mcq: int = 10):
    rows = [{"instance_uid": uid, "qtype": "mcq"} for _ in range(n_mcq)]
    rows.append({"instance_uid": uid, "qtype": "open"})
    return rows


# ------------------------------------------------------------------- r_bar


def test_r_bar_weighted_sum():
    rows = _rows("u1")
    grades = ["correct"] * 5 + ["wrong"] * 5 + ["correct"]  # 5/10 mcq + desc hit
    rb = compute_r_bar(rows, grades, lambda_desc=1.0)
    assert rb["u1"] == pytest.approx((5 + 1.0 * 1) / 11)


def test_r_bar_parse_fail_counts_as_zero():
    rows = _rows("u1")
    grades = ["parse_fail"] * 10 + ["wrong"]
    rb = compute_r_bar(rows, grades)
    assert rb["u1"] == 0.0


def test_r_bar_lambda_desc_weighting():
    rows = _rows("u1")
    grades = ["wrong"] * 10 + ["correct"]
    assert compute_r_bar(rows, grades, lambda_desc=1.0)["u1"] == pytest.approx(1 / 11)
    assert compute_r_bar(rows, grades, lambda_desc=3.0)["u1"] == pytest.approx(3 / 13)


def test_r_bar_averages_repeated_open_rollouts():
    rows = _rows("u1") + [
        {"instance_uid": "u1", "qtype": "open"} for _ in range(3)]
    grades = ["wrong"] * 10 + ["correct", "correct", "wrong", "wrong"]
    assert compute_r_bar(rows, grades, lambda_desc=1.0)["u1"] == pytest.approx(0.5 / 11)


# ----------------------------------------------------------------- rewards


def test_proposer_reward_four_tiers_via_deprecated_alias():
    """AZR eq. (4)+(6) as the pre-split ARM 1/2 ran it: degenerate=0.0 puts a
    valid-but-worthless proposal at 0, not -0.5 (regression for the alias that
    every pre-2026-09-14 launcher still passes)."""
    outcomes = ["parse_fail", "rejected", "scored", "scored", "scored"]
    uids = [None, None, "a", "b", "c"]
    r_bar = {"a": 0.0, "b": 0.4, "c": 1.0}
    r = proposer_scalar_rewards(outcomes, uids, r_bar, degenerate=0.0)
    assert r.tolist() == [-1.0, -0.5, 0.0, pytest.approx(0.6), 0.0]


def test_proposer_reward_reference_code_behaviour():
    """degenerate=-0.5 reproduces AZR's implementation (reward_managers.py:434)."""
    r = proposer_scalar_rewards(
        ["parse_fail", "rejected", "scored", "scored", "scored"],
        [None, None, "a", "b", "c"], {"a": 0.0, "b": 0.4, "c": 1.0},
        degenerate=-0.5)
    assert r.tolist() == [-1.0, -0.5, -0.5, pytest.approx(0.6), -0.5]


def test_proposer_reward_counts_missing_r_bar():
    """A lookup miss is a bug, not a difficulty of 0 -- it must be countable,
    and it is paid the r_bar==0 reward (no evidence of a correct answer)."""
    miss: list = []
    r = proposer_scalar_rewards(["scored"], ["ghost"], {}, miss_counter=miss,
                                r_bar_zero_reward=0.0, r_bar_one_reward=-0.5)
    assert miss == ["ghost"] and r.tolist() == [0.0]
    miss = []
    r = proposer_scalar_rewards(["scored"], ["ghost"], {}, miss_counter=miss,
                                r_bar_zero_reward=-0.5, r_bar_one_reward=-0.5)
    assert miss == ["ghost"] and r.tolist() == [-0.5]


def test_solver_rewards_table():
    r = solver_scalar_rewards(["correct", "wrong", "parse_fail"])
    assert r.tolist() == [1.0, -0.5, -1.0]  # AZR prediction cliff


def test_sparse_reward_on_last_valid_token():
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]])
    t = make_sparse_reward_tensor(mask, np.array([0.5, -1.0, 0.7]))
    assert t[0].tolist() == [0, 0, 0.5, 0, 0]
    assert t[1].tolist() == [0, 0, 0, 0, -1.0]
    assert t[2][0] == pytest.approx(0.7)  # fully-masked row: reward kept at pos 0


# --------------------------------------------------------------- advantage


def test_solver_advantage_merged_11_group_sums_to_zero():
    uids = ["u1"] * 11 + ["u2"] * 11
    qtypes = (["mcq"] * 10 + ["open"]) * 2
    rewards = np.array([1.0] * 5 + [0.0] * 5 + [1.0] + [0.0] * 10 + [1.0])
    adv = solver_scalar_advantage(rewards, uids, qtypes, "merged_11",
                                  mode="group_mean")
    assert adv[:11].sum() == pytest.approx(0.0)
    assert adv[11:].sum() == pytest.approx(0.0)
    # no sigma division: a correct answer in a 6/11 group has adv = 1 - 6/11
    assert adv[0] == pytest.approx(1.0 - 6 / 11)


def test_solver_advantage_per_format():
    uids = ["u1"] * 11 + ["u2"] * 11
    qtypes = (["mcq"] * 10 + ["open"]) * 2
    rewards = np.array([1.0] * 10 + [1.0] + [0.0] * 10 + [0.0])
    adv = solver_scalar_advantage(rewards, uids, qtypes, "per_format",
                                  mode="group_mean")
    # u1 MCQ group all-correct -> baseline 1.0 -> adv 0
    assert adv[:10].sum() == pytest.approx(0.0)
    # open rows baselined on the batch mean of the 2 open rewards (0.5)
    assert adv[10] == pytest.approx(0.5)
    assert adv[21] == pytest.approx(-0.5)


def test_solver_advantage_per_instance_format():
    uids = ["u1"] * 6 + ["u2"] * 6
    qtypes = (["mcq"] * 4 + ["open"] * 2) * 2
    rewards = np.array([
        1.0, 1.0, -0.5, -0.5, 1.0, -0.5,
        1.0, -0.5, -0.5, -0.5, -0.5, -0.5,
    ])
    adv = solver_scalar_advantage(
        rewards, uids, qtypes, "per_instance_format", mode="group_mean")
    assert adv[:4].sum() == pytest.approx(0.0)
    assert adv[4:6].sum() == pytest.approx(0.0)
    assert adv[6:10].sum() == pytest.approx(0.0)
    assert adv[10:12].sum() == pytest.approx(0.0)


def test_solver_advantage_batch_whiten_default():
    # default mode = AZR reinforce++ parity: whole-sub-batch (r - mean) / std
    uids = ["u1"] * 3 + ["u2"] * 3
    qtypes = ["mcq"] * 6
    rewards = np.array([1.0, 1.0, -0.5, -1.0, 1.0, -0.5])
    adv = solver_scalar_advantage(rewards, uids, qtypes)
    assert adv.mean() == pytest.approx(0.0, abs=1e-9)
    assert adv.std() == pytest.approx(1.0, rel=1e-4)
    # order is preserved: better rewards get larger advantages
    assert adv[0] == max(adv) and adv[3] == min(adv)
    # a 1-row batch carries no contrast
    assert solver_scalar_advantage(np.array([1.0]), ["u"], ["mcq"]).tolist() == [0.0]


def test_solver_advantage_group_whiten():
    uids = ["u1"] * 4 + ["u2"] * 4
    qtypes = ["mcq"] * 8
    rewards = np.array([1.0, 1.0, -0.5, -0.5, 1.0, -0.5, -0.5, -0.5])
    adv = solver_scalar_advantage(rewards, uids, qtypes, mode="group_whiten")
    assert adv[:4].mean() == pytest.approx(0.0, abs=1e-9)
    assert adv[4:].mean() == pytest.approx(0.0, abs=1e-9)
    assert adv[:4].std() == pytest.approx(1.0, rel=1e-4)


def test_proposer_advantage_zscore_valid_only():
    outcomes = ["scored", "scored", "scored", "parse_fail", "rejected"]
    rewards = np.array([0.8, 0.6, 0.4, -1.0, -0.5])
    adv = proposer_scalar_advantage(rewards, outcomes)
    scored = adv[:3]
    assert scored.mean() == pytest.approx(0.0, abs=1e-6)  # z-scored over scored only
    assert adv[3] == -1.0 and adv[4] == -0.5              # penalties untouched
    assert scored[0] > scored[1] > scored[2]


def test_proposer_advantage_single_valid():
    adv = proposer_scalar_advantage(np.array([0.7, -1.0]), ["scored", "parse_fail"])
    assert adv[0] == 0.0 and adv[1] == -1.0


def test_broadcast_masks_tokens():
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    out = broadcast_to_tokens(np.array([2.0, -1.0]), mask)
    assert out[0].tolist() == [2.0, 2.0, 0.0]
    assert out[1].tolist() == [-1.0, -1.0, -1.0]


# ------------------------------------------- per-(class x role) advantage


def test_class_advantage_does_not_bury_a_hard_class():
    """전체를 한 그룹으로 묶으면 구조적으로 어려운 클래스가 통째로 눌린다.

    right는 다 맞고 정지는 대부분 틀리는 상황에서, batch_whiten은 정지 행들의
    advantage 합을 음수로 만든다(클래스 전체에 균일한 하향 압력). 클래스별로
    나누면 합이 0이 되고, "정지 치고 잘한" 행이 제대로 양수를 받는다.
    """
    cls = ["right"] * 4 + ["does_not_move"] * 4
    r = np.array([1.0, 1.0, 1.0, -0.5] + [-0.5, -0.5, 1.0, -0.5])
    uid, qt = ["u"] * 8, ["mcq"] * 8

    flat = solver_scalar_advantage(r, uid, qt, mode="batch_whiten")
    assert flat[4:].sum() < -1.0                       # 정지가 눌림

    for mode in ("class_whiten", "class_mean"):
        a = solver_scalar_advantage(r, uid, qt, mode=mode, classes=cls)
        assert abs(a[:4].sum()) < 1e-9 and abs(a[4:].sum()) < 1e-9
        assert a[6] > flat[6]                          # 유일한 정답이 더 큰 보상


def test_class_advantage_survives_a_degenerate_group():
    """한 클래스가 전부 정답이면 sigma=0 -- 폭발이 아니라 advantage 0이어야."""
    cls = ["right"] * 3 + ["up"] * 3
    r = np.array([1.0, 1.0, 1.0, 1.0, -0.5, -0.5])
    a = solver_scalar_advantage(r, ["u"] * 6, ["mcq"] * 6,
                                mode="class_whiten", classes=cls)
    assert np.all(a[:3] == 0.0) and np.isfinite(a).all()


def test_class_advantage_reports_stats():
    cls = ["right"] * 2 + ["up"] * 2
    st: dict = {}
    solver_scalar_advantage(np.array([1.0, -0.5, 1.0, 1.0]), ["u"] * 4,
                            ["mcq"] * 4, mode="class_whiten", classes=cls, stats=st)
    assert set(st["n"]) == {"right", "up"} and st["n"]["right"] == 2
    assert st["degenerate"]["up"] == 1.0        # up은 전부 정답


def test_proposer_class_modes():
    """정지 4행 중 3행이 게이트 기각인 상황에서 네 모드의 차이.

    핵심: 유효행만 정규화하면(class_zscore_valid_only) 클래스 합이 음수로 남아
    "그 클래스를 만들지 마라"는 압력이 되고, 살아남은 한 행의 신호마저 0이 된다.
    거부행까지 포함해 정규화하면(class_zscore) 합이 0이면서 신호는 가장 크다.
    """
    out = ["scored"] * 4 + ["rejected"] * 3 + ["scored"]
    r = np.array([0.6, 0.4, 0.5, 0.3] + [-0.5, -0.5, -0.5, 0.7])
    cls = ["right"] * 4 + ["does_not_move"] * 4

    vo = proposer_scalar_advantage(r, out, classes=cls,
                                   mode="class_zscore_valid_only")
    assert vo[4:].sum() < -1.0       # 클래스 전체에 균일한 음의 압력
    assert vo[7] == 0.0              # 살아남은 한 행마저 신호가 사라짐

    c = proposer_scalar_advantage(r, out, classes=cls, mode="class_center")
    assert abs(c[4:].sum()) < 1e-9   # 합이 0
    assert c[7] > 0 and all(c[i] < 0 for i in (4, 5, 6))   # 교정 방향은 유지

    z = proposer_scalar_advantage(r, out, classes=cls, mode="class_zscore")
    assert abs(z[4:].sum()) < 1e-9                    # 합이 0
    assert z[7] == pytest.approx(1.732, abs=1e-3)     # 신호가 가장 큼
    assert z[7] > c[7] > vo[7]
    # solver의 class_whiten과 같은 계산이어야 한다 (이름이 같으니 수학도 같아야)
    same = solver_scalar_advantage(r[4:], ["u"] * 4, ["mcq"] * 4,
                                   mode="class_whiten", classes=cls[4:])
    assert z[4:].tolist() == pytest.approx(same.tolist())


def test_advantage_defaults_unchanged():
    """모드를 안 주면 예전 동작 그대로."""
    r = np.array([1.0, -0.5, 1.0, -0.5])
    a = solver_scalar_advantage(r, ["u"] * 4, ["mcq"] * 4)
    assert abs(a.mean()) < 1e-9 and abs(a.std() - 1.0) < 1e-3
    p = proposer_scalar_advantage(np.array([0.5, -0.5, 0.3]),
                                  ["scored", "rejected", "scored"])
    assert p[1] == -0.5              # 기각행은 원값 유지


# ------------------------------------------------------- legacy contract


def test_legacy_settings_reproduce_the_old_math_exactly():
    """스위치를 전부 끈 설정이 리팩터 이전 계산과 정확히 같은지 못 박는다.

    V4의 결과에서 구조 패키지의 몫을 뺄셈으로 읽으려면, "아무것도 안 켠 상태"가
    옛 코드와 같다는 것이 먼저 보장돼야 한다. 옛 공식을 여기에 직접 적어두고
    대조한다(코드가 아니라 수식이 기준).

    설정: proposer_degenerate_reward=-0.5, solver_adv_mode=batch_whiten,
          proposer_adv_mode=batch, class_conditioned=false, per_class_buffer=false
    """
    # 1) proposer 보상: 옛 공식 = (1-r_bar) if 0<r_bar<1 else -0.5
    outcomes = ["parse_fail", "rejected", "scored", "scored", "scored"]
    uids = [None, None, "a", "b", "c"]
    r_bar = {"a": 0.0, "b": 0.35, "c": 1.0}
    old = []
    for o, u in zip(outcomes, uids):
        if o == "parse_fail":
            old.append(-1.0)
        elif o == "rejected":
            old.append(-0.5)
        else:
            rb = r_bar[u]
            old.append((1.0 - rb) if 0.0 < rb < 1.0 else -0.5)
    new = proposer_scalar_rewards(outcomes, uids, r_bar, degenerate=-0.5)
    assert new.tolist() == pytest.approx(old)

    # 2) solver advantage: 옛 공식 = (r - mean) / (std + eps), 그룹 없음
    r = np.array([1.0, -0.5, 1.0, -0.5, 1.0, 1.0])
    cls = ["right", "right", "up", "up", "does_not_move", "does_not_move"]
    old_adv = (r - r.mean()) / (r.std() + 1e-6)
    # classes를 넘겨도 모드가 batch_whiten이면 무시돼야 한다
    new_adv = solver_scalar_advantage(r, ["u"] * 6, ["mcq"] * 6,
                                      mode="batch_whiten", classes=cls)
    assert new_adv.tolist() == pytest.approx(old_adv.tolist())

    # 3) proposer advantage: 옛 공식 = scored 행만 z-score, 나머지는 원값
    pr = np.array([0.8, 0.6, 0.4, -1.0, -0.5])
    outs = ["scored", "scored", "scored", "parse_fail", "rejected"]
    sc = np.array([o == "scored" for o in outs])
    old_p = pr.copy()
    old_p[sc] = (pr[sc] - pr[sc].mean()) / (pr[sc].std() + 1e-6)
    new_p = proposer_scalar_advantage(pr, outs, classes=cls[:5], mode="batch")
    assert new_p.tolist() == pytest.approx(old_p.tolist())


@pytest.mark.parametrize("n_correct", range(9))
def test_cot_and_direct_reward_pipeline_parity(n_correct, tmp_path):
    """Real MCQ parser -> scalar rewards -> r_bar -> proposer/solver advantages."""
    import json
    from pathlib import Path
    from video_azr.environment import MotionEnvironment

    config = Path(__file__).resolve().parents[1] / "data/motionworld/config.json"
    knobs = {"direction": "right", "speed_pct": 6.0, "size_px": 20.0,
             "start_along": 0.5, "start_across": 0.5,
             "foreground": "circle", "background": "plain", "is_static": False}
    results = []
    for cot in (False, True):
        env = MotionEnvironment(config, out_root=tmp_path, solver_cot=cot)
        p = env.parse_and_validate(json.dumps(knobs), seed=21)
        rows = env.build_solver_rows(p.spec, [], "p", n_mcq=8)
        grades = []
        for i, row in enumerate(rows):
            right = row["answer_letter"]
            wrong = next(c for c in "ABCDE" if c != right)
            answer = right if i < n_correct else wrong
            # CoT mode: explanation, then <answer> and the answer text; the grader
            # reads only what follows the tag, with direct mode's own rules.
            response = (f"Spatial: left of frame. Temporal: position changes."
                        f"\n<answer>{answer}" if cot else answer)
            grades.append(env.grade_row(row, response))
        scalars = solver_scalar_rewards(grades)
        rb = compute_r_bar(rows, grades)
        prop = proposer_scalar_rewards(["scored"], ["p"], rb, degenerate=0.0)
        adv = solver_scalar_advantage(scalars, ["p"] * 8, ["mcq"] * 8,
                                      mode="class_whiten", classes=["right"] * 8)
        assert rb["p"] == n_correct / 8
        expected = 1 - n_correct / 8 if 0 < n_correct < 8 else 0.0
        assert prop[0] == expected
        assert scalars.tolist() == [1.0] * n_correct + [-0.5] * (8 - n_correct)
        results.append((scalars, rb, prop, adv))
        # Malformed output has the same penalty and r_bar contribution in both modes.
        bad = "an explanation with no answer tag at all" if cot else ""
        grade = env.grade_row(rows[0], bad)
        assert grade == "parse_fail"
        assert solver_scalar_rewards([grade])[0] == -1.0
        assert compute_r_bar([rows[0]], [grade])["p"] == 0.0
    for index in (0, 2, 3):
        np.testing.assert_array_equal(results[0][index], results[1][index])
    assert results[0][1] == results[1][1]
    # Both modes feed the same proposer class normalization, including failures.
    for _, _, prop, _ in results:
        vals = np.array([prop[0], 0., -0.5, -1.])
        actual = proposer_scalar_advantage(vals, ["scored", "scored", "rejected", "parse_fail"],
                                           classes=["right"] * 4, mode="class_zscore")
        np.testing.assert_allclose(actual, (vals - vals.mean()) / (vals.std() + 1e-6))


# ------------------------------------------------------------------ 2026-09-26
# Token-unit modes (length-weighted statistics) and the batch-scope proposer
# modes. The expected values are the existing rule (r - mu) / (std + eps),
# eps=1e-6, population std, computed by hand -- std=1 after whitening is only
# checked where the variance is positive.
from video_azr.advantage import (  # noqa: E402
    PROPOSER_ADV_MODES,
    SOLVER_ADV_MODES,
    broadcast_to_tokens,
)

EPS = 1e-6
_TOK_SOLVER = ("class_token_whiten", "batch_token_whiten")
_TOK_PROP = ("class_token_zscore", "batch_token_zscore")
_LEGACY_SOLVER = ("batch_whiten", "group_mean", "group_whiten",
                  "class_whiten", "class_mean")
_LEGACY_PROP = ("batch", "class_zscore", "class_center",
                "class_zscore_valid_only")


def _hand(vals, w):
    """mean / population std of np.repeat(vals, w) -- the definition."""
    rep = np.repeat(np.asarray(vals, dtype=float), np.asarray(w, dtype=int))
    return float(rep.mean()), float(rep.std())


def test_new_modes_registered_and_legacy_lists_unchanged():
    assert set(_LEGACY_SOLVER) <= set(SOLVER_ADV_MODES)
    assert set(_TOK_SOLVER) <= set(SOLVER_ADV_MODES)
    assert set(_LEGACY_PROP) <= set(PROPOSER_ADV_MODES)
    assert {"batch_zscore", *_TOK_PROP} <= set(PROPOSER_ADV_MODES)


def test_required_example_response_vs_token_mean():
    """L=2/r=+1 and L=8/r=-0.5: response-unit mean 0.25, token-unit mean -0.2."""
    r = np.array([1.0, -0.5])
    L = [2, 8]
    st = {}
    a_resp = solver_scalar_advantage(r, ["u", "v"], ["mcq"] * 2,
                                     mode="batch_whiten", lengths=L, stats=st)
    assert st["mu"]["all"] == pytest.approx(0.25)
    assert st["n"]["all"] == 2 and st["n_tok"]["all"] == 10.0
    assert a_resp == pytest.approx((r - 0.25) / (0.75 + EPS))

    st = {}
    a_tok = solver_scalar_advantage(r, ["u", "v"], ["mcq"] * 2,
                                    mode="batch_token_whiten", lengths=L, stats=st)
    mu, sd = _hand(r, L)
    assert mu == pytest.approx(-0.2) and st["mu"]["all"] == pytest.approx(-0.2)
    assert st["sigma"]["all"] == pytest.approx(sd)
    assert a_tok == pytest.approx((r - mu) / (sd + EPS))

    # proposer: same numbers, all rows in (a rejected row counts)
    st = {}
    p_tok = proposer_scalar_advantage(r, ["scored", "rejected"],
                                      mode="batch_token_zscore", lengths=L, stats=st)
    assert st["mu"]["all"] == pytest.approx(-0.2)
    assert p_tok == pytest.approx((r - mu) / (sd + EPS))
    st = {}
    proposer_scalar_advantage(r, ["scored", "rejected"], mode="batch_zscore",
                              lengths=L, stats=st)
    assert st["mu"]["all"] == pytest.approx(0.25)


@pytest.mark.parametrize("seed", range(5))
def test_token_modes_match_explicit_repeat(seed):
    rng = np.random.default_rng(seed)
    n = 12
    r = rng.choice([1.0, -0.5, 0.0, 0.3], size=n)
    L = rng.integers(1, 40, size=n)
    cls = list(rng.choice(["a", "b", "c"], size=n))
    mu, sd = _hand(r, L)
    a = solver_scalar_advantage(r, ["u"] * n, ["mcq"] * n,
                                mode="batch_token_whiten", lengths=L)
    assert a == pytest.approx((r - mu) / (sd + EPS))
    if sd > 0:  # whitening only normalises when there is variance
        assert np.average(a, weights=L) == pytest.approx(0.0, abs=1e-9)
        assert np.sqrt(np.average(a ** 2, weights=L)) == pytest.approx(1.0, rel=1e-4)

    a_cls = solver_scalar_advantage(r, ["u"] * n, ["mcq"] * n,
                                    mode="class_token_whiten", lengths=L, classes=cls)
    p_cls = proposer_scalar_advantage(r, ["scored"] * n, mode="class_token_zscore",
                                      lengths=L, classes=cls)
    for c in set(cls):
        m = np.array([x == c for x in cls])
        mu_c, sd_c = _hand(r[m], L[m])
        if sd_c > 1e-9:
            assert a_cls[m] == pytest.approx((r[m] - mu_c) / (sd_c + EPS))
        else:  # one reward value (or one row) in the class: no contrast, exactly
            # 0 in the implementation; np.repeat's mean can be off by ~1e-11
            assert np.all(a_cls[m] == 0.0)
    assert np.array_equal(a_cls, p_cls), "same math for both roles"


def test_lengths_do_not_change_legacy_modes():
    rng = np.random.default_rng(7)
    n = 10
    r = rng.choice([1.0, -0.5, 0.0], size=n)
    L = list(rng.integers(0, 30, size=n))
    cls = list(rng.choice(["a", "b"], size=n))
    uids = [f"u{i % 3}" for i in range(n)]
    qt = ["mcq"] * n
    for mode in _LEGACY_SOLVER:
        before = solver_scalar_advantage(r, uids, qt, mode=mode, classes=cls)
        st = {}
        after = solver_scalar_advantage(r, uids, qt, mode=mode, classes=cls,
                                        lengths=L, stats=st)
        assert np.array_equal(before, after), mode
        if mode.startswith(("batch", "class")):
            assert "n_tok" in st and "n" in st and "mu" in st, mode
    outs = rng.choice(["scored", "rejected", "parse_fail"], size=n)
    for mode in _LEGACY_PROP:
        before = proposer_scalar_advantage(r, outs, mode=mode, classes=cls)
        st = {}
        after = proposer_scalar_advantage(r, outs, mode=mode, classes=cls,
                                          lengths=L, stats=st)
        assert np.array_equal(before, after), mode
        assert "n_tok" in st and "n_scored" in st, mode


def test_batch_mode_stats_are_observation_only():
    """batch / batch_whiten report under 'all' what they always computed."""
    r = np.array([0.7, -0.5, 0.2, -1.0])
    outs = ["scored", "rejected", "scored", "parse_fail"]
    st = {}
    a = proposer_scalar_advantage(r, outs, mode="batch", stats=st)
    assert np.array_equal(a, proposer_scalar_advantage(r, outs, mode="batch"))
    assert st["mu"]["all"] == pytest.approx(np.mean([0.7, 0.2]))
    assert st["sigma"]["all"] == pytest.approx(np.std([0.7, 0.2]))
    assert st["n"]["all"] == 4 and st["n_scored"]["all"] == 2
    assert "n_tok" not in st  # no lengths given


def test_padding_width_does_not_change_broadcast():
    r = np.array([1.0, -0.5, 0.0])
    L = [2, 8, 5]
    a = solver_scalar_advantage(r, ["u"] * 3, ["mcq"] * 3,
                                mode="batch_token_whiten", lengths=L)
    for width in (8, 16, 64):
        mask = torch.zeros(3, width)
        for i, n in enumerate(L):
            mask[i, :n] = 1
        assert mask.sum(-1).tolist() == L          # lengths are the mask sum
        tok = broadcast_to_tokens(a, mask)
        for i, n in enumerate(L):
            assert torch.all(tok[i, :n] == float(a[i]))
            assert torch.all(tok[i, n:] == 0)


def test_class_token_modes_isolate_classes_batch_modes_do_not():
    r = np.array([1.0, -0.5, 0.0, 1.0, 1.0, -0.5])
    L = np.array([3, 9, 4, 6, 2, 7])
    cls = ["a", "a", "a", "b", "b", "b"]
    base = solver_scalar_advantage(r, ["u"] * 6, ["mcq"] * 6,
                                   mode="class_token_whiten", lengths=L, classes=cls)
    r2, L2 = r.copy(), L.copy()
    r2[3:] = [-0.5, -0.5, 1.0]
    L2[3:] = [30, 1, 1]
    moved = solver_scalar_advantage(r2, ["u"] * 6, ["mcq"] * 6,
                                    mode="class_token_whiten", lengths=L2, classes=cls)
    assert np.array_equal(base[:3], moved[:3]), "class a untouched by class b"
    p_base = proposer_scalar_advantage(r, ["scored"] * 6, mode="class_token_zscore",
                                       lengths=L, classes=cls)
    p_moved = proposer_scalar_advantage(r2, ["scored"] * 6, mode="class_token_zscore",
                                        lengths=L2, classes=cls)
    assert np.array_equal(p_base[:3], p_moved[:3])
    # contrast: the batch-scope modes DO move
    b_base = solver_scalar_advantage(r, ["u"] * 6, ["mcq"] * 6,
                                     mode="batch_token_whiten", lengths=L)
    b_moved = solver_scalar_advantage(r2, ["u"] * 6, ["mcq"] * 6,
                                      mode="batch_token_whiten", lengths=L2)
    assert not np.allclose(b_base[:3], b_moved[:3])


def test_new_proposer_modes_include_rejected_rows_batch_does_not():
    outs = ["scored", "scored", "rejected", "parse_fail"]
    cls = ["a"] * 4
    L = [10, 12, 3, 1]
    r1 = np.array([0.7, 0.2, -0.5, -1.0])
    r2 = np.array([0.7, 0.2, -0.5, -0.1])          # only a rejected row moves
    for mode in ("batch_zscore", "class_token_zscore", "batch_token_zscore",
                 "class_zscore"):
        a1 = proposer_scalar_advantage(r1, outs, mode=mode, classes=cls, lengths=L)
        a2 = proposer_scalar_advantage(r2, outs, mode=mode, classes=cls, lengths=L)
        assert not np.allclose(a1[:2], a2[:2]), f"{mode}: rejected rows are in the stats"
        assert np.isfinite(a1).all()
    b1 = proposer_scalar_advantage(r1, outs, mode="batch", lengths=L)
    b2 = proposer_scalar_advantage(r2, outs, mode="batch", lengths=L)
    assert np.array_equal(b1[:2], b2[:2]), "batch: scored rows only"
    assert b1[3] == -1.0 and b2[3] == -0.1, "batch: penalties stay raw"


@pytest.mark.parametrize("mode,role", [(m, "solver") for m in _TOK_SOLVER]
                         + [(m, "proposer") for m in _TOK_PROP + ("batch_zscore",)])
def test_numerical_stability_degenerate_inputs(mode, role):
    def run(r, L, cls, st):
        if role == "solver":
            return solver_scalar_advantage(r, ["u"] * len(r), ["mcq"] * len(r),
                                           mode=mode, lengths=L, classes=cls, stats=st)
        return proposer_scalar_advantage(r, ["scored"] * len(r), mode=mode,
                                         lengths=L, classes=cls, stats=st)

    cases = {
        "singleton": (np.array([1.0]), [5], ["a"]),
        "same reward": (np.array([1.0, 1.0, 1.0]), [1, 9, 4], ["a", "a", "b"]),
        "zero-length row mixed in": (np.array([1.0, -0.5, 0.3]), [4, 0, 6],
                                     ["a", "a", "a"]),
        "zero-length row, others equal": (np.array([1.0, -0.5]), [4, 0], ["a", "a"]),
        "all zero length": (np.array([1.0, -0.5, 0.0]), [0, 0, 0], ["a", "b", "a"]),
    }
    for name, (r, L, cls) in cases.items():
        st = {}
        a = run(r, L, cls, st)
        assert np.isfinite(a).all(), name
        for k in ("mu", "sigma", "absmax"):
            assert all(np.isfinite(v) for v in st[k].values()), (name, k)
        if "token" in mode:
            # rows without valid tokens carry nothing, even when they alone differ
            for i, n in enumerate(L):
                if n == 0:
                    assert a[i] == 0.0, name
    if "token" in mode:
        # the two-row case above: the L=0 row would be (r - mu)/eps without the guard
        st = {}
        a = run(np.array([1.0, -0.5]), [4, 0], ["a", "a"], st)
        assert a.tolist() == [0.0, 0.0]
        assert st["degenerate"]["a" if "class" in mode else "all"] == 1.0
    else:  # batch_zscore: response unit, the empty row is one response like any other
        a = run(np.array([1.0, -0.5]), [4, 0], ["a", "a"], {})
        assert np.isfinite(a).all() and a[0] > 0 > a[1]


def test_lengths_validation():
    r = np.array([1.0, -0.5, 0.0])
    ok = solver_scalar_advantage(r, ["u"] * 3, ["mcq"] * 3,
                                 mode="batch_token_whiten", lengths=[2.0, 8.0, 5.0])
    assert np.isfinite(ok).all(), "integer-valued floats (tensor.sum().tolist()) pass"
    for bad in ([2, 8], [2, 8, -1], [2, np.nan, 5], [2, 8.5, 5]):
        with pytest.raises(AssertionError):
            solver_scalar_advantage(r, ["u"] * 3, ["mcq"] * 3,
                                    mode="batch_token_whiten", lengths=bad)
        with pytest.raises(AssertionError):
            proposer_scalar_advantage(r, ["scored"] * 3, mode="batch_token_zscore",
                                      lengths=bad)
    with pytest.raises(AssertionError):
        solver_scalar_advantage(r, ["u"] * 3, ["mcq"] * 3, mode="class_token_whiten",
                                classes=["a"] * 3)          # token mode needs lengths
    with pytest.raises(AssertionError):
        proposer_scalar_advantage(r, ["scored"] * 3, mode="batch_token_zscore")


def test_token_advantage_reaches_actor_loss_only_through_mask():
    """Synthetic actor input: masked tokens get no gradient, and the token-unit
    advantage sums to ~0 over the valid tokens (its defining property)."""
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
    from types import SimpleNamespace

    class _Cfg(SimpleNamespace):
        def get(self, key, default=None):
            return getattr(self, key, default)

    r = np.array([1.0, -0.5, 0.0, 1.0])
    L = [3, 7, 2, 5]
    a = solver_scalar_advantage(r, ["u"] * 4, ["mcq"] * 4,
                                mode="batch_token_whiten", lengths=L)
    mask = torch.zeros(4, 8)
    for i, n in enumerate(L):
        mask[i, :n] = 1
    adv = broadcast_to_tokens(a, mask)
    assert float((adv * mask).sum()) == pytest.approx(0.0, abs=1e-5)
    torch.manual_seed(0)
    old_lp = torch.randn(4, 8)
    lp = (old_lp + 0.1 * torch.randn(4, 8)).requires_grad_()
    cfg = _Cfg(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.2,
               clip_ratio_c=3.0,
               global_batch_info={"dp_size": 1, "batch_num_tokens": int(mask.sum()),
                                  "global_batch_size": None, "loss_scale_factor": None})
    loss, _ = compute_policy_loss_vanilla(old_lp, lp, adv, mask, "token-mean", config=cfg)
    loss.backward()
    assert lp.grad[mask == 0].abs().max() == 0.0
    assert lp.grad[mask == 1].abs().max() > 0.0
