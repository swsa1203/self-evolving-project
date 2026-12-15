"""Reward computation for Video-AZR (plan.md §3, §6.1).

Conventions follow AZR's CodeIORewardManager (reference:
absolute_zero_reasoner/rewards/reward_managers.py): scalar outcome rewards are
placed sparsely on the LAST valid response token; everything upstream of the
tensor stays plain floats so it can be logged and unit-tested without torch.

Proposer (AZR cliff, reward_managers.py:435-437 + one_minus at :820):
    gate A parse_fail          -> -1.0
    gate B rejected            -> -0.5   (validate() rejection or target mismatch)
    scored, 0 < r_bar < 1      ->  1 - r_bar   (learnability)
    scored, r_bar == 0         -> motion.proposer_r_bar_zero_reward
    scored, r_bar == 1         -> motion.proposer_r_bar_one_reward

The two boundary rewards are set independently (2026-09-14). Both default to
-0.5, which is what AZR's reference code does (one_minus gives acc_reward 0 at
either end and the cliff at :435 drops that to -0.5). The named alternatives
live in R_BAR_BOUND_REWARD_MODES; the pre-split single key
``proposer_degenerate_reward`` is a deprecated alias that sets both ends.

Solver (AZR prediction cliff, reward_managers.py:513-520):
    correct -> 1.0, wrong -> -0.5, parse_fail -> -1.0

Learnability r_bar per instance (plan.md §6.1):
    r_bar = (sum mcq_i + lambda_desc * mean(desc_i)) / (n_mcq + lambda_desc)
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from typing import Any

import numpy as np
import torch

#: length_exceeded(응답이 상한에 닿아 잘림, motion.solver_max_answer_tokens)는 wrong 과 같은 −0.5.
#: 파싱 실패보다 덜 나쁜 이유는 답을 낼 수는 있었으되 장황했다는 것이고, 그 벌은 간결함을 강제하는
#: 데 충분하기 때문이다 (출처: uroboros 결정 #21, score.SOLVER_REWARD).
SOLVER_REWARD = {"correct": 1.0, "wrong": -0.5, "parse_fail": -1.0, "length_exceeded": -0.5}
PROPOSER_PENALTY = {"parse_fail": -1.0, "rejected": -0.5}

#: The two r_bar-boundary experiments by name; values are
#: (reward at r_bar == 0, reward at r_bar == 1). The middle tier is 1 - r_bar
#: in both.
#:   both_penalty       AZR's reference code: reward_managers.py:820 (one_minus)
#:                      yields acc_reward 0 at either end and :434-435 routes
#:                      acc_reward <= 0 to -0.5. A clip nobody solves and a clip
#:                      everybody solves are penalised alike.
#:   easy_only_penalty  keeps the cliff only for the always-solved clip; the
#:                      never-solved one gets the paper's eq. (4) value, 0.
#: The yaml default and arm_2b.sh's default RBAR_MODE are both_penalty;
#: test_proposer_rbar_bound_rewards pins the table, the yaml and the launcher
#: to each other.
R_BAR_BOUND_REWARD_MODES: dict[str, tuple[float, float]] = {
    "both_penalty": (-0.5, -0.5),
    "easy_only_penalty": (0.0, -0.5),
}
DEFAULT_R_BAR_BOUND_REWARDS: tuple[float, float] = R_BAR_BOUND_REWARD_MODES["both_penalty"]
#: Every proposer reward lives in [-1, 1]: -1 is gate A, 1 is the supremum of
#: 1 - r_bar. A boundary reward outside that range would rank a degenerate clip
#: below malformed output or above every learnable one, so it is refused.
R_BAR_BOUND_REWARD_RANGE: tuple[float, float] = (-1.0, 1.0)


def _check_bound_reward(key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"motion.{key} must be a number, got {value!r}")
    v = float(value)
    lo, hi = R_BAR_BOUND_REWARD_RANGE
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(
            f"motion.{key} must be finite and within [{lo}, {hi}], got {value!r}")
    return v


def resolve_r_bar_bound_rewards(motion_cfg, *, warn: bool = True) -> tuple[float, float]:
    """(reward at r_bar == 0, reward at r_bar == 1) from the motion config.

    Two ways to say it, and mixing them is an error rather than a precedence
    rule -- a reward that silently came from the other key is exactly the kind
    of thing that gets discovered three runs later:

    * ``proposer_r_bar_zero_reward`` + ``proposer_r_bar_one_reward``: the
      current keys. Both must be set.
    * ``proposer_degenerate_reward``: the pre-split single value (deprecated).
      Every checkpoint folder written before 2026-09-14 carries it in its
      experiment_signature.txt, and arm2_prompt.sh / solver_ppo_replay.sh /
      arm_2b.sh ARM 0-1 (and RBAR_MODE=legacy_arm2) still pass it, so those
      signatures keep matching on resume. When it is set the two new keys must
      be untouched (their yaml default) or equal to it.

    Raises ValueError, so a misconfigured run dies at startup rather than
    training for hours on a reward nobody chose. ``warn=False`` silences the
    deprecation line for the per-step call (it is printed once at startup).
    """
    legacy = motion_cfg.get("proposer_degenerate_reward")
    zero = motion_cfg.get("proposer_r_bar_zero_reward")
    one = motion_cfg.get("proposer_r_bar_one_reward")
    if legacy is not None:
        v = _check_bound_reward("proposer_degenerate_reward", legacy)
        explicit = tuple(None if x is None else float(x) for x in (zero, one))
        if explicit not in ((None, None), DEFAULT_R_BAR_BOUND_REWARDS, (v, v)):
            raise ValueError(
                "motion.proposer_degenerate_reward (deprecated, sets both ends) "
                f"= {legacy!r} conflicts with motion.proposer_r_bar_zero_reward / "
                f"proposer_r_bar_one_reward = {zero!r} / {one!r}. Drop the "
                "deprecated key or make the values agree.")
        if warn:
            print(f"[motion] WARNING: motion.proposer_degenerate_reward is deprecated; "
                  f"using {v} for both r_bar == 0 and r_bar == 1. New launchers set "
                  f"motion.proposer_r_bar_zero_reward / proposer_r_bar_one_reward.",
                  file=sys.stderr)
        return v, v
    if zero is None or one is None:
        raise ValueError(
            "motion.proposer_r_bar_zero_reward and motion.proposer_r_bar_one_reward "
            f"must both be set (got {zero!r} / {one!r}); the named choices are "
            f"{R_BAR_BOUND_REWARD_MODES}. The deprecated single key "
            "motion.proposer_degenerate_reward is accepted only on its own.")
    return (_check_bound_reward("proposer_r_bar_zero_reward", zero),
            _check_bound_reward("proposer_r_bar_one_reward", one))


def compute_r_bar(rows: list[dict[str, Any]], grades: list[str],
                  lambda_desc: float = 1.0) -> dict[str, float]:
    """Per-instance learnability from the graded solver rows.

    ``rows`` are the dicts from MotionEnvironment.build_solver_rows (need
    'instance_uid' and 'qtype'); ``grades`` align 1:1. parse_fail counts as 0
    toward r_bar (the answer was not correct) while still drawing its own
    solver penalty via SOLVER_REWARD.
    """
    num = defaultdict(float)
    n_mcq = defaultdict(int)
    desc = defaultdict(float)
    n_desc = defaultdict(int)
    has_desc = defaultdict(bool)
    for row, g in zip(rows, grades):
        uid = row["instance_uid"]
        correct = 1.0 if g == "correct" else 0.0
        if row["qtype"] == "mcq":
            num[uid] += correct
            n_mcq[uid] += 1
        else:
            desc[uid] += correct
            n_desc[uid] += 1
            has_desc[uid] = True
    out = {}
    for uid in set(num) | set(desc):
        denom = n_mcq[uid] + (lambda_desc if has_desc[uid] else 0.0)
        desc_mean = desc[uid] / max(n_desc[uid], 1)
        out[uid] = (num[uid] + lambda_desc * desc_mean) / max(denom, 1e-9)
    return out


def solver_scalar_rewards(grades: list[str],
                          reward_table: dict[str, float] | None = None
                          ) -> np.ndarray:
    table = reward_table or SOLVER_REWARD
    return np.asarray([table[g] for g in grades], dtype=np.float64)


def proposer_scalar_rewards(outcomes: list[str], uids: list[str | None],
                            r_bar: dict[str, float],
                            penalty_table: dict[str, float] | None = None,
                            *,
                            r_bar_zero_reward: float | None = None,
                            r_bar_one_reward: float | None = None,
                            degenerate: float | None = None,
                            miss_counter: list | None = None,
                            ) -> np.ndarray:
    """One scalar per proposer response, ordered like the proposer batch.

    ``uids[i]`` is the instance uid for 'scored' proposals (to look up r_bar)
    and None for penalty rows.

    Tiers:
        parse fail          -1.0                  (gate A)
        validation fail     -0.5                  (gate B)
        valid, r_bar == 0   ``r_bar_zero_reward``  nobody solved it
        valid, r_bar == 1   ``r_bar_one_reward``   everybody solved it
        valid, otherwise    1 - r_bar in (0, 1)   (learnability)

    The two boundary rewards are required, and separately: the paper and the
    reference implementation disagree about them. Eq. (4) sends r_bar == 0 to
    0 and 1 - r_bar is 0 at r_bar == 1 anyway, so a valid-but-worthless task
    scores 0 while -0.5 is reserved for failed validation; the code branches
    on ``acc_reward > 0`` (reward_managers.py:820 -> :434-435) and drops both
    ends to -0.5, collapsing two tiers into one. Measured over three 2B runs
    that cliff fired on 15-18% of proposals overall, on roughly half of every
    valid `right` proposal (r_bar 0.93) and on essentially every stationary
    one (r_bar ~1.0). Which end deserves the penalty is an experiment, not a
    setting to guess at: rewards.R_BAR_BOUND_REWARD_MODES names the two arms.

    ``degenerate`` is the pre-split alias that sets both ends to one value
    (-0.5 reproduces the reference code, 0.0 the paper); it cannot be combined
    with the explicit keys.

    A missing r_bar for a scored row is a bug, not a difficulty of 0 -- it is
    counted in ``miss_counter`` and paid ``r_bar_zero_reward`` (no evidence of a
    correct answer), which is what the single-value code did as well.
    """
    if degenerate is not None:
        if r_bar_zero_reward is not None or r_bar_one_reward is not None:
            raise ValueError(
                "pass either degenerate= (deprecated, sets both ends) or "
                "r_bar_zero_reward= + r_bar_one_reward=, not both")
        r_bar_zero_reward = r_bar_one_reward = float(degenerate)
    if r_bar_zero_reward is None or r_bar_one_reward is None:
        raise ValueError(
            "r_bar_zero_reward and r_bar_one_reward are both required "
            "(see rewards.resolve_r_bar_bound_rewards)")
    table = penalty_table or PROPOSER_PENALTY
    out = np.zeros(len(outcomes), dtype=np.float64)
    for i, (outcome, uid) in enumerate(zip(outcomes, uids)):
        if outcome in table:
            out[i] = table[outcome]
            continue
        # 'scored'. A missing r_bar is a bug, not a difficulty of 0: defaulting
        # it silently turns a lookup failure into a plausible-looking reward.
        if uid not in r_bar:
            if miss_counter is not None:
                miss_counter.append(uid)
            out[i] = r_bar_zero_reward
            continue
        rb = float(r_bar[uid])
        if rb <= 0.0:
            out[i] = r_bar_zero_reward
        elif rb >= 1.0:
            out[i] = r_bar_one_reward
        else:
            out[i] = 1.0 - rb
    return out


def make_sparse_reward_tensor(response_mask: torch.Tensor,
                              scalars: np.ndarray) -> torch.Tensor:
    """[bs, resp_len] tensor with each scalar on the last valid response token.

    Rows whose response is entirely masked (shouldn't happen, but a fully
    truncated generation could) put the reward on position 0 so it is not lost.
    """
    assert response_mask.dim() == 2 and response_mask.shape[0] == len(scalars)
    reward = torch.zeros_like(response_mask, dtype=torch.float32)
    lengths = response_mask.sum(dim=-1)
    last = (lengths - 1).clamp(min=0)
    reward[torch.arange(reward.shape[0]), last] = torch.tensor(
        scalars, dtype=torch.float32)
    return reward


# ------------------------------------------------------------------ metrics


def scalar_stats(key_prefix: str, values) -> dict[str, float]:
    """mean/std/min/max/p50 of one scalar family, e.g. rewards or advantages."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {}
    return {
        f"{key_prefix}_mean": float(v.mean()),
        f"{key_prefix}_std": float(v.std()),
        f"{key_prefix}_min": float(v.min()),
        f"{key_prefix}_max": float(v.max()),
        f"{key_prefix}_p50": float(np.median(v)),
    }


def per_class_metrics(rows: list[dict[str, Any]], grades: list[str],
                      key_prefix: str, qtype: str | None = None) -> dict[str, float]:
    """Accuracy + parse_fail rate per motion class, e.g. 'motion/solve'.

    ``qtype`` filters to one question type (validation's class accuracy is
    MCQ-only by convention); None counts every row."""
    by_class: dict[str, list[str]] = defaultdict(list)
    for row, g in zip(rows, grades):
        if qtype is not None and row["qtype"] != qtype:
            continue
        by_class[row["target_class"]].append(g)
    m: dict[str, float] = {}
    for cls, gs in by_class.items():
        m[f"{key_prefix}_acc/{cls}"] = float(np.mean(
            [g == "correct" for g in gs]))
        m[f"{key_prefix}_parse_fail/{cls}"] = float(np.mean(
            [g == "parse_fail" for g in gs]))
        m[f"{key_prefix}_n/{cls}"] = float(len(gs))
    return m


def per_qtype_metrics(rows: list[dict[str, Any]], grades: list[str],
                      key_prefix: str) -> dict[str, float]:
    """acc + parse_fail per qtype; shared by the train step ("motion/solve")
    and the held-out eval ("val/motion") so the two stay comparable."""
    m: dict[str, float] = {}
    for qt in ("mcq", "open"):
        g = [x for r, x in zip(rows, grades) if r["qtype"] == qt]
        if g:
            m[f"{key_prefix}_{qt}_acc"] = float(np.mean(
                [x == "correct" for x in g]))
            m[f"{key_prefix}_{qt}_parse_fail"] = float(np.mean(
                [x == "parse_fail" for x in g]))
    return m


def per_class_proposal_metrics(proposals: list,
                               classes: tuple[str, ...]) -> dict[str, float]:
    """Gate outcomes split by the class the environment ASKED for.

    Only meaningful under class conditioning; returns {} otherwise. Every class
    gets a key even when it has no proposals, because a class silently missing
    from the dashboard is how the stationary collapse hid for three runs.

    The headline series is ``motion/class_mismatch/{cls}``: the share of a
    class's proposals that built something else. It should start high for
    'does_not_move' -- the model has to emit is_static, a pattern it produced
    zero times in 721 free proposals -- and fall as the proposer learns the
    instruction. ``motion/mismatch_to/{cls}`` says what it builds instead.
    """
    targeted = [p for p in proposals if getattr(p, "target_class", None)]
    if not targeted:
        return {}
    # Since 2026-09-14 a gate-A failure keeps the class it was asked for, so
    # ``targeted`` now includes parse failures. gate_a_rate/{cls} is over ALL
    # of the class's proposals (before the fix it was identically 0: those rows
    # had no class and fell out of ``targeted``). class_mismatch/{cls} and
    # valid_rate/{cls} stay over the PARSEABLE ones, as the docstring above and
    # every earlier run define them -- an unparseable response says nothing
    # about whether the proposer obeys the class instruction, and changing the
    # denominator would break the curve against the runs before the fix.
    m: dict[str, float] = {}
    by_target: dict[str, list] = {c: [] for c in classes}
    for p in targeted:
        by_target.setdefault(p.target_class, []).append(p)
    fell_to: dict[str, int] = defaultdict(int)
    n_parseable_total = 0
    for cls in classes:
        ps = by_target.get(cls, [])
        m[f"motion/target_class/{cls}"] = float(len(ps))
        if not ps:
            continue
        n = len(ps)
        parseable = [p for p in ps if p.outcome != "parse_fail"]
        n_parseable_total += len(parseable)
        m[f"motion/gate_a_rate/{cls}"] = (n - len(parseable)) / n
        if not parseable:
            continue
        mismatched = [p for p in parseable
                      if any(r.startswith("class_mismatch") for r in p.reasons)]
        m[f"motion/class_mismatch/{cls}"] = len(mismatched) / len(parseable)
        m[f"motion/valid_rate/{cls}"] = sum(
            1 for p in parseable if p.outcome == "scored") / len(parseable)
        for p in mismatched:
            if p.realized_class:
                fell_to[p.realized_class] += 1
    total_mismatch = sum(fell_to.values())
    m["motion/class_mismatch_rate"] = (
        total_mismatch / n_parseable_total if n_parseable_total else 0.0)
    for cls in classes:
        m[f"motion/mismatch_to/{cls}"] = (
            fell_to.get(cls, 0) / total_mismatch if total_mismatch else 0.0)
    return m


#: Coarse r_bar buckets. The middle one is the band the reward optimises
#: (0.2-0.5; expected reward peaks near 0.22 at 10 scoring rollouts, 0.26 at 8).
R_BAR_BINS = (("zero", 0.0, 0.0), ("low", 0.0, 0.2), ("band", 0.2, 0.5),
              ("high", 0.5, 1.0), ("one", 1.0, 1.0))


def r_bar_histogram(proposals: list, r_bar: dict[str, float],
                    classes: tuple[str, ...]) -> dict[str, float]:
    """Where a class's proposals actually land on the difficulty scale.

    This is the instrument that replaces the number in the prompt. Once
    motion.ref_show_r_bar is off the proposer is no longer TOLD to aim at
    0.2-0.5 -- it has to learn the band from reward alone -- so the question
    "did removing the crutch cost anything" needs an answer from the run itself.
    A healthy class puts most of its mass in ``band``; mass piling into ``zero``
    and ``one`` is the collapse the cliff punishes, and is the signal to turn
    ref_show_r_bar back on and compare.

    Fractions are over the class's SCORED proposals (a rejected one has no r_bar).
    """
    scored = [p for p in proposals
              if p.outcome == "scored" and p.uid in r_bar]
    if not scored:
        return {}
    m: dict[str, float] = {}
    by_class: dict[str, list[float]] = {}
    for p in scored:
        cls = getattr(p, "target_class", None) or (
            "does_not_move" if (p.knobs or {}).get("is_static")
            else (p.knobs or {}).get("direction"))
        by_class.setdefault(cls, []).append(float(r_bar[p.uid]))
    for cls in classes:
        vals = by_class.get(cls, [])
        if not vals:
            continue
        n = len(vals)
        for name, lo, hi in R_BAR_BINS:
            if lo == hi:
                k = sum(1 for v in vals if v == lo)
            elif name == "low":
                k = sum(1 for v in vals if lo < v < hi)
            elif name == "band":
                k = sum(1 for v in vals if lo <= v <= hi)
            else:
                k = sum(1 for v in vals if lo < v < hi)
            m[f"motion/r_bar_hist/{cls}/{name}"] = k / n
    return m


def solve_pool_metrics(solve_dicts: list[dict[str, Any]], current_step: int,
                       classes: tuple[str, ...]) -> dict[str, float]:
    """Is a class actually being fed, or is the loop recycling its seeds?

    The empty-bucket fallback counter cannot see this. The common failure is a
    bucket that is NOT empty but holds only the initial seeds, because the
    proposer stopped producing that class (or the class gate keeps rejecting
    what it does produce). The counter stays 0 while the solver re-solves the
    same handful of clips forever.

    Three series per class, all read off the solve batch that was actually
    trained on:
      seed_frac   share drawn from the seed set (step 0)
      age_mean    mean staleness in steps
      unique_frac distinct clips / batch size -- 1.0 is healthy, low means repeats

    The judgement this exists to support: **high seed_frac + high training
    accuracy + low held-out accuracy is memorisation, not learning.** Job 181808
    showed exactly that shape -- seeded stationary clips at 100% train against
    11% val. When it appears, do not read the class's val number as progress;
    look at motion/class_mismatch/{cls} first, because the reason nothing new is
    flowing in is almost always the gate.
    """
    if not solve_dicts or "class" not in solve_dicts[0]:
        return {}
    m: dict[str, float] = {}
    by_class: dict[str, list] = {c: [] for c in classes}
    for d in solve_dicts:
        by_class.setdefault(d["class"], []).append(d)
    for cls in classes:
        ds = by_class.get(cls, [])
        if not ds:
            continue
        n = len(ds)
        m[f"motion/solve_seed_frac/{cls}"] = sum(
            1 for d in ds if int(d["step"]) == 0) / n
        m[f"motion/solve_age_mean/{cls}"] = sum(
            current_step - int(d["step"]) for d in ds) / n
        shas = {d.get("spec_sha") for d in ds if d.get("spec_sha")}
        if shas:
            m[f"motion/solve_unique_frac/{cls}"] = len(shas) / n
    return m


def motion_metrics(proposals: list, rows: list[dict[str, Any]],
                   grades: list[str], r_bar: dict[str, float],
                   lambda_desc: float = 1.0) -> dict[str, float]:
    """Step metrics (plan.md §8 monitoring hooks). Keys prefixed 'motion/'."""
    m: dict[str, float] = {}
    n = max(len(proposals), 1)
    outcomes = [p.outcome for p in proposals]
    m["motion/gate_a_rate"] = outcomes.count("parse_fail") / n
    m["motion/gate_b_rate"] = outcomes.count("rejected") / n
    m["motion/valid_rate"] = outcomes.count("scored") / n
    reason_counts = defaultdict(int)
    for p in proposals:
        for r in p.reasons:
            reason_counts[r.split(":")[0]] += 1
    for reason, c in reason_counts.items():
        m[f"motion/reject/{reason}"] = c / n
    # gate_b now carries two different failures -- the validator rejecting a
    # clip, and the proposer ignoring its assigned class. Split them, or the
    # -0.5 bucket is uninterpretable.
    m["motion/gate_b_validator_rate"] = (
        m["motion/gate_b_rate"] - m.get("motion/reject/class_mismatch", 0.0))

    # proposer class distribution over VALID proposals -- with no assigned
    # target classes, this is the collapse alarm: one class swallowing the
    # distribution means the proposer stopped exploring
    prop_classes = ["does_not_move" if p.knobs.get("is_static")
                    else p.knobs.get("direction")
                    for p in proposals if p.outcome == "scored" and p.knobs]
    if prop_classes:
        for cls in ("right", "left", "up", "down", "does_not_move"):
            m[f"motion/prop_class/{cls}"] = prop_classes.count(cls) / len(prop_classes)

    # format-wise accuracy + the gap that decides the desc-baseline choice (§6.2)
    mcq_correct = [1.0 if g == "correct" else 0.0
                   for row, g in zip(rows, grades) if row["qtype"] == "mcq"]
    open_correct = [1.0 if g == "correct" else 0.0
                    for row, g in zip(rows, grades) if row["qtype"] == "open"]
    mcq_pf = [1.0 if g == "parse_fail" else 0.0
              for row, g in zip(rows, grades) if row["qtype"] == "mcq"]
    open_pf = [1.0 if g == "parse_fail" else 0.0
               for row, g in zip(rows, grades) if row["qtype"] == "open"]
    if mcq_correct:
        m["motion/r_bar_mcq"] = float(np.mean(mcq_correct))
        m["motion/solver_parse_fail_mcq"] = float(np.mean(mcq_pf))
    if open_correct:
        m["motion/r_bar_desc"] = float(np.mean(open_correct))
        m["motion/solver_parse_fail_desc"] = float(np.mean(open_pf))
    if mcq_correct and open_correct:
        m["motion/mcq_desc_gap"] = m["motion/r_bar_mcq"] - m["motion/r_bar_desc"]

    # class-wise learnability (does_not_move collapse watch, plan.md §8-7)
    uid_class = {row["instance_uid"]: row["target_class"] for row in rows}
    by_class = defaultdict(list)
    for uid, rb in r_bar.items():
        by_class[uid_class.get(uid, "unknown")].append(rb)
    for cls, vals in by_class.items():
        m[f"motion/learnability/{cls}"] = float(np.mean(
            [0.0 if v <= 0 else 1.0 - v for v in vals]))
        m[f"motion/r_bar/{cls}"] = float(np.mean(vals))

    scored_rb = list(r_bar.values())
    if scored_rb:
        m.update(scalar_stats("motion/r_bar", scored_rb))
        m["motion/proposer_zero_cliff_rate"] = float(
            np.mean([v <= 0.0 for v in scored_rb]))
    return m
