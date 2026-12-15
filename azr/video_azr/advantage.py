"""Custom advantage estimators for Video-AZR (plan.md §6.2).

Motion batches do NOT go through verl's compute_advantage: that would mix
proposer penalty rows into solver statistics. Instead each motion sub-batch
gets its own estimator -- the TRR++ "per-task baseline" spirit, and also what
AZR itself does (compute_advantage per problem-type sub-batch,
azr_ray_trainer.py:1028).

Solver (outcome-level: scalar advantage broadcast over response tokens x
response_mask), per ``mode``:
    'batch_whiten' (default) -> A = (r - mean) / (std + eps) over the WHOLE
        solver sub-batch, no grouping. This is what AZR's
        reinforce_plus_plus + masked_whiten does to a sparse terminal reward
        (core_algos.py compute_reinforce_plus_plus_outcome_advantage).
    'group_mean'   -> A = r - mean(group), NO sigma (the pre-parity mode)
    'group_whiten' -> A = (r - mean(group)) / (std(group) + eps), GRPO-style
    group modes group per ``desc_baseline``:
        'merged_11'  -> group = all rows belonging to the instance
        'per_format' -> MCQ group = the instance's MCQ rows;
                        open baseline = batch mean of all open rewards
        'per_instance_format' -> separate MCQ/open groups within each instance

Proposer:
    scored rows:  A = (R - mu_valid) / (sigma_valid + eps)   over scored ONLY
    penalty rows: A = R  (fixed -1 / -0.5, not normalized)

Token-unit modes (2026-09-26): ``*_token_*``. Same (r - mu) / (sigma + eps)
rule, but mu/sigma are taken over the population in which each response's
scalar reward is repeated once per valid response token (``lengths`` =
``response_mask.sum(-1)``, EOS included -- the number ``grade_with_cap`` sees).
That population's mean/std is exactly the length-weighted mean / population std
of the scalars, so no repeated array is built. The result is still one scalar
per response, broadcast over its valid tokens like every other mode. This is
NOT a time discount or a return: a 2-token +1 and an 8-token -0.5 give a
response-unit mean of +0.25 and a token-unit mean of -0.2, that is all.
A row with zero valid tokens carries no gradient (nothing to broadcast to) and
gets advantage 0 rather than (r - mu) / eps.
    solver:   class_token_whiten (per class, weights = lengths)
              batch_token_whiten (whole solver sub-batch, weights = lengths)
    proposer: batch_zscore        (whole proposer sub-batch, ALL rows incl.
                                   rejected, response unit -- unlike ``batch``)
              class_token_zscore  (per class, ALL rows, weights = lengths)
              batch_token_zscore  (whole sub-batch, ALL rows, weights = lengths)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

SOLVER_ADV_MODES = ("batch_whiten", "group_mean", "group_whiten",
                    "class_whiten", "class_mean",
                    "class_token_whiten", "batch_token_whiten")
SOLVER_TOKEN_MODES = ("class_token_whiten", "batch_token_whiten")


def _check_lengths(lengths, n: int) -> np.ndarray:
    """Valid-token counts per row, as float64 weights. Must line up with the
    rewards and be finite non-negative integers (``response_mask.sum(-1)``
    arrives as a list of ints, or as integer-valued floats via ``.tolist()``)."""
    w = np.asarray(lengths, dtype=np.float64)
    assert w.shape == (n,), f"lengths has shape {w.shape}, expected ({n},)"
    assert np.all(np.isfinite(w)), "lengths must be finite"
    assert np.all(w >= 0), "lengths must be non-negative"
    assert np.all(w == np.floor(w)), "lengths must be integers (token counts)"
    return w


def _weighted_whiten(vals: np.ndarray, w: np.ndarray,
                     eps: float) -> tuple[np.ndarray, float, float]:
    """(vals - mu) / (sigma + eps) with weighted mean and weighted POPULATION
    std -- identical to np.mean/np.std over ``np.repeat(vals, w)``. Returns
    (adv, mu, sigma). Rows with w == 0 get 0; if every w is 0 so does the
    whole batch (mu, sigma reported as 0)."""
    total = float(w.sum())
    if total <= 0.0:
        return np.zeros_like(vals), 0.0, 0.0
    mu = float((w * vals).sum() / total)
    sigma = float(np.sqrt((w * (vals - mu) ** 2).sum() / total))
    # sigma == 0 leaves every weighted row at exactly 0; the eps only matters
    # for rows with w == 0, which are zeroed explicitly below
    adv = (vals - mu) / (sigma + eps)
    adv[w == 0.0] = 0.0
    return adv, mu, sigma


def _fill_stats(stats: dict | None, key: str, vals: np.ndarray, adv: np.ndarray,
                mu: float, sigma: float, w: np.ndarray | None,
                scored: np.ndarray | None = None) -> None:
    """The per-class stats block the trainer logs (mu/sigma/n/absmax/degenerate,
    plus n_scored/degenerate_all_rejected for the proposer), with the token
    count ``n_tok`` when lengths are known. Batch-wide modes use key 'all'."""
    if stats is None:
        return
    stats.setdefault("mu", {})[key] = float(mu)
    stats.setdefault("sigma", {})[key] = float(sigma)
    stats.setdefault("n", {})[key] = int(len(vals))
    if w is not None:
        stats.setdefault("n_tok", {})[key] = float(w.sum())
    stats.setdefault("absmax", {})[key] = float(np.abs(adv).max()) if len(adv) else 0.0
    degenerate = float(sigma == 0.0)
    stats.setdefault("degenerate", {})[key] = degenerate
    if scored is not None:
        n_scored = int(scored.sum())
        stats.setdefault("n_scored", {})[key] = n_scored
        stats.setdefault("degenerate_all_rejected", {})[key] = float(
            degenerate and n_scored == 0)


def _class_weighted(rewards: np.ndarray, classes: list[str], w: np.ndarray,
                    eps: float, stats: dict | None,
                    scored: np.ndarray | None = None) -> np.ndarray:
    """Token-unit whitening inside each class: _weighted_whiten per class."""
    adv = np.zeros_like(rewards)
    idx_by_class: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(classes):
        idx_by_class[c].append(i)
    for cls, idx in idx_by_class.items():
        sub = np.asarray(idx)
        a, mu, sigma = _weighted_whiten(rewards[sub], w[sub], eps)
        adv[sub] = a
        _fill_stats(stats, cls, rewards[sub], a, mu, sigma, w[sub],
                    None if scored is None else scored[sub])
    return adv


def _class_groups(rewards: np.ndarray, classes: list[str], whiten: bool,
                  eps: float, stats: dict | None,
                  w: np.ndarray | None = None) -> np.ndarray:
    """A separate baseline per motion class -- AZR's TRR++ with 5 task types.

    Whitening the whole sub-batch as one population buries a structurally hard
    class: every one of its rows sits below the global mean, so the class gets a
    uniform push down no matter which of its rows was the better answer. Per
    class, the mean is 0 *within* the class, so "did well for a stationary clip"
    still earns a positive advantage. Splitting the solve batch evenly across
    classes and then normalising them together would undo the split.

    **This is a trade, not a free win.** A class that goes 0/B or B/B in a batch
    has every row on the same reward, so r - mu is exactly 0 and the class
    contributes NOTHING to that update -- and that happens most often to the
    class that is most broken. Whitening the whole batch at least gave those
    rows a negative advantage, which for the solver is harmless in the way it is
    not for the proposer (the class is not an action it chooses, so pushing down
    a wrong answer just lowers that option's probability). So: per class rescues
    "did well within a hard class" and gives up "learned something from a class
    that failed completely". ``stats['degenerate'][cls]`` is 1.0 on exactly
    those steps -- watch it per class, because ten degenerate steps in a row for
    stationary means the solver did zero learning on stationary for ten steps,
    which is a direct answer to why its val is flat. The probability falls fast
    with B (one correct answer breaks it), which is another reason to prefer
    B=32 over B=16.

    Cost: mu and sigma are now estimated from B rows, not 5B.
    """
    adv = np.zeros_like(rewards)
    idx_by_class: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(classes):
        idx_by_class[c].append(i)
    for cls, idx in idx_by_class.items():
        vals = rewards[idx]
        mu = vals.mean()
        # sigma == 0 (all correct or all wrong) leaves every row at exactly
        # r - mu == 0, so the division is a no-op rather than a blow-up.
        scale = (vals.std() + eps) if whiten else 1.0
        adv[idx] = (vals - mu) / scale
        if stats is not None:
            stats.setdefault("mu", {})[cls] = float(mu)
            stats.setdefault("sigma", {})[cls] = float(vals.std())
            stats.setdefault("n", {})[cls] = len(idx)
            stats.setdefault("absmax", {})[cls] = float(np.abs(adv[idx]).max())
            stats.setdefault("degenerate", {})[cls] = float(vals.std() == 0.0)
            if w is not None:                 # observation only; adv unchanged
                stats.setdefault("n_tok", {})[cls] = float(w[idx].sum())
    return adv


def solver_scalar_advantage(rewards: np.ndarray, instance_uids: list[str],
                            qtypes: list[str],
                            desc_baseline: str = "per_instance_format",
                            mode: str = "batch_whiten",
                            eps: float = 1e-6,
                            *,
                            classes: list[str] | None = None,
                            stats: dict | None = None,
                            lengths=None) -> np.ndarray:
    assert mode in SOLVER_ADV_MODES, mode
    assert desc_baseline in (
        "merged_11", "per_format", "per_instance_format"), desc_baseline
    rewards = np.asarray(rewards, dtype=np.float64)
    w = _check_lengths(lengths, len(rewards)) if lengths is not None else None
    if mode in SOLVER_TOKEN_MODES:
        assert w is not None, f"{mode} needs lengths (valid tokens per row)"

    if mode in ("class_whiten", "class_mean", "class_token_whiten"):
        assert classes is not None and len(classes) == len(rewards), \
            "class_* advantage modes need a class per row"
        if mode == "class_token_whiten":
            return _class_weighted(rewards, classes, w, eps, stats)
        return _class_groups(rewards, classes, mode == "class_whiten", eps, stats, w)

    if mode == "batch_token_whiten":
        adv, mu, sigma = _weighted_whiten(rewards, w, eps)
        _fill_stats(stats, "all", rewards, adv, mu, sigma, w)
        return adv

    if mode == "batch_whiten":
        if len(rewards) < 2:
            adv = np.zeros_like(rewards)      # a 1-row batch carries no contrast
            _fill_stats(stats, "all", rewards, adv,
                        float(rewards.mean()) if len(rewards) else 0.0, 0.0, w)
            return adv
        adv = (rewards - rewards.mean()) / (rewards.std() + eps)
        # observation only (2026-09-26): the batch-wide stats under 'all', so
        # the response-unit and token-unit modes can be read side by side
        _fill_stats(stats, "all", rewards, adv, float(rewards.mean()),
                    float(rewards.std()), w)
        return adv

    adv = np.zeros_like(rewards)
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, (uid, qt) in enumerate(zip(instance_uids, qtypes)):
        if desc_baseline == "merged_11":
            groups[(uid,)].append(i)
        elif desc_baseline == "per_instance_format":
            groups[(uid, qt)].append(i)
        else:
            groups[(uid, qt) if qt == "mcq" else ("__open__",)].append(i)

    for idx in groups.values():
        baseline = rewards[idx].mean()
        scale = (rewards[idx].std() + eps) if mode == "group_whiten" else 1.0
        for i in idx:
            adv[i] = (rewards[i] - baseline) / scale
    return adv


PROPOSER_ADV_MODES = ("batch", "class_zscore", "class_center",
                      "class_zscore_valid_only",
                      "batch_zscore", "class_token_zscore", "batch_token_zscore")
PROPOSER_TOKEN_MODES = ("class_token_zscore", "batch_token_zscore")


def _proposer_batch(rewards: np.ndarray, scored: np.ndarray,
                    eps: float) -> np.ndarray:
    adv = rewards.copy()                      # penalty rows keep their fixed value
    if scored.sum() >= 2:
        mu = rewards[scored].mean()
        sigma = rewards[scored].std()
        adv[scored] = (rewards[scored] - mu) / (sigma + eps)
    elif scored.sum() == 1:
        adv[scored] = 0.0                     # a single valid proposal: no signal
    return adv


def proposer_scalar_advantage(rewards: np.ndarray, outcomes: list[str],
                              eps: float = 1e-6,
                              *,
                              classes: list[str] | None = None,
                              mode: str = "batch",
                              stats: dict | None = None,
                              lengths=None) -> np.ndarray:
    """Modes, all reachable so the choice can be an ablation rather than a guess:

    ``batch``  one population over the whole proposer sub-batch, scored rows
        only (today's behaviour).

    ``class_zscore_valid_only``  that same rule applied inside each class. This
        is the spec's wording, and it breaks exactly where it matters: a class
        whose proposals are mostly gate-rejected keeps those rows at a raw -0.5
        and z-scores the two or three survivors among themselves, so the class
        sums to a large negative -- a uniform push away from generating that
        class, which is what conditioning exists to prevent. Note the name: this
        is NOT the same computation as the solver's class_whiten, which is why
        it is not called class_zscore.

    ``class_zscore``  mu and sigma over ALL of the class's rows, rejected ones
        included. Symmetric with the solver's class_whiten, sums to 0 per class
        by construction, and gives the surviving proposal the largest signal of
        the three (on a 3-rejected/1-scored class: +1.73, against class_center's
        +0.90 and class_zscore_valid_only's 0.0).

    ``class_center``  the class mean over all rows, no sigma. Also sums to 0,
        with a smaller spread; avoids quantising onto a +-sqrt(n-1) ladder when
        only a handful of rows are scored.

    ``batch_zscore``  (2026-09-26) class_zscore's rule over the WHOLE proposer
        sub-batch: mu/sigma over ALL rows, rejected included, response unit.
        Not the same as ``batch``, which normalises scored rows only and leaves
        penalties raw -- the two are kept apart on purpose.

    ``class_token_zscore`` / ``batch_token_zscore``  the same two scopes with
        every row weighted by its valid token count (module docstring).
    """
    assert mode in PROPOSER_ADV_MODES, mode
    rewards = np.asarray(rewards, dtype=np.float64)
    scored = np.asarray([o == "scored" for o in outcomes], dtype=bool)
    w = _check_lengths(lengths, len(rewards)) if lengths is not None else None
    if mode in PROPOSER_TOKEN_MODES:
        assert w is not None, f"{mode} needs lengths (valid tokens per row)"

    if mode == "batch":
        adv = _proposer_batch(rewards, scored, eps)
        # observation only (2026-09-26): what the existing rule normalises
        # over -- the scored rows -- under 'all', with the full row count
        n_sc = int(scored.sum())
        mu = float(rewards[scored].mean()) if n_sc else 0.0
        sigma = float(rewards[scored].std()) if n_sc >= 2 else 0.0
        _fill_stats(stats, "all", rewards, adv, mu, sigma, w, scored)
        return adv

    if mode in ("batch_zscore", "batch_token_zscore"):
        ww = w if mode == "batch_token_zscore" else np.ones_like(rewards)
        adv, mu, sigma = _weighted_whiten(rewards, ww, eps)
        _fill_stats(stats, "all", rewards, adv, mu, sigma, w, scored)
        return adv

    assert classes is not None and len(classes) == len(rewards), \
        "class_* proposer modes need a class per row"
    if mode == "class_token_zscore":
        return _class_weighted(rewards, classes, w, eps, stats, scored)
    adv = np.zeros_like(rewards)
    idx_by_class: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(classes):
        idx_by_class[c].append(i)
    for cls, idx in idx_by_class.items():
        sub = np.asarray(idx)
        if mode == "class_center":
            adv[sub] = rewards[sub] - rewards[sub].mean()
        elif mode == "class_zscore":
            vals = rewards[sub]
            adv[sub] = (vals - vals.mean()) / (vals.std() + eps)
        else:                                  # class_zscore_valid_only
            adv[sub] = _proposer_batch(rewards[sub], scored[sub], eps)
        if stats is not None:
            n_scored = int(scored[sub].sum())
            # A class whose rows all carry the same reward gets advantage 0
            # everywhere -- no gradient at all. Two very different causes:
            #   all rejected -> the class cannot produce a valid proposal AND
            #       gets no pressure to learn how, because every row is -0.5 and
            #       the mean is -0.5. It also puts nothing in the buffer, so the
            #       solver starves on the same class in the same step. That is a
            #       NEW absorbing state, created by normalising per class: the
            #       old whole-batch baseline at least pushed those rows down.
            #       Round-robin keeps re-asking, and shared parameters leak some
            #       learning in from other classes, so it is not sealed -- but
            #       the direct corrective signal is zero.
            #   all scored, same reward -> nothing to learn this step. Normal.
            degenerate = float(rewards[sub].std() == 0.0)
            stats.setdefault("mu", {})[cls] = float(rewards[sub].mean())
            stats.setdefault("sigma", {})[cls] = float(rewards[sub].std())
            stats.setdefault("n_scored", {})[cls] = n_scored
            stats.setdefault("n", {})[cls] = len(idx)
            stats.setdefault("absmax", {})[cls] = float(np.abs(adv[sub]).max())
            stats.setdefault("degenerate", {})[cls] = degenerate
            stats.setdefault("degenerate_all_rejected", {})[cls] = float(
                degenerate and n_scored == 0)
            if w is not None:                 # observation only; adv unchanged
                stats.setdefault("n_tok", {})[cls] = float(w[sub].sum())
    return adv


def broadcast_to_tokens(scalars: np.ndarray,
                        response_mask: torch.Tensor) -> torch.Tensor:
    """Scalar-per-sequence -> [bs, resp_len] token-level advantages (masked)."""
    s = torch.tensor(np.asarray(scalars), dtype=torch.float32,
                     device=response_mask.device)
    return s.unsqueeze(-1) * response_mask.float()
