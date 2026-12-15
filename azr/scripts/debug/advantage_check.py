"""Debug entrypoint: drive the REAL advantage estimators on crafted cases.

Like render_spec.py / gate_check.py this is a thin launcher on the actual
training code (video_azr/advantage.py), so breakpoints land on real functions.
Each case reproduces a design property and self-checks it:

  batch_whiten (default)      AZR reinforce++ parity: (r - mean)/std over the batch
  group_mean mode             trivial clip auto-cancels; no sigma division
  per_format grouping         MCQ baseline = the clip's 10 rows; open = batch open
  proposer                    z-score scored only; penalty rows fixed
  broadcast                   scalar advantage -> masked token grid

Run from VS Code via "Video-AZR: advantage check", or:
  python azr/scripts/debug/advantage_check.py
"""
from __future__ import annotations

from pathlib import Path

VIDEO_AZR = Path(__file__).resolve().parents[2]
import _bootstrap  # noqa: E402,F401  (inserts azr/ AND the repo root)

import numpy as np
import torch

from video_azr.advantage import (
    broadcast_to_tokens,
    proposer_scalar_advantage,
    solver_scalar_advantage,
)

# One instance = 11 solver rows: 10 circular-MCQ + 1 open.
UIDS = ["A"] * 11 + ["B"] * 11
QTYPES = (["mcq"] * 10 + ["open"]) * 2


def check(name: str, cond: bool) -> bool:
    print(f"  [{'OK' if cond else 'XX'}] {name}")
    return cond


def case_batch_whiten() -> bool:
    print("batch_whiten (default) -- whole-batch (r - mean)/std, AZR parity")
    rewards = np.array([1.0] * 11 + [1.0, 1.0] + [0.0] * 9)
    adv = solver_scalar_advantage(rewards, UIDS, QTYPES)
    print(f"    mean={adv.mean():.2e} std={adv.std():.6f}")
    ok = check("batch mean ~0", abs(adv.mean()) < 1e-9)
    ok &= check("batch std ~1", abs(adv.std() - 1.0) < 1e-3)
    ok &= check("order preserved (correct > wrong)", adv[0] > adv[13])
    return ok


def case_per_instance() -> bool:
    print("group_mean mode -- trivial clip auto-cancels")
    # clip A all-correct (trivial); clip B 2/11 correct (hard)
    rewards = np.array([1.0] * 11 + [1.0, 1.0] + [0.0] * 9)
    adv = solver_scalar_advantage(rewards, UIDS, QTYPES, "merged_11",
                                  mode="group_mean")
    print(f"    A baseline={rewards[:11].mean():.3f} adv={np.round(adv[:11],3).tolist()}")
    print(f"    B baseline={rewards[11:].mean():.3f} adv[correct]={adv[11]:.3f} "
          f"adv[wrong]={adv[13]:.3f}")
    ok = check("trivial clip A all-zero", bool(np.allclose(adv[:11], 0.0)))
    ok &= check("groups each sum to 0",
                abs(adv[:11].sum()) < 1e-9 and abs(adv[11:].sum()) < 1e-9)
    ok &= check("hard clip B correct row = 1 - 2/11", abs(adv[11] - (1 - 2 / 11)) < 1e-9)
    return ok


def case_no_sigma() -> bool:
    print("group_mean has no sigma division -- raw-reward units")
    b = np.array([1.0, 1.0] + [0.0] * 9)          # clip B's 11 rewards
    ours = (b - b.mean())[0]
    grpo = ((b - b.mean()) / (b.std() + 1e-6))[0]  # GRPO would divide by std
    print(f"    ours(no-sigma)={ours:.3f}  GRPO(/sigma)={grpo:.3f}  "
          f"({grpo/ours:.2f}x amplified)")
    adv = solver_scalar_advantage(b, ["B"] * 11, ["mcq"] * 10 + ["open"], "merged_11",
                                  mode="group_mean")
    return check("estimator output equals raw mean-subtracted (no /std)",
                 abs(adv[0] - ours) < 1e-9)


def case_per_format() -> bool:
    print("per_format -- MCQ baseline = clip's 10 rows; open = batch open mean")
    rewards = np.array([1.0] * 10 + [1.0] + [0.0] * 10 + [0.0])  # A all-correct, B all-wrong
    adv = solver_scalar_advantage(rewards, UIDS, QTYPES, "per_format",
                                  mode="group_mean")
    print(f"    A MCQ all-correct -> adv[:10] sum={adv[:10].sum():.3f}")
    print(f"    open rows (A=1,B=0) -> batch mean 0.5 -> A={adv[10]:.3f} B={adv[21]:.3f}")
    ok = check("A MCQ group cancels", abs(adv[:10].sum()) < 1e-9)
    ok &= check("open baselined on batch mean (+/-0.5)",
                abs(adv[10] - 0.5) < 1e-9 and abs(adv[21] + 0.5) < 1e-9)
    return ok


def case_proposer() -> bool:
    print("proposer -- z-score scored only; penalty rows fixed")
    outcomes = ["scored", "scored", "scored", "parse_fail", "rejected"]
    pr = np.array([0.8, 0.6, 0.4, -1.0, -0.5])
    adv = proposer_scalar_advantage(pr, outcomes)
    print(f"    scored adv={np.round(adv[:3],3).tolist()} (mean {adv[:3].mean():.6f})")
    print(f"    penalty adv={adv[3]:.1f},{adv[4]:.1f} (fixed)")
    adv1 = proposer_scalar_advantage(np.array([0.7, -1.0]), ["scored", "parse_fail"])
    ok = check("scored mean 0 + descending",
               abs(adv[:3].mean()) < 1e-6 and adv[0] > adv[1] > adv[2])
    ok &= check("penalties untouched", adv[3] == -1.0 and adv[4] == -0.5)
    ok &= check("single scored -> 0 (no signal)", adv1[0] == 0.0)
    return ok


def case_broadcast() -> bool:
    print("broadcast -- scalar advantage -> masked token grid")
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    out = broadcast_to_tokens(np.array([2.0, -1.0]), mask)
    print(f"    {out.tolist()}")
    return check("masked positions are 0",
                 out[0].tolist() == [2.0, 2.0, 0.0] and out[1].tolist() == [-1.0, -1.0, -1.0])


def case_token_unit() -> bool:
    print("token-unit modes -- reward repeated once per valid token, i.e. "
          "length-weighted mean/std; NOT a discount")
    rewards = np.array([1.0, -0.5])
    lengths = [2, 8]
    st: dict = {}
    resp = solver_scalar_advantage(rewards, ["A", "B"], ["mcq"] * 2,
                                   mode="batch_whiten", lengths=lengths, stats=st)
    mu_resp = st["mu"]["all"]
    st = {}
    tok = solver_scalar_advantage(rewards, ["A", "B"], ["mcq"] * 2,
                                  mode="batch_token_whiten", lengths=lengths, stats=st)
    mu_tok, sd_tok = st["mu"]["all"], st["sigma"]["all"]
    rep = np.repeat(rewards, lengths)
    print(f"    response-unit mean={mu_resp:+.3f}  token-unit mean={mu_tok:+.3f} "
          f"std={sd_tok:.3f}  (np.repeat: mean={rep.mean():+.3f} std={rep.std():.3f})")
    ok = check("response-unit mean is 0.25", abs(mu_resp - 0.25) < 1e-12)
    ok &= check("token-unit mean is -0.2 (L=2 at +1, L=8 at -0.5)", abs(mu_tok + 0.2) < 1e-12)
    ok &= check("token-unit std equals np.repeat's", abs(sd_tok - rep.std()) < 1e-12)
    ok &= check("token advantage = (r - mu)/(std + eps)",
                np.allclose(tok, (rewards - rep.mean()) / (rep.std() + 1e-6)))
    ok &= check("order preserved (correct > wrong) in both units",
                resp[0] > resp[1] and tok[0] > tok[1])
    # a row with no valid tokens gets exactly 0 (nothing to broadcast to)
    z = solver_scalar_advantage(np.array([1.0, -0.5, 0.0]), ["A"] * 3, ["mcq"] * 3,
                                mode="batch_token_whiten", lengths=[4, 0, 6])
    ok &= check("zero-length row -> advantage 0", z[1] == 0.0 and np.isfinite(z).all())
    # proposer: same rule, rejected rows included (unlike 'batch')
    p = proposer_scalar_advantage(np.array([0.7, -0.5]), ["scored", "rejected"],
                                  mode="batch_token_zscore", lengths=[10, 3])
    ok &= check("proposer batch_token_zscore includes the rejected row",
                p[1] != -0.5 and np.isfinite(p).all())
    return ok


def main() -> int:
    cases = [case_batch_whiten, case_per_instance, case_no_sigma, case_per_format,
             case_proposer, case_broadcast, case_token_unit]
    all_ok = True
    for fn in cases:
        ok = fn()
        all_ok &= ok
        print()
    print(f"{'ALL OK' if all_ok else 'FAILURES PRESENT'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
