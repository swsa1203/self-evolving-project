"""Token-unit advantages through the REAL updates.annotate_for_update (CPU).

Only the model calls are stubbed (old log-prob pass, no reference policy). The
chain under test is the one _motion_step runs:
    generation.response_lengths(batch)          # valid tokens per row, EOS incl.
    -> solver_scalar_advantage(mode=*_token_*, lengths=...)
    -> annotate_for_update                       # broadcast over response_mask
    -> advantages / returns / response_mask as the actor receives them
    -> verl compute_policy_loss_vanilla (token-mean) gradient lives inside the mask
Rows of different lengths and right padding are deliberate: the same scalar
must land on every valid token of its row and nowhere else.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla

from video_azr import generation, updates
from video_azr.advantage import (
    broadcast_to_tokens,
    proposer_scalar_advantage,
    solver_scalar_advantage,
)

P, R = 4, 10                         # prompt width, response width (padded)
LENGTHS = [3, 10, 1, 6, 0]           # a full row, a 1-token row, an empty row
REWARDS = np.array([1.0, -0.5, 1.0, 0.0, -0.5])
CLASSES = ["a", "a", "b", "b", "b"]


def _batch() -> tuple[DataProto, torch.Tensor]:
    bs = len(LENGTHS)
    resp_mask = torch.zeros(bs, R, dtype=torch.long)
    for i, n in enumerate(LENGTHS):
        resp_mask[i, :n] = 1
    attn = torch.cat([torch.ones(bs, P, dtype=torch.long), resp_mask], dim=1)
    b = DataProto.from_dict(tensors={
        "prompts": torch.ones(bs, P, dtype=torch.long),
        "responses": torch.ones(bs, R, dtype=torch.long) * resp_mask,
        "attention_mask": attn,
        "response_mask": resp_mask.clone(),
    })
    return b, resp_mask


class _Trainer(SimpleNamespace):
    """Just what annotate_for_update touches on the trainer."""

    def _compute_old_log_prob(self, batch):
        torch.manual_seed(0)
        lp = torch.randn(len(batch), R)
        return DataProto.from_dict(tensors={"old_log_probs": lp,
                                            "entropys": torch.zeros(len(batch), R)}), None


def _trainer(motion_cfg: dict) -> _Trainer:
    return _Trainer(
        use_reference_policy=False,
        motion_cfg=motion_cfg,
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(temperature=1.0))))


@pytest.mark.parametrize("role,mode", [
    ("solve", "class_token_whiten"), ("solve", "batch_token_whiten"),
    ("propose", "class_token_zscore"), ("propose", "batch_token_zscore"),
    ("propose", "batch_zscore"),
])
def test_lengths_to_actor_input(role, mode):
    batch, resp_mask = _batch()
    lengths = generation.response_lengths(batch)
    assert lengths == LENGTHS, "response_lengths is the response_mask row sum"

    st: dict = {}
    if role == "solve":
        scal = solver_scalar_advantage(REWARDS, [f"u{i}" for i in range(5)], ["mcq"] * 5,
                                       mode=mode, classes=CLASSES, lengths=lengths, stats=st)
    else:
        scal = proposer_scalar_advantage(REWARDS, ["scored", "rejected", "scored",
                                                   "parse_fail", "scored"],
                                         mode=mode, classes=CLASSES, lengths=lengths, stats=st)
    if "token" in mode:
        assert scal[4] == 0.0, "the empty row carries no advantage"
    assert all(v == len([c for c in CLASSES if c == k]) if k != "all" else v == 5
               for k, v in st["n"].items())

    metrics, timing = {}, {}
    out = updates.annotate_for_update(_trainer({}), batch, REWARDS, scal, role,
                                      metrics, timing)

    adv = out.batch["advantages"]
    assert torch.equal(adv, broadcast_to_tokens(scal, resp_mask))
    for i, n in enumerate(LENGTHS):
        assert torch.all(adv[i, :n] == float(scal[i]))
        assert torch.all(adv[i, n:] == 0)
    assert torch.equal(out.batch["returns"], adv), "returns is a copy of advantages"
    assert torch.equal(out.batch["response_mask"], resp_mask), "mask untouched"
    # sparse reward on the last valid token (row with 0 tokens: slot 0, never read)
    tl = out.batch["token_level_rewards"]
    for i, n in enumerate(LENGTHS):
        if n:
            assert tl[i, n - 1] == float(REWARDS[i]) and tl[i, :n - 1].sum() == 0
    assert "old_log_probs" in out.batch.keys() and "entropys" not in out.batch.keys()
    assert metrics[f"{role}/active_tokens"] == float(sum(LENGTHS))
    assert metrics[f"{role}/rows"] == 5.0
    assert out.meta_info["global_token_num"] == [P + n for n in LENGTHS]

    # the actor's view: token-mean policy loss, gradient only inside the mask,
    # token-unit advantage sums to ~0 over the tokens it is spread on
    mask = out.batch["response_mask"].float()
    if mode.endswith(("token_whiten", "token_zscore")):
        assert float((adv * mask).sum()) == pytest.approx(0.0, abs=1e-5)

    class _Cfg(SimpleNamespace):
        def get(self, key, default=None):
            return getattr(self, key, default)

    cfg = _Cfg(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=3.0,
               global_batch_info={"dp_size": 1, "batch_num_tokens": int(mask.sum()),
                                  "global_batch_size": None, "loss_scale_factor": None})
    old_lp = out.batch["old_log_probs"]
    lp = (old_lp + 0.1 * torch.randn_like(old_lp)).requires_grad_()
    loss, _ = compute_policy_loss_vanilla(old_lp, lp, adv, mask, "token-mean", config=cfg)
    loss.backward()
    assert lp.grad[mask == 0].abs().max() == 0.0
    assert lp.grad[mask == 1].abs().max() > 0.0
    assert lp.grad[4].abs().max() == 0.0, "empty row: no gradient at all"


def test_pad_align_keeps_token_advantages():
    """After propose/solve are padded to a common width the values and mask are
    unchanged, so the token statistics defined before padding still hold."""
    b1, m1 = _batch()
    scal = solver_scalar_advantage(REWARDS, [f"u{i}" for i in range(5)], ["mcq"] * 5,
                                   mode="batch_token_whiten", lengths=LENGTHS)
    out = updates.annotate_for_update(_trainer({}), b1, REWARDS, scal, "solve", {}, {})
    wide = DataProto.from_dict(tensors={
        "prompts": torch.ones(2, P + 3, dtype=torch.long),
        "responses": torch.ones(2, R + 5, dtype=torch.long),
        "attention_mask": torch.ones(2, P + R + 8, dtype=torch.long),
        "response_mask": torch.ones(2, R + 5, dtype=torch.long),
    })
    updates.pad_align([out, wide])
    adv = out.batch["advantages"]
    assert adv.shape[1] == R + 5
    assert torch.equal(adv[:, :R], broadcast_to_tokens(scal, m1))
    assert torch.all(adv[:, R:] == 0)
    assert out.batch["response_mask"].sum(-1).tolist() == LENGTHS
