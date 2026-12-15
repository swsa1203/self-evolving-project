"""zero_proposer_pg ablation의 정확성 증명 (CPU, 실제 verl loss 함수 사용).

증명하는 것:
  1. apply_zero_proposer_pg — flag off/tag!=propose 는 no-op(bit),
     on이면 propose advantage/returns=0, response_mask 불변.
  2. verl compute_policy_loss_vanilla + token-mean agg에서
     (i) propose 행 advantage=0 -> propose 행의 log_prob gradient 정확히 0,
     (ii) solve 행 gradient는 baseline과 **bit 동일** (분모 불변이 핵심),
     (iii) 참고: mask=0 방식은 solve gradient 스케일을 N_total/N_solve 배
          바꾼다 — (a) 방식을 기각한 근거를 테스트로 고정.
  3. entropy 항은 propose 행에서 0이 아니다 — 알려진 잔류(coeff 0.001)를
     테스트로 고정해 나중에 조용히 잊히지 않게 한다.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_vanilla

from video_azr.updates import apply_zero_proposer_pg

B_PROP, B_SOLVE, T = 4, 4, 6


def _mk_batch(tag_rows: int) -> DataProto:
    torch.manual_seed(0)
    adv = torch.randn(tag_rows, T)
    mask = torch.ones(tag_rows, T, dtype=torch.long)
    mask[:, -2:] = 0
    return DataProto.from_dict(tensors={
        "advantages": adv.clone(), "returns": adv.clone(),
        "response_mask": mask.clone()})


def test_apply_zero_proposer_pg_off_is_noop():
    b = _mk_batch(B_PROP)
    before = {k: v.clone() for k, v in b.batch.items()}
    out = apply_zero_proposer_pg(b, "propose", False)
    for k, v in before.items():
        assert torch.equal(out.batch[k], v)
    out = apply_zero_proposer_pg(_mk_batch(B_SOLVE), "solve", True)
    assert not torch.equal(out.batch["advantages"],
                           torch.zeros(B_SOLVE, T)), "solve는 건드리면 안 됨"


def test_apply_zero_proposer_pg_on():
    b = _mk_batch(B_PROP)
    mask_before = b.batch["response_mask"].clone()
    out = apply_zero_proposer_pg(b, "propose", True)
    assert out.batch["advantages"].abs().max() == 0.0
    assert out.batch["returns"].abs().max() == 0.0
    # 분모 불변의 실체: response_mask(=loss_mask)가 bit 그대로
    assert torch.equal(out.batch["response_mask"], mask_before)


class _Cfg(SimpleNamespace):
    def get(self, key, default=None):  # config.get("clip_ratio_c", ...) 대응
        return getattr(self, key, default)


def _loss_cfg(n_tokens: int) -> SimpleNamespace:
    # arm2 resolved 값 그대로 (core_algos.compute_policy_loss_vanilla가 읽는 것)
    return _Cfg(
        clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.2,
        clip_ratio_c=3.0,
        global_batch_info={"dp_size": 1, "batch_num_tokens": n_tokens,
                           "global_batch_size": None,
                           "loss_scale_factor": None})


def _grads(advantages: torch.Tensor, mask: torch.Tensor,
           n_tokens: int) -> torch.Tensor:
    torch.manual_seed(1)
    old_lp = torch.randn(B_PROP + B_SOLVE, T)
    lp = (old_lp + 0.1 * torch.randn(B_PROP + B_SOLVE, T)).requires_grad_()
    loss, _ = compute_policy_loss_vanilla(
        old_lp, lp, advantages, mask, "token-mean",
        config=_loss_cfg(n_tokens))
    loss.backward()
    return lp.grad.clone()


def test_pg_gradients_zero_for_propose_bitexact_for_solve():
    torch.manual_seed(2)
    adv = torch.randn(B_PROP + B_SOLVE, T)
    mask = torch.ones(B_PROP + B_SOLVE, T, dtype=torch.float32)
    mask[:, -1] = 0
    n_total = int(mask.sum())

    g_base = _grads(adv, mask, n_total)                      # 기존 joint
    adv_zeroed = adv.clone()
    adv_zeroed[:B_PROP] = 0.0                                 # 방식 (b)
    g_b = _grads(adv_zeroed, mask, n_total)

    assert g_b[:B_PROP].abs().max() == 0.0, "propose pg-gradient가 정확히 0"
    assert torch.equal(g_b[B_PROP:], g_base[B_PROP:]), \
        "solve gradient는 baseline과 bit 동일 (분모 불변)"

    # 참고 고정: 방식 (a) mask=0 은 solve gradient 스케일을 바꾼다
    mask_a = mask.clone()
    mask_a[:B_PROP] = 0.0
    n_solve = int(mask_a.sum())
    g_a = _grads(adv_zeroed, mask_a, n_solve)
    ratio = n_total / n_solve
    assert torch.allclose(g_a[B_PROP:], g_base[B_PROP:] * ratio,
                          rtol=1e-6, atol=1e-7), \
        "mask 방식은 정확히 N_total/N_solve 배 스케일 변화"
    assert not torch.equal(g_a[B_PROP:], g_base[B_PROP:])


def test_entropy_term_still_flows_to_propose_rows():
    """알려진 잔류: entropy 항(coeff 0.001)은 advantage=0으로 죽지 않는다."""
    torch.manual_seed(3)
    logits_like = torch.randn(B_PROP + B_SOLVE, T).requires_grad_()
    entropy = logits_like ** 2  # 임의의 미분 가능한 entropy proxy
    mask = torch.ones(B_PROP + B_SOLVE, T)
    n = int(mask.sum())
    ent_loss = agg_loss(loss_mat=entropy, loss_mask=mask,
                        loss_agg_mode="token-mean", dp_size=1,
                        batch_num_tokens=n, global_batch_size=None,
                        loss_scale_factor=None)
    (-0.001 * ent_loss).backward()
    assert logits_like.grad[:B_PROP].abs().max() > 0.0, \
        "entropy gradient는 propose 행에 잔류 (문서화된 한계)"


def test_scalar_advantage_zeroing_matches_tokenwise():
    """annotate 경로와의 정합: broadcast 후 0으로 만드는 것과 스칼라를 0으로
    두고 broadcast하는 것이 동일."""
    from video_azr.advantage import broadcast_to_tokens
    mask = torch.ones(3, T)
    a = broadcast_to_tokens(np.zeros(3), mask)
    assert a.abs().max() == 0.0
