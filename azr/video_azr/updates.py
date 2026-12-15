"""PPO-side annotation and the single joint actor update.

Free functions taking the trainer explicitly (see generation.py for why).
The flow per step: annotate each task batch (log-probs, sparse rewards,
broadcast advantages) against the SAME actor parameters, then concatenate the
propose + solve sub-batches into one update_actor call -- AZR's convention
(azr_ray_trainer.py:1733-1749).
"""

from __future__ import annotations

import numpy as np
import torch

from verl import DataProto
from verl.utils.metric import reduce_metrics
from verl.utils.profiler import marked_timer

from video_azr.advantage import broadcast_to_tokens
from video_azr.rewards import make_sparse_reward_tensor


def set_batch_meta(batch: DataProto, temperature: float) -> None:
    """Meta every log-prob/update pass needs: token counts, sampling
    temperature (ray_trainer.py:1454), and the multimodal image seqlens.
    verl's extractor supports mixed text/MM batches by skipping ``None``
    multimodal entries."""
    batch.meta_info["global_token_num"] = torch.sum(
        batch.batch["attention_mask"], dim=-1).tolist()
    batch.meta_info["temperature"] = temperature
    images_seqlens = []
    for mmi in batch.non_tensor_batch.get("multi_modal_inputs", []):
        if mmi is not None and "image_grid_thw" in mmi:
            images_seqlens.extend(mmi["images_seqlens"].tolist())
    batch.meta_info["images_seqlens"] = images_seqlens


def annotate_for_update(trainer, batch: DataProto, scalars: np.ndarray,
                        advantages: np.ndarray, tag: str,
                        metrics: dict, timing_raw: dict) -> DataProto:
    """Attach log-probs, token rewards, and advantages before the joint update."""
    set_batch_meta(batch, trainer.config.actor_rollout_ref.rollout.temperature)

    with marked_timer(f"old_log_prob/{tag}", timing_raw):
        old_log_prob, _ = trainer._compute_old_log_prob(batch)
        old_log_prob.batch.pop("entropys", None)
        batch = batch.union(old_log_prob)
    if trainer.use_reference_policy:
        with marked_timer(f"ref/{tag}", timing_raw):
            batch = batch.union(trainer._compute_ref_log_prob(batch))

    response_mask = batch.batch["response_mask"]
    reward_tensor = make_sparse_reward_tensor(response_mask, scalars)
    batch.batch["token_level_scores"] = reward_tensor
    batch.batch["token_level_rewards"] = reward_tensor
    adv = broadcast_to_tokens(advantages, response_mask)
    batch.batch["advantages"] = adv
    batch.batch["returns"] = adv.clone()
    if trainer.motion_cfg.get("gradient_diagnostics", False):
        batch.batch["gradient_role"] = torch.full(
            (len(batch),), 0 if tag == "propose" else 1, dtype=torch.long)
    batch = apply_zero_proposer_pg(
        batch, tag, trainer.motion_cfg.get("zero_proposer_pg", False))

    metrics[f"{tag}/reward_mean"] = float(np.mean(scalars))
    # loss 분모(token-mean의 batch_num_tokens) 해석용: 서브배치별 활성 토큰
    # 수. zero_proposer_pg ablation에서 N_total/N_solve 비율의 실측치가 된다.
    metrics[f"{tag}/active_tokens"] = float(response_mask.sum())
    metrics[f"{tag}/rows"] = float(response_mask.shape[0])
    return batch


def apply_zero_proposer_pg(batch: DataProto, tag: str,
                           enabled: bool) -> DataProto:
    """Proposer policy-gradient 차단 (ablation; 기본 off = 기존 그대로).

    의미를 정확히: propose 서브배치의 token advantage를 0으로 만들어 PPO
    policy-gradient 항의 기여를 정확히 0으로 만든다. response_mask는 건드리지
    않으므로 loss 분모(batch_num_tokens)가 불변이고, 따라서 **solver 행의
    gradient는 기존 joint run과 bit 동일**하다. 한계(문서·로그에 반드시
    명시): entropy 항(entropy_coeff=0.001)은 response_mask 기준으로 계산되어
    proposer 행의 entropy gradient가 잔류한다 — 이 flag는 "proposer gradient
    전체 차단"이 아니라 "proposer policy-gradient 차단"이다.

    순수 함수로 분리한 이유: dryrun/pytest가 합성 DataProto로 직접 검증할 수
    있게 (annotate_for_update는 GPU log-prob 패스를 포함해 단위 테스트 불가).
    """
    if not enabled or tag != "propose":
        return batch
    adv = batch.batch["advantages"]
    batch.batch["advantages"] = torch.zeros_like(adv)
    batch.batch["returns"] = torch.zeros_like(adv)
    return batch


# --------------------------------------------------------------- 길이 정렬
# 출처: uroboros src/train/engine.py (pad_align / _pad) @ e229fa7.

#: 응답 블록 폭([bsz, R])을 갖는 키. 오른쪽으로 패딩한다.
_RESPONSE_KEYS = (
    "responses", "response_mask", "rollout_log_probs", "old_log_probs",
    "ref_log_prob", "entropys", "token_level_scores", "token_level_rewards",
    "advantages", "returns",
)
#: 프롬프트+응답 전체 폭을 갖는 키. 앞은 왼쪽, 뒤는 오른쪽으로 패딩한다.
_FULL_KEYS = ("input_ids", "attention_mask", "position_ids")


def pad_align(batches: list[DataProto]) -> None:
    """서브배치들을 공통 길이로 맞춘다. 제자리에서 고친다.

    generation.trim 이 propose 와 solve 를 각자의 실제 길이까지 줄이기 때문에, 둘은
    거의 항상 서로 다른 폭으로 도착한다(propose 는 JSON 몇백 토큰, solve 는
    비디오 1700 토큰). 그대로 DataProto.concat 하면 torch.cat 이 dim 1 에서
    터진다. 여기서 짧은 쪽을 **원래 패딩이 있던 방향으로** 늘려 맞춘다 --
    프롬프트는 왼쪽, 응답은 오른쪽. 방향을 틀리면 모델이 보는 토큰 순서가
    바뀌므로, attention_mask 가 0 이라 값은 무해해도 정렬은 무해하지 않다.

    패딩 값은 0 이다. 그 자리의 attention_mask 가 0 이라 무엇을 넣든 읽히지
    않지만, 0 이 디버깅할 때 가장 눈에 띈다. 트림이 꺼져 있으면(폭이 이미 같으면)
    아무것도 하지 않는다.
    """
    if len(batches) < 2:
        return
    if not all("prompts" in b.batch.keys() and "responses" in b.batch.keys() for b in batches):
        return                                  # 스텁 배치(dryrun)
    n_resp = [b.batch["responses"].size(1) for b in batches]
    n_prompt = [b.batch["prompts"].size(1) for b in batches]
    max_r, max_p = max(n_resp), max(n_prompt)
    if all(r == max_r for r in n_resp) and all(p == max_p for p in n_prompt):
        return

    for batch, n_p, n_r in zip(batches, n_prompt, n_resp):
        pad_p, pad_r = max_p - n_p, max_r - n_r
        if not pad_p and not pad_r:
            continue
        b = batch.batch
        if pad_p:
            b["prompts"] = _pad(b["prompts"], pad_p, left=True)
        for key in _RESPONSE_KEYS:
            if key in b.keys() and pad_r:
                b[key] = _pad(b[key], pad_r, left=False)
        for key in _FULL_KEYS:
            if key not in b.keys():
                continue
            t = b[key]
            head = _pad(t[..., :n_p], pad_p, left=True)
            tail = _pad(t[..., n_p:], pad_r, left=False)
            b[key] = torch.cat([head, tail], dim=-1)


def _pad(t: torch.Tensor, width: int, *, left: bool) -> torch.Tensor:
    if width <= 0:
        return t
    shape = list(t.shape)
    shape[-1] = width
    block = torch.zeros(shape, dtype=t.dtype, device=t.device)
    return torch.cat([block, t] if left else [t, block], dim=-1)


def concat_for_update(batches: list[DataProto]) -> DataProto:
    """Align lengths and optional metadata, then concatenate task batches AZR-style."""
    pad_align(batches)
    keys = set().union(*(b.non_tensor_batch.keys() for b in batches))
    for batch in batches:
        for key in keys - set(batch.non_tensor_batch):
            batch.non_tensor_batch[key] = np.full(len(batch), None, dtype=object)
        batch.meta_info.pop("global_token_num", None)
        batch.meta_info.pop("images_seqlens", None)
    return DataProto.concat(batches)


def check_step1_ppo_kl(trainer, out_metrics: dict) -> None:
    """첫 joint update의 |actor/ppo_kl| > 0.1 이면 시작을 거부한다.

    첫 update는 old policy와 현재 policy가 같은 가중치라 ratio가 1, ppo_kl이
    0이어야 한다. 크게 어긋나면 old log-prob이 update와 다른 입력을 봤다는
    뜻이다 — 균일 배치 position_ids 버그(joint 런 5개에서 −4.2)든 다른
    log-prob 불일치든 같은 지문으로 잡힌다. 실측 기준: 정상 −0.002, 파손
    −4.25 (2026-09-07_uniform_batch_position_ids_ab.md §5). 0.1은 그 사이의
    보수적 경계다. +motion.step1_ppo_kl_guard=false 는 A/B 대조(ctrl) 전용.
    """
    if getattr(trainer, "_step1_ppo_kl_checked", False):
        return
    trainer._step1_ppo_kl_checked = True
    kl = out_metrics.get("actor/ppo_kl")
    if kl is None:  # 스텁 경로(dryrun)에는 지표가 없다
        return
    if trainer.motion_cfg.get("step1_ppo_kl_guard", True) and abs(float(kl)) > 0.1:
        raise RuntimeError(
            f"첫 joint update의 actor/ppo_kl={float(kl):.4f} (|kl|>0.1) — "
            "old log-prob과 update log-prob이 다른 입력을 봤다. 균일 배치 "
            "position_ids 파손(doc/verl-uniform-batch-position-ids.md) 또는 다른 "
            "log-prob 불일치를 의심하고 학습을 중단한다.")


def update_joint(trainer, batches: list[DataProto], metrics: dict,
                 timing_raw: dict) -> None:
    batch = concat_for_update(batches)
    set_batch_meta(batch, trainer.config.actor_rollout_ref.rollout.temperature)

    with marked_timer("update_actor/joint", timing_raw):
        if trainer.motion_cfg.get("gradient_diagnostics", False):
            batch.meta_info["gradient_diagnostics_dir"] = str(
                trainer.config.trainer.default_local_dir)
            batch.meta_info["gradient_diagnostics_gate"] = str(
                trainer.motion_cfg.get("gradient_diagnostics_gate", "hard"))
        actor_output = trainer._update_actor(batch)
    out_metrics = reduce_metrics(actor_output.meta_info["metrics"])
    check_step1_ppo_kl(trainer, out_metrics)
    metrics.update({f"joint/{k}": v for k, v in out_metrics.items()})
