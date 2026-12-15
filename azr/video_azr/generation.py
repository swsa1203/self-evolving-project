"""Rollout I/O plumbing: prompt assembly, DataProto packing, generation, decode.

Free functions, not trainer methods: the trainer passes itself explicitly where
verl state is needed (async_rollout_manager / checkpoint_manager / tokenizer),
so every call site shows which module the behaviour lives in, and the debug
dry-run can stub the GPU boundary by patching THESE module attributes
(video_azr.generation.generate = ...) instead of subclassing.
"""

from __future__ import annotations

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.ray_trainer import compute_response_mask
from verl.utils.profiler import marked_timer


def messages_for_solver_row(row: dict, input_mode: str = "frames",
                            system_prompt: str | None = None) -> list[dict]:
    """One chat message with the row's frames (or video) plus its prompt text.

    ``system_prompt`` prepends a system turn -- the shapebias_sft solver format
    trains and evaluates with one ("You are a helpful assistant."), so the
    in-loop prompt must carry it too. None (default) keeps the legacy shape.

    Deliberately no assistant turn. A prefilled ``<think>\\n`` was tried (job 213257)
    and the model still failed to close the block 10/16 times; the CoT contract now
    asks only for ``<answer>`` in the response, so there is nothing to prefill.
    """
    paths = [f"file://{p}" for p in row["images"]]
    if input_mode == "video":
        content = [{"type": "video", "video": paths}]
    else:
        content = [{"type": "image", "image": p} for p in paths]
    content.append({"type": "text", "text": row["prompt_text"]})
    messages = [{"role": "user", "content": content}]
    if system_prompt is not None:
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


def role_cap(trainer, role: str) -> int | None:
    """역할별 생성 상한 토큰 수. None 이면 봉투(rollout.response_length)가 그대로 상한이다.

    출처: uroboros src/train/engine.py role_cap @ e229fa7 (결정 #21).
      solve / score  -> motion.solver_max_answer_tokens   (0 = 끔)
      propose / seed -> motion.propose_max_tokens         (0 = 끔)
      val            -> 상한 없음. held-out 은 greedy 라 길이 벌점을 걸지 않는다.
    """
    mc = trainer.motion_cfg
    if role in ("solve", "score"):
        cap = int(mc.get("solver_max_answer_tokens", 0) or 0)
    elif role in ("propose", "seed"):
        cap = int(mc.get("propose_max_tokens", 0) or 0)
    else:
        cap = 0
    return cap or None


def make_gen_dataproto(raw_prompts: list, extra: dict[str, list],
                       global_steps: int, max_tokens: int | None = None) -> DataProto:
    """Pack prompts + per-row metadata the way the AgentLoop rollout expects.

    ``max_tokens`` 가 있으면 행마다 ``max_tokens`` 와 ``agent_name`` 열을 붙여
    video_azr.agent_loop.CappedSingleTurnAgentLoop 을 타게 한다. 그 루프가 등록돼
    있지 않으면 AgentLoopWorker 가 assert 로 죽으므로, main_video_azr 가 상한이 켜진
    런에서만 agent_loop_config_path 를 채운다 (출처: uroboros engine.make_gen_dataproto).
    """
    n = len(raw_prompts)
    non_tensors = {
        "raw_prompt": np.array([list(m) for m in raw_prompts], dtype=object),
        "index": np.arange(n),
        "data_source": np.array(["motion"] * n, dtype=object),
    }
    for k, vals in extra.items():
        non_tensors[k] = np.array(vals, dtype=object)
    if max_tokens:
        from video_azr.agent_loop import AGENT_NAME
        non_tensors["max_tokens"] = np.array([int(max_tokens)] * n, dtype=object)
        non_tensors["agent_name"] = np.array([AGENT_NAME] * n, dtype=object)
    batch = DataProto.from_single_dict({
        "dummy_tensor": torch.zeros(n, 1, dtype=torch.uint8), **non_tensors})
    batch.meta_info["global_steps"] = global_steps
    return batch


def ensure_awake(trainer) -> None:
    """Wake the vLLM replicas if this trainer put them to sleep.

    Base verl generates ONCE per step and sleeps (ray_trainer.py:1489); the
    wake happens inside the next step's update_weights. Our step generates
    several times (propose / score / solve), and verl's own REMAX note warns
    that a rollout sent "after replicas have been put to sleep ... can leave
    async vLLM engines in an invalid state" (ray_trainer.py:1471) -- observed
    as ~10-minute stalls per generate on the free_cache_engine=True path (GPU
    idle, zero requests reaching the vLLM server). The engine therefore stays
    awake across a step's generates and is put to sleep exactly once, right
    before the FSDP update needs the GPU memory (sleep_replicas below).
    Gated on free_cache_engine: a resident engine never transitions.
    """
    if not trainer.config.actor_rollout_ref.rollout.free_cache_engine:
        return
    if getattr(trainer, "_replicas_awake", False):
        return
    trainer.checkpoint_manager.wake_up_replicas()
    trainer._replicas_awake = True


def sleep_replicas(trainer) -> None:
    """Offload the vLLM engine so FSDP has the GPU for log-prob/update passes."""
    if not trainer.config.actor_rollout_ref.rollout.free_cache_engine:
        return
    trainer.checkpoint_manager.sleep_replicas()
    trainer._replicas_awake = False


def generate(trainer, gen_batch: DataProto, tag: str, timing_raw: dict,
             validate: bool = False) -> DataProto:
    """One AgentLoop generation pass; wakes the replicas first if needed."""
    from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

    gen_batch.meta_info["validate"] = validate
    # AgentLoopManager chunks equally across its workers; pad to divisor
    size_divisor = trainer.config.actor_rollout_ref.rollout.agent.num_workers
    gen_batch_padded, pad_size = pad_dataproto_to_divisor(gen_batch, size_divisor)
    with marked_timer(f"gen/{tag}", timing_raw):
        with marked_timer(f"wake/{tag}", timing_raw):
            ensure_awake(trainer)
        out = trainer.async_rollout_manager.generate_sequences(gen_batch_padded)
    out = unpad_dataproto(out, pad_size=pad_size)
    out.meta_info.pop("timing", None)
    out.meta_info.pop("validate", None)
    # 에이전트 루프가 입력 메시지를 raw_prompt / tool_extra_fields 로 되돌려 준다. 아무도 읽지
    # 않는데, motion.frame_input=pil 이면 그 안에 PIL 프레임(챌린지당 약 5 MB)이 들어 있어
    # old_log_prob·update 때마다 배치와 함께 워커로 다시 실려 간다 (출처: uroboros engine.generate).
    for key in ("raw_prompt", "tool_extra_fields"):
        out.non_tensor_batch.pop(key, None)
    if "response_mask" not in out.batch.keys():
        out.batch["response_mask"] = compute_response_mask(out)
    return out


def response_lengths(batch: DataProto) -> list[int]:
    """행별 실제 응답 토큰 수(마스크 합). 결정 #21 의 길이 상한 판정이 본다 — 상한에 닿은 응답은
    EOS 없이 잘린 것이라 letter 가 있어도 length_exceeded 다. 출처: uroboros engine.response_lengths."""
    if "response_mask" not in batch.batch.keys():
        return [0] * len(batch)
    return batch.batch["response_mask"].sum(dim=-1).tolist()


# --------------------------------------------------------------- 길이 트림
# 출처: uroboros src/train/engine.py (trim / measure / trim_and_report) @ e229fa7.
# 실측 근거는 trim() docstring.

#: 트림 후에도 남기는 최소 폭. 한 배치가 통째로 빈 응답이면 0 폭이 되어
#: 이후 마스크 연산이 shape 0 텐서를 만나므로, 바닥을 깔아 둔다.
MIN_KEEP = 8

#: 트림이 손댈 키. 하나라도 없으면(디버그 드라이런의 스텁 배치처럼) 건너뛴다.
_REQUIRED = ("prompts", "responses", "input_ids", "attention_mask", "position_ids")


def _trimmable(batch: DataProto) -> bool:
    keys = set(batch.batch.keys())
    return all(k in keys for k in _REQUIRED)


def measure(batch: DataProto) -> tuple[int, int]:
    """(실제 프롬프트 최대 길이, 실제 응답 최대 길이). 패딩은 세지 않는다."""
    n_resp = batch.batch["responses"].size(1)
    attn = batch.batch["attention_mask"]
    prompt_len = int(attn[:, :-n_resp].sum(-1).max().item())
    resp_len = int(attn[:, -n_resp:].sum(-1).max().item())
    return prompt_len, resp_len


def trim(batch: DataProto) -> tuple[int, int]:
    """배치를 이 배치의 실제 내용 길이까지 줄인다. 제자리에서 고친다.

    verl 은 모든 시퀀스를 ``rollout.prompt_length`` (왼쪽) + ``response_length``
    (오른쪽) 라는 **고정 버퍼**로 패딩한다(agent_loop.py). 호출마다 길이를
    받지 않으므로, propose 와 solve 가 아무리 다른 길이를 써도 둘 다 같은 폭이
    된다. 실측(uroboros 2026-08-14, Qwen3-VL-2B): solver 프롬프트가 1698 토큰인데 버퍼는
    4096 -- 58.5% 가 패딩이고, 그 패딩은 log-prob 과 backward 를 전부 통과한다.

    여기서 줄이는 것이 그 낭비를 직접 없앤다. 트림은 **데이터가 정하고**
    (실제 최대 길이), motion.token_budget 의 역할별 예산은 그 위의 봉투이자 감시선이다
    -- 예산을 넘으면 지표로 뜨지, 실제 내용을 잘라내지는 않는다. 내용을 자르면
    조용히 학습을 망가뜨리기 때문이다.

    프롬프트는 왼쪽 패딩이라 뒤에서, 응답은 오른쪽 패딩이라 앞에서 남긴다.
    ``position_ids`` 는 Qwen3-VL 의 mrope 때문에 [bsz, 3or4, L] 일 수 있어 마지막
    축으로만 자른다. 패딩 위치는 attention_mask 가 0 이라 no-padding 변환
    (left_right_2_no_padding)이 어차피 버리는 자리다 — 값은 바뀌지 않고 폭만 준다.
    """
    if not _trimmable(batch):
        return 0, 0
    n_resp = batch.batch["responses"].size(1)
    n_prompt = batch.batch["prompts"].size(1)
    keep_p, keep_r = measure(batch)
    keep_p = max(MIN_KEEP, min(keep_p, n_prompt))
    keep_r = max(MIN_KEEP, min(keep_r, n_resp))
    if keep_p == n_prompt and keep_r == n_resp:
        return keep_p, keep_r

    p0 = n_prompt - keep_p          # 왼쪽 패딩을 버리는 시작점

    def cut_seq(t):
        """[.., L] 텐서를 프롬프트/응답 두 블록으로 나눠 각각 자른 뒤 잇는다."""
        head = t[..., p0:n_prompt]
        tail = t[..., n_prompt:n_prompt + keep_r]
        return torch.cat([head, tail], dim=-1)

    b = batch.batch
    b["prompts"] = b["prompts"][:, p0:]
    for key in ("responses", "response_mask", "rollout_log_probs"):
        if key in b.keys():
            b[key] = b[key][:, :keep_r]
    for key in ("input_ids", "attention_mask"):
        b[key] = cut_seq(b[key])
    b["position_ids"] = cut_seq(b["position_ids"])
    assert b["input_ids"].size(-1) == keep_p + keep_r, (
        f"trim 결과가 어긋났다: {b['input_ids'].size(-1)} != {keep_p}+{keep_r}")
    return keep_p, keep_r


def trim_and_report(trainer, batch: DataProto, role: str,
                    metrics: dict) -> DataProto:
    """트림하고, 역할별 예산 대비 어디쯤인지를 지표로 남긴다.

    ``motion.token_budget.{role}.{prompt,response}`` 가 그 역할이 쓰기로 선언한 예산이다
    (없으면 감시하지 않는다). 넘으면 ``motion/tokens_over_budget/{role}`` 이 1 이 된다 --
    자르지는 않지만, 봉투(rollout.prompt_length/response_length)를 다시 재라는 신호다.
    ``motion.trim_batches=false`` 면 트림 없이 폭 지표만 남긴다 (A/B 대조용).
    """
    if not _trimmable(batch):
        return batch
    before_p, before_r = (batch.batch["prompts"].size(1),
                          batch.batch["responses"].size(1))
    if trainer.motion_cfg.get("trim_batches", True):
        keep_p, keep_r = trim(batch)
    else:
        keep_p, keep_r = measure(batch)

    budget = (trainer.motion_cfg.get("token_budget") or {}).get(role, {}) or {}
    bp = int(budget.get("prompt", 0) or 0)
    br = int(budget.get("response", 0) or 0)
    over = (bp and keep_p > bp) or (br and keep_r > br)
    metrics[f"motion/tokens/{role}/prompt"] = float(keep_p)
    metrics[f"motion/tokens/{role}/response"] = float(keep_r)
    metrics[f"motion/tokens/{role}/kept_fraction"] = (
        (keep_p + keep_r) / max(1, before_p + before_r))
    metrics[f"motion/tokens_over_budget/{role}"] = 1.0 if over else 0.0
    return batch


def decode_responses(trainer, batch: DataProto) -> list[str]:
    resp = batch.batch["responses"]
    mask = batch.batch["response_mask"]
    out = []
    for i in range(resp.shape[0]):
        ids = resp[i][mask[i].bool()]
        out.append(trainer.tokenizer.decode(ids, skip_special_tokens=True))
    return out
