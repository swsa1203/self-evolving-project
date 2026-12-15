"""uroboros 접목분(2026-09-20)의 CPU 검증 — 배치 트림·패딩 정렬, 역할별 상한 루프, length_exceeded
채점, 버퍼의 held-out 거부, 어댑터 저장 헬퍼, 진입점의 agent loop 등록.

출처 코드는 /data/taesoo270/project/MPU/uroboros @ e229fa7. 여기서는 그 코드가 **우리 스택(verl main
0.9.0.dev, torch 2.10)의 DataProto 위에서** 같은 불변식을 지키는지 본다. GPU 경계(실제 log-prob·update)는
스모크(azr/scripts/smoke/uroboros_port_smoke.sh)가 본다.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto

from video_azr import generation, updates
from video_azr.environment import LENGTH_EXCEEDED, grade_with_cap
from video_azr.rewards import solver_scalar_rewards

VIDEO_AZR_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = VIDEO_AZR_ROOT / "data" / "motionworld" / "config.json"
EVAL_SPECS = VIDEO_AZR_ROOT / "data" / "motionworld" / "eval_specs.json"


# ------------------------------------------------------------------ helpers

def _batch(prompt_lens: list[int], resp_lens: list[int], P: int, R: int, base: int = 1) -> DataProto:
    """agent loop 가 만드는 모양: prompt 좌패딩 + response 우패딩, position_ids (B, 3, P+R).
    토큰 값은 행·위치마다 다르게 두어 트림/정렬 뒤 내용 보존을 값으로 확인한다."""
    B = len(prompt_lens)
    prompts = torch.zeros(B, P, dtype=torch.long)
    responses = torch.zeros(B, R, dtype=torch.long)
    attn = torch.zeros(B, P + R, dtype=torch.long)
    rmask = torch.zeros(B, R, dtype=torch.long)
    pos = torch.zeros(B, 3, P + R, dtype=torch.long)
    for i, (pl, rl) in enumerate(zip(prompt_lens, resp_lens)):
        prompts[i, P - pl:] = torch.arange(1, pl + 1) + 1000 * i + base
        responses[i, :rl] = torch.arange(1, rl + 1) + 1000 * i + 500 + base
        attn[i, P - pl:P + rl] = 1
        rmask[i, :rl] = 1
        for a in range(3):
            pos[i, a, P - pl:P + rl] = torch.arange(pl + rl) + 100 * a
    input_ids = torch.cat([prompts, responses], dim=1)
    return DataProto.from_single_dict({
        "prompts": prompts, "responses": responses, "input_ids": input_ids,
        "attention_mask": attn, "response_mask": rmask, "position_ids": pos,
        "dummy": torch.zeros(B, 1),
    })


def _content(b: DataProto) -> list[tuple[list[int], list[int]]]:
    """행별 (프롬프트 실제 토큰, 응답 실제 토큰). 패딩 위치는 뺀다."""
    out = []
    P = b.batch["prompts"].size(1)
    for i in range(len(b)):
        attn = b.batch["attention_mask"][i].bool()
        ids = b.batch["input_ids"][i]
        out.append((ids[:P][attn[:P]].tolist(), ids[P:][attn[P:]].tolist()))
    return out


# ------------------------------------------------------------------ trim

def test_trim_shrinks_to_content_and_keeps_tokens():
    b = _batch([5, 9, 3], [2, 4, 1], P=32, R=16)
    before = _content(b)
    keep_p, keep_r = generation.trim(b)
    assert (keep_p, keep_r) == (9, 8), "실제 최대 길이(프롬프트 9)와 MIN_KEEP 바닥(응답 4 -> 8)"
    assert b.batch["prompts"].shape == (3, 9)
    assert b.batch["responses"].shape == (3, 8)
    assert b.batch["input_ids"].shape == (3, 17)
    assert b.batch["position_ids"].shape == (3, 3, 17), "mrope 3축은 마지막 축만 잘린다"
    assert _content(b) == before, "패딩만 사라지고 실제 토큰은 그대로"
    # 프롬프트는 여전히 왼쪽 패딩: 마지막 프롬프트 열은 전 행이 실제 토큰
    assert b.batch["attention_mask"][:, 8].tolist() == [1, 1, 1]
    # 응답은 여전히 오른쪽 패딩: 첫 응답 열은 전 행이 실제 토큰
    assert b.batch["attention_mask"][:, 9].tolist() == [1, 1, 1]


def test_trim_noop_when_full_and_skips_stub_batches():
    b = _batch([32, 32], [16, 16], P=32, R=16)
    assert generation.trim(b) == (32, 16)
    assert b.batch["input_ids"].shape == (2, 48)
    stub = DataProto.from_single_dict({"dummy_tensor": torch.zeros(2, 1)})
    assert generation.trim(stub) == (0, 0)          # 드라이런의 스텁 배치는 건너뛴다


def test_response_lengths_read_the_mask():
    b = _batch([5, 9], [2, 4], P=32, R=16)
    assert generation.response_lengths(b) == [2, 4]


# ------------------------------------------------------------------ pad_align

def test_pad_align_restores_padding_direction_then_concat_works():
    prop = _batch([5, 9], [2, 4], P=32, R=16, base=0)
    solve = _batch([20, 25], [1, 2], P=32, R=16, base=7)
    generation.trim(prop)                   # (9, 8)
    generation.trim(solve)                  # (25, 8)
    want = _content(prop) + _content(solve)
    assert prop.batch["prompts"].size(1) != solve.batch["prompts"].size(1)
    joint = updates.concat_for_update([prop, solve])
    assert joint.batch["input_ids"].shape == (4, 25 + 8)
    assert _content(joint) == want, "내용은 같고 패딩만 늘었다"
    # 정렬 방향: 프롬프트는 왼콍(마지막 프롬프트 열이 전 행 실제 토큰), 응답은 오른쪽(첫 응답 열이 전 행 실제 토큰)
    P = joint.batch["prompts"].size(1)
    assert joint.batch["attention_mask"][:, P - 1].tolist() == [1, 1, 1, 1]
    assert joint.batch["attention_mask"][:, P].tolist() == [1, 1, 1, 1]
    assert joint.batch["position_ids"].shape == (4, 3, 33)


def test_pad_align_pads_annotated_response_keys_too():
    a = _batch([4], [2], P=8, R=8)
    b = _batch([4], [2], P=8, R=8)
    generation.trim(b)                      # b 만 (4, 8) -> 폭 12; a 는 16
    for x in (a, b):
        R = x.batch["responses"].size(1)
        x.batch["advantages"] = torch.ones(1, R)
        x.batch["old_log_probs"] = torch.ones(1, R)
    updates.pad_align([a, b])
    assert a.batch["prompts"].shape == b.batch["prompts"].shape == (1, 8)
    assert b.batch["advantages"].shape == (1, 8)
    assert b.batch["advantages"][0].tolist() == [1.0] * 8, "패딩이 필요 없던 쪽은 그대로"


# ------------------------------------------------------------------ 길이 상한 채점

class _Env:
    def grade_row(self, row, resp):
        return "correct" if resp == "A" else "wrong"


def test_grade_with_cap_marks_truncated_rows_only_when_cap_on():
    rows = [{}, {}, {}]
    responses = ["A", "A", "B"]
    lengths = [3, 32, 5]
    assert grade_with_cap(_Env(), rows, responses, lengths, cap=32) == ["correct", LENGTH_EXCEEDED, "wrong"]
    assert grade_with_cap(_Env(), rows, responses, lengths, cap=0) == ["correct", "correct", "wrong"]


def test_solver_reward_table_has_length_exceeded():
    r = solver_scalar_rewards(["correct", "wrong", "parse_fail", LENGTH_EXCEEDED])
    assert r.tolist() == [1.0, -0.5, -1.0, -0.5]


def test_make_gen_dataproto_cap_columns():
    b = generation.make_gen_dataproto([[{"role": "user", "content": "x"}]] * 3, extra={}, global_steps=1)
    assert "max_tokens" not in b.non_tensor_batch and "agent_name" not in b.non_tensor_batch
    b = generation.make_gen_dataproto([[{"role": "user", "content": "x"}]] * 3, extra={}, global_steps=1, max_tokens=32)
    assert b.non_tensor_batch["max_tokens"].tolist() == [32, 32, 32]
    assert set(b.non_tensor_batch["agent_name"].tolist()) == {"capped_single_turn"}


def test_role_cap_reads_motion_cfg():
    class T:
        motion_cfg = OmegaConf.create({"solver_max_answer_tokens": 32, "propose_max_tokens": 0})
    assert generation.role_cap(T(), "solve") == 32
    assert generation.role_cap(T(), "score") == 32
    assert generation.role_cap(T(), "propose") is None
    assert generation.role_cap(T(), "val") is None


def test_capped_agent_loop_moves_max_tokens_into_sampling_params(monkeypatch):
    from video_azr.agent_loop import AGENT_NAME, CappedSingleTurnAgentLoop
    from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

    seen = {}

    async def fake_run(self, sampling_params, **kwargs):
        seen["sp"] = dict(sampling_params)
        seen["kw"] = dict(kwargs)
        return "out"

    monkeypatch.setattr(SingleTurnAgentLoop, "run", fake_run)
    loop = object.__new__(CappedSingleTurnAgentLoop)     # __init__ 은 verl config 를 요구한다
    out = asyncio.run(loop.run({"temperature": 1.0}, max_tokens=32, raw_prompt=[]))
    assert out == "out"
    assert seen["sp"] == {"temperature": 1.0, "max_tokens": 32}
    assert "max_tokens" not in seen["kw"] and "raw_prompt" in seen["kw"]
    # 등록 파일의 이름이 행에 실리는 이름과 같아야 워커가 이 루프를 고른다
    import yaml
    reg = yaml.safe_load((VIDEO_AZR_ROOT / "video_azr" / "configs" / "agent_loop.yaml").read_text())
    assert reg[0]["name"] == AGENT_NAME
    assert reg[0]["_target_"] == "video_azr.agent_loop.CappedSingleTurnAgentLoop"


def test_register_capped_agent_loop_only_when_a_cap_is_set():
    from video_azr.main_video_azr import AGENT_LOOP_CONFIG, register_capped_agent_loop

    def cfg(**motion):
        return OmegaConf.create({"motion": {"solver_max_answer_tokens": 0, "propose_max_tokens": 0, **motion},
                                 "actor_rollout_ref": {"rollout": {"agent": {"agent_loop_config_path": None}}}})

    c = cfg()
    assert register_capped_agent_loop(c) is False
    assert c.actor_rollout_ref.rollout.agent.agent_loop_config_path is None
    c = cfg(solver_max_answer_tokens=32)
    assert register_capped_agent_loop(c) is True
    assert c.actor_rollout_ref.rollout.agent.agent_loop_config_path == AGENT_LOOP_CONFIG
    assert Path(AGENT_LOOP_CONFIG).is_file()
    c = cfg(propose_max_tokens=256)
    c.actor_rollout_ref.rollout.agent.agent_loop_config_path = "/elsewhere/loops.yaml"
    with pytest.raises(ValueError):
        register_capped_agent_loop(c)


# ------------------------------------------------------------------ 버퍼: held-out 거부

def _specs(n: int):
    if not EVAL_SPECS.exists():
        pytest.skip("eval_specs.json not built")
    dicts = json.loads(EVAL_SPECS.read_text())
    if len(dicts) < n:
        pytest.skip("eval_specs.json too small")
    return dicts[:n]


def test_buffer_refuses_excluded_shas_and_counts():
    from motionworld.spec import spec_from_dict, spec_sha256
    from video_azr.buffer import MotionBufferActor

    dicts = _specs(6)
    excluded = [spec_sha256(spec_from_dict(d)) for d in dicts[:2]]
    Actor = MotionBufferActor.__ray_actor_class__
    buf = Actor(str(CONFIG_PATH), max_size=64, excluded_shas=excluded)
    assert buf.seed(dicts[:3]) == 1, "시드 3개 중 held-out 2개는 거부"
    assert buf.excluded_hits() == 2
    assert buf.add_batch([(dicts[1], 0.5, 3), (dicts[4], 0.5, 3)]) == 2
    assert buf.excluded_hits() == 3
    plain = Actor(str(CONFIG_PATH), max_size=64)
    assert plain.seed(dicts[:3]) == 3 and plain.excluded_hits() == 0


# ------------------------------------------------------------------ 어댑터 저장 헬퍼

def test_lora_tensors_keep_peft_prefix_and_adapter_name():
    from video_azr import worker as W

    sd = {
        "_fsdp_wrapped_module.base_model.model.model.layers.0.q_proj.lora_A.default.weight": torch.ones(2, 3),
        "base_model.model.model.layers.0.q_proj.lora_B.default.weight": torch.ones(4, 2),
        "base_model.model.model.layers.0.q_proj.base_layer.weight": torch.ones(4, 3),
        "_checkpoint_wrapped_module.base_model.model.model.layers.1.k_proj.lora_A.default.weight": torch.ones(2, 3),
    }
    t = W.lora_tensors(sd)
    assert set(t) == {
        "base_model.model.model.layers.0.q_proj.lora_A.default.weight",
        "base_model.model.model.layers.0.q_proj.lora_B.default.weight",
        "base_model.model.model.layers.1.k_proj.lora_A.default.weight",
    }, "extract_verl_lora_adapter.py 와 같은 키: base_model.model. 접두와 .default. 유지, 래퍼 접두만 제거"
    key_of = W.lora_key_map(sd.keys())
    assert key_of["base_model.model.model.layers.1.k_proj.lora_A.default.weight"].startswith("_checkpoint_wrapped_module.")
    with pytest.raises(RuntimeError):
        W.lora_key_map(list(sd) + ["base_model.model.model.layers.1.k_proj.lora_A.default.weight"])


def test_validate_lora_import_rejects_partial_or_reshaped():
    from video_azr import worker as W

    key_of = {"a.lora_A.default.weight": "w.a.lora_A.default.weight", "b.lora_B.default.weight": "w.b.lora_B.default.weight"}
    cur = {"w.a.lora_A.default.weight": (2, 3), "w.b.lora_B.default.weight": (4, 2)}
    W.validate_lora_import(key_of, cur, {"a.lora_A.default.weight": (2, 3), "b.lora_B.default.weight": (4, 2)})
    with pytest.raises(RuntimeError):
        W.validate_lora_import(key_of, cur, {"a.lora_A.default.weight": (2, 3)})
    with pytest.raises(RuntimeError):
        W.validate_lora_import(key_of, cur, {"a.lora_A.default.weight": (2, 3), "b.lora_B.default.weight": (4, 3)})
    with pytest.raises(RuntimeError):
        W.validate_lora_metadata({"lora_rank": 8, "lora_alpha": 32}, rank=16, alpha=32)


def test_adapter_metadata_matches_extract_script_schema():
    """런 중 저장(worker.adapter_metadata)과 사후 추출(extract_verl_lora_adapter._build_metadata)이 같은
    로더 필드를 낸다. 값이 아니라 **필드 집합**을 대조한다 -- 로더가 읽는 것은 그쪽이다."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "extract_verl_lora_adapter", VIDEO_AZR_ROOT / "scripts" / "eval" / "extract_verl_lora_adapter.py")
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    from video_azr import worker as W

    class Peft:
        r, lora_alpha, lora_dropout = 16, 32, 0.0

    tensors = {"base_model.model.m.lora_A.default.weight": torch.zeros(2, 3)}
    ours = W.adapter_metadata(Peft(), tensors, {"model_family": "qwen3vl", "model_path": "/m", "global_step": 3})
    theirs = X._build_metadata(model_family="qwen3vl", base_model_path=Path("/m"), lora_state=tensors,
                               lora_rank=16, lora_alpha=32.0, lora_dropout=0.0, system_prompt=None,
                               source_checkpoint=Path("/ckpt"))
    loader_fields = {"format_version", "model_family", "model_path", "trained_components", "projector_mode",
                     "lora_rank", "lora_alpha", "lora_dropout", "projector_parameter_names", "lora_parameter_names",
                     "trainable_parameter_count"}
    assert loader_fields <= set(ours) and loader_fields <= set(theirs)
    for k in loader_fields:
        assert ours[k] == theirs[k], k
    assert "system_prompt" not in ours, "학습 프롬프트는 평가 프롬프트와 달라 넣지 않는다(로더가 불일치로 거부)"


def test_model_family_reads_the_whole_path_not_the_snapshot_hash():
    """HF 캐시 스냅샷 경로의 마지막 구성요소는 40자 해시다. 그걸 model_family 로 내보내면 vlm 로더가 어댑터를
    거부한다(2026-09-20 리뷰; 스모크 215189 의 메타데이터가 실제로 해시였다)."""
    from video_azr.trainer import _model_family

    assert _model_family("/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203") == "qwen3vl"
    assert _model_family("/x/Qwen3-VL-8B-Instruct") == "qwen3vl"
    assert _model_family("/x/Qwen3.5-0.8B-Base-chat") == "qwen3.5"
    assert _model_family("/nowhere/at/all") == "qwen3vl"          # extract 스크립트의 --model-family 기본값과 같다
