"""The assistant-prefill template patch: it must prefix, and must change nothing else."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from video_azr.experiments.chat_template import (
    ChatTemplatePatchError,
    patch_for_assistant_prefill,
    supports_assistant_prefill,
)

MODEL = Path("/data/mreraser/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/"
             "89644892e4d85e24eaac8bacfd4f463576704203")


@pytest.fixture(scope="module")
def stock() -> str:
    cfg = MODEL / "tokenizer_config.json"
    if not cfg.exists():
        pytest.skip(f"base model snapshot not present: {MODEL}")
    return json.loads(cfg.read_text())["chat_template"]


def test_patch_is_detectable_and_idempotent(stock):
    assert not supports_assistant_prefill(stock)
    once = patch_for_assistant_prefill(stock)
    assert supports_assistant_prefill(once)
    assert patch_for_assistant_prefill(once) == once   # no double edit


def test_missing_anchors_raise_instead_of_skipping_the_prefill(stock):
    """Silence here would be the failure we are removing: no prefix, all parse_fail."""
    with pytest.raises(ChatTemplatePatchError):
        patch_for_assistant_prefill("")
    with pytest.raises(ChatTemplatePatchError):
        patch_for_assistant_prefill("{{ messages }}")          # no anchors
    with pytest.raises(ChatTemplatePatchError):
        patch_for_assistant_prefill(stock + stock)             # ambiguous anchors


def _render(tokenizer, template, messages):
    tokenizer.chat_template = template
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    if not MODEL.exists():
        pytest.skip(f"base model snapshot not present: {MODEL}")
    return transformers.AutoTokenizer.from_pretrained(str(MODEL))


def test_trailing_assistant_message_becomes_the_generation_prefix(tokenizer, stock):
    patched = patch_for_assistant_prefill(stock)
    convo = [{"role": "user", "content": "Q?"},
             {"role": "assistant", "content": "<think>\n"}]
    rendered = _render(tokenizer, patched, convo)
    assert rendered.endswith("<|im_start|>assistant\n<think>\n")
    assert rendered.count("<|im_start|>assistant") == 1      # no duplicated header
    assert "<think>" not in rendered[: rendered.index("<|im_start|>assistant")]


def test_conversations_without_a_trailing_assistant_turn_are_byte_identical(
        tokenizer, stock):
    """Why solver_cot=False and the proposer are unaffected by the patch."""
    patched = patch_for_assistant_prefill(stock)
    for convo in ([{"role": "user", "content": "Q?"}],
                  [{"role": "user", "content": "a"},
                   {"role": "assistant", "content": "b"},
                   {"role": "user", "content": "c"}]):
        assert _render(tokenizer, stock, convo) == _render(tokenizer, patched, convo)
