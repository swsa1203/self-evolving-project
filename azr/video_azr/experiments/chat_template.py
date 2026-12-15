"""Turn a trailing assistant message into a generation PREFIX.

NOT INSTALLED by the trainer since the CoT contract dropped the <think> envelope
(the prefill was tried in job 213257: the model still failed to close the block
10/16 times). Kept, with its tests, because it is the one working way to prefill an
assistant turn through verl's hardcoded add_generation_prompt=True without touching
the vendored checkout -- if a contract that needs a prefix comes back, this is it.

Why this exists
---------------
solver_cot asks for ``<think>explanation</think>\\n<answer>C</answer>``. Qwen3-VL-2B
ignored the opening tag in 16 of 16 samples (job 213231) and still ignored it with
three worked examples in the prompt (job 213252: ``<answer>`` adoption went 0/16 ->
9/16, ``<think>`` stayed 0/16). It writes the explanation as bare prose and tags only
the answer. Under the strict envelope every row is parse_fail, so the solver reward is
a constant -1 and whitening a constant gives an advantage of exactly 0 for BOTH roles:
the run cannot even learn the format it is failing.

AZR's answer is not to ask harder. Its prompt ENDS at ``Assistant: <think>``, so the
model has no opportunity to omit the tag -- it resumes inside an already-open block and
only has to close it. The format check then counts that opening tag even though the
model never emitted it.

Why a template patch rather than the obvious alternatives
---------------------------------------------------------
* Not a ``<think>`` appended to the user message. That is a different string in a
  different turn; the model would still have to open its own block.
* Not ``continue_final_message=True``. ``AgentLoopWorker.apply_chat_template``
  (agent_loop.py:396) hardcodes ``add_generation_prompt=True`` and transformers rejects
  both flags together. The only per-call channel, ``data.apply_chat_template_kwargs``,
  is global, and the proposer -- whose conversation ends with a user turn -- must keep
  the ordinary generation prompt.
* Not a hand-written template. Copying AZR's plain-text template would drop the vision
  branches that emit ``<|vision_start|><|video_pad|><|vision_end|>``, and the processor
  needs those placeholders to line up 1:1 with the pixel features. We patch the model's
  OWN template at two anchors and leave everything else, vision included, untouched.

The patched template implements exactly ``continue_final_message`` semantics: when the
conversation ends with an assistant message and a generation prompt was requested, that
message is rendered without its ``<|im_end|>`` and no second assistant header follows.
Every other conversation renders byte-identically, which is why solver_cot=False and the
proposer are unaffected -- they never send a trailing assistant message.
"""

from __future__ import annotations

# The stock Qwen3-VL assistant branch always closes the turn. Keep the close except
# when this message IS the continuation being handed to the model.
_CLOSE_ANCHOR = """        {{- '<|im_end|>\\n' }}
    {%- elif message.role == "tool" %}"""
_CLOSE_PATCHED = """        {%- if not (loop.last and add_generation_prompt) %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- elif message.role == "tool" %}"""

# ...and the trailing header must not be emitted a second time on top of it.
_HEADER_ANCHOR = """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
{%- endif %}"""
_HEADER_PATCHED = """{%- if add_generation_prompt and (not messages or messages[-1].role != 'assistant') %}
    {{- '<|im_start|>assistant\\n' }}
{%- endif %}"""


class ChatTemplatePatchError(RuntimeError):
    """Raised when the anchors are missing, instead of silently not prefilling.

    A template that changed shape must stop the run here. The alternative failure is
    invisible: the assistant prefix would never be emitted, the solver would be graded
    on a response whose opening tag it was told not to produce, and every row would
    parse_fail with a constant reward -- the exact silent collapse this module exists
    to remove.
    """


def supports_assistant_prefill(template: str) -> bool:
    """True if `template` already continues a trailing assistant message."""
    return _HEADER_PATCHED in template and _CLOSE_PATCHED in template


def patch_for_assistant_prefill(template: str) -> str:
    """Return `template` with continue-final-message semantics, or raise.

    Idempotent: patching an already-patched template returns it unchanged, so a
    re-entrant config build cannot double-apply the edit.
    """
    if not template:
        raise ChatTemplatePatchError("no chat template to patch")
    if supports_assistant_prefill(template):
        return template

    patched = template
    for anchor, replacement, what in (
        (_CLOSE_ANCHOR, _CLOSE_PATCHED, "assistant <|im_end|> block"),
        (_HEADER_ANCHOR, _HEADER_PATCHED, "add_generation_prompt block"),
    ):
        if patched.count(anchor) != 1:
            raise ChatTemplatePatchError(
                f"expected exactly one {what} in the chat template, found "
                f"{patched.count(anchor)}; solver_cot prefill cannot be installed "
                f"safely. Inspect the model's chat_template before enabling it."
            )
        patched = patched.replace(anchor, replacement, 1)
    return patched
