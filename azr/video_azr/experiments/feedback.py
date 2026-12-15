"""Previous-step proposal feedback for the ARM2 prompt-comparison arms.

The experiment compares four proposer prompts on the same biased Solver:
``original`` (today's prompt, buffer refs), ``feedback`` (refs replaced by the
PREVIOUS step's own scored proposals with their measured r_bar), ``bias_given``
(feedback + a fixed sentence naming the shape-shortcut possibility) and
``find_bias`` (feedback + a fixed sentence asking for systematic
weakness-hunting, no 'shape'). The treatment sentences apply from step 1 --
before any results exist -- so each note has a no-feedback variant that does
not say "the results above" (motionworld.prompts NOFEEDBACK_*).

Everything here is a pure function so the rules the experiment depends on --
same class only, previous step only, at most ``feedback_max``, no backfill, no
selection by accuracy/shape/mapping, deterministic order and formatting -- are
unit-testable without Ray or a GPU. The no-backfill rule is structural: the
trainer keeps only ONE step of captured records and stamps the step they came
from, so a gap (crash, class with zero valid proposals) degrades to the
no-feedback prompt rather than reaching for older data.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from motionworld import prompts as P
from motionworld.knobs import knobs_from_spec
from motionworld.spec import spec_sha256

ARMS = ("original", "feedback", "bias_given", "find_bias")

#: Arm -> (note with feedback, note without feedback). ``feedback`` shows the
#: block alone -- no guidance -- which is what isolates "does seeing results at
#: all matter" from "does naming the weakness matter".
NOTE_OF: dict[str, tuple[str | None, str | None]] = {
    "original": (None, None),
    "feedback": (None, None),
    "bias_given": (P.FEEDBACK_NOTE_BIAS_GIVEN, P.NOFEEDBACK_NOTE_BIAS_GIVEN),
    "find_bias": (P.FEEDBACK_NOTE_FIND_BIAS, P.NOFEEDBACK_NOTE_FIND_BIAS),
}


def note_for(arm: str, has_feedback: bool) -> str | None:
    with_fb, without_fb = NOTE_OF[arm]
    return with_fb if has_feedback else without_fb


def capture(scored: list, r_bar: dict[str, float], step: int,
            feedback_max: int = 32, sample_k: int | None = None,
            seed: int = 0, miss_counter: list | None = None,
            ) -> dict[str, list[dict[str, Any]]]:
    """Records for the NEXT step's prompts, grouped by target class.

    ``scored`` are this step's MotionProposals with outcome == 'scored', in
    batch order -- that order is preserved (the spec forbids selecting by
    accuracy, shape or mapping, and forbids reordering). A scored proposal
    whose uid is missing from ``r_bar`` is excluded and counted: showing a
    made-up rate would violate "r_bar is the genuine 8-rollout result".

    The record is shaped exactly like a buffer reference ({'knobs', 'r_bar'}
    plus provenance), so prompts._format_refs renders it unchanged, and the
    knobs come from ``knobs_from_spec`` (canonical) rather than the model's raw
    JSON -- deterministic formatting, no stray keys.
    """
    by_class: dict[str, list[dict[str, Any]]] = {}
    for p in scored:
        if p.uid not in r_bar:
            if miss_counter is not None:
                miss_counter.append(p.uid)
            continue
        cls = p.target_class or "__free__"
        bucket = by_class.setdefault(cls, [])
        if len(bucket) >= feedback_max:
            continue
        bucket.append({
            "knobs": knobs_from_spec(p.spec),
            "r_bar": float(r_bar[p.uid]),
            "spec_sha": spec_sha256(p.spec),
            "uid": p.uid,
            "step": step,
        })
    if sample_k is not None:
        by_class = {cls: subsample(recs, sample_k, seed, step, cls)
                    for cls, recs in by_class.items()}
    return by_class


def subsample(records: list[dict[str, Any]], k: int,
              seed: int, step: int, cls: str) -> list[dict[str, Any]]:
    """The 25-record fallback: uniform, deterministic, arm-independent.

    Seeded on (motion.seed, step, class) and NEVER on the arm, so the three
    feedback arms subsample identically. The picked indices are re-sorted so
    the surviving records keep their original batch order.
    """
    if len(records) <= k:
        return records
    idx = random.Random(f"{seed}:{step}:{cls}").sample(range(len(records)), k)
    return [records[i] for i in sorted(idx)]


def should_save(step: int, save_steps, save_freq: int) -> bool:
    """Checkpoint trigger -- the body now lives in core trainer.should_save_checkpoint (every run
    calls it, not only the feedback arms). Kept as a thin alias for existing callers and tests."""
    from video_azr.trainer import should_save_checkpoint
    return should_save_checkpoint(step, save_steps, save_freq)


# ---------------------------------------------------------------- persistence


def state_dict(by_class: dict[str, list[dict[str, Any]]], step: int,
               arm: str) -> dict:
    return {"step": int(step), "arm": arm, "by_class": by_class}


def load_state(state: dict, expected_step: int) -> dict[str, list[dict]] | None:
    """Accept the persisted feedback only when it belongs to the step the run
    resumed at. A stale file (older crash, hand-copied folder) must degrade to
    the no-feedback prompt, not leak step t-2 results into step t+1."""
    if int(state.get("step", -1)) != int(expected_step):
        return None
    return state.get("by_class", {})


# ------------------------------------------------------------ curriculum log


def write_curriculum_step(root: Path, step: int, rows: list[dict]) -> Path:
    """One JSONL per step, opened 'w': a re-run step rewrites its own file, so
    resume can never double-count without any dedup logic."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"step_{step:05d}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
