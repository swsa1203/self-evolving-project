"""Keep a few of the solver's actual words each step.

Everything else in the step consumes the response and drops it: grade_row turns
it into one of three labels, the label into a scalar, the scalar into an advantage.
After the smoke (job 213693) nothing on disk could show what a CoT reply looked
like -- only that 99% of them parsed. A format regression during RL (the
explanation shrinking to a bare letter, tags drifting, the <tool_call> leakage seen
in a zero-shot sample) would therefore be invisible until it moved val accuracy.

So each stage keeps ``motion.sample_responses`` rows per step, chosen STRATIFIED by
grade: round-robin over correct / wrong / parse_fail so a failure mode with a 1%
rate is still in the file, which a uniform draw of 8 would miss most steps. Every
``sample_dense_every`` steps (aligned with save_freq, so each checkpoint has one)
the draw is widened to ``sample_responses_dense``. Deterministic in (step, stage),
so two readers of the same run see the same rows. A line is ~1 KB; a 100-step run
writes a few MB. ``sample_responses: 0`` disables all of it and creates nothing.

Records carry spec_sha and rotation rather than the prompt: the prompt is 4k
tokens of video placeholders, and the pair is enough to rebuild it -- spec_sha
indexes motion_buffer.json and motion_render/<step>/frames/<sha>/.
"""

from __future__ import annotations

import json
import zlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def stratified_indices(grades: list[str], k: int, seed: int) -> list[int]:
    """Up to ``k`` row indices, round-robin across grade groups, seeded."""
    if k <= 0 or not grades:
        return []
    rng = random.Random(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(grades):
        groups[g].append(i)
    for idx in groups.values():
        rng.shuffle(idx)
    order = sorted(groups)                      # stable group order: correct, parse_fail, wrong
    picked: list[int] = []
    while len(picked) < k and any(groups[g] for g in order):
        for g in order:
            if groups[g] and len(picked) < k:
                picked.append(groups[g].pop())
    return sorted(picked)


def build_records(env, stage: str, step: int, rows: list[dict[str, Any]],
                  responses: list[str], grades: list[str], k: int,
                  seed: int = 0) -> list[dict[str, Any]]:
    # 내장 hash() 는 프로세스마다 소금이 달라(PYTHONHASHSEED) 같은 (seed, step, stage) 가 런마다 다른 표본을
    # 뽑았다 -- 팔 사이 diff 가 안 됐다. crc32 는 어디서나 같다.
    idx = stratified_indices(grades, k, seed=zlib.crc32(f"{seed}:{step}:{stage}".encode()))
    out = []
    for i in idx:
        row, resp, grade = rows[i], responses[i], grades[i]
        rec = {
            "step": step, "stage": stage,
            "instance_uid": row["instance_uid"], "spec_sha": row.get("spec_sha"),
            "target_class": row.get("target_class"), "answer_label": row.get("answer_label"),
            "answer_letter": row.get("answer_letter"), "rotation": row.get("rotation"),
            "qtype": row["qtype"],
            "response": resp if isinstance(resp, str) else None,
            "extracted": env.extract_solver_answer(resp, row["qtype"]),
            "grade": grade,
            "format": env.cot_format_reason(row, resp) if row["qtype"] == "mcq" else "n/a",
        }
        out.append(rec)
    return out


def sample_size(motion_cfg, step: int) -> int:
    k = int(motion_cfg.get("sample_responses", 0) or 0)
    if k <= 0:
        return 0
    every = int(motion_cfg.get("sample_dense_every", 0) or 0)
    dense = int(motion_cfg.get("sample_responses_dense", k) or k)
    if every > 0 and step % every == 0:
        return max(k, dense)
    return k


#: 이 프로세스가 이미 시작한 (step, 파일이름). dump() 의 truncate/append 판정용.
_WRITTEN_THIS_PROCESS: set = set()


def dump(trainer, stage: str, step: int, rows: list[dict[str, Any]],
         responses: list[str], grades: list[str]) -> Path | None:
    """Append this stage's samples to <default_local_dir>/solver_samples/. No-op at 0."""
    k = sample_size(trainer.motion_cfg, step)
    if k <= 0 or not rows:
        return None
    records = build_records(trainer.env, stage, step, rows, responses, grades, k,
                            seed=int(trainer.motion_cfg.get("seed", 0) or 0))
    out_dir = Path(trainer.config.trainer.default_local_dir) / "solver_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"val_step{step:04d}.jsonl" if stage == "val" else f"step{step:04d}.jsonl"
    path = out_dir / name
    # resume 은 마지막 체크포인트로 돌아가 스텝을 다시 돈다. 이 프로세스가 (step, stage) 를 처음 쓰는 순간
    # 파일을 새로 시작해야 옛 시도의 표본과 섞이지 않는다; 같은 스텝 안의 두 stage(score, solve)는 이어 쓴다.
    first = (step, name) not in _WRITTEN_THIS_PROCESS
    _WRITTEN_THIS_PROCESS.add((step, name))
    with path.open("w" if first else "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path
