"""Coherent-sham feedback: proposer에게 보여주는 지난-step 도형 이름만 치환.

bias-compass 실험(doc/plans/2026-09-09_bias_compass_and_sham.md)의 처치 B.
proposer의 프롬프트에 렌더되는 feedback record의 ``knobs["foreground"]``만
고정 permutation으로 바꾼다. 실제 spec/버퍼/채점/보상/커리큘럼/저장 상태는
전부 원본 그대로다 — 적용은 렌더 직전의 deep-copy에만 한다(trainer.py의
propose 프롬프트 조립 지점). 그래서 resume가 복원하는 ``_prev_feedback``도
원본이고, 다음 렌더에서 같은 permutation이 다시 적용된다.

"coherent"의 의미: 7a→a7 5-cycle은 각 방향 c에 대해
``perm(mapping_7a[c]) == mapping_a7[c]``가 되도록 만들어져 있어, sham
프롬프트는 "무작위 거짓"이 아니라 **일관된 다른 세계**(a7 mapping의 세계)를
보여준다. 이 관계는 import 시점에 전수 assert된다.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

#: mappings.json (mapping_id -> class_to_shape)와 일치해야 하는 사본.
#: 테스트가 authoritative mappings.json과 대조한다.
MAPPING_7A = {"right": "circle", "left": "triangle", "up": "diamond",
              "down": "pentagon", "does_not_move": "square"}
MAPPING_A7 = {"right": "square", "left": "diamond", "up": "circle",
              "down": "triangle", "does_not_move": "pentagon"}

PERMUTATIONS: dict[str, dict[str, str]] = {
    "7a_to_a7": {"circle": "square", "square": "pentagon",
                 "pentagon": "triangle", "triangle": "diamond",
                 "diamond": "circle"},
}


def verify_cycle(perm: dict[str, str], src: dict[str, str],
                 dst: dict[str, str]) -> None:
    """perm(src[c]) == dst[c] 전수 검증 + perm이 5-도형 전단사인지."""
    assert sorted(perm) == sorted(set(perm.values())), f"전단사 아님: {perm}"
    for c, shape in src.items():
        assert perm[shape] == dst[c], (
            f"perm({shape})={perm[shape]} != {dst[c]} (class {c})")


verify_cycle(PERMUTATIONS["7a_to_a7"], MAPPING_7A, MAPPING_A7)


def resolve(permutation_id: str | None) -> dict[str, str] | None:
    if permutation_id is None:
        return None
    if permutation_id not in PERMUTATIONS:
        raise ValueError(f"unknown sham permutation {permutation_id!r}; "
                         f"known: {sorted(PERMUTATIONS)}")
    return PERMUTATIONS[permutation_id]


def apply(records: list[dict[str, Any]],
          perm: dict[str, str]) -> list[dict[str, Any]]:
    """foreground만 치환한 deep-copy 목록. 원본은 절대 변형하지 않는다.

    permutation에 없는 도형(예: cutout)이 나오면 조용히 잘못 보여주는 대신
    실패한다 — sham은 정의된 5-도형 세계에서만 의미가 있다.
    """
    out = []
    for rec in records:
        fg = rec["knobs"]["foreground"]
        if fg not in perm:
            raise ValueError(f"sham permutation has no entry for {fg!r}")
        c = copy.deepcopy(rec)
        c["knobs"]["foreground"] = perm[fg]
        out.append(c)
    return out


def audit_rows(actual: list[dict[str, Any]], shown: list[dict[str, Any]],
               target_class: str, permutation_id: str) -> list[dict]:
    rows = []
    for a, s in zip(actual, shown):
        rows.append({
            "actual_foreground": a["knobs"]["foreground"],
            "shown_foreground": s["knobs"]["foreground"],
            "r_bar": a["r_bar"],
            "target_class": target_class,
            "source_step": a["step"],
            "uid": a["uid"],
            "permutation_id": permutation_id,
            "sham_enabled": True,
        })
    return rows


def write_audit(root: Path, step: int, rows: list[dict]) -> Path:
    """step별 'w' 재작성 — 재실행 step이 자기 파일을 덮어써 중복 없이 남는다
    (feedback.write_curriculum_step과 같은 규약)."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"step_{step:05d}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
