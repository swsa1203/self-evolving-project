"""Chronological Solver-Only PPO Replay (계획: whimsical-sprouting-pearl).

기존 ARM2 self-play step에서 Proposer 전체(생성·scoring·buffer·feedback)를
제거하고, Solver가 실제로 학습했던 16,000행을 solve step별 160행 블록
그대로 다시 학습한다. **solve 경로는 trainer._motion_step의 solve 반쪽과
같은 함수들을 같은 인자로 호출한다** — 여기서 새로 구현하는 것은 "고정
replay 블록을 buffer 샘플 자리에 끼우는 것"뿐이다.

이 모듈은 `+motion.solver_replay_records=...` 가 설정된 경우에만 트레이너가
불러 쓴다. 설정이 없으면 어떤 코드 경로도 바뀌지 않는다.

proposer 함수 무호출이 이 파일의 정체성이다: env.propose_prompt /
parse_and_validate, buffer.sample_* / add_batch, feedback.note_for / capture,
proposer_scalar_* , generate(tag propose/score/seed) 는 여기 등장하지 않으며
replay_step_dryrun.py 가 monkeypatch로 이를 실행 중에도 증명한다.
"""

from __future__ import annotations

import faulthandler
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from motionworld import qa
from motionworld.spec import spec_from_dict, spec_sha256

from verl.utils.profiler import marked_timer

from video_azr import generation, updates
from video_azr.experiments import feedback
# 하위 호환: 옛 호출부는 solver_replay.install_uniform_batch_workaround 를 부른다. 본체는 코어 verl_patches.
from video_azr.verl_patches import install_uniform_batch_workaround  # noqa: F401
from video_azr.advantage import solver_scalar_advantage
from video_azr.environment import solver_system_prompt_for, spec_from_transportable
from video_azr.rewards import (
    per_class_metrics,
    per_qtype_metrics,
    scalar_stats,
    solver_scalar_rewards,
)

_LETTERS = "ABCDE"


def load_replay_steps(records_path: str, specs_dir: str, mw_cfg,
                      bs: int = 160, total_steps: int = 100) -> dict:
    """Hard gate 로더 (계획 §10). 위반 시 예외로 학습 시작 자체를 차단한다.

    반환: {"steps": {step: [solve_dict×160]}, "records": {step: [record×160]}}
    solve_dict는 buffer.sample_solve_balanced 반환 스키마 그대로
    ({"spec": dict, "step": creation_step, "class", "spec_sha"}) — 이후
    trainer 경로가 기대하는 필드를 전부 갖춘다.
    record에는 안정적 source identity(source_solve_step, source_row_index,
    spec_sha, target_class)가 들어 있어 사후 audit의 기준이 된다.
    """
    rows = [json.loads(l) for l in Path(records_path).open()]
    if len(rows) != bs * total_steps:
        raise ValueError(f"replay records {len(rows)}행 != {bs * total_steps}")
    rows.sort(key=lambda r: (r["solve_step"], r["row_index"]))
    specs_dir = Path(specs_dir)

    spec_cache: dict[str, dict] = {}
    steps: dict[int, list[dict]] = {}
    records: dict[int, list[dict]] = {}
    for step in range(1, total_steps + 1):
        block = rows[(step - 1) * bs: step * bs]
        if [r["solve_step"] for r in block] != [step] * bs or \
                [r["row_index"] for r in block] != list(range(bs)):
            raise ValueError(f"step {step}: (solve_step,row_index) 블록이 "
                             "정확히 160행 연속이 아님")
        cls_counts = Counter(r["label"] for r in block)
        if any(v != bs // 5 for v in cls_counts.values()) or len(cls_counts) != 5:
            raise ValueError(f"step {step}: class 분포 위반 {dict(cls_counts)}")
        sds, recs = [], []
        for r in block:
            sha = r["spec_sha"]
            if sha not in spec_cache:
                d = json.loads((specs_dir / f"{sha[:16]}.json").read_text())
                # spec sha 재검증 + GT 재계산 == 기록 label == letter->label
                spec = spec_from_dict(d)
                if spec_sha256(spec) != sha:
                    raise ValueError(f"spec sha 불일치: {sha[:16]}")
                gt = qa.answer_label(spec, mw_cfg)
                letter_label = qa.LABELS[_LETTERS.index(r["answer_letter"])]
                if not (gt == r["label"] == letter_label):
                    raise ValueError(
                        f"GT 불일치 {sha[:16]}: recomputed={gt} "
                        f"record={r['label']} letter={letter_label}")
                spec_cache[sha] = d
            sds.append({"spec": spec_cache[sha], "step": r["creation_step"],
                        "class": r["label"], "spec_sha": sha})
            recs.append({"source_solve_step": r["solve_step"],
                         "source_row_index": r["row_index"],
                         "spec_sha": sha, "target_class": r["label"],
                         "source": r["source"],
                         "creation_step": r["creation_step"]})
        steps[step] = sds
        records[step] = recs
    # 중복은 원본 그대로 보존된다: dedup도 추가도 하지 않았음을 명시적으로
    # 기록 (occurrence 수 = 행 수, unique 수는 정보로만).
    n_unique = len({r["spec_sha"] for b in records.values() for r in b})
    print(f"[solver-replay] records={records_path}: {bs * total_steps}행 "
          f"(unique spec {n_unique}, 중복 occurrence "
          f"{bs * total_steps - n_unique}) hard gate 통과", file=sys.stderr)
    return {"steps": steps, "records": records}


def check_replay_config(trainer) -> None:
    """replay 모드 전제 조건 — 어긋나면 시작 거부 (계획 §10, 수정 1)."""
    mc = trainer.motion_cfg
    problems = []
    if mc.get("train_propose", True):
        problems.append("motion.train_propose=False 여야 한다 (solver-only)")
    if mc.get("solver_prompt_format") != "shapebias_sft":
        problems.append("solver_prompt_format=shapebias_sft 여야 한다")
    if int(mc.get("n_mcq_rollouts", 10)) != 1 or int(mc.get("n_open_rollouts", 0)) != 0:
        problems.append("n_mcq_rollouts=1, n_open_rollouts=0 이어야 한다")
    actor = trainer.config.actor_rollout_ref.actor
    if bool(actor.get("shuffle", False)):
        problems.append("actor.shuffle=False 여야 한다")
    if int(actor.get("ppo_epochs", 1)) != 1:
        problems.append("actor.ppo_epochs=1 이어야 한다")
    if int(actor.ppo_mini_batch_size) != 80:
        problems.append(f"ppo_mini_batch_size=80 != {actor.ppo_mini_batch_size}")
    if int(actor.ppo_micro_batch_size_per_gpu) != 10:
        problems.append("ppo_micro_batch_size_per_gpu=10 이어야 한다")
    if problems:
        raise ValueError("solver replay config 위반:\n  - "
                         + "\n  - ".join(problems))


def replay_motion_step(trainer, metrics: dict, timing_raw: dict) -> None:
    """_motion_step의 solve 반쪽(trainer.py:571-728)과 동일한 호출 순서.

    다른 점은 두 가지뿐: solve_dicts가 buffer 샘플이 아니라 고정 replay
    블록이고, update_batches에 solve 하나만 들어간다(train_propose=False가
    강제되므로 기존 update_joint 경로 그대로).
    """
    faulthandler.dump_traceback_later(1800, repeat=True, file=sys.stderr)
    bs = trainer.config.data.train_batch_size
    input_mode = trainer.motion_cfg.get("input_mode", "frames")
    sys_prompt = solver_system_prompt_for(
        trainer.motion_cfg.get("solver_prompt_format", "legacy"))
    step = trainer.global_steps
    trainer._ph(f"[replay] step {step} begin (bs={bs})")

    # ---- 1. 고정 replay 블록 (buffer 샘플링 대체) -------------------------
    solve_dicts = trainer._replay_steps["steps"][step]
    recs = trainer._replay_steps["records"][step]
    if len(solve_dicts) != bs:
        raise RuntimeError(f"replay block {len(solve_dicts)}/{bs}")
    solve_instances = [
        (f"solve-{step}-{i}", spec_from_transportable(d["spec"]), True)
        for i, d in enumerate(solve_dicts)]

    # ---- 2. 렌더 + solver row (trainer.py:583-592와 동일; letter 밸런싱은
    # shapebias_sft에서 원래 비활성 — balance_letters=False 경로 그대로) ----
    sol_rows: list[dict] = []
    with marked_timer("render", timing_raw):
        frames_of = trainer._render_many(solve_instances, step)
        for (uid, spec, _), frames in zip(solve_instances, frames_of):
            sol_rows.extend(trainer.env.build_solver_rows(
                spec, frames, uid, replay=True, answer_letter=None))
    # source identity와 파생 row의 정합 (수정 3·4): 순서·sha·class·letter
    for r, rec in zip(sol_rows, recs):
        if r["spec_sha"] != rec["spec_sha"] \
                or r["target_class"] != rec["target_class"] \
                or qa.LABELS[_LETTERS.index(r["answer_letter"])] != rec["target_class"]:
            raise RuntimeError(f"replay row 불일치 step {step}: {rec} vs "
                               f"{ {k: r[k] for k in ('spec_sha', 'target_class', 'answer_letter')} }")

    # ---- 3. 생성 (trainer.py:594-607과 동일 인자) -------------------------
    trainer._ph("[replay] solve: calling generate")
    sol_gen = generation.make_gen_dataproto(
        [generation.messages_for_solver_row(r, input_mode, sys_prompt)
         for r in sol_rows],
        extra={
            "instance_uid": [r["instance_uid"] for r in sol_rows],
            "qtype": [r["qtype"] for r in sol_rows],
            "target_class": [r["target_class"] for r in sol_rows],
        }, global_steps=step)
    sol_batch = generation.generate(trainer, sol_gen, "solve", timing_raw)
    sol_responses = generation.decode_responses(trainer, sol_batch)

    # ---- 4. 채점 -> reward -> advantage (GT는 여기서만 쓰인다) ------------
    grades = [trainer.env.grade_row(r, resp)
              for r, resp in zip(sol_rows, sol_responses)]
    sol_scalars = solver_scalar_rewards(
        grades, dict(trainer.motion_cfg.get("solver_reward", {})) or None)
    sol_adv_stats: dict = {}
    sol_adv = solver_scalar_advantage(
        sol_scalars, [r["instance_uid"] for r in sol_rows],
        [r["qtype"] for r in sol_rows],
        trainer.motion_cfg.get("desc_baseline", "per_instance_format"),
        mode=trainer.motion_cfg.get("solver_adv_mode", "batch_whiten"),
        classes=[r["target_class"] for r in sol_rows],
        stats=sol_adv_stats,
        lengths=generation.response_lengths(sol_batch))

    with marked_timer("sleep_replicas", timing_raw):
        generation.sleep_replicas(trainer)

    # ---- 5. solver-only update (updates.update_joint의 1-원소 경로) -------
    trainer._ph("[replay] annotate + update_actor (solve only)")
    sol_annotated = updates.annotate_for_update(
        trainer, sol_batch, sol_scalars, sol_adv, "solve", metrics, timing_raw)
    updates.update_joint(trainer, [sol_annotated], metrics, timing_raw)

    # ---- 6. 지표 (계획 §9 / 수정 7: 두 지표를 구분해 기록) ----------------
    for cls, v in sol_adv_stats.get("mu", {}).items():
        metrics[f"motion/adv_mu/solve/{cls}"] = v
    for cls, v in sol_adv_stats.get("sigma", {}).items():
        metrics[f"motion/adv_sigma/solve/{cls}"] = v
    absmax = sol_adv_stats.get("absmax", {})
    total = sum(absmax.values()) or 0.0
    for cls, v in absmax.items():
        metrics[f"motion/adv_absmax/solve/{cls}"] = v
        if total:
            metrics[f"motion/adv_l1_share/solve/{cls}"] = v / total
    # degenerate class: 방향 32개 reward가 전부 같아 class 전체 adv=0
    for cls, v in sol_adv_stats.get("degenerate", {}).items():
        metrics[f"motion/adv_degenerate/solve/{cls}"] = v
    degen = sol_adv_stats.get("degenerate", {})
    metrics["motion/degenerate_class_frac"] = (
        float(np.mean(list(degen.values()))) if degen else 0.0)
    # zero-advantage row fraction: 개별 행 adv==0 비율 (비퇴화 class에서도
    # reward==class 평균이면 발생 -- degenerate와 혼동 금지)
    metrics["motion/zero_adv_row_frac"] = float(
        np.mean([1.0 if v == 0.0 else 0.0 for v in sol_adv]))
    metrics.update(per_qtype_metrics(sol_rows, grades, "motion/solve"))
    metrics.update(per_class_metrics(sol_rows, grades, "motion/solve"))
    metrics.update(scalar_stats("motion/sol_reward", sol_scalars))
    metrics.update(scalar_stats("motion/sol_adv", sol_adv))
    # class별 reward 평균/표준편차 (계획 §9)
    by_cls: dict[str, list[float]] = {}
    for r, s in zip(sol_rows, sol_scalars):
        by_cls.setdefault(r["target_class"], []).append(float(s))
    for cls, vs in by_cls.items():
        metrics[f"motion/sol_reward_mu/{cls}"] = float(np.mean(vs))
        metrics[f"motion/sol_reward_sigma/{cls}"] = float(np.std(vs))

    # ---- 7. 소비 기록 (order audit 원장; 수정 4: stable source identity) --
    out_rows = []
    for rec, row, grade, s, a in zip(recs, sol_rows, grades, sol_scalars, sol_adv):
        out_rows.append({
            "kind": "replay_solve",
            "step": step,
            "source_solve_step": rec["source_solve_step"],
            "source_row_index": rec["source_row_index"],
            "spec_sha": rec["spec_sha"],
            "target_class": rec["target_class"],
            "source": rec["source"],
            "creation_step": rec["creation_step"],
            "runtime_uid": row["instance_uid"],
            "answer_letter": row["answer_letter"],
            "grade": grade,
            "reward": float(s),
            "advantage": float(a),
        })
    root = Path(trainer.config.trainer.default_local_dir) / "replay_curriculum"
    feedback.write_curriculum_step(root, step, out_rows)

    faulthandler.cancel_dump_traceback_later()
    trainer._ph(f"[replay] step {step} complete")
