"""Buffer bootstrap before step 1. Free function taking the trainer (see
generation.py for the convention)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import ray

from motionworld.eval_stub import position_shortcut_accuracy
from motionworld.spec import spec_sha256

from video_azr import generation
from video_azr.environment import assign_target_classes, target_dict_for_class


def seed_motion_buffer(trainer) -> None:
    """Fill the buffer before step 1 with a class-balanced seed set.

    The seed set is the run's starting curriculum: at step 1 the whole solve
    batch comes from it (window-recent under max_new), and it is also what the
    proposer sees as refs. Both jobs that seeded from a single 'right' clip and
    a cold proposer ended up 73-80% right with zero static clips before step 1
    -- see ``environment.seed_specs`` for the measurement and the fix.

    Construction stays motionworld's (knobs -> spec -> validate); this module
    only chooses the class balance. Seeds carry r_bar=None and are not
    proposer-rewarded. The proposer-driven top-up below still runs if the
    balanced set falls short of the target, and only an EMPTY buffer is fatal:
    sample_solve draws with replacement when the buffer is under one batch.
    """
    size = ray.get(trainer.motion_buffer.size.remote())
    bs = trainer.config.data.train_batch_size
    n_refs = trainer.motion_cfg.get("n_refs", 4)
    target = bs * trainer.motion_cfg.get("seed_buffer_factor", 4)
    max_size = trainer.motion_cfg.get("buffer_max_size", 2048)
    if target > max_size:
        raise ValueError(
            f"motion seed target {target} exceeds buffer_max_size {max_size}")
    if size >= target:
        return
    if size == 0:
        # the whole seed set at once, balanced across the five classes
        # (env.seed_specs). Asking the cold proposer to fill it instead is what
        # produced the collapse: it copies whatever the refs show it, so jobs
        # 181697/181795 started 73-80% right with zero static clips.
        specs = trainer.env.seed_specs(
            target, seed=trainer.motion_cfg.get("seed", 0))
        # ARM2 prompt-comparison: a mapping-locked seed set must hold ONLY
        # mapping-consistent clips -- a handful of conflicts in the initial
        # buffer would repair the bias on its own (repair experiment, N=250)
        # and every arm would "succeed" regardless of its proposer. Assert at
        # the source rather than trusting seed_specs.
        fg_of = trainer.env.seed_foreground_by_class
        if fg_of:
            from motionworld import qa as _qa
            from motionworld.knobs import knobs_from_spec as _kfs
            bad = [(i, _qa.answer_label(s, trainer.env.cfg,
                                        direction_vocab=trainer.env.direction_vocab), _kfs(s)["foreground"])
                   for i, s in enumerate(specs)
                   if _kfs(s)["foreground"] != fg_of[_qa.answer_label(s, trainer.env.cfg,
                                                                        direction_vocab=trainer.env.direction_vocab)]]
            if bad:
                raise RuntimeError(
                    f"mapping-locked seed set contains {len(bad)} "
                    f"mapping-conflict clips; e.g. {bad[:3]}")
            print(f"[motion] mapping-locked seed set verified: 0 conflicts "
                  f"over {len(specs)} specs")
        # What identifies a run right now is not a config flag, it is WHICH seed
        # set it started from -- the seed position fix moved the measured leak
        # 0.80 -> 0.50 -> 0.37 without any flag changing. Record both the set's
        # identity and its leak so a past run can be placed later.
        report = position_shortcut_accuracy(specs, seed=0)
        digest = hashlib.sha256(
            "".join(sorted(spec_sha256(s) for s in specs)).encode()).hexdigest()[:12]
        print(f"[motion] seed set {digest}: {len(specs)} specs, "
              f"single-frame position leak {report.best_single_frame_accuracy:.3f} "
              f"(chance {report.chance:.2f})")
        trainer._seed_set_info = {
            "motion/seed_set_leak": float(report.best_single_frame_accuracy),
            "motion/seed_set_n": float(len(specs)),
        }
        trainer._seed_set_sha = digest
        if trainer.motion_cfg.get("gradient_diagnostics", False):
            from video_azr.experiments.gradient_diagnostics_run import check_seed_set
            check_seed_set(trainer, specs, digest)
        # Persist the seed set's identity so the four ARM2 prompt arms can be
        # cross-checked for byte-identical starting curricula (arm2_eval
        # refuses to aggregate arms whose sha differ).
        try:
            _p = Path(trainer.config.trainer.default_local_dir) / "seed_set.json"
            _p.parent.mkdir(parents=True, exist_ok=True)
            _p.write_text(json.dumps({
                "sha": digest, "n": len(specs),
                "leak": float(report.best_single_frame_accuracy),
                "specs": [s.to_dict() for s in specs]}), encoding="utf-8")
        except OSError as e:            # 기록 실패가 학습을 죽일 일은 아니다
            print(f"[motion] WARNING: could not write seed_set.json: {e}")
        size = ray.get(trainer.motion_buffer.seed.remote(
            [s.to_dict() for s in specs]))
        # 버퍼가 held-out 키를 입구에서 거부한다(motion.exclude_heldout_from_buffer). 시드 세트가 평가 세트와
        # 겹치면 위 digest 는 실제로 들어간 것과 다른 세트를 가리키고, 부족분은 proposer 가 채워 팔 사이
        # "같은 출발 curriculum" 비교가 깨진다. 조용히 빼는 대신 여기서 멈춘다 -- 시드나 평가 세트를 다시 만든다.
        hits = ray.get(trainer.motion_buffer.excluded_hits.remote())
        if hits:
            raise RuntimeError(
                f"seed set overlaps the held-out set: {hits}/{len(specs)} seed specs were refused by the buffer. "
                "Rebuild the seed set (motion.seed) or the eval set; do not train on eval clips.")
    max_rounds = trainer.motion_cfg.get("seed_max_rounds", 30)
    if size < target and trainer.env.seed_foreground_by_class:
        # The proposer top-up can emit mapping-conflict seeds, which a
        # mapping-locked run must never hold. seed_specs builds the full
        # target in one call, so reaching here means something upstream broke.
        raise RuntimeError(
            f"mapping-locked seeding fell short ({size}/{target}) and the "
            "proposer top-up is forbidden in this mode")
    # Under class conditioning the top-up must carry targets too. A cold model
    # asked freely fills the shortfall almost entirely with 'right', which is
    # precisely the imbalance the balanced seed set just removed.
    class_conditioned = trainer.motion_cfg.get("class_conditioned", False)
    for rnd in range(max_rounds):
        if size >= target:
            break
        targets = (assign_target_classes(bs, offset=rnd * bs,
                                         classes=tuple(trainer.env.classes))
                   if class_conditioned else [None] * bs)
        refs_all = ray.get(trainer.motion_buffer.sample_refs_batch.remote(
            n_refs, [(rnd + 1) * 100003 + i for i in range(bs)], list(targets)))
        prompts = []
        for i in range(bs):
            tgt = target_dict_for_class(targets[i], classes=tuple(trainer.env.classes)) if targets[i] else None
            prompts.append([{"role": "user",
                             "content": trainer.env.propose_prompt(
                                 refs_all[i], target=tgt,
                                 show_r_bar=trainer.motion_cfg.get(
                                     "ref_show_r_bar", True),
                                 knob_glossary=trainer.motion_cfg.get(
                                     "knob_glossary", False))}])
        gen = generation.make_gen_dataproto(prompts, extra={},
                                            global_steps=trainer.global_steps,
                                            max_tokens=generation.role_cap(trainer, "seed"))
        batch = generation.generate(trainer, gen, "seed", {})
        responses = generation.decode_responses(trainer, batch)
        specs = [
            p.spec.to_dict()
            for i, raw in enumerate(responses)
            for p in [trainer.env.parse_and_validate(
                raw, seed=abs(hash(("seed", rnd, i))) % (2**31),
                target_class=targets[i])]
            if p.outcome == "scored"
        ]
        if specs:
            size = ray.get(trainer.motion_buffer.seed.remote(specs))
        trainer._ph(f"seeding round {rnd + 1}: buffer {size}/{target}")
    if size == 0:
        raise RuntimeError("motion seeding produced an empty buffer")
    print(f"[motion] seeded buffer to {size} (target {target}, "
          f"proposer-generated, r_bar=None, not proposer-rewarded)")
