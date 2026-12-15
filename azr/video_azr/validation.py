"""Held-out eval passes over frozen spec sets. Free functions taking the trainer
(see generation.py for the convention).

Two sets, both frozen, both untouched by training:

  * the MAIN set (``motion.eval_specs_path``, defaulting to
    ``eval_specs_indist_heldout_assets.json``) -- the trajectory the run is
    judged on. It changed on 2026-08-12, from ``eval_specs.json``, for two
    independent reasons (speed band, asset split); see validate_motion for both
    and for what they do to comparisons with earlier runs.
  * an optional LOW-LEAK diagnostic set (``motion.eval_specs_lowleak_path``).
    This dataset leaks: a mover needs room ahead of it, so its legal starting
    interval is shifted relative to a static clip's, and single-frame position
    alone predicts the five-way answer well above chance. That is why
    ``val/motion_lift`` exists -- accuracy minus the part position explains. The
    low-leak set attacks the cause instead: travel distance is what shifts the
    intervals, so capping speed at 4% (vs the 3-7% band) takes the measured
    single-frame leak from 0.39 to 0.28 against a 0.20 chance line. On that set
    "how far above 20%" is close to a direct read of motion understanding, with
    a small correction rather than a large one.

    Caveat worth carrying: slower clips are also harder to SEE (3% is the
    perceptibility floor -- 2% was tried and the solver stopped reading motion at
    all, see config.json's _speed_comment). So a low score here can mean "less
    leak to exploit" or "motion too subtle", and the two are not separated by
    this set alone. Read it against its own 0.28 baseline, not against the main
    set's numbers.
"""

from __future__ import annotations

from pathlib import Path


from video_azr import environment, generation, samples
from video_azr.rewards import per_class_metrics, per_qtype_metrics


def _eval_pass(trainer, specs: list, prefix: str, uid_tag: str) -> dict:
    """Grade one frozen spec set and return its metrics under ``prefix``."""
    trainer.env.clear_question_cache()
    # Pinned, NOT inherited from the training rollout count. Training is moving
    # to one rollout per clip (the option order rotates across clips instead of
    # within them); inheriting that here would drop held-out eval from 640 rows
    # to 64, lose the rotation debiasing, and make the val trajectory
    # incomparable to every run before it -- the one measurement the whole
    # refactor is judged on. Default keeps today's behaviour.
    n_val_mcq = trainer.motion_cfg.get("n_val_mcq_rollouts") or trainer.env.n_mcq_rollouts
    rows = []
    if trainer.motion_cfg.get("val_render_cache", False):
        # Frames through the trainer's thread pool, into the persistent folder
        # cleanup_renders never touches, so the 200 held-out clips are rendered
        # once per run instead of serially at every validation (~166 s each,
        # 2026-09-26 efficiency audit). Same specs, same renderer, same pixels;
        # only the directory changes. Row construction stays in the ordered
        # loop below (build_solver_rows draws letters by position).
        frames_of = trainer._render_many(
            [(f"{uid_tag}-{i}", spec, False) for i, spec in enumerate(specs)],
            step=0, persistent=True)
    else:
        frames_of = [trainer.env.render(spec, step=0) for spec in specs]
    for i, (spec, frames) in enumerate(zip(specs, frames_of)):
        rows.extend(trainer.env.build_solver_rows(spec, frames, f"{uid_tag}-{i}",
                                                  n_mcq=n_val_mcq))
    input_mode = trainer.motion_cfg.get("input_mode", "frames")
    sys_prompt = environment.solver_system_prompt_for(
        trainer.motion_cfg.get("solver_prompt_format", "legacy"))
    prompts = [generation.messages_for_solver_row(r, input_mode, sys_prompt)
               for r in rows]
    gen = generation.make_gen_dataproto(prompts, extra={
        "instance_uid": [r["instance_uid"] for r in rows]},
        global_steps=trainer.global_steps)
    out = generation.generate(trainer, gen, "val", {}, validate=True)
    responses = generation.decode_responses(trainer, out)
    grades = [trainer.env.grade_row(r, resp)
              for r, resp in zip(rows, responses)]
    samples.dump(trainer, "val", trainer.global_steps, rows, responses, grades)
    m = per_qtype_metrics(rows, grades, prefix)
    m.update(trainer.env.cot_format_metrics(rows, responses, prefix))
    # class accuracy on MCQ rows only (the held-out convention)
    m.update(per_class_metrics(rows, grades, prefix, qtype="mcq"))
    return m


def main_eval_path(trainer) -> str:
    """The MAIN held-out set. Rationale for the default is in validate_motion."""
    return trainer.motion_cfg.get("eval_specs_path") or str(
        Path(trainer.motion_cfg["config_path"]).parent
        / "eval_specs_indist_heldout_assets.json")


def heldout_shas(trainer) -> list[str]:
    """spec_sha256 of every held-out clip the run will be graded on (main + low-leak set).

    The buffer refuses these at its door (video_azr.buffer.MotionBufferActor excluded_shas,
    출처: uroboros Buffer.excluded): a proposer that reinvents an eval clip must not
    put it in front of the solver. Missing files contribute nothing -- validate_motion
    would fail on them anyway.
    """
    from motionworld.spec import spec_sha256

    shas: list[str] = []
    paths = [main_eval_path(trainer), trainer.motion_cfg.get("eval_specs_lowleak_path")]
    for path in paths:
        if path and Path(path).exists():
            shas.extend(spec_sha256(s) for s in trainer.env.load_eval_specs(path))
    return shas


def validate_motion(trainer) -> dict:
    # eval_specs_indist_heldout_assets.json (2026-08-12). Two things were wrong
    # with the old default, eval_specs.json, and this set fixes both.
    #
    # SPEED. It was built when the generator ran at 5-9% and was never rebuilt
    # after the band moved to 3-7%, so it measures 5.01-8.97% (median 6.75)
    # against a training band whose maximum is 7.0: every run so far was judged
    # OUTSIDE the distribution it was trained on, on the easier side.
    # config.json's _speed_comment records single-frame position alone predicting
    # the five-way answer 84% at 8-9% against a 40.9% baseline at 3-7% (chance
    # 0.20), so part of the held-out curve was a leak training never contains.
    # This set is 3.01-6.99%, mean 4.77, matching the training band exactly.
    #
    # ASSETS. Neither old set marked its specs "heldout", so both drew cutouts
    # and backgrounds from the TRAIN split -- 35% of eval_specs_indist.json's
    # backgrounds and 55% of its cutouts were already in arm2's seed buffer
    # before a single proposal. This set is built with condition="heldout" and
    # measures 0 train-split assets: 24 cutouts and 56 photographs the training
    # clips can never draw.
    #
    # CARRY THIS: the val trajectory does not cross either change. arm0/arm1 at
    # 100 steps, arm2 through ~640, the 38.x% zero-shot baselines, and the
    # 0.339/0.377/0.350 indist comparison in doc/result_analysis/
    # 2026-08-09_arm_results.md all belong to older sets. Re-measure a baseline
    # here before reading any movement as progress.
    eval_path = main_eval_path(trainer)
    specs = trainer.env.load_eval_specs(eval_path)
    n_val = trainer.motion_cfg.get("val_specs")
    if n_val:
        specs = specs[:n_val]
    m = _eval_pass(trainer, specs, "val/motion", "val")
    m.update(trainer.shortcut.val_metrics(specs, m.get("val/motion_mcq_acc")))

    # optional second pass on the low-leak diagnostic set (see module docstring)
    lowleak_path = trainer.motion_cfg.get("eval_specs_lowleak_path")
    if lowleak_path and Path(lowleak_path).exists():
        ll_specs = trainer.env.load_eval_specs(lowleak_path)
        n_ll = trainer.motion_cfg.get("val_lowleak_specs")
        if n_ll:
            ll_specs = ll_specs[:n_ll]
        m.update(_eval_pass(trainer, ll_specs, "val/lowleak", "vall"))
    return m
