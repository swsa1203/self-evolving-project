"""Debug entrypoint: run the REAL trainer step wiring on canned rollouts (no GPU).

MotionRayPPOTrainer._motion_step orchestrates: solve-batch sampling from the
buffer snapshot -> targets -> gate -> throwaway scoring rollouts (r_bar) ->
proposer reward -> buffer add -> render/solve the buffer batch -> grade ->
rewards -> advantage -> joint update -> r_bar refresh. Only the GPU/verl
boundary is stubbed, by patching the module attributes the trainer calls
(video_azr.generation.generate/decode_responses, video_azr.updates.
annotate_for_update/update_joint); everything else runs for real -- the
environment, buffer (a live Ray actor, since _motion_step calls .remote()),
reward/advantage math, and the _motion_step body itself. Breakpoints in
trainer.py hit because the step runs in this driver process.

Canned responses deliberately mix gate outcomes (parse_fail / target_mismatch /
scored) and solver answers so grading / r_bar / rewards / advantage all light up.
The checks are on WIRING invariants (row counts, per-instance advantage sums,
solve-batch provenance, buffer growth + step preservation, metric keys), not on
the already-verified module internals.

Run from VS Code via "Video-AZR: step dry-run", or:
  python azr/scripts/debug/step_dryrun.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

VIDEO_AZR = Path(__file__).resolve().parents[2]
import _bootstrap  # noqa: E402,F401  (inserts azr/ AND the repo root)

import numpy as np
import ray
from omegaconf import OmegaConf

from video_azr.advantage import PROPOSER_ADV_MODES, SOLVER_ADV_MODES
from video_azr import generation, updates
from video_azr.experiments import feedback as fb_mod
from video_azr.experiments import sham
from motionworld import prompts as P
from motionworld.spec import spec_sha256
from video_azr.environment import MotionEnvironment
from video_azr.buffer import MotionBufferActor
from video_azr.buffer import resolve_reference_sampling
from video_azr.rewards import DEFAULT_R_BAR_BOUND_REWARDS
from video_azr.trainer import MotionRayPPOTrainer

# ---- canned proposer knobs (valid, in-band; start_along/across are fractions) --
def _valid_knobs(direction: str | None) -> dict:
    if direction is None:
        return dict(direction=None, speed_pct=0, size_px=20,
                    start_along=0.5, start_across=0.5,
                    foreground="circle", background="plain", is_static=True)
    return dict(direction=direction, speed_pct=5, size_px=20,
                start_along=0.25, start_across=0.5,
                foreground="circle", background="plain", is_static=False)


_DIRS = ["right", "left", "up", "down", None]  # None -> static


def _canned_proposer(n: int, targets: list | None = None) -> list[str]:
    """i%4==1 -> parse_fail (gate A); i%4==2 -> validator reject (gate B, speed
    out of band); else a valid clip.

    Under class conditioning the valid ones OBEY their assigned target, except
    i%4==3, which deliberately builds the wrong class so the class gate has
    something to catch.
    """
    out = []
    for i in range(n):
        if i % 4 == 1:
            out.append("I think it drifts around, hard to say.")     # no JSON
        elif i % 4 == 2:
            bad = {**_valid_knobs("right"), "speed_pct": 20}          # rejected
            out.append(json.dumps(bad))
        elif targets is None:
            out.append(json.dumps(_valid_knobs(_DIRS[i % len(_DIRS)])))
        else:
            want = targets[i]
            if i % 4 == 3:                                            # disobey
                want = "right" if want != "right" else "left"
            if want == "does_not_move":
                out.append(json.dumps({**_valid_knobs("right"),
                                       "direction": None, "is_static": True}))
            else:
                out.append(json.dumps(_valid_knobs(want)))
    return out


def _canned_solver(qtypes: list[str]) -> list[str]:
    """Every 5th row unparseable; MCQ -> a letter; open -> a direction word."""
    out = []
    for j, qt in enumerate(qtypes):
        if j % 5 == 4:
            out.append("hmm, not sure about this one")               # parse_fail
        elif qt == "mcq":
            out.append("A")
        else:
            out.append("left")
    return out


class DryRunTrainer(MotionRayPPOTrainer):
    """Skips verl __init__; holds only the state _motion_step reads."""

    def __init__(self, env, buffer, motion_cfg, config):
        from video_azr.shortcut import ShortcutMonitor

        self.env = env
        self.motion_buffer = buffer
        self.motion_cfg = motion_cfg
        self.config = config
        self.global_steps = 1
        self.captured: list[dict] = []
        # semantic-buffer / diversity switches (the real __init__ resolves these)
        self._ref_sampling = resolve_reference_sampling(motion_cfg)
        self._diversity = dict(motion_cfg.get("diversity_metrics") or {})
        self.shortcut = ShortcutMonitor(env.cfg, window=200, enabled=True,
                                        direction_vocab=env.direction_vocab,
                                        knob_bins=self._diversity.get("continuous_bins"))
        # ARM2 prompt-comparison state (set by the real __init__ we skip)
        self.prompt_arm = motion_cfg.get("prompt_arm", "original")
        self._prev_feedback: dict = {}
        self._prev_feedback_step = -1
        self._sham_perm_id = motion_cfg.get("sham_feedback_permutation")
        self._sham_perm = sham.resolve(self._sham_perm_id)


# ---- GPU/verl-boundary stubs: patch the module attrs the trainer calls ----

def _fake_generate(trainer, gen_batch, tag, timing_raw, validate=False):
    gen_batch.meta_info["_tag"] = tag                 # tag it; return unchanged
    # a response_mask of deliberately varied lengths (1..12, one empty row per
    # 16), so response_lengths -> the token-unit advantage modes -> the
    # broadcast see rows of different weight, as they do in a real step
    import torch as _torch
    n = len(gen_batch.non_tensor_batch["raw_prompt"])
    lengths = [(i * 5) % 12 + 1 if i % 16 else 0 for i in range(n)]
    mask = _torch.zeros(n, 12, dtype=_torch.long)
    for i, L in enumerate(lengths):
        mask[i, :L] = 1
    gen_batch.batch["response_mask"] = mask
    return gen_batch


def _fake_decode_responses(trainer, batch):
    tag = batch.meta_info["_tag"]
    if tag == "propose":
        return _canned_proposer(len(batch.non_tensor_batch["raw_prompt"]),
                                getattr(trainer, "_last_target_classes", None) or None)
    return _canned_solver(list(batch.non_tensor_batch["qtype"]))


def _fake_annotate_for_update(trainer, batch, scalars, advantages, tag,
                              metrics, timing_raw):
    # joint-update structure: annotate returns the batch, update_joint
    # (stubbed below) does the single combined optimizer step.
    #
    # zero_proposer_pg 배선 검증: 실제 annotate_for_update가 하는 것과 같은
    # 지점에서 같은 helper를 호출한다 (advantage/mask 텐서를 합성해 붙인 뒤).
    # helper 자체의 정확성은 tests/test_zero_proposer_pg.py가 bit 단위로
    # 증명하고, 여기서는 flag가 motion_cfg에서 propose 서브배치까지
    # 흐르는지를 본다.
    import torch as _torch
    resp_mask = (batch.batch["response_mask"].float()
                 if "response_mask" in batch.batch.keys()
                 else _torch.ones(len(scalars), 4))
    batch.batch["advantages"] = _torch.tensor(
        np.asarray(advantages), dtype=_torch.float32).unsqueeze(-1) * resp_mask
    batch.batch["returns"] = batch.batch["advantages"].clone()
    batch.batch["response_mask"] = resp_mask
    batch = updates.apply_zero_proposer_pg(
        batch, tag, trainer.motion_cfg.get("zero_proposer_pg", False))
    trainer.captured.append({"tag": tag, "n": len(scalars),
                             "scalars": np.asarray(scalars),
                             "adv": np.asarray(advantages),
                             "batch": batch})
    metrics[f"{tag}/reward_mean"] = float(np.mean(scalars))
    metrics[f"{tag}/active_tokens"] = float(
        batch.batch["response_mask"].sum())
    return batch


def _fake_update_joint(trainer, batches, metrics, timing_raw):
    metrics["joint/stub_subbatches"] = float(len(batches))


generation.generate = _fake_generate
generation.decode_responses = _fake_decode_responses
generation.sleep_replicas = lambda trainer: None      # no vLLM in the dry-run
updates.annotate_for_update = _fake_annotate_for_update
updates.update_joint = _fake_update_joint


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(VIDEO_AZR / "data/motionworld/config.json"))
    ap.add_argument("--assets", default=str(VIDEO_AZR / "data/motionworld/assets"))
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--class-conditioned", action="store_true",
                    help="assign the motion class round-robin (motion.class_conditioned)")
    ap.add_argument("--per-class-buffer", action="store_true",
                    help="five class buckets, balanced solve batch (motion.per_class_buffer)")
    ap.add_argument("--prompt-arm", default="original", choices=fb_mod.ARMS,
                    help="ARM2 prompt-comparison arm (motion.prompt_arm)")
    ap.add_argument("--steps", type=int, default=1,
                    help=">=2 exercises the step-t -> step-t+1 feedback flow")
    ap.add_argument("--solver-adv-mode", default=None, choices=SOLVER_ADV_MODES,
                    help="motion.solver_adv_mode (default: yaml default batch_whiten)")
    ap.add_argument("--proposer-adv-mode", default=None, choices=PROPOSER_ADV_MODES,
                    help="motion.proposer_adv_mode (default: yaml default batch)")
    ap.add_argument("--zero-proposer-pg", action="store_true",
                    help="proposer policy-gradient 차단 flag 배선 검증 "
                         "(motion.zero_proposer_pg)")
    ap.add_argument("--direction9", action="store_true",
                    help="Direction9 x Shape9 opt-in (motion.direction_vocab="
                         "direction9, action_vocab=shape9, solver_prompt_format="
                         "direction9_circular, seed foregrounds pinned to the "
                         "frozen mapping). Implies class conditioning + per-class "
                         "buffer; bs is rounded up to a multiple of 9.")
    ap.add_argument("--semantic-buffer", action="store_true",
                    help="the arm2_prompt_semantic_buffer.sh package: strict knob "
                         "schema, semantic_uniform references with no cross-class "
                         "fallback, vocab-aware + semantic diversity metrics, "
                         "10-bin knob entropies. Implies class conditioning + "
                         "per-class buffer.")
    args = ap.parse_args()
    if args.semantic_buffer:
        args.class_conditioned = True
        args.per_class_buffer = True
    if args.direction9:
        # The direction9 runtime is only meaningful class-conditioned (9 target
        # classes, 9 buffer buckets); the smoke config sets both.
        args.class_conditioned = True
        args.per_class_buffer = True
        if args.bs % 9:
            args.bs = -(-args.bs // 9) * 9
            print(f"[dryrun] --direction9: bs rounded up to {args.bs} (multiple of 9)")
    if args.prompt_arm != "original" and not args.class_conditioned:
        # feedback is keyed by the assigned target class; without conditioning
        # there is nothing to key on. The real arms always run conditioned.
        print("[dryrun] --prompt-arm requires class conditioning; enabling "
              "--class-conditioned --per-class-buffer")
        args.class_conditioned = True
        args.per_class_buffer = True
    bs = args.bs
    out_root = VIDEO_AZR / "outputs/debug/dryrun"

    env_kwargs: dict = {}
    if args.direction9:
        # The frozen direction->shape mapping lived in the direction9_shape9 package, which was
        # removed on 2026-12-15 with the rest of the experiments outside the report's scope.
        raise SystemExit("[dryrun] --direction9: the direction9_shape9 package is no longer in this repository")
    env = MotionEnvironment(args.config, asset_root=args.assets or None,
                            out_root=out_root, n_mcq_rollouts=10,
                            write_video=False,
                            strict_knob_schema=args.semantic_buffer, **env_kwargs)
    classes = tuple(env.classes)       # 5 legacy labels, or the 9 of direction9
    # record every proposal without adding debug-only state to the trainer
    captured_props: list = []
    _orig_parse = env.parse_and_validate

    def _recording_parse(*a, **kw):
        p = _orig_parse(*a, **kw)
        captured_props.append(p)
        return p

    env.parse_and_validate = _recording_parse
    # record every proposer prompt, per step, with its target class
    captured_prompts: dict[int, list[tuple[str | None, str]]] = {}
    _orig_pp = env.propose_prompt

    def _recording_pp(*a, **kw):
        text = _orig_pp(*a, **kw)
        tgt = kw.get("target") or {}
        cls = ("does_not_move" if tgt.get("is_static")
               else tgt.get("direction"))
        captured_prompts.setdefault(_step_holder[0], []).append((cls, text))
        return text

    _step_holder = [1]
    env.propose_prompt = _recording_pp
    motion_cfg = OmegaConf.create({
        "config_path": args.config, "asset_root": args.assets,
        "n_refs": 4, "lambda_desc": 1.0, "seed": 0,
        "n_mcq_rollouts": 10, "train_propose": True,
        "input_mode": "frames", "solver_reward": {}, "proposer_penalty": {},
        # the trainer refuses to start without an explicit r_bar-boundary
        # choice; the dry run takes the yaml default (both_penalty)
        "proposer_r_bar_zero_reward": DEFAULT_R_BAR_BOUND_REWARDS[0],
        "proposer_r_bar_one_reward": DEFAULT_R_BAR_BOUND_REWARDS[1],
        "class_conditioned": args.class_conditioned,
        "per_class_buffer": args.per_class_buffer,
        "strict_knob_schema": args.semantic_buffer,
        "reference_sampling": ({"strategy": "semantic_uniform", "aggregate_r_bar": "mean",
                                "sample_without_replacement": True,
                                "cross_class_fallback": False}
                               if args.semantic_buffer else None),
        "diversity_metrics": ({"vocab_aware": True, "semantic_signature": True,
                               "continuous_bins": 10, "log_solver_batch_signatures": True}
                              if args.semantic_buffer else None),
        "prompt_arm": args.prompt_arm,
        "feedback_max": 32, "feedback_sample_k": None,
        "curriculum_log": args.prompt_arm != "original" or args.steps > 1,
        "zero_proposer_pg": args.zero_proposer_pg,
        **({"solver_adv_mode": args.solver_adv_mode} if args.solver_adv_mode else {}),
        **({"proposer_adv_mode": args.proposer_adv_mode} if args.proposer_adv_mode else {}),
        **{k: v for k, v in env_kwargs.items()},
    })
    config = OmegaConf.create({
        "data": {"train_batch_size": bs},
        "trainer": {"default_local_dir": str(out_root / "ckpt")},
    })

    ray.init(include_dashboard=False, ignore_reinit_error=True, log_to_driver=False)
    ok = True
    try:
        buf = MotionBufferActor.remote(
            args.config, max_size=2048, per_class=args.per_class_buffer,
            classes=classes, direction_vocab=env.direction_vocab,
            foregrounds=tuple(env.foregrounds) if args.semantic_buffer else None,
            ref_strategy="semantic_uniform" if args.semantic_buffer else "record_uniform",
            cross_class_fallback=not args.semantic_buffer)
        seed_specs = (env.seed_specs(4 * bs, seed=0) if args.per_class_buffer
                      else env.load_eval_specs(                          # fixed solve pool
                          Path(args.config).parent / "eval_specs.json")[:4 * bs])
        ray.get(buf.seed.remote([s.to_dict() for s in seed_specs]))
        buf_before = ray.get(buf.size.remote())
        state_before = ray.get(buf.state_dict.remote())
        steps_before = {r["spec_sha"]: r["step"] for r in state_before["records"]}

        tr = DryRunTrainer(env, buf, motion_cfg, config)
        metrics: dict = {}
        tr._motion_step(metrics, {})                                   # <-- REAL step body
        buf_after = ray.get(buf.size.remote())
        state_after = ray.get(buf.state_dict.remote())
        recs_after = state_after["records"]

        cap = {c["tag"]: c for c in tr.captured}
        n_inst = cap["solve"]["n"] // 10
        print(f"\n{'='*60}\nWIRING CHECKS (bs={bs})\n{'='*60}")

        def chk(name, cond):
            nonlocal ok
            ok &= bool(cond)
            print(f"  [{'OK' if cond else 'XX'}] {name}")

        chk("update sub-batches are exactly {propose, solve} (score discarded)",
            set(cap) == {"propose", "solve"})
        if args.zero_proposer_pg:
            pb = cap["propose"]["batch"].batch
            sb = cap["solve"]["batch"].batch
            chk("zero_proposer_pg: propose 서브배치 advantage 전부 0",
                float(pb["advantages"].abs().max()) == 0.0
                and float(pb["returns"].abs().max()) == 0.0)
            chk("zero_proposer_pg: propose response_mask(분모)는 불변(>0)",
                float(pb["response_mask"].sum()) > 0)
            chk("zero_proposer_pg: solve advantage는 그대로(0 아님)",
                float(sb["advantages"].abs().max()) > 0.0)
            chk("active_tokens 로그 존재",
                "propose/active_tokens" in metrics
                and "solve/active_tokens" in metrics)
        chk("proposer sub-batch n == bs", cap["propose"]["n"] == bs)
        chk("solver rows == bs x 10 (MCQ-only), all from the buffer solve batch",
            cap["solve"]["n"] == bs * 10 and n_inst == bs)
        solve_uids = set(cap["solve"]["batch"].non_tensor_batch["instance_uid"])
        chk("every solve row carries a buffer-batch uid (solve-*)",
            all(u.startswith("solve-") for u in solve_uids))
        # the advantage rule actually configured, checked on the sub-batch the
        # update saw. Response-unit: plain mean/std; token-unit: weighted by the
        # row's valid tokens (response_mask sum); class modes: per class. std~1
        # is only asked for where the group has variance (the rule is
        # (r-mu)/(std+eps), all-equal groups are exactly 0).
        def _whitened(a, w, tag):
            if a.size == 0 or w.sum() == 0:
                return True
            mu = np.average(a, weights=w)
            var = np.average((a - mu) ** 2, weights=w)
            ok_ = abs(mu) < 1e-6 and (var < 1e-12 or abs(np.sqrt(var) - 1.0) < 1e-3)
            if not ok_:
                print(f"      {tag}: weighted mean={mu:.3e} std={np.sqrt(var):.4f}")
            return ok_
        for role, cfg_key, default in (("solve", "solver_adv_mode", "batch_whiten"),
                                       ("propose", "proposer_adv_mode", "batch")):
            mode = motion_cfg.get(cfg_key, default)
            c = cap[role]
            adv = np.asarray(c["adv"], dtype=float)
            m = c["batch"].batch["response_mask"]
            lengths = np.asarray(m.sum(-1).tolist(), dtype=float)
            w = lengths if "token" in mode else np.ones_like(adv)
            if mode == "batch":
                # scored rows only are normalised; penalties keep their raw value
                continue
            if mode.startswith("class"):
                cls = list(c["batch"].non_tensor_batch["target_class"]) \
                    if "target_class" in c["batch"].non_tensor_batch else None
                if cls is None:
                    cls = [p.target_class for p in captured_props[-len(adv):]]
                res = all(_whitened(adv[np.array([x == k for x in cls])],
                                    w[np.array([x == k for x in cls])], f"{role}/{k}")
                          for k in set(cls))
            elif mode in ("group_mean", "group_whiten", "class_mean", "class_center"):
                res = np.isfinite(adv).all()      # not a whitening rule
            else:
                res = _whitened(adv, w, role)
            chk(f"{role} advantages follow {mode} on the captured sub-batch", res)
            if "token" in mode:
                tok = c["batch"].batch["advantages"]
                chk(f"{role}: token advantage grid = scalar x response_mask",
                    bool(np.allclose(tok.numpy(),
                                     adv[:, None] * m.float().numpy(), atol=1e-6)))
                chk(f"{role}: rows with 0 valid tokens have advantage 0",
                    bool(np.all(adv[lengths == 0] == 0.0)))
            for key in (f"motion/adv_n/{role}", f"motion/adv_n_tok/{role}"):
                chk(f"metric present: {key}/*",
                    any(k.startswith(key + "/") for k in metrics))
        chk("no NaN in any scalars/advantages",
            all(np.isfinite(c["scalars"]).all() and np.isfinite(c["adv"]).all()
                for c in tr.captured))
        chk("buffer grew by scored count (<= bs new)",
            buf_before < buf_after <= buf_before + bs)
        new_shas = {r["spec_sha"] for r in recs_after} - set(steps_before)
        # solve batch was sampled before this step's proposals were added
        solved_shas = {r["spec_sha"] for r in recs_after
                       if r["spec_sha"] in steps_before and r["r_bar"] is not None}
        chk("this step's proposals were not solved (t+1 rule)",
            not (new_shas & solved_shas) and len(solved_shas) > 0)
        chk("r_bar refresh preserved pre-existing step tags",
            all(r["step"] == steps_before[r["spec_sha"]]
                for r in recs_after if r["spec_sha"] in steps_before))
        for key in ("motion/gate_a_rate", "motion/gate_b_rate", "motion/valid_rate",
                    "motion/solve_recent_fraction", "motion/solve_mcq_acc",
                    "motion/prop_class/right", "motion/prop_reward_mean",
                    "motion/sol_adv_std", "motion/sol_reward_p50"):
            chk(f"metric present: {key}", key in metrics)
        cls_keys = [k for k in metrics if k.startswith("motion/solve_acc/")]
        chk("per-class solve accuracy logged", len(cls_keys) >= 1)

        if args.class_conditioned:
            from collections import Counter
            ALL_CLASSES = classes
            tgts = tr._last_target_classes
            chk(f"exactly bs/{len(classes)} targets per class",
                Counter(tgts) == {c: bs // len(classes) for c in ALL_CLASSES})
            mismatched = [p for p in captured_props
                          if any(r.startswith("class_mismatch") for r in p.reasons)]
            chk("the disobedient canned proposals were rejected by the class gate",
                len(mismatched) > 0
                and all(p.outcome == "rejected" for p in mismatched))
            chk("mismatched proposals never entered the buffer",
                not ({spec_sha256(p.spec) for p in mismatched} & new_shas))
            chk("every scored proposal built the class it was told to",
                all(p.realized_class == p.target_class
                    for p in captured_props if p.outcome == "scored"))
            for key in ("motion/class_mismatch_rate", "motion/gate_b_validator_rate",
                        "motion/reject/class_mismatch"):
                chk(f"metric present: {key}", key in metrics)
            chk(f"all {len(classes)} classes appear in target_class/*",
                all(f"motion/target_class/{c}" in metrics for c in ALL_CLASSES))
            print(f"        mismatch={metrics.get('motion/class_mismatch_rate', 0):.2f} "
                  f"validator_only={metrics.get('motion/gate_b_validator_rate', 0):.2f}")

        if args.per_class_buffer:
            from collections import Counter
            ALL_CLASSES = classes
            sol_cls = list(cap["solve"]["batch"].non_tensor_batch["target_class"])
            per_inst = Counter(sol_cls)          # 10 rows per clip
            chk(f"solve batch is balanced across the {len(classes)} classes",
                {c: n // 10 for c, n in per_inst.items()}
                == {c: bs // len(classes) for c in ALL_CLASSES})
            chk("buffer size logged per class",
                all(f"motion/buffer_size/{c}" in metrics for c in ALL_CLASSES))
            chk("starving-class fallbacks logged",
                all(f"motion/buffer_fallback/solve/{c}" in metrics for c in ALL_CLASSES))
            print("        buckets " + " ".join(
                f"{c[:4]}={int(metrics.get(f'motion/buffer_size/{c}', 0))}"
                for c in ALL_CLASSES))

        if args.semantic_buffer:
            import re as _re
            for key in ("motion/semantic_unique_count", "motion/semantic_unique_ratio",
                        "motion/semantic_repeat_ratio", "motion/semantic_seen_before_ratio",
                        "motion/ref_unique_count",
                        "motion/ref_shortfall", "motion/ref_variant_count_mean",
                        "motion/ref_variant_count_max", "motion/solve_semantic_unique_count",
                        "motion/solve_semantic_unique_ratio",
                        "motion/solve_semantic_max_multiplicity",
                        "motion/knob_entropy_is_static", "motion/knob_entropy_speed_bin",
                        "motion/knob_entropy_size_bin", "motion/knob_entropy_start_along_bin",
                        "motion/knob_entropy_start_across_bin"):
                chk(f"semantic: metric present: {key}", key in metrics)
            # every reference shown in a prompt is of the prompt's own class,
            # and the metric-only fields never reach the prompt text
            cross, exposed, n_ref_lines = 0, 0, 0
            for cls, text in captured_prompts.get(1, []):
                exposed += ("variant" in text) + ("signature" in text)
                for m_ in _re.finditer(r"^\d+\. (\{.*\})$", text, flags=_re.M):
                    k = json.loads(m_.group(1))
                    n_ref_lines += 1
                    ref_cls = "does_not_move" if k.get("is_static") else k.get("direction")
                    cross += ref_cls != cls
            chk(f"semantic: {n_ref_lines} shown references, all of the prompt's class",
                n_ref_lines > 0 and cross == 0)
            chk("semantic: variant_count/signature never appear in prompt text", exposed == 0)
            chk("semantic: strict schema left the canned (8-key) proposals scored",
                sum(p.outcome == "scored" for p in captured_props) > 0
                and not any(r.startswith("schema:") for p in captured_props for r in p.reasons))
            chk("semantic: no cross-class reference fallback was counted",
                all(metrics.get(f"motion/buffer_fallback/refs/{c}", 0) == 0 for c in classes))

        if args.direction9:
            from collections import Counter
            ntb = cap["solve"]["batch"].non_tensor_batch
            chk("direction9: nine target classes exist and diagonals were targeted",
                len(classes) == 9 and {"up_right", "down_left"} <= set(tgts))
            chk("direction9: environment runs the circular 5-option solver format",
                env.solver_prompt_format == "direction9_circular"
                and tr.motion_cfg.get("solver_prompt_format") == "direction9_circular")
            # Only a few row fields survive into the verl batch; the letter
            # balance is read from whichever of them carries it.
            letter_key = next((k for k in ("answer_letter", "rotation")
                               if k in ntb), None)
            if letter_key is not None:
                per_clip = Counter()
                for uid, v in zip(ntb["instance_uid"], ntb[letter_key]):
                    per_clip[(uid, str(v))] += 1
                chk(f"direction9: 10 rollouts/clip = each {letter_key} exactly twice",
                    all(n == 2 for n in per_clip.values())
                    and len(per_clip) == n_inst * 5)
            else:
                print(f"        (no letter/rotation field in the batch: "
                      f"{sorted(ntb.keys())})")
            diag_scored = [p for p in captured_props if p.outcome == "scored"
                           and p.realized_class in ("up_right", "up_left",
                                                    "down_left", "down_right")]
            chk("direction9: diagonal proposals survive the gate as their own class",
                len(diag_scored) > 0)

        # ---- ARM2 prompt-comparison flow (t -> t+1 feedback) -------------
        arm = args.prompt_arm
        if arm != "original" or args.steps > 1:
            p1 = captured_prompts.get(1, [])
            chk("step-1 prompts carry no feedback heading",
                p1 and all(P._FEEDBACK_HEADING not in t for _, t in p1))
            if arm in ("bias_given", "find_bias"):
                want = fb_mod.note_for(arm, False)
                chk("step-1 prompts carry the no-feedback treatment note",
                    all(want in t for _, t in p1))
            elif arm == "feedback":
                chk("step-1 feedback-arm prompts carry no note",
                    all(fb_mod.note_for("bias_given", False) not in t
                        and fb_mod.note_for("find_bias", False) not in t
                        for _, t in p1))
            fb_step1 = {c: list(v) for c, v in tr._prev_feedback.items()}
            if arm != "original":
                chk("step-1 capture holds only step-1 records, <=32/class",
                    tr._prev_feedback_step == 1
                    and all(r["step"] == 1 for v in fb_step1.values() for r in v)
                    and all(len(v) <= 32 for v in fb_step1.values()))
                # crash-resume: the persisted state restores exactly
                tr._save_feedback_state()
                state = json.loads(tr._feedback_path().read_text())
                chk("feedback state round-trips through motion_feedback.json",
                    fb_mod.load_state(state, expected_step=1) == fb_step1
                    and fb_mod.load_state(state, expected_step=2) is None)

            for s in range(2, args.steps + 1):
                _step_holder[0] = s
                tr.global_steps = s
                m_s: dict = {}
                tr._motion_step(m_s, {})

            if args.steps >= 2 and arm != "original":
                p2 = captured_prompts.get(2, [])
                with_fb = [(c, t) for c, t in p2 if c in fb_step1 and fb_step1[c]]
                without_fb = [(c, t) for c, t in p2
                              if c not in fb_step1 or not fb_step1[c]]
                chk("step-2 prompts of classes with step-1 results show feedback",
                    with_fb and all(P._FEEDBACK_HEADING in t
                                    and "solver success rate:" in t
                                    for _, t in with_fb))
                if arm in ("bias_given", "find_bias"):
                    chk("...with the feedback-variant treatment note",
                        all(fb_mod.note_for(arm, True) in t for _, t in with_fb))
                    chk("classes without step-1 results keep the no-feedback note",
                        all(fb_mod.note_for(arm, False) in t
                            for _, t in without_fb) if without_fb else True)
                chk("classes without step-1 results fall back to buffer refs",
                    all(P._FEEDBACK_HEADING not in t for _, t in without_fb))
                shown = getattr(tr, "_last_fb_by_class", {})
                chk("step-2 prompts consumed step-1 records only",
                    all(r["step"] == 1 for v in shown.values() for r in v))
            if motion_cfg.get("curriculum_log"):
                cdir = Path(config.trainer.default_local_dir) / "curriculum"
                want_rows = bs + bs * 10           # propose + solve x n_mcq
                files_ok = all(
                    (cdir / f"step_{s:05d}.jsonl").exists()
                    and len((cdir / f"step_{s:05d}.jsonl")
                            .read_text().splitlines()) == want_rows
                    for s in range(1, args.steps + 1))
                chk(f"curriculum files exist with {want_rows} rows/step",
                    files_ok)

        print(f"\n  flow: bs={bs} -> solve instances={n_inst} "
              f"-> solver_rows={cap['solve']['n']}")
        print(f"        gate_a={metrics.get('motion/gate_a_rate'):.2f} "
              f"gate_b={metrics.get('motion/gate_b_rate'):.2f} "
              f"valid={metrics.get('motion/valid_rate'):.2f}")
        print(f"        buffer {buf_before} -> {buf_after} "
              f"(+{buf_after - buf_before} scored), "
              f"recent_frac={metrics.get('motion/solve_recent_fraction'):.2f}")
        print(f"        propose reward_mean={metrics.get('propose/reward_mean'):.3f} "
              f"solve reward_mean={metrics.get('solve/reward_mean'):.3f}")
    finally:
        ray.shutdown()

    print(f"\n{'ALL WIRING OK' if ok else 'WIRING FAILURE'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
