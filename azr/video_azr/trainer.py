"""MotionRayPPOTrainer: Video-AZR self-play trainer on verl main.

Subclasses verl's RayPPOTrainer (AgentLoop rollout era). AZR's
CodeIORayPPOTrainer (absolute_zero_reasoner/trainer/ppo/azr_ray_trainer.py,
verl 0.4.1 SPMD era) is the *design reference* for the propose/solve step
structure, buffer flow, and penalty conventions, but is NOT imported: the vLLM
SPMD sync rollout it builds on was retired in verl (PR #4411), and every
qwen3_5-capable verl only offers the AgentLoop async-server rollout.

File map -- this module keeps the narrative (fit + _motion_step); plumbing
lives in sibling modules as free functions taking the trainer explicitly:
    generation.py   prompt assembly, DataProto packing, generate, decode
    updates.py      log-prob annotation, sparse rewards, joint update_actor
    seeding.py      buffer bootstrap before step 1
    validation.py   held-out eval pass

One training step (AZR data flow, azr_ray_trainer.py:1622-1749):
    1. sample the solve batch from the buffer SNAPSHOT (steps <= t-1 + seed;
       max_new strategy) -- this step's proposals cannot appear in it
    2. proposer generation (buffer refs in-context, free class choice like
       AZR: no assigned targets) -> gate A/B
    3. scoring rollouts on this step's valid proposals ONLY to estimate r_bar
       (AZR's n_samples estimation rollouts, reward_managers.py:645/680):
       graded, then DISCARDED -- no gradient
    4. proposer reward from r_bar; valid proposals enter the buffer (step t,
       first solvable at t+1)
    5. render + solve the buffer batch: per instance 10 circular-MCQ rows
       (open-ended parked at n_open_rollouts=0); grade -> solver reward
    6. solver advantage = batch whitening (AZR reinforce++ parity; modes in
       advantage.py) -> concatenate proposer/solver -> one update_actor call
    7. solve-phase r_bar refreshes the solved records (step tags preserved),
       metrics, render cleanup, checkpoint
"""

from __future__ import annotations

import faulthandler
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import ray
from omegaconf import OmegaConf

from motionworld import qa
from motionworld.spec import spec_sha256

from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.profiler import marked_timer

from video_azr import generation, samples, seeding, updates, validation
from video_azr.experiments import feedback, sham
from video_azr.verl_patches import install_uniform_batch_workaround
from video_azr.advantage import proposer_scalar_advantage, solver_scalar_advantage
from video_azr.buffer import (
    MotionBufferActor,
    check_buffer_capacity,
    resolve_reference_sampling,
    semantic_batch_metrics,
)
from video_azr.environment import (
    ALL_CLASSES,
    LENGTH_EXCEEDED,
    MotionEnvironment,
    assign_target_classes,
    diversity_note_for,
    grade_with_cap,
    solver_system_prompt_for,
    spec_from_transportable,
    target_dict_for_class,
)
from video_azr.shortcut import ShortcutMonitor
from video_azr.rewards import (
    compute_r_bar,
    motion_metrics,
    per_class_metrics,
    per_class_proposal_metrics,
    r_bar_histogram,
    solve_pool_metrics,
    per_qtype_metrics,
    proposer_scalar_rewards,
    resolve_r_bar_bound_rewards,
    scalar_stats,
    solver_scalar_rewards,
)


def should_save_checkpoint(step: int, save_steps, save_freq: int) -> bool:
    """체크포인트 트리거. `motion.save_steps` 리스트가 있으면 그것이 스케줄 전부(save_freq 무시), null 이면
    save_freq 주기. 2026-09-20 에 experiments/feedback.py 에서 코어로 옮겼다 -- 기본 경로가 매 스텝 부른다."""
    if save_steps is not None:
        return step in set(int(s) for s in save_steps)
    return save_freq > 0 and step % save_freq == 0


def check_batch_geometry(config, n_classes: int = 5) -> dict:
    """Reproduce verl's divisibility asserts on the CPU, before any GPU exists.

    verl checks these in ``validate_config``, which Video-AZR never reaches:
    MotionTaskRunner.run overrides BaseTaskRunner.run and does not call it. So a
    bad geometry surfaces hours later as a bare AssertionError inside a worker --
    job 181806 died that way, on the propose sub-batch (16 rows over 8 GPUs = 2
    per rank) not being divisible by a log-prob micro-batch of 4.

    The propose sub-batch is the smallest batch in the step and is therefore the
    binding constraint. Returns the geometry it validated so callers can log it.
    """
    n_gpus = int(config.trainer.n_gpus_per_node) * int(config.trainer.get("nnodes", 1))
    bs = int(config.data.train_batch_size)
    mc = config.motion
    arr = config.actor_rollout_ref
    mini = int(arr.actor.ppo_mini_batch_size)
    ppo_micro = int(arr.actor.ppo_micro_batch_size_per_gpu)
    lp_micro = int(arr.rollout.log_prob_micro_batch_size_per_gpu)
    n_rollouts = int(mc.get("n_mcq_rollouts", 10)) + int(mc.get("n_open_rollouts", 0))
    class_conditioned = bool(mc.get("class_conditioned", False))

    solve_rows = bs * n_rollouts
    joint_rows = bs + solve_rows if mc.get("train_propose", True) else solve_rows
    problems: list[str] = []

    def need(ok: bool, msg: str):
        if not ok:
            problems.append(msg)

    need(bs % n_gpus == 0,
         f"propose sub-batch {bs} rows is not divisible by n_gpus {n_gpus}")
    need(solve_rows % n_gpus == 0,
         f"solve sub-batch {solve_rows} rows is not divisible by n_gpus {n_gpus}")
    need(joint_rows % n_gpus == 0,
         f"joint update batch {joint_rows} rows is not divisible by n_gpus {n_gpus}")
    need(mini % n_gpus == 0,
         f"ppo_mini_batch_size {mini} is not divisible by n_gpus {n_gpus}")
    need(mini == 0 or joint_rows % mini == 0,
         f"joint update batch {joint_rows} is not divisible by ppo_mini_batch_size {mini}")
    if bs % n_gpus == 0:
        need((bs // n_gpus) % lp_micro == 0,
             f"log_prob_micro_batch_size_per_gpu {lp_micro} does not divide the "
             f"propose sub-batch's per-rank slice {bs // n_gpus} "
             f"(= train_batch_size {bs} / n_gpus {n_gpus})")
    if solve_rows % n_gpus == 0:
        need((solve_rows // n_gpus) % lp_micro == 0,
             f"log_prob_micro_batch_size_per_gpu {lp_micro} does not divide the "
             f"solve sub-batch's per-rank slice {solve_rows // n_gpus}")
    if mini % n_gpus == 0:
        need((mini // n_gpus) % ppo_micro == 0,
             f"ppo_micro_batch_size_per_gpu {ppo_micro} does not divide the "
             f"per-rank mini-batch {mini // n_gpus}")

    geom = {"n_gpus": n_gpus, "train_batch_size": bs, "propose_rows": bs,
            "solve_rows": solve_rows, "joint_rows": joint_rows,
            "ppo_mini_batch_size": mini, "ppo_micro": ppo_micro,
            "lp_micro": lp_micro, "n_rollouts": n_rollouts,
            "class_conditioned": class_conditioned, "per_class_B": None}

    if class_conditioned:
        need(bs % n_classes == 0,
             f"class_conditioned needs train_batch_size ({bs}) divisible by "
             f"{n_classes} classes; it is the total clip count, not the per-class one")
        if bs % n_classes == 0:
            geom["per_class_B"] = bs // n_classes

    if problems:
        raise ValueError(
            "motion batch geometry is illegal; verl would fail hours into the run:\n  - "
            + "\n  - ".join(problems)
            + f"\n  geometry: {geom}")

    B = geom["per_class_B"]
    if B is not None and B < 16:
        print(f"[motion] WARNING: per-class B={B} (<16). A timing sweep cannot tell "
              f"you about statistics quality; per-(class x role) advantage groups "
              f"this small give a noisy baseline. Prefer B>=16.")
    return geom


class MotionRayPPOTrainer(RayPPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mc = self.config.motion
        check_batch_geometry(self.config, n_classes=(9 if mc.get("direction_vocab", "legacy") == "direction9" else 5))
        # Resolved again at the call site each step (pure, cheap); doing it here
        # too makes a missing/malformed boundary reward die at startup instead
        # of at the first proposer reward, hours in. The print is what tells a
        # log which r_bar-boundary experiment this folder is running.
        rb_zero, rb_one = resolve_r_bar_bound_rewards(mc)
        print(f"[motion] proposer reward at r_bar==0: {rb_zero}, at r_bar==1: "
              f"{rb_one} (1 - r_bar in between)")
        render_root = mc.get("render_out_root") or str(
            Path(self.config.trainer.default_local_dir) / "motion_render")
        self.motion_cfg = mc
        seed_fg = mc.get("seed_foreground_by_class")
        self.env = MotionEnvironment(
            mc.config_path,
            asset_root=mc.get("asset_root"),
            out_root=render_root,
            n_mcq_rollouts=mc.get("n_mcq_rollouts", 10),
            # open-ended is parked until MCQ-only training is proven; the
            # machinery stays and reactivates by raising this above 0
            n_open_rollouts=mc.get("n_open_rollouts", 0),
            write_video=mc.get("write_video", False),
            action_vocab=mc.get("action_vocab", "legacy"),
            solver_prompt_format=mc.get("solver_prompt_format", "legacy"),
            direction_vocab=mc.get("direction_vocab", "legacy"),
            seed_foreground_by_class=(
                dict(seed_fg) if seed_fg is not None else None),
            strict_knob_schema=bool(mc.get("strict_knob_schema", False)),
            solver_cot=mc.get("solver_cot", False),
        )
        # ---- semantic buffer / diversity metrics (2026-09-15, all default off) --
        # Resolved once here so a misspelt key or an unimplemented aggregation
        # dies before Ray comes up. motion.diversity_metrics only adds metrics;
        # motion.reference_sampling changes how proposer references are drawn.
        self._ref_sampling = resolve_reference_sampling(mc)
        dm = mc.get("diversity_metrics")
        self._diversity = dict(dm) if dm is not None else {}
        unknown = sorted(set(self._diversity) - {
            "vocab_aware", "semantic_signature", "continuous_bins",
            "log_solver_batch_signatures"})
        if unknown:
            raise ValueError(f"motion.diversity_metrics: unknown keys {unknown}")
        bins = self._diversity.get("continuous_bins")
        if bins is not None and (isinstance(bins, bool) or int(bins) < 2):
            raise ValueError(
                f"motion.diversity_metrics.continuous_bins must be null or an int >= 2, got {bins!r}")
        print(f"[motion] reference_sampling={self._ref_sampling} "
              f"diversity_metrics={self._diversity}")
        # Will the per-class quota hold the whole run? Seeds are inserted first
        # and eviction is FIFO, so an undersized buffer silently drops the seeds
        # the class-balanced solve batch relies on. Warn, do not stop: a short
        # smoke run over-fills nothing and a long one may accept the trade.
        bs = int(self.config.data.train_batch_size)
        n_buckets = len(self.env.classes) if mc.get("per_class_buffer", False) else 1
        cap = check_buffer_capacity(
            int(mc.get("buffer_max_size", 2048)), n_buckets,
            bs * int(mc.get("seed_buffer_factor", 4)), bs,
            int(self.config.trainer.total_training_steps))
        if cap["ok"]:
            print(f"[motion] buffer quota per bucket {cap['quota_per_bucket']} >= "
                  f"expected {cap['expected_per_bucket']} records: no eviction expected")
        else:
            print(f"[motion] WARNING: buffer quota per bucket {cap['quota_per_bucket']} "
                  f"< expected {cap['expected_per_bucket']} records over "
                  f"{self.config.trainer.total_training_steps} steps -- FIFO eviction "
                  f"will drop the seeds first. Raise motion.buffer_max_size "
                  f"(>= {cap['expected_per_bucket'] * n_buckets} total) to keep the "
                  f"whole history.")
        # ---- ARM2 prompt-comparison plumbing --------------------------------
        arm = mc.get("prompt_arm", "original")
        if arm not in feedback.ARMS:
            raise ValueError(
                f"motion.prompt_arm must be one of {feedback.ARMS}, got {arm!r}")
        self.prompt_arm = arm
        # previous step's scored proposals (class -> records); replaced whole
        # each step, so a gap can never backfill from older steps
        self._prev_feedback: dict[str, list[dict]] = {}
        self._prev_feedback_step: int = -1
        # Coherent-sham feedback (bias-compass 실험, 기본 off): 렌더 직전
        # 복사본의 foreground만 치환한다. 원본 _prev_feedback/저장 상태가
        # 그대로라 resume 후에도 같은 permutation이 다시 적용된다.
        self._sham_perm_id = mc.get("sham_feedback_permutation")
        self._sham_perm = sham.resolve(self._sham_perm_id)
        if self._sham_perm is not None and arm == "original":
            raise ValueError("motion.sham_feedback_permutation requires a "
                             "feedback arm (prompt_arm != 'original')")
        if self._sham_perm is not None:
            print(f"[motion] SHAM feedback ON: permutation="
                  f"{self._sham_perm_id} {self._sham_perm} — 프롬프트 표시만 "
                  f"치환, 실제 spec/보상/버퍼는 불변")
        if mc.get("assert_kl_off", False):
            # The KL reference under LoRA is the base model with adapters
            # DISABLED -- for a run that starts from the biased adapter that
            # is a data-independent de-biasing force. The experiment requires
            # both KL paths off; refuse to start otherwise.
            kl_loss = bool(self.config.actor_rollout_ref.actor.use_kl_loss)
            kl_rew = bool(self.config.algorithm.use_kl_in_reward)
            if kl_loss or kl_rew:
                raise ValueError(
                    "motion.assert_kl_off=True but resolved config has "
                    f"use_kl_loss={kl_loss}, use_kl_in_reward={kl_rew}; "
                    "both must be false for the ARM2 prompt comparison")
            print(f"[motion] KL off verified (use_kl_loss={kl_loss}, "
                  f"use_kl_in_reward={kl_rew}); prompt_arm={arm}, "
                  f"feedback_max={mc.get('feedback_max', 32)}, "
                  f"feedback_sample_k={mc.get('feedback_sample_k')}")
        if mc.get("class_conditioned", False) and mc.get("diversity_hint", False):
            raise ValueError(
                "motion.class_conditioned and motion.diversity_hint are mutually "
                "exclusive: the nudge names the classes recent history is missing, "
                "which is exactly what assigning the class already guarantees.")
        self._last_target_classes: list = []
        # identity of the seed set this run started from, filled by seeding
        self._seed_set_info: dict = {}
        self._seed_set_sha: str = ""
        self.motion_buffer = None          # ray actor, created in init_workers
        # rolling class history of valid proposals, read by the diversity nudge.
        # Deliberately in-memory only: a resumed run re-fills it within a few
        # steps, and persisting it would make the nudge depend on buffer state
        # that the checkpoint does not otherwise carry.
        self._recent_prop_classes = deque(
            maxlen=mc.get("diversity_window", 50))
        self.shortcut = ShortcutMonitor(
            self.env.cfg,
            window=mc.get("shortcut_window", 200),
            enabled=mc.get("shortcut_weighting", True),
            direction_vocab=self.env.direction_vocab,
            knob_bins=self._diversity.get("continuous_bins"))
        # ---- Chronological Solver-Only PPO Replay (opt-in) ------------------
        # +motion.solver_replay_records 가 있을 때만 활성. hydra struct mode라
        # 새 키는 `+motion.*` override로만 들어오고, 없으면 .get()이 None을
        # 돌려줘 아래 전체가 건너뛰어진다 -- 기본 경로 무변화.
        # ---- Proposer policy-gradient 차단 ablation (opt-in) ----------------
        # +motion.zero_proposer_pg=true 일 때만 활성. propose 서브배치의 token
        # advantage를 0으로 만들어 PPO pg 항 기여를 정확히 0으로 만든다
        # (updates.apply_zero_proposer_pg). solver gradient는 분모 불변으로
        # 기존 joint와 bit 동일. 주의: entropy 항(0.001)은 잔류 — "policy-
        # gradient 차단"이지 "gradient 전체 차단"이 아니다.
        if mc.get("zero_proposer_pg", False):
            if not mc.get("train_propose", True):
                raise ValueError(
                    "motion.zero_proposer_pg는 train_propose=True에서만 "
                    "의미가 있다 (propose 서브배치가 update에 있어야 차단할 "
                    "것이 있음)")
            print("[motion] zero_proposer_pg ON — proposer policy-gradient "
                  "차단 (advantage=0, 분모 불변, entropy 항(0.001) 잔류)",
                  flush=True)
        # ---- 균일 길이 배치 position_ids 워크어라운드 (joint 경로, 기본 ON) ----
        # replay 경로가 쓰던 같은 함수(verl_patches.install_uniform_batch_workaround)
        # 를 joint 경로에도 건다. 균일 길이 solve 서브배치의 old log-prob이 깨져
        # solver policy gradient가 사실상 0이 되는 verl 버그의 대책 — 세 고리
        # 검증(A/B 2스텝: ppo_kl −4.25 ↔ −0.002)으로 확정됐다. 가변 배치에는
        # no-op(재구성 조건 _ragged_idx==1). 근거: doc/verl-uniform-batch-position-ids.md,
        # doc/result_analysis/2026-09-07_uniform_batch_position_ids_ab.md §9.
        # +motion.uniform_batch_workaround=false 는 A/B 대조(ctrl) 전용이다.
        if mc.get("uniform_batch_workaround", True):
            install_uniform_batch_workaround()
        else:
            print("[motion] uniform_batch_workaround OFF — 균일 solve 배치의 "
                  "old log-prob이 깨진 채 돈다 (A/B 대조 전용)", flush=True)
        self._replay_steps = None
        replay_records = mc.get("solver_replay_records")
        if replay_records:
            from video_azr.experiments import solver_replay
            solver_replay.check_replay_config(self)
            install_uniform_batch_workaround()
            self._replay_steps = solver_replay.load_replay_steps(
                str(replay_records), str(mc.get("solver_replay_specs")),
                self.env.cfg, bs=int(self.config.data.train_batch_size),
                total_steps=int(self.config.trainer.total_training_steps))

    # ------------------------------------------------------------- workers

    def init_workers(self):
        super().init_workers()
        # The base class always attaches reward-loop workers to the AgentLoop
        # (enable_agent_reward_loop = not use_rm), which (a) crashes per-sample
        # scoring on rows without a reward_model/ground_truth field and (b)
        # suppresses the input non_tensor passthrough we rely on for metadata.
        # Video-AZR computes all rewards in the trainer, so recreate the manager
        # without reward handles (the original workers idle; cheap CPU actors).
        from verl.experimental.agent_loop import AgentLoopManager

        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            llm_client=self.llm_server_manager.get_client(),
            teacher_client=None,
            reward_loop_worker_handles=None,
        )
        # held-out 스펙의 sha 를 버퍼 입구에서 거부한다(출처: uroboros Buffer.excluded). 제안자가
        # 평가 세트의 클립을 그대로 재발명하면 solver 가 측정 문항으로 학습하게 되므로 파일이 아니라
        # 입구에서 막는다. 거부는 motion/heldout_hits 로 센다 — 자주 걸리면 세트가 학습 분포와 가깝다는 신호.
        excluded = (validation.heldout_shas(self)
                    if self.motion_cfg.get("exclude_heldout_from_buffer", True) else [])
        if excluded:
            print(f"[motion] buffer excludes {len(excluded)} held-out specs")
        self.motion_buffer = MotionBufferActor.remote(
            str(self.motion_cfg.config_path),
            max_size=self.motion_cfg.get("buffer_max_size", 2048),
            per_class=self.motion_cfg.get("per_class_buffer", False),
            excluded_shas=excluded,
            classes=tuple(self.env.classes),
            direction_vocab=self.env.direction_vocab,
            # legacy 4-shape distance vector unless vocab_aware asks for the
            # environment's own foreground vocabulary
            foregrounds=(tuple(self.env.foregrounds)
                         if self._diversity.get("vocab_aware") else None),
            ref_strategy=self._ref_sampling["strategy"],
            cross_class_fallback=self._ref_sampling["cross_class_fallback"])

    # ------------------------------------------------------------- fitting

    def fit(self):
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0
        # load checkpoint and push weights to the rollout replicas before anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)
        self._load_motion_buffer_state()
        self._load_feedback_state()
        if getattr(self, "_replay_steps", None) is None:
            # replay 모드는 buffer를 쓰지 않는다 -- seeding은 버퍼가 모자라면
            # proposer 생성까지 가므로 반드시 건너뛴다 (빈 buffer actor는
            # fit 끝의 buffer_size 지표에서 0으로 무해하게 읽힌다).
            seeding.seed_motion_buffer(self)

        if self.config.trainer.get("val_before_train", False):
            val_metrics = validation.validate_motion(self)
            logger.log(data=val_metrics, step=self.global_steps)

        total_steps = self.total_training_steps
        while self.global_steps < total_steps:
            self.global_steps += 1
            metrics: dict = {}
            timing_raw: dict = {}
            with marked_timer("step", timing_raw):
                self._motion_step(metrics, timing_raw)

                # 어댑터만, 자주 (출처: uroboros 결정 #12). 전체 체크포인트(save_freq)는 resume 용이고
                # 평가는 이 35 MB 만 읽는다 — checkpoints_to_adapters.sh 가 사후에 하던 일을 런 안에서 끝낸다.
                adapter_every = int(self.motion_cfg.get("adapter_every", 0) or 0)
                if adapter_every > 0 and self.global_steps % adapter_every == 0:
                    with marked_timer("export_adapter", timing_raw):
                        self._export_adapter()
                if should_save_checkpoint(self.global_steps,
                                        self.motion_cfg.get("save_steps"),
                                        self.config.trainer.save_freq):
                    with marked_timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()
                        self._save_motion_buffer_state()
                        self._save_feedback_state()
                with marked_timer("update_weights", timing_raw):
                    self.checkpoint_manager.update_weights(self.global_steps)

                if (self.config.trainer.test_freq > 0
                        and self.global_steps % self.config.trainer.test_freq == 0):
                    metrics.update(validation.validate_motion(self))

            metrics.update({f"timing_s/{k}": v for k, v in timing_raw.items()})
            metrics["motion/buffer_size"] = ray.get(self.motion_buffer.size.remote())
            metrics.update(self._seed_set_info)
            logger.log(data=metrics, step=self.global_steps)
            self.env.cleanup_renders(
                self.global_steps, self.motion_cfg.get("keep_render_steps", 4))

        self._save_checkpoint()
        self._save_motion_buffer_state()
        self._save_feedback_state()

    # ------------------------------------------------------------ the step

    def _ph(self, msg: str) -> None:
        """Phase-boundary trace: flushed, timestamped stdout line for the log."""
        print(f"[motion-trace {time.strftime('%H:%M:%S')}] {msg}",
              flush=True, file=sys.stderr)

    def _render_many(self, instances: list[tuple], step: int, *,
                     persistent: bool = False) -> list[list[str]]:
        """Render every instance's clip, in parallel, preserving input order.

        Rendering was the single largest cost in the step and it ran on one core.
        Measured on the class-conditioned config (B=16, job 181920 step 3 on vll6):
        render_score 179.3s + render 8.5s out of a 368.7s step, i.e. 51%, while
        the job held 80 CPUs and the node's load average sat at 4.8.

        Threads are enough -- no process pool. Rendering spends its time in C
        (video encode, image composition), which releases the GIL, so a thread
        pool scales nearly linearly. Measured on 32 clips (vll3, 1 -> 32 threads):
        122.1 / 61.5 / 31.1 / 17.2 / 11.5 / 8.4 s, i.e. 1.0x / 2.0x / 3.9x /
        7.1x / 10.6x / 14.6x. A process pool would have had to ship the rendered
        frames back across a pipe and would have given up much of that.

        Only the render is parallel. Row construction stays in this loop's caller
        because build_solver_rows draws from an RNG and assigns answer letters by
        position, so running it out of order would change the questions a given
        seed produces. env.render is a pure spec -> frame paths mapping, and
        ThreadPoolExecutor.map preserves order, so results are identical to the
        serial version -- pinned by test_render_parallel_matches_serial.

        The frame cache (env._frame_cache, a plain dict) is safe here: within one
        batch the specs are distinct, and a dict set/get is atomic under the GIL.
        A duplicate spec would at worst be rendered twice to the same path.
        """
        n = int(self.motion_cfg.get("render_workers", 16) or 1)
        if n <= 1 or len(instances) <= 1:
            return [self.env.render(spec, step, persistent=persistent)
                    for _, spec, _ in instances]
        with ThreadPoolExecutor(max_workers=min(n, len(instances))) as ex:
            return list(ex.map(
                lambda t: self.env.render(t[1], step, persistent=persistent), instances))

    def _motion_step(self, metrics: dict, timing_raw: dict) -> None:
        # getattr: step_dryrun.DryRunTrainer는 __init__을 건너뛰므로 속성이
        # 없을 수 있다 -- 그 경우도 기존 경로다.
        if getattr(self, "_replay_steps", None) is not None:
            from video_azr.experiments import solver_replay
            return solver_replay.replay_motion_step(self, metrics, timing_raw)
        # DIAG (S3 hang hunt): if a phase blocks this long, dump every thread's
        # Python stack of THIS process to stderr (no ptrace needed, unlike
        # py-spy). repeat=True keeps dumping so we see if it is stuck vs slow.
        #
        # 90s -> 1800s (2026-08-11). 90초는 S3 시절 배치(bs=10)에서 "이건 멈춘
        # 거다"라는 뜻이었는데, arm2 는 bs=160 이라 rollout 한 번이 정상적으로
        # 5분씩 걸린다. 그래서 이 덤프가 10시간 런에서 300번 터져 err 로그
        # 2만 줄을 채웠고, 진단 가치는 0이 됐다 -- 항상 켜져 있는 경보는 경보가
        # 아니다. 게다가 dump_traceback_later 는 GIL 을 잡지 않고 다른 스레드의
        # 프레임을 훑는다. arm2 런이 8~13시간마다 트레이너 actor 만 조용히
        # 죽는데(파이썬 예외도 CUDA OOM 도 커널 OOM 기록도 없음) 마지막 로그가
        # 매번 이 덤프 도중에 잘려 있어서, 원인 후보에서 먼저 지워야 할 대상이다.
        # 1800초면 진짜 멈춤은 여전히 잡고 정상 스텝은 건드리지 않는다.
        faulthandler.dump_traceback_later(1800, repeat=True, file=sys.stderr)
        bs = self.config.data.train_batch_size
        n_refs = self.motion_cfg.get("n_refs", 4)
        lambda_desc = self.motion_cfg.get("lambda_desc", 1.0)
        window = self.motion_cfg.get("past_step_window", 1)
        input_mode = self.motion_cfg.get("input_mode", "frames")
        # 결정 #21(uroboros): 응답 토큰 수가 이 값 이상이면(=상한에 닿아 잘림) 채점 전에
        # length_exceeded(−0.5). 0 이면 끔 — 지금까지의 모든 런이 그랬다.
        solver_cap = int(self.motion_cfg.get("solver_max_answer_tokens", 0) or 0)
        classes = tuple(self.env.classes)
        sys_prompt = solver_system_prompt_for(
            self.motion_cfg.get("solver_prompt_format", "legacy"))
        # metric switches; getattr so the dry-run trainer (own __init__) keeps
        # the legacy metric set
        dm = getattr(self, "_diversity", None) or {}
        step = self.global_steps
        self._ph(f"step {step} begin (bs={bs})")

        # ---- 1. sample the solve batch from the buffer snapshot -----------
        # Taken BEFORE this step's proposals are added, so -- like AZR, which
        # builds the pred dataloader from the pre-step buffer
        # (azr_ray_trainer.py:1633-1672) -- a step-t proposal is first solvable
        # at t+1, and solver training never shares rollouts with proposer
        # scoring.
        self._ph("solve-batch: sampling from buffer")
        strategy = self.motion_cfg.get("pred_data_mix_strategy", "max_new")
        per_class_buffer = self.motion_cfg.get("per_class_buffer", False)
        if per_class_buffer:
            # Equal share per class. Without this the solver's training
            # distribution is just the proposer's output distribution, and a
            # class the proposer stops making vanishes from training even though
            # its bucket still holds seeds.
            solve_dicts = ray.get(self.motion_buffer.sample_solve_balanced.remote(
                bs // len(classes), step, strategy=strategy,
                window=window, seed=step * 7907 + 1, classes=classes))
        else:
            solve_dicts = ray.get(self.motion_buffer.sample_solve.remote(
                bs, step, strategy=strategy,
                window=window, seed=step * 7907 + 1))
        if len(solve_dicts) != bs:
            raise RuntimeError(
                f"motion solve batch returned {len(solve_dicts)}/{bs} specs")
        if dm.get("log_solver_batch_signatures"):
            # describes the drawn batch by design identity; sampling untouched
            sm = ray.get(self.motion_buffer.signature_multiplicities.remote(
                [d["spec"] for d in solve_dicts]))
            metrics["motion/solve_semantic_unique_count"] = float(sm["unique_count"])
            metrics["motion/solve_semantic_unique_ratio"] = sm["unique_count"] / max(sm["n"], 1)
            metrics["motion/solve_semantic_max_multiplicity"] = float(sm["max_multiplicity"])
        solve_instances = [
            (f"solve-{step}-{i}", spec_from_transportable(d["spec"]), True)
            for i, d in enumerate(solve_dicts)]

        # ---- 2. propose
        # motion.class_conditioned on: the environment assigns the motion class
        # round-robin and the proposer designs everything else within it. This is
        # what AZR does -- its proposer is conditioned on the task type and never
        # picks it. Off: free choice, and optionally a diversity NUDGE naming the
        # classes recent history is missing (nothing is rejected for ignoring it).
        # The two are mutually exclusive; __init__ refuses both.
        class_conditioned = self.motion_cfg.get("class_conditioned", False)
        targets: list[str | None] = [None] * bs
        note = None
        if class_conditioned:
            targets = assign_target_classes(bs, offset=step % len(classes), classes=classes)
        elif self.motion_cfg.get("diversity_hint", False):
            note = diversity_note_for(list(self._recent_prop_classes))
            if note is not None:
                metrics["motion/diversity_hint_on"] = 1.0
        self._last_target_classes = targets
        # one round trip for the whole batch: this used to be bs sequential
        # ray.get calls inside the loop, which at bs=80 is 80 per step.
        refs_all = ray.get(self.motion_buffer.sample_refs_batch.remote(
            n_refs, [step * 100003 + i for i in range(bs)], list(targets)))
        if dm.get("semantic_signature"):
            # what the proposer was shown: distinct designs per prompt, how far
            # short of n_refs the bucket fell, and how many clips each shown
            # design stands for (variant_count is a metric, never prompt text)
            uniq = [len({r.get("spec_sha") for r in refs}) for refs in refs_all]
            metrics["motion/ref_unique_count"] = float(np.mean(uniq)) if uniq else 0.0
            metrics["motion/ref_shortfall"] = float(np.mean(
                [n_refs - len(refs) for refs in refs_all])) if refs_all else 0.0
            vc = [r["variant_count"] for refs in refs_all for r in refs
                  if "variant_count" in r]
            if vc:
                metrics["motion/ref_variant_count_mean"] = float(np.mean(vc))
                metrics["motion/ref_variant_count_max"] = float(max(vc))
        show_r_bar = self.motion_cfg.get("ref_show_r_bar", True)
        glossary = self.motion_cfg.get("knob_glossary", False)
        # ARM2 prompt-comparison: replace the buffer refs with the PREVIOUS
        # step's own results of the same class. The step guard is the whole
        # no-backfill rule -- feedback is either exactly one step old or
        # absent. Note that sample_refs_batch above ran unconditionally, so
        # the buffer actor's RNG consumption is byte-identical across arms.
        fb_by_class: dict[str, list[dict]] = {}
        if self.prompt_arm != "original" and self._prev_feedback_step == step - 1:
            fb_by_class = self._prev_feedback
        # Sham: 렌더에 쓸 사본만 치환한다. fb_by_class(원본)는 아래
        # _last_fb_by_class/저장 경로로 그대로 흘러가야 audit이 성립한다.
        fb_render = fb_by_class
        if self._sham_perm is not None:
            fb_render = {}
            audit = []
            for cls, recs in fb_by_class.items():
                shown = sham.apply(recs, self._sham_perm)
                fb_render[cls] = shown
                audit += sham.audit_rows(recs, shown, cls, self._sham_perm_id)
            sham.write_audit(
                Path(self.config.trainer.default_local_dir) / "sham_audit",
                step, audit)
        prompts = []
        for i in range(bs):
            tgt = target_dict_for_class(targets[i], classes=classes) if targets[i] else None
            fb = fb_render.get(targets[i]) or None if targets[i] else None
            fb_note = (feedback.note_for(self.prompt_arm, fb is not None)
                       if self.prompt_arm != "original" else None)
            if self.prompt_arm != "original" and fb is None and targets[i]:
                metrics[f"motion/feedback_fallback/{targets[i]}"] = (
                    metrics.get(f"motion/feedback_fallback/{targets[i]}", 0.0)
                    + 1.0)
            prompts.append([{"role": "user",
                             "content": self.env.propose_prompt(
                                 refs_all[i], note, target=tgt,
                                 show_r_bar=show_r_bar,
                                 knob_glossary=glossary,
                                 feedback=fb, feedback_note=fb_note)}])
        if self.prompt_arm != "original":
            metrics["motion/feedback_active"] = float(bool(fb_by_class))
            for cls in classes:
                metrics[f"motion/feedback_n/{cls}"] = float(
                    len(fb_by_class.get(cls, [])))
        # remembered for the curriculum log rows written at the end of the step
        self._last_fb_by_class = fb_by_class
        if self.motion_cfg.get("curriculum_log", False):
            # one real prompt per class, for debugging what each arm actually
            # saw (rewritten on a resumed step, like the curriculum files)
            sample_of: dict[str, str] = {}
            for i in range(bs):
                cls = targets[i] or "__free__"
                sample_of.setdefault(cls, prompts[i][0]["content"])
            pdir = Path(self.config.trainer.default_local_dir) / "prompt_samples"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / f"step_{step:05d}.txt").write_text(
                "\n\n".join(f"===== arm={self.prompt_arm} class={c} =====\n{t}"
                            for c, t in sample_of.items()),
                encoding="utf-8")
        prop_gen = generation.make_gen_dataproto(prompts, extra={},
                                                 global_steps=step,
                                                 max_tokens=generation.role_cap(self, "propose"))
        self._ph("propose: calling generate")
        prop_batch = generation.generate(self, prop_gen, "propose", timing_raw)
        # 고정 봉투를 이 배치의 실제 길이로 줄인다. 제안은 몇백 토큰, solver 프롬프트는 수천 토큰인데
        # verl 은 둘을 같은 폭으로 패딩한다 (generation.trim 머리말).
        generation.trim_and_report(self, prop_batch, "propose", metrics)
        self._ph("propose: generate returned; decoding")

        responses = generation.decode_responses(self, prop_batch)
        self._ph(f"propose: decoded {len(responses)} responses; parsing/validating")
        # order guaranteed: AgentLoopManager chunks/gathers/concats in order
        def _parse_one(i_raw):
            i, raw = i_raw
            return self.env.parse_and_validate(
                raw,
                seed=abs(hash((self.motion_cfg.get("seed", 0), step, i))) % (2**31),
                target_class=targets[i])
        # motion.parse_workers > 1 spreads gate A+B over a thread pool. The seed
        # is explicit per row and the registry caches are lru_cache (locked), so
        # the outcome/spec of each row does not depend on who parses it when;
        # ex.map preserves order. Serial, this loop was ~8 s of a ~160 s step
        # with the GPUs idle, 97% of it in the validator's contrast check
        # rendering the 1x background (2026-09-26 efficiency audit). Default 0
        # keeps the serial loop.
        n_parse = int(self.motion_cfg.get("parse_workers", 0) or 0)
        if n_parse > 1 and len(responses) > 1:
            with ThreadPoolExecutor(max_workers=min(n_parse, len(responses))) as ex:
                proposals = list(ex.map(_parse_one, enumerate(responses)))
        else:
            proposals = [_parse_one(t) for t in enumerate(responses)]
        scored = [p for p in proposals if p.outcome == "scored"]
        self._ph(f"parsed: {len(scored)}/{len(proposals)} scored")
        # class history for the next step's diversity note: valid proposals
        # only, since a rejected one never reaches the solver either way. The
        # nudge is its only consumer, so skip the bookkeeping when it is off.
        if self.motion_cfg.get("diversity_hint", False):
            self._recent_prop_classes.extend(
                "does_not_move" if p.knobs.get("is_static") else p.knobs.get("direction")
                for p in scored if p.knobs)

        # ---- 3. scoring rollouts on this step's proposals (throwaway) -----
        # AZR's n_samples estimation rollouts (reward_managers.py:645/680):
        # they exist only to estimate r_bar for the proposer reward and are
        # never annotated for the update.
        self.env.clear_question_cache()
        score_instances: list[tuple] = []
        score_rows: list[dict] = []
        score_grades: list[str] = []
        score_responses: list[str] = []
        r_bar: dict[str, float] = {}
        if scored:
            score_instances = [(p.uid, p.spec, False) for p in scored]
            self._ph(f"score: render {len(score_instances)} proposals")
            with marked_timer("render_score", timing_raw):
                frames_of = self._render_many(score_instances, step)
                for (uid, spec, _), frames in zip(score_instances, frames_of):
                    score_rows.extend(self.env.build_solver_rows(
                        spec, frames, uid, replay=False,
                        n_mcq=self.motion_cfg.get("n_score_mcq_rollouts"),
                        n_open=self.motion_cfg.get("n_score_open_rollouts")))
            self._ph(f"score: {len(score_rows)} rows; calling generate")
            score_gen = generation.make_gen_dataproto(
                [generation.messages_for_solver_row(r, input_mode, sys_prompt)
                 for r in score_rows],
                extra={"instance_uid": [r["instance_uid"] for r in score_rows],
                       "qtype": [r["qtype"] for r in score_rows]},
                global_steps=step, max_tokens=generation.role_cap(self, "score"))
            score_batch = generation.generate(self, score_gen, "score", timing_raw)
            score_responses = generation.decode_responses(self, score_batch)
            score_grades = grade_with_cap(
                self.env, score_rows, score_responses,
                generation.response_lengths(score_batch), solver_cap)
            samples.dump(self, "score", step, score_rows, score_responses, score_grades)
            r_bar = compute_r_bar(score_rows, score_grades, lambda_desc)
            del score_batch                    # discarded: no gradient
            self._ph(f"score: graded; r_bar for {len(r_bar)} instances")

        # ---- 4. proposer reward + buffer add (solvable from t+1) ----------
        r_bar_misses: list = []
        rb_zero, rb_one = resolve_r_bar_bound_rewards(self.motion_cfg, warn=False)
        prop_scalars = proposer_scalar_rewards(
            [p.outcome for p in proposals],
            [p.uid if p.outcome == "scored" else None for p in proposals],
            r_bar, dict(self.motion_cfg.get("proposer_penalty", {})) or None,
            r_bar_zero_reward=rb_zero, r_bar_one_reward=rb_one,
            miss_counter=r_bar_misses)
        metrics["motion/r_bar_lookup_miss"] = float(len(r_bar_misses))
        prop_adv_stats: dict = {}
        # same response_mask annotate_for_update broadcasts over (post-trim),
        # so the token-unit modes weight exactly the tokens that get the gradient
        prop_lengths = generation.response_lengths(prop_batch)
        prop_adv = proposer_scalar_advantage(
            prop_scalars, [p.outcome for p in proposals],
            classes=[p.target_class for p in proposals] if class_conditioned else None,
            mode=self.motion_cfg.get("proposer_adv_mode", "batch"),
            stats=prop_adv_stats, lengths=prop_lengths)
        entries = [(p.spec.to_dict(), float(r_bar.get(p.uid, 0.0)), step)
                   for p in scored]
        if dm.get("semantic_signature"):
            # BEFORE add_batch, so seen_before means "this design was already in
            # the bucket" rather than "it is in there now". Over SCORED
            # proposals only (entries). repeat_ratio is within-batch repetition
            # (1 - unique_ratio); seen_before_ratio is re-proposal from the past.
            ss = ray.get(self.motion_buffer.semantic_batch_stats.remote(
                [e[0] for e in entries]))
            metrics.update(semantic_batch_metrics(ss))
        if entries:
            ray.get(self.motion_buffer.add_batch.remote(entries))
        # feedback for the NEXT step's prompts (ARM2 prompt-comparison):
        # replaced whole, so only step t's results ever reach step t+1
        if self.prompt_arm != "original":
            fb_miss: list = []
            self._prev_feedback = feedback.capture(
                scored, r_bar, step,
                feedback_max=int(self.motion_cfg.get("feedback_max", 32)),
                sample_k=self.motion_cfg.get("feedback_sample_k"),
                seed=int(self.motion_cfg.get("seed", 0)),
                miss_counter=fb_miss)
            self._prev_feedback_step = step
            metrics["motion/feedback_missing_r_bar"] = float(len(fb_miss))

        # ---- 5. render + solve the buffer batch ---------------------------
        # With one rollout per clip there is no within-clip rotation cycle left,
        # so the answer letter is balanced ACROSS clips instead: round-robin
        # within each class. B rarely divides 5 (32 -> 6,6,6,7,7), and if the
        # remainder always landed on the same letters, 100 steps would build a
        # letter bias while we are busy removing a position one. Starting the
        # cycle at a step-dependent offset spreads the remainder over steps.
        # the shapebias_sft format has no rotation to steer -- the letter is a
        # pure function of the label and class round-robin balances it already
        balance_letters = (self.env.n_mcq_rollouts == 1
                           and self.env.solver_prompt_format in
                           ("legacy", "direction9_circular"))
        n_letters = 5
        letter_of: dict[str, int] = {}
        if balance_letters:
            per_class_seen: dict[str, int] = {}
            for uid, spec, _ in solve_instances:
                cls = qa.answer_label(spec, self.env.cfg,
                                       direction_vocab=self.env.direction_vocab)
                j = per_class_seen.get(cls, 0)
                per_class_seen[cls] = j + 1
                letter_of[uid] = (j + step) % n_letters
        sol_rows: list[dict] = []
        self._ph(f"render: {len(solve_instances)} solve instances")
        with marked_timer("render", timing_raw):
            # frame-cache hit for anything scored this step, so this is usually cheap
            frames_of = self._render_many(solve_instances, step)
            for (uid, spec, _), frames in zip(solve_instances, frames_of):
                sol_rows.extend(self.env.build_solver_rows(
                    spec, frames, uid, replay=True,
                    answer_letter=letter_of.get(uid)))
        self._ph(f"render: all done; {len(sol_rows)} solver rows")

        self._ph("solve: calling generate")
        sol_gen = generation.make_gen_dataproto(
            [generation.messages_for_solver_row(r, input_mode, sys_prompt)
             for r in sol_rows],
            extra={
                "instance_uid": [r["instance_uid"] for r in sol_rows],
                "qtype": [r["qtype"] for r in sol_rows],
                # needed by the per-(class x role) advantage grouping, and it
                # makes the class visible on the batch for inspection
                "target_class": [r["target_class"] for r in sol_rows],
            }, global_steps=step, max_tokens=generation.role_cap(self, "solve"))
        sol_batch = generation.generate(self, sol_gen, "solve", timing_raw)
        generation.trim_and_report(self, sol_batch, "solve", metrics)
        self._ph("solve: generate returned; decoding")
        sol_responses = generation.decode_responses(self, sol_batch)
        self._ph(f"solve: decoded {len(sol_responses)}; grading + advantages")

        # valid tokens per row (EOS included): the cap judgement and the
        # token-unit advantage modes read the same number
        sol_lengths = generation.response_lengths(sol_batch)
        grades = grade_with_cap(self.env, sol_rows, sol_responses,
                                sol_lengths, solver_cap)
        metrics["motion/solve_length_exceeded"] = (
            float(np.mean([g == LENGTH_EXCEEDED for g in grades])) if grades else 0.0)
        samples.dump(self, "solve", step, sol_rows, sol_responses, grades)
        sol_scalars = solver_scalar_rewards(
            grades, dict(self.motion_cfg.get("solver_reward", {})) or None)

        # ---- 6. advantages + updates --------------------------------------
        # Shortcut CORRECTION is off (user decision 2026-08-07): advantages are
        # not reweighted; the shortcut monitor below keeps logging the baseline
        # that would catch a position-reading collapse.
        sol_adv_stats: dict = {}
        sol_adv = solver_scalar_advantage(
            sol_scalars, [r["instance_uid"] for r in sol_rows],
            [r["qtype"] for r in sol_rows],
            self.motion_cfg.get("desc_baseline", "per_instance_format"),
            mode=self.motion_cfg.get("solver_adv_mode", "batch_whiten"),
            classes=[r["target_class"] for r in sol_rows],
            stats=sol_adv_stats, lengths=sol_lengths)

        # generation is done for this step: offload the vLLM engine ONCE so
        # FSDP has the GPU for the log-prob and update passes below
        with marked_timer("sleep_replicas", timing_raw):
            generation.sleep_replicas(self)

        update_batches = []
        if self.motion_cfg.get("train_propose", True):
            self._ph("annotate: propose sub-batch")
            update_batches.append(updates.annotate_for_update(
                self, prop_batch, prop_scalars, prop_adv, "propose",
                metrics, timing_raw))
        self._ph("annotate: solve sub-batch")
        update_batches.append(updates.annotate_for_update(
            self, sol_batch, sol_scalars, sol_adv, "solve", metrics, timing_raw))
        self._ph("update_actor: joint batch")
        updates.update_joint(self, update_batches, metrics, timing_raw)
        self._ph("update_actor: done")

        # ---- 7. r_bar refresh + metrics -----------------------------------
        # Solve results refresh the solved records' r_bar (kept fresh for the
        # proposer's in-context reference difficulties) WITHOUT re-tagging
        # their step -- rewards are never touched retroactively.
        if self.motion_cfg.get("refresh_replay_r_bar", True):
            solve_r_bar = compute_r_bar(sol_rows, grades, lambda_desc)
            sha_by_uid = {r["instance_uid"]: r["spec_sha"] for r in sol_rows}
            ray.get(self.motion_buffer.update_r_bar.remote(
                [(sha_by_uid[uid], float(v)) for uid, v in solve_r_bar.items()]))

        metrics.update(motion_metrics(proposals, score_rows, score_grades,
                                      r_bar, lambda_desc))
        metrics.update(per_class_proposal_metrics(proposals, self.env.classes))
        # the dial that replaces the number we stopped printing in the prompt
        metrics.update(r_bar_histogram(proposals, r_bar, self.env.classes))
        # which class is steering the update. grad_clip is 1.0 and the observed
        # pre-clip norm is ~2.8, so clipping is on essentially every step: a
        # large |A| cannot lengthen the step, but it can still point it. l1_share
        # is that reading -- one class's share of the total |advantage|.
        #
        # READ IT NEXT TO motion/class_mismatch/{cls}. A wide spread of rewards
        # is what makes |advantage| large, and the commonest source of a wide
        # spread is rejections (-0.5) mixed with valid proposals -- so the class
        # that disobeys most takes the largest share of the update. High share +
        # high mismatch is not "the model is focusing here", it is "this class
        # still cannot produce a valid proposal", and the step is being spent
        # teaching obedience rather than how to build a good clip. Early that is
        # correct; sustained, it is a stall.
        # Likewise motion/adv_degenerate/solve/{cls} == 1 means that class was
        # 0/B or B/B and contributed nothing to this update at all.
        for role, st in (("propose", prop_adv_stats), ("solve", sol_adv_stats)):
            absmax = st.get("absmax", {})
            total = sum(absmax.values()) or 0.0
            for cls, v in st.get("mu", {}).items():
                metrics[f"motion/adv_mu/{role}/{cls}"] = v
            for cls, v in st.get("sigma", {}).items():
                metrics[f"motion/adv_sigma/{role}/{cls}"] = v
            for cls, v in absmax.items():
                metrics[f"motion/adv_absmax/{role}/{cls}"] = v
                if total:
                    metrics[f"motion/adv_l1_share/{role}/{cls}"] = v / total
            for cls, v in st.get("degenerate", {}).items():
                metrics[f"motion/adv_degenerate/{role}/{cls}"] = v
            # how many responses / valid tokens each baseline was estimated
            # from -- the token-unit modes weight by the second, so the two
            # together say how far a class's statistics can drift between the
            # response-unit and token-unit readings (2026-09-26)
            for cls, v in st.get("n", {}).items():
                metrics[f"motion/adv_n/{role}/{cls}"] = float(v)
            for cls, v in st.get("n_tok", {}).items():
                metrics[f"motion/adv_n_tok/{role}/{cls}"] = float(v)
            # split the proposer's degeneracy by cause: a class that is entirely
            # gate-rejected gets no gradient to learn obedience AND puts nothing
            # in the buffer, so proposer and solver stall together on it. A class
            # that is entirely valid with identical rewards is just a quiet step.
            for cls, v in st.get("degenerate_all_rejected", {}).items():
                metrics[f"motion/adv_degenerate_all_rejected/{role}/{cls}"] = v
        if self.motion_cfg.get("per_class_buffer", False):
            # starvation the fallback counter cannot see: a bucket that is not
            # empty but holds only seeds (see rewards.solve_pool_metrics)
            metrics.update(solve_pool_metrics(solve_dicts, step, self.env.classes))
            for cls, n_rec in ray.get(self.motion_buffer.sizes.remote()).items():
                metrics[f"motion/buffer_size/{cls}"] = float(n_rec)
            # non-zero means a class is starving and the loop is recycling seeds
            fb = ray.get(self.motion_buffer.fallback_counts.remote())
            for kind, per_cls in fb.items():
                for cls in self.env.classes:
                    metrics[f"motion/buffer_fallback/{kind}/{cls}"] = float(
                        per_cls.get(cls, 0))
        metrics.update(per_qtype_metrics(sol_rows, grades, "motion/solve"))
        # parse_fail says a response could not be read; this says WHY. Truncation and
        # "ignored the format" both land on parse_fail but call for opposite fixes
        # (response_length vs. the prompt), and the two were indistinguishable before.
        metrics.update(self.env.cot_format_metrics(sol_rows, sol_responses,
                                                   "motion/solve"))
        if score_rows:
            metrics.update(self.env.cot_format_metrics(score_rows, score_responses,
                                                       "motion/score"))
        metrics.update(per_class_metrics(sol_rows, grades, "motion/solve"))
        # 버퍼 입구에서 거부된 held-out 재발명 횟수(누적). 0 이 정상이다.
        metrics["motion/heldout_hits"] = float(ray.get(self.motion_buffer.excluded_hits.remote()))
        if balance_letters:
            from collections import Counter as _C
            lc = _C(r.get("answer_letter") for r in sol_rows
                    if r["qtype"] == "mcq")
            tot = sum(lc.values()) or 1
            for L in "ABCDE":
                metrics[f"motion/solve_letter/{L}"] = lc.get(L, 0) / tot
        # reward/advantage distributions, per role -- the step's health strip
        metrics.update(scalar_stats("motion/prop_reward", prop_scalars))
        metrics.update(scalar_stats("motion/prop_adv", prop_adv))
        metrics.update(scalar_stats("motion/sol_reward", sol_scalars))
        metrics.update(scalar_stats("motion/sol_adv", sol_adv))
        metrics["motion/solve_recent_fraction"] = float(np.mean(
            [step - int(d["step"]) <= window for d in solve_dicts]))
        metrics.update(self.shortcut.step_metrics(
            self.env, score_instances, sol_rows, sol_responses,
            ray.get(self.motion_buffer.nearest_distances.remote())))
        if self.motion_cfg.get("curriculum_log", False):
            self._write_curriculum(step, proposals, r_bar, solve_dicts,
                                   sol_rows, grades)
        faulthandler.cancel_dump_traceback_later()
        self._ph(f"step {step} complete")

    def _write_curriculum(self, step: int, proposals, r_bar: dict,
                          solve_dicts: list[dict], sol_rows: list[dict],
                          grades: list[str]) -> None:
        """One JSONL per step: what was proposed and what the solver trained on.

        The analysis (curriculum_report.py) never feeds anything back into a
        prompt -- this is a post-hoc record. knobs are the canonical
        knobs_from_spec form so class x shape / conflict aggregation is exact.
        """
        from motionworld.knobs import knobs_from_spec

        fb_by_class = getattr(self, "_last_fb_by_class", {})
        fed_shas = {r["spec_sha"] for recs in fb_by_class.values() for r in recs}
        rows: list[dict] = []
        for i, p in enumerate(proposals):
            rows.append({
                "kind": "propose", "step": step, "arm": self.prompt_arm,
                "idx": i, "uid": p.uid, "target_class": p.target_class,
                "outcome": p.outcome, "reasons": p.reasons,
                "realized_class": p.realized_class,
                "spec_sha": (None if p.spec is None else spec_sha256(p.spec)),
                "knobs": (knobs_from_spec(p.spec) if p.spec is not None
                          else p.knobs),
                "r_bar": (float(r_bar[p.uid]) if p.uid in r_bar else None),
                "n_feedback_shown": len(fb_by_class.get(p.target_class, [])),
                "feedback_note_shown": self.prompt_arm in ("bias_given",
                                                           "find_bias"),
            })
        # sol_rows carry n_rollout rows per instance; grades align 1:1. Emit
        # one row per (instance, rollout) so repeats stay visible.
        by_uid_step = {f"solve-{step}-{i}": d for i, d in enumerate(solve_dicts)}
        for row, g in zip(sol_rows, grades):
            d = by_uid_step.get(row["instance_uid"], {})
            buffer_step = int(d.get("step", -1))
            rows.append({
                "kind": "solve", "step": step, "arm": self.prompt_arm,
                "instance_uid": row["instance_uid"],
                "spec_sha": row["spec_sha"],
                "target_class": row["target_class"],
                "knobs": knobs_from_spec(spec_from_transportable(d["spec"]))
                         if d else None,
                "buffer_step": buffer_step,
                "is_seed": buffer_step == 0,
                "fed_back": row["spec_sha"] in fed_shas,
                "qtype": row["qtype"],
                "answer_letter": row.get("answer_letter"),
                "grade": g,
            })
        out = feedback.write_curriculum_step(
            Path(self.config.trainer.default_local_dir) / "curriculum",
            step, rows)
        self._ph(f"curriculum: wrote {len(rows)} rows to {out}")

    # --------------------------------------------------------- checkpoints

    def _adapter_dir(self, step: int) -> Path:
        """checkpoints_to_adapters.sh 와 같은 자리·이름: <default_local_dir>/adapters/checkpoint-step-NNNNNN.
        그래야 eval_multi_adapter.sh 가 두 경로의 산출물을 구분 없이 읽는다."""
        return Path(self.config.trainer.default_local_dir) / "adapters" / f"checkpoint-step-{step:06d}"

    def _export_adapter(self) -> None:
        """LoRA 텐서만 vlm 형식으로 저장한다(video_azr/worker.py). 학습 상태는 건드리지 않는다."""
        step = self.global_steps
        path = self._adapter_dir(step)
        model_path = str(self.config.actor_rollout_ref.model.path)
        manifest = {
            "global_step": step,
            "world_size": int(self.config.trainer.n_gpus_per_node) * int(self.config.trainer.get("nnodes", 1)),
            "experiment_name": str(self.config.trainer.experiment_name),
            "model_path": model_path,
            "model_family": _model_family(model_path),
            "source_checkpoint": str(self.config.trainer.default_local_dir),
        }
        n = self.actor_rollout_wg.export_adapter(str(path), manifest)
        n0 = n[0] if isinstance(n, list) else n
        print(f"[motion] adapter saved: step={step} tensors={n0} path={path}", flush=True)

    def _motion_buffer_path(self) -> Path:
        return Path(self.config.trainer.default_local_dir) / "motion_buffer.json"

    def _save_motion_buffer_state(self) -> None:
        state = ray.get(self.motion_buffer.state_dict.remote())
        p = self._motion_buffer_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(state), encoding="utf-8")

    def _load_motion_buffer_state(self) -> None:
        p = self._motion_buffer_path()
        if p.exists():
            state = json.loads(p.read_text(encoding="utf-8"))
            n = ray.get(self.motion_buffer.load_state_dict.remote(state))
            print(f"[motion] restored buffer with {n} records from {p}")

    def _feedback_path(self) -> Path:
        return Path(self.config.trainer.default_local_dir) / "motion_feedback.json"

    def _save_feedback_state(self) -> None:
        if self.prompt_arm == "original":
            return
        p = self._feedback_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(feedback.state_dict(
            self._prev_feedback, self._prev_feedback_step, self.prompt_arm)),
            encoding="utf-8")

    def _load_feedback_state(self) -> None:
        """Restore the previous step's feedback on resume.

        A checkpoint at step t stores the feedback captured at t; the resumed
        step t+1 consumes it -- same as an uninterrupted run. The step guard
        makes a stale or mismatched file a logged no-op instead of leaking
        older results forward.
        """
        if self.prompt_arm == "original":
            return
        p = self._feedback_path()
        if not p.exists():
            return
        state = json.loads(p.read_text(encoding="utf-8"))
        restored = feedback.load_state(state, self.global_steps)
        if restored is None:
            print(f"[motion] ignoring stale feedback state {p} "
                  f"(step {state.get('step')} != resumed {self.global_steps})")
            return
        self._prev_feedback = restored
        self._prev_feedback_step = self.global_steps
        print(f"[motion] restored feedback for step {self.global_steps} "
              f"({sum(len(v) for v in restored.values())} records)")


def _model_family(model_path: str) -> str:
    """vlm 의 model_family 표기(qwen3vl 등). **경로 전체**에서 읽는다 — 우리 기본 base 는 HF 캐시 스냅샷
    (`models--Qwen--Qwen3-VL-2B-Instruct/snapshots/<해시>`)이라 마지막 구성요소만 보면 40자 해시가 나가고
    vlm 로더(`lora_projector_loader._normalise_family`)가 어댑터를 거부한다(2026-09-20 리뷰). 어디에도 없으면
    extract_verl_lora_adapter.py 의 --model-family 기본값 qwen3vl 을 쓰고 로그에 남긴다. 출처: uroboros trainer._model_family."""
    flat = str(model_path).lower().replace("-", "").replace("_", "").replace(".", "")
    for fam in ("qwen3.5", "qwen3vl", "qwen2vl", "internvl"):
        if fam.replace(".", "") in flat:
            return fam
    print(f"[motion] WARNING: model_family 를 경로에서 못 읽어 qwen3vl 로 둔다: {model_path}", flush=True)
    return "qwen3vl"
