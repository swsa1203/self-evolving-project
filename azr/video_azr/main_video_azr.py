"""Video-AZR entry point.

Modeled on verl/trainer/main_ppo_v0.py's TaskRunner (the legacy RayPPOTrainer
assembly; the pinned verl commit keeps it), with two deltas:
  1. the trainer class is MotionRayPPOTrainer (self-play fit, no external data)
  2. train/val parquet files are replaced by a generated dummy parquet — the
     base __init__ requires a dataloader but our fit() never reads it; the real
     total step count comes from trainer.total_training_steps.

Run from the Video-AZR directory (PYTHONPATH must include Video-AZR):
    python -m video_azr.main_video_azr trainer.total_training_steps=200 ...
"""

from __future__ import annotations

import os
import pathlib
import socket
import sys

import hydra
import ray
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict

from verl.trainer.main_ppo import run_ppo
from verl.trainer.main_ppo_v0 import BaseTaskRunner

from video_azr.rewards import resolve_r_bar_bound_rewards


def refuse_mixed_r_bar_reward_overrides(overrides: list[str]) -> None:
    """The deprecated ``motion.proposer_degenerate_reward`` and the two
    ``motion.proposer_r_bar_*_reward`` keys may not appear on one command line.

    The value-level check in rewards.resolve_r_bar_bound_rewards cannot see an
    override that happens to equal the yaml default (``..._one_reward=-0.5``
    next to ``proposer_degenerate_reward=0.0`` would resolve to 0.0/0.0 and
    only warn). Here, at the one place that still has the raw override list,
    the mix is refused outright.
    """
    keys = [o.lstrip("+~").split("=", 1)[0] for o in overrides]
    alias = [k for k in keys if k == "motion.proposer_degenerate_reward"]
    split = [k for k in keys if k.startswith("motion.proposer_r_bar_")]
    if alias and split:
        raise ValueError(
            "motion.proposer_degenerate_reward (deprecated) was passed together "
            f"with {split}; choose one way to set the r_bar-boundary rewards.")


def _make_dummy_parquet(path: str, n_rows: int) -> str:
    """The base trainer insists on a dataloader; give it something inert."""
    import pandas as pd

    rows = [{
        "prompt": [{"role": "user", "content": "dummy"}],
        "data_source": "motion-dummy",
        "extra_info": {"index": i},
    } for i in range(n_rows)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_parquet(path)
    return path


def _env_on(name: str, default: str = "0") -> bool:
    """Truthy env parse: '0'/'false'/'no'/'' are OFF (a bare `VAR=0` must not
    enable a feature)."""
    return os.environ.get(name, default).strip().lower() not in (
        "", "0", "false", "no")


def _maybe_start_debugpy():
    """Optional debugpy server inside the Ray actor.

    The training loop (trainer.fit -> _motion_step, environment, rewards,
    advantage) runs inside THIS Ray actor process, not the driver, so a plain
    VSCode "launch" only hits driver-side code. Set VIDEOAZR_DEBUGPY=1 to open
    a debugpy listener here and attach VSCode to it (launch.json: "attach
    :5678"). Guarded by env var -> no-op for normal runs. VIDEOAZR_DEBUGPY_WAIT=0
    lets the run proceed without blocking for an attach. Binds 127.0.0.1 only:
    debugpy is unauthenticated code execution, and on a shared cluster an
    0.0.0.0 listener is open to every user -- attach through an SSH tunnel.
    """
    if not _env_on("VIDEOAZR_DEBUGPY"):
        return
    import debugpy

    port = int(os.environ.get("VIDEOAZR_DEBUGPY_PORT", "5678"))
    debugpy.listen(("127.0.0.1", port))
    print(f"[debugpy] MotionTaskRunner listening on 127.0.0.1:{port} "
          f"(PID {os.getpid()}) — attach VSCode now", flush=True)
    if _env_on("VIDEOAZR_DEBUGPY_WAIT", default="1"):
        debugpy.wait_for_client()
        print("[debugpy] client attached", flush=True)


@ray.remote
class MotionTaskRunner(BaseTaskRunner):
    def run(self, config):
        from pprint import pprint

        from verl.utils.fs import copy_to_local

        _maybe_start_debugpy()
        print(f"MotionTaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        # 어댑터 저장/주입 메서드가 있는 서브클래스로 교체(video_azr/worker.py). 학습 경로는 상속
        # 그대로라 항상 바꾼다 -- motion.adapter_every 가 0 이면 메서드가 불리지 않을 뿐이다.
        from verl.trainer.ppo.ray_trainer import Role

        from video_azr.worker import AdapterActorRolloutRefWorker

        # worker.export/import_adapter 는 fsdp2 의 full-state-dict 경로만 검증했다(스모크 215189). fsdp1 은 막는다.
        assert config.actor_rollout_ref.actor.strategy == "fsdp2", config.actor_rollout_ref.actor.strategy
        self.role_worker_mapping[Role.ActorRollout] = ray.remote(AdapterActorRolloutRefWorker)
        actor_rollout_cls = AdapterActorRolloutRefWorker
        if config.motion.get("gradient_diagnostics", False):
            from video_azr.experiments.gradient_diagnostics_worker import DiagnosticActorRolloutRefWorker
            from video_azr.experiments.gradient_diagnostics_run import prepare_run
            prepare_run(config)
            for role in self.role_worker_mapping:
                self.role_worker_mapping[role] = ray.remote(DiagnosticActorRolloutRefWorker)
            actor_rollout_cls = DiagnosticActorRolloutRefWorker
        self.add_critic_worker(config)
        self.add_reward_model_resource_pool(config)
        self.add_teacher_model_resource_pool(config)
        self.add_ref_policy_worker(config, actor_rollout_cls)

        # dummy dataset files (see module docstring)
        dummy = _make_dummy_parquet(
            os.path.join(config.trainer.default_local_dir, "dummy_data.parquet"),
            n_rows=config.data.train_batch_size)
        with open_dict(config):
            config.data.train_files = dummy
            config.data.val_files = dummy

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False))

        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code,
                                 use_fast=True)

        # Thinking control (see motion.enable_thinking in the config): the
        # multimodal rollout applies the *processor* chat template
        # (agent_loop.py: processing_class = processor), and the base-chat
        # processor's chat_template.json has no enable_thinking toggle, so the
        # model free-generates <think> CoT and truncates before the answer.
        # The tokenizer's embedded template renders byte-identical vision tokens
        # and honours the toggle, so route both classes through it via verl's
        # custom_chat_template (workers/config/model.py applies it to the
        # processor+tokenizer inside every worker) and pin the kwarg.
        tmpl = getattr(tokenizer, "chat_template", None)
        if tmpl:
            with open_dict(config):
                config.actor_rollout_ref.model.custom_chat_template = tmpl
                if config.data.get("apply_chat_template_kwargs") is None:
                    config.data.apply_chat_template_kwargs = {}
                config.data.apply_chat_template_kwargs.enable_thinking = bool(
                    config.motion.get("enable_thinking", False))

        resource_pool_manager = self.init_resource_pool_mgr(config)

        from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
        from verl.utils.dataset.rl_dataset import collate_fn

        train_dataset = create_rl_dataset(
            config.data.train_files, config.data, tokenizer, processor,
            is_train=True, max_samples=-1)
        val_dataset = create_rl_dataset(
            config.data.val_files, config.data, tokenizer, processor,
            is_train=False, max_samples=-1)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        from video_azr.trainer import MotionRayPPOTrainer

        trainer = MotionRayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
        )
        trainer.init_workers()
        trainer.fit()


#: 역할별 응답 상한 루프(video_azr/agent_loop.py)의 등록 파일. 절대 경로여야 한다 --
#: AgentLoopWorker 는 다른 프로세스라 cwd 를 믿을 수 없다.
AGENT_LOOP_CONFIG = str(pathlib.Path(__file__).resolve().parent / "configs" / "agent_loop.yaml")


def register_capped_agent_loop(config) -> bool:
    """motion.solver_max_answer_tokens / motion.propose_max_tokens 중 하나라도 켜져 있으면
    rollout.agent.agent_loop_config_path 에 우리 등록 파일을 넣는다. 둘 다 0 이면 건드리지 않는다
    (기존 SingleTurnAgentLoop 그대로). 이미 다른 파일이 지정돼 있으면 덮지 않고 실패한다 --
    조용히 다른 루프 목록으로 바꾸면 행의 agent_name 이 등록되지 않은 채 워커에서 assert 로 죽는다."""
    mc = config.motion
    want = int(mc.get("solver_max_answer_tokens", 0) or 0) or int(mc.get("propose_max_tokens", 0) or 0)
    if not want:
        return False
    agent = config.actor_rollout_ref.rollout.agent
    current = agent.get("agent_loop_config_path")
    if current and str(current) != AGENT_LOOP_CONFIG:
        raise ValueError(
            f"rollout.agent.agent_loop_config_path={current!r} 가 이미 있어 capped agent loop 을 등록할 수 없다. "
            f"둘을 한 파일로 합치거나 motion.*_max_tokens 를 0 으로 둔다.")
    with open_dict(config):
        agent.agent_loop_config_path = AGENT_LOOP_CONFIG
    return True


@hydra.main(config_path="configs", config_name="video_azr_trainer", version_base=None)
def main(config):
    # fail in the driver, before Ray comes up, on a reward nobody chose
    refuse_mixed_r_bar_reward_overrides(list(HydraConfig.get().overrides.task))
    resolve_r_bar_bound_rewards(config.motion)
    if register_capped_agent_loop(config):
        print(f"[motion] capped agent loop registered: {AGENT_LOOP_CONFIG} "
              f"(solver cap {config.motion.get('solver_max_answer_tokens', 0)}, "
              f"propose cap {config.motion.get('propose_max_tokens', 0)})")
    run_ppo(config, task_runner_class=MotionTaskRunner)


if __name__ == "__main__":
    from video_azr.cli import normalize_solver_cot_args

    sys.argv[1:] = normalize_solver_cot_args(sys.argv[1:])
    main()
