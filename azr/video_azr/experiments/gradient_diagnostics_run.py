"""Fail-closed run contract and provenance for Original gradient diagnostics."""
import hashlib
import json
import subprocess
from pathlib import Path

from omegaconf import OmegaConf


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_run(config):
    fixed = {
        "motion.prompt_arm": "original", "motion.train_propose": True,
        "motion.zero_proposer_pg": False,
        "motion.solver_replay_records": None,
        "actor_rollout_ref.actor.use_kl_loss": False, "algorithm.use_kl_in_reward": False,
        "actor_rollout_ref.actor.entropy_coeff": .001,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "actor_rollout_ref.actor.ppo_mini_batch_size": 80,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 10,
        "actor_rollout_ref.actor.ppo_epochs": 1, "actor_rollout_ref.actor.shuffle": False,
        "actor_rollout_ref.actor.use_dynamic_bsz": False,
        "actor_rollout_ref.actor.ulysses_sequence_parallel_size": 1,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla",
        "actor_rollout_ref.actor.data_loader_seed": 42,
        "actor_rollout_ref.actor.fsdp_config.seed": 42,
        "actor_rollout_ref.rollout.seed": 42,
        "motion.seed": 0, "motion.val_seed": 123456,
        "actor_rollout_ref.rollout.n": 1, "data.train_batch_size": 160,
        "trainer.n_gpus_per_node": 8, "trainer.nnodes": 1, "trainer.resume_mode": "disable",
    }
    for key, expected in fixed.items():
        actual = OmegaConf.select(config, key, default=False if expected is False else None)
        if actual != expected:
            raise ValueError(f"Gradient diagnostics contract: {key}={actual!r}, expected {expected!r}")
    from hydra.core.override_parser.overrides_parser import OverridesParser
    root = Path(__file__).resolve().parents[2]
    original_signature = (root / "azr/checkpoints/arm2p-original/experiment_signature.txt").read_text()
    overrides = OverridesParser.create().parse_overrides(original_signature.split(" args=", 1)[1].split())
    for override in overrides:
        if override.key_or_group == "motion.save_steps":
            continue
        actual = OmegaConf.select(config, override.key_or_group)
        if OmegaConf.is_config(actual):
            actual = OmegaConf.to_container(actual, resolve=True)
        if actual != override.value():
            raise ValueError(f"Original signature mismatch: {override.key_or_group}: {actual!r} != {override.value()!r}")
    gate = config.motion.get("gradient_diagnostics_gate", "hard")
    if gate not in ("hard", "warn"):
        raise ValueError(f"gradient_diagnostics_gate must be hard|warn, got {gate!r}")
    # 균일 solve 배치의 old log-prob 파손이 고쳐진 상태에서만 진단이 의미가
    # 있다 (파손 상태의 S_pg는 3.5e-9로 소거되어 있었다 — 잡 210347).
    if config.motion.get("uniform_batch_workaround", True) is False:
        raise ValueError("Gradient diagnostics require the uniform-batch position_ids workaround ON")
    if config.motion.get("step1_ppo_kl_guard", True) is False:
        raise ValueError("Gradient diagnostics require the step-1 ppo_kl guard ON")
    steps = config.trainer.total_training_steps
    if steps not in (2, 40):
        raise ValueError("Gradient diagnostics require 2 smoke or 40 main outer steps")
    if steps == 40 and gate != "hard":
        raise ValueError("The 40-step main run only runs with the hard decomposition gate")
    if list(config.motion.save_steps) != ([2] if steps == 2 else [20, 40]):
        raise ValueError("Unexpected diagnostics checkpoint schedule")
    root = Path(__file__).resolve().parents[2]
    run_dir = Path(config.trainer.default_local_dir)
    expected_name = "arm2p-graddiag-original-" + ("smoke" if steps == 2 else "main")
    # Smoke dirs may carry a suffix (e.g. -noise1): reuse stays prohibited, so a
    # repeated technical smoke needs a fresh, explicitly named directory.
    ok = (run_dir.name == expected_name if steps == 40
          else run_dir.name == expected_name or run_dir.name.startswith(expected_name + "-"))
    if not ok:
        raise ValueError(f"Expected isolated run directory {expected_name}[-<tag>]")
    if list(run_dir.glob("global_step_*")) or (run_dir / "gradient_diagnostics.jsonl").exists():
        raise ValueError("Diagnostics run directory has training state; reuse is prohibited")
    adapter = Path(config.actor_rollout_ref.model.lora_adapter_path)
    reference = root / "azr/checkpoints/arm2p-original/seed_set.json"
    seed = json.loads(reference.read_text())
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    code_paths = {p for p in tracked if p.endswith((".py", ".yaml", ".sh", ".json"))
                  and p.startswith(("azr/video_azr/", "azr/verl/", "azr/scripts/", "motionworld/"))}
    code_paths.update(str(p.relative_to(root)) for p in (root / "azr/video_azr").glob("gradient_diagnostics*.py"))
    code_paths.add("azr/experiments/2026-09-03_arm2_ablations/arm2_gradient_diagnostics.sh")
    code = {p: sha256(root / p) for p in sorted(code_paths) if (root / p).is_file()}
    identity = {
        "config": OmegaConf.to_container(config, resolve=True),
        "total_outer_steps": steps, "gradient_diagnostics": True,
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "adapter_config_sha256": sha256(adapter / "adapter_config.json"),
        "original_seed_sha": seed["sha"], "original_seed_n": seed["n"],
        "original_seed_file_sha256": sha256(reference),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip(),
        "code_sha256": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
    }
    # Extend the existing run signature, without creating a third diagnostics artifact.
    signature = run_dir / "experiment_signature.txt"
    with signature.open("a") as f:
        f.write("\ngradient_diagnostics_identity=" + json.dumps(identity, sort_keys=True) + "\n")


def check_seed_set(trainer, specs, digest):
    """Compare actual generated specs before registration in the live buffer."""
    if not trainer.motion_cfg.get("gradient_diagnostics", False):
        return
    root = Path(__file__).resolve().parents[2]
    original = json.loads((root / "azr/checkpoints/arm2p-original/seed_set.json").read_text())
    current = sorted(json.dumps(s.to_dict(), sort_keys=True) for s in specs)
    baseline = sorted(json.dumps(s, sort_keys=True) for s in original["specs"])
    if digest != original["sha"] or current != baseline:
        raise RuntimeError("Actual gradient diagnostics seed set differs from Original")
    print(f"[gradient diagnostics] actual Original seed set verified: {digest}, n={len(specs)}")
