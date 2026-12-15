"""Pre-clip raw loss-gradient diagnostics; never reuse probes for training.

The engine's existing forward/backward and optimizer methods are scoped hooks.
All vectors stay as local shards. Only FP64 sufficient statistics are reduced.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def ratio(a, b):
    return a / b if b else None


def summarize(gram, errors_sq):
    """Order: Ppg, Pent, Spg, Sent, repeated joint, actual joint.

    The repeated joint is the SAME loss run through a second forward/backward
    under restored RNG/buffers: its distance to the actual joint is the pure
    run-to-run (BF16/CUDA nondeterminism) noise floor, so a decomposition
    error is attributable to code only when it clearly exceeds that floor.
    No epsilon-defined cosines.
    """
    def norm(v):
        return math.sqrt(max(0., float(v @ gram @ v)))

    eye = torch.eye(6, dtype=torch.float64)
    p, s, repeat, j = eye[0] + eye[1], eye[2] + eye[3], eye[4], eye[5]
    def cosine(a, b):
        value = ratio(float(a @ gram @ b), norm(a) * norm(b))
        return None if value is None else min(1., max(-1., value))

    err_sum, err_repeat, err_sum_repeat = (
        math.sqrt(max(0., float(e))) for e in errors_sq)
    return {
        "component_norms": dict(zip(("P_pg", "P_ent", "S_pg", "S_ent"),
                                    [norm(v) for v in eye[:4]])),
        "P_total_norm": norm(p), "S_total_norm": norm(s),
        "joint_norm": norm(j), "joint_repeat_norm": norm(repeat),
        "sum_component_norm": norm(p + s),
        "total_norm_ratio": ratio(norm(p), norm(s)),
        "pg_cosine": cosine(eye[0], eye[2]), "total_cosine": cosine(p, s),
        "P_pg_entropy_cosine": cosine(eye[0], eye[1]),
        "S_pg_entropy_cosine": cosine(eye[2], eye[3]),
        "cancellation_ratio": ratio(norm(p + s), norm(p) + norm(s)),
        "decomposition_absolute_error": err_sum,
        "decomposition_relative_error": ratio(err_sum, norm(j)),
        "joint_repeat_absolute_error": err_repeat,
        "joint_repeat_relative_error": ratio(err_repeat, norm(j)),
        "decomposition_vs_repeat_relative_error": ratio(err_sum_repeat, norm(repeat)),
    }


def shard_statistics(names, vectors, group=None):
    """Reduce Gram matrices plus directly computed errors (no subtractive cancellation)."""
    blocks = sorted({block_name(n) for n in names})
    keys = ["global", *blocks]
    device = vectors[0][0].device
    stats = torch.zeros((len(keys), 39), dtype=torch.float64, device=device)
    for index, name in enumerate(names):
        vs = [v[index].detach().reshape(-1).double() for v in vectors]
        gram = torch.stack([torch.dot(a, b) for a in vs for b in vs])
        parts = vs[0] + vs[1] + vs[2] + vs[3]
        errors = torch.stack([torch.dot(e, e) for e in
                              (parts - vs[5], vs[4] - vs[5], parts - vs[4])])
        value = torch.cat((gram, errors))
        stats[0] += value
        stats[keys.index(block_name(name))] += value
    if dist.is_initialized():
        dist.all_reduce(stats, group=group)
    if not bool(torch.isfinite(stats).all()):
        raise RuntimeError("Non-finite raw gradient statistics; optimizer blocked")
    stats = stats.cpu()
    result = {key: summarize(row[:36].reshape(6, 6), row[36:])
              for key, row in zip(keys, stats)}
    return {**result.pop("global"), "blocks": result}


def block_name(name):
    match = re.search(r"(?:layers|blocks)\.(\d+)\.", name)
    return f"block_{int(match[1]):02d}" if match else "other"


def rng_snapshot():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


def component_loss(loss_fn, role, component):
    """Reuse actual PPO/entropy loss and its unchanged global denominator.

    Fixed Original geometry has role-pure local minibatches. Multiplication
    after loss evaluation avoids empty local masks in verl's PPO metrics.
    """
    def loss(model_output, data, dp_group=None):
        roles = data["gradient_role"]
        if not bool((roles == roles[0]).all()):
            raise RuntimeError("Diagnostics require role-pure local minibatches")
        probe = data.clone(recurse=False)
        output = dict(model_output)
        if component == "pg":
            output.pop("entropy", None)
        else:
            probe["advantages"] = torch.zeros_like(data["advantages"])
        value, metrics = loss_fn(model_output=output, data=probe, dp_group=dp_group)
        return value * (roles[0] == role).to(value.dtype), metrics
    return loss


def row_statistics(data, group=None):
    mask = data["response_mask"].to(bool)
    adv = data["advantages"]
    roles = data["gradient_role"]
    counts = []
    for role in (0, 1):
        selected = roles == role
        active = mask.any(-1) & selected
        zero = ((adv == 0) | ~mask).all(-1) & active
        counts.extend([selected.sum(), active.sum(), mask[selected].sum(), zero.sum()])
    values = torch.stack(counts).double()
    if dist.is_initialized():
        # data can still be CPU at the forward/backward boundary.
        if dist.get_backend(group) == "nccl":
            values = values.to(torch.cuda.current_device())
        dist.all_reduce(values, group=group)
    values = values.cpu().tolist()
    return {role: {"rows": v[0], "active_rows": v[1], "active_tokens": v[2],
                   "zero_advantage_row_ratio": ratio(v[3], v[1])}
            for role, v in zip(("P", "S"), (values[:4], values[4:]))}


def canonical_name(name):
    return name.replace("._fsdp_wrapped_module", "").replace(".default.weight", ".weight")


def optimizer_parameters(engine, adapter_path=None):
    registered = {id(p) for g in engine.optimizer.param_groups for p in g["params"] if p.requires_grad}
    named = [(n, p) for n, p in engine.module.named_parameters() if id(p) in registered]
    if len(named) != len(registered) or not named or any("lora_" not in n for n, _ in named):
        raise RuntimeError("Optimizer trainable space must consist exclusively of named LoRA tensors")
    if adapter_path is not None:
        from safetensors import safe_open
        with safe_open(str(Path(adapter_path) / "adapter_model.safetensors"), framework="pt") as f:
            expected = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys() if "lora_" in k}
        actual = {canonical_name(n): tuple(p.shape) for n, p in named}
        if len(expected) != 392 or actual != expected:
            raise RuntimeError(f"LoRA manifest mismatch: expected 392 tensors; adapter={len(expected)}, "
                               f"optimizer={len(actual)}, missing={sorted(expected.keys()-actual.keys())}, "
                               f"extra={sorted(actual.keys()-expected.keys())}")
        # Pure eight-way sharding is required to count every element exactly once.
        for _, p in named:
            if not hasattr(p, "placements") or len(p.placements) != 1 or not p.placements[0].is_shard():
                raise RuntimeError("Diagnostics require one-dimensional FSDP2 sharded LoRA parameters")
    return named


class GradientDiagnostics:
    def __init__(self, engine, path, adapter_path=None, gate="hard"):
        if gate not in ("hard", "warn"):
            raise ValueError(f"gradient diagnostics gate must be hard|warn, got {gate!r}")
        self.engine, self.path, self.gate = engine, Path(path), gate
        self.named = optimizer_parameters(engine, adapter_path)
        self.update = 0

    @contextmanager
    def hooks(self):
        engine = self.engine
        if getattr(engine, "scaler", None) is not None:
            raise RuntimeError("Scaled gradients are outside the BF16 diagnostics contract")
        forward, step = engine.forward_backward_batch, engine.optimizer_step
        saved_attributes = {n: engine.__dict__.get(n) for n in ("forward_backward_batch", "optimizer_step")}
        self.probes = None

        def diagnostic_forward(data, loss_function, forward_only=False):
            if forward_only:
                return forward(data, loss_function, forward_only=True)
            self.rows = row_statistics(data, engine.get_data_parallel_group())
            if any(self.rows[r]["rows"] != 40 for r in ("P", "S")) and getattr(self, "strict_geometry", True):
                raise RuntimeError(f"Expected 40P+40S per update, got {self.rows}")
            rng = rng_snapshot()
            buffers = [(b, b.detach().clone()) for b in engine.module.buffers()]
            def restore():
                with torch.no_grad():
                    for buffer, saved in buffers:
                        buffer.copy_(saved)
                restore_rng(rng)
            self.probes = []
            try:
                # The fifth probe repeats the untouched joint loss: probe-vs-real
                # distance is the nondeterminism noise floor for this update.
                for role, component in ((0, "pg"), (0, "ent"), (1, "pg"), (1, "ent"),
                                        (None, "repeat")):
                    restore()
                    probe_loss = (copy.deepcopy(loss_function) if component == "repeat"
                                  else component_loss(copy.deepcopy(loss_function), role, component))
                    # Clone metadata because the engine injects global batch information.
                    forward(data.clone(recurse=False), probe_loss, forward_only=False)
                    self.probes.append([local(p.grad).detach().clone() if p.grad is not None
                                        else torch.zeros_like(local(p)) for _, p in self.named])
                    for _, p in self.named:
                        p.grad = None
            finally:
                for _, p in self.named:
                    p.grad = None
                restore()
            return forward(data, loss_function, forward_only=False)

        def diagnostic_step():
            joint = [local(p.grad) if p.grad is not None else torch.zeros_like(local(p)) for _, p in self.named]
            result = shard_statistics([n for n, _ in self.named], [*self.probes, joint],
                                      engine.get_data_parallel_group())
            dtype = getattr(engine, "_autocast_dtype", joint[0].dtype)
            ceiling = 5e-3 if dtype == torch.bfloat16 else (1e-10 if dtype == torch.float64 else 1e-5)
            error = result["decomposition_relative_error"]
            passed = ((error is not None and math.isfinite(error) and error <= ceiling)
                      or (result["joint_norm"] == 0 and result["decomposition_absolute_error"] == 0))
            self.update += 1
            result.update(optimizer_update=self.update, outer_step=(self.update-1)//4+1,
                          mini_batch=(self.update-1)%4+1, rows=self.rows,
                          decomposition_ceiling=ceiling, decomposition_pass=passed,
                          gate_mode=self.gate,
                          analysis="raw_loss_gradient_before_clipping_and_Adam")
            if not dist.is_initialized() or dist.get_rank() == 0:
                with self.path.open("a") as f:
                    f.write(json.dumps(result, allow_nan=False) + "\n")
            self.probes = None
            if not passed:
                message = (f"Gradient decomposition gate failed: {result}. "
                           "Inspect numerical/RNG/denominator/DP/FSDP errors; "
                           "do not infer conflict or relax the ceiling.")
                if self.gate == "hard":
                    raise RuntimeError(message)
                # warn mode exists only to MEASURE the noise floor (the repeat
                # probe); rows are still recorded with decomposition_pass=false
                # and must never be interpreted as research results.
                if not dist.is_initialized() or dist.get_rank() == 0:
                    print(f"[gradient diagnostics] WARN-ONLY {message}")
            return step()

        engine.forward_backward_batch = diagnostic_forward
        engine.optimizer_step = diagnostic_step
        try:
            yield
        finally:
            self.probes = None
            for name, previous in saved_attributes.items():
                if previous is None:
                    delattr(engine, name)
                else:
                    setattr(engine, name, previous)
