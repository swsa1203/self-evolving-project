"""CPU evidence only: actual verl loss, engine update boundary and dispatch iterator."""
import copy
import json
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.workers.config import ActorConfig
from verl.workers.engine.base import BaseEngine
from verl.workers.utils.losses import ppo_loss
from video_azr.experiments.gradient_diagnostics import (
    GradientDiagnostics, component_loss, rng_snapshot, restore_rng, shard_statistics,
)


def batch(dtype, role=0):
    # Uneven response lengths, both signs, and old/new ratios on either side of clipping.
    lengths = torch.tensor([1, 2, 3, 4] * 2)
    mask = torch.arange(4)[None, :] < lengths[:, None]
    td = TensorDict({"prompts": torch.ones(8, 1, dtype=torch.long),
                     "responses": torch.ones(8, 4, dtype=torch.long),
                     "attention_mask": torch.cat((torch.ones(8, 1, dtype=torch.bool), mask), 1),
                     "response_mask": mask, "loss_mask": mask,
                     "advantages": torch.tensor([1., -1.] * 4, dtype=dtype)[:, None].expand(8, 4).clone(),
                     "old_log_probs": torch.tensor([-.1, -3.] * 4, dtype=dtype)[:, None].expand(8, 4).clone(),
                     "gradient_role": torch.full((8,), role)}, batch_size=[8])
    tu.assign_non_tensor(td, dp_size=1, batch_num_tokens=int(mask.sum()), global_batch_size=8)
    return td


class TinyLoRA(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.randn(3, 5, dtype=dtype) * .1)
        self.lora_B = torch.nn.Parameter(torch.randn(5, 3, dtype=dtype) * .1)
        self.register_buffer("calls", torch.tensor(0))
        self.dropout = torch.nn.Dropout(.25)

    def forward(self, data):
        self.calls.add_(1)
        n = int(data["attention_mask"].sum())
        x = torch.arange(n*3, dtype=self.lora_A.dtype).reshape(n, 3) / (n*3)
        logits = self.dropout(x @ self.lora_A) @ self.lora_B
        logp = logits.log_softmax(-1)
        return {"log_probs": logp[:, 0], "entropy": -(logp.exp() * logp).sum(-1)}


class CPUEngine:
    train_batch = BaseEngine.train_batch

    def __init__(self, dtype):
        self.module = TinyLoRA(dtype)
        self.optimizer = torch.optim.Adam(self.module.parameters(), lr=1e-3)
        self.calls = 0
        self.backward_calls = 0
        self._autocast_dtype = dtype
        self.joint = []

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()

    def forward_backward_batch(self, data, loss_function, forward_only=False):
        self.backward_calls += 1
        loss, _ = loss_function(model_output=self.module(data), data=data)
        loss.backward()
        return {"metrics": {}, "model_output": {}}

    def optimizer_step(self):
        self.calls += 1
        self.joint.append([p.grad.clone() for p in self.module.parameters()])
        norm = torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.)
        self.optimizer.step()
        return norm

    def get_data_parallel_group(self):
        return None

    def is_mp_src_rank_with_outputs(self):
        return True


def loss_fn():
    return partial(ppo_loss, config=ActorConfig(strategy="fsdp2", rollout_n=1,
                                              ppo_micro_batch_size_per_gpu=8,
                                              entropy_coeff=.001, use_kl_loss=False,
                                              loss_agg_mode="token-mean"))


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        if not torch.equal(a, b):
            delta = (a-b).abs()
            pytest.fail(f"ON/OFF differs: max={delta.max()}, mean={delta.double().mean()}")
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    else:
        assert a == b


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_on_off_bit_equal(tmp_path, dtype):
    torch.manual_seed(4)
    off = CPUEngine(dtype)
    on = copy.deepcopy(off)
    initial = rng_snapshot()
    data = batch(dtype)
    for _ in range(4):
        off.train_batch(data.clone(), loss_fn())
    final = rng_snapshot()
    restore_rng(initial)
    diagnostics = GradientDiagnostics(on, tmp_path / "gradient_diagnostics.jsonl")
    diagnostics.strict_geometry = False
    for _ in range(4):
        with diagnostics.hooks():
            on.train_batch(data.clone(), loss_fn())
    assert_equal(off.joint, on.joint)
    assert_equal(off.module.state_dict(), on.module.state_dict())
    assert_equal(off.optimizer.state_dict(), on.optimizer.state_dict())
    assert_equal(final, rng_snapshot())
    assert on.calls == off.calls == 4
    assert on.backward_calls == 24 and off.backward_calls == 4
    assert on.module.calls.item() == 4
    records = [json.loads(x) for x in diagnostics.path.read_text().splitlines()]
    assert all(x["decomposition_pass"] for x in records)
    assert all(x["total_cosine"] is None for x in records)
    # Deterministic CPU: the repeated joint is bitwise the actual joint.
    assert all(x["joint_repeat_relative_error"] == 0 for x in records)


def test_zero_pg_entropy_and_total(tmp_path):
    engine = CPUEngine(torch.float64)
    data = batch(torch.float64)
    data["advantages"].zero_()
    diag = GradientDiagnostics(engine, tmp_path / "diag.jsonl")
    diag.strict_geometry = False
    with diag.hooks():
        engine.train_batch(data, loss_fn())
    row = json.loads(diag.path.read_text())
    assert row["component_norms"]["P_pg"] == 0
    assert row["P_total_norm"] > 0
    assert row["pg_cosine"] is None and row["P_pg_entropy_cosine"] is None
    assert row["rows"]["P"]["zero_advantage_row_ratio"] == 1
    zero = [[torch.zeros(3)] for _ in range(6)]
    row = shard_statistics(["layers.0.lora_A"], zero)
    assert row["total_norm_ratio"] is None and row["cancellation_ratio"] is None


def test_hard_gate_prevents_update_and_restores_hooks(tmp_path):
    engine = CPUEngine(torch.float64)
    original = engine.forward_backward_batch
    def corrupt(data, loss_function, forward_only=False):
        output = original(data, loss_function, forward_only)
        if isinstance(loss_function, partial):
            next(engine.module.parameters()).grad.add_(1)
        return output
    engine.forward_backward_batch = corrupt
    diag = GradientDiagnostics(engine, tmp_path / "diag.jsonl")
    diag.strict_geometry = False
    with pytest.raises(RuntimeError, match="gate failed"):
        with diag.hooks():
            engine.train_batch(batch(torch.float64), loss_fn())
    assert engine.calls == 0
    assert engine.forward_backward_batch is corrupt


def test_warn_gate_records_and_continues(tmp_path):
    engine = CPUEngine(torch.float64)
    original = engine.forward_backward_batch
    def corrupt(data, loss_function, forward_only=False):
        output = original(data, loss_function, forward_only)
        if isinstance(loss_function, partial):
            next(engine.module.parameters()).grad.add_(1)
        return output
    engine.forward_backward_batch = corrupt
    diag = GradientDiagnostics(engine, tmp_path / "diag.jsonl", gate="warn")
    diag.strict_geometry = False
    with diag.hooks():
        engine.train_batch(batch(torch.float64), loss_fn())
    assert engine.calls == 1
    row = json.loads(diag.path.read_text())
    assert row["gate_mode"] == "warn" and not row["decomposition_pass"]
    # The corruption hits repeat and actual joint identically (both run the
    # partial), so the noise-floor readout separates it from the components.
    assert row["joint_repeat_relative_error"] == 0
    assert row["decomposition_relative_error"] > row["decomposition_ceiling"]


def test_real_dispatch_iterator(monkeypatch):
    from verl.single_controller.base.decorator import dispatch_nd_compute_dataproto
    from verl.single_controller.base.worker_group import WorkerGroup
    import verl.utils.ray_utils as ray_utils
    # Only Ray object-store transport is replaced; splitting and rank mapping are real.
    monkeypatch.setattr(ray_utils, "parallel_put", lambda values, **kw: values)
    group = object.__new__(WorkerGroup)
    group._workers = [None] * 8
    td = TensorDict({"gradient_role": torch.cat((torch.zeros(160), torch.ones(160))),
                     "row_id": torch.arange(320)}, batch_size=[320])
    args, _ = dispatch_nd_compute_dataproto(list(range(8)), 8, group, td)
    shards = args[0]
    iterators = [list(tu.make_iterator(x, 10, 1, seed=42+r, dataloader_kwargs={"shuffle": False}))
                 for r, x in enumerate(shards)]
    assert all(len(it) == 4 for it in iterators)
    for update in range(4):
        roles = torch.cat([it[update]["gradient_role"] for it in iterators])
        assert (roles == 0).sum() == (roles == 1).sum() == 40
        for rank, it in enumerate(iterators):
            assert (it[update]["gradient_role"] == (rank >= 4)).all()
            assert torch.equal(it[update]["row_id"], torch.arange(rank*40+update*10, rank*40+update*10+10))


def _gloo(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    torch.manual_seed(8)
    full = [torch.randn(12, dtype=torch.float64) for _ in range(4)]
    full += [sum(full), sum(full)]
    shards = [[v.chunk(2)[rank]] for v in full]
    stats = shard_statistics(["layers.0.lora_A"], shards)
    if rank == 0:
        with open(output, "w") as f:
            json.dump(stats, f)
    dist.destroy_process_group()


def test_gloo_shards_match_single_process(tmp_path):
    mp.spawn(_gloo, args=(str(tmp_path / "rendezvous"), str(tmp_path / "result.json")), nprocs=2, join=True)
    torch.manual_seed(8)
    full = [torch.randn(12, dtype=torch.float64) for _ in range(4)]
    full += [sum(full), sum(full)]
    expected = shard_statistics(["layers.0.lora_A"], [[v] for v in full])
    actual = json.loads((tmp_path / "result.json").read_text())
    for key, value in expected.items():
        if isinstance(value, (float, int)):
            assert actual[key] == pytest.approx(value, abs=1e-14)


def test_actual_worker_loop_and_scheduler(tmp_path):
    from verl.workers.engine_workers import TrainingWorker
    from video_azr.experiments.gradient_diagnostics_worker import DiagnosticTrainingWorker
    def worker(cls, engine):
        w = object.__new__(cls)
        w.engine = engine
        w.loss_fn = loss_fn()
        w.model_config = {}
        w.engine_config = SimpleNamespace(forward_only=False, use_dynamic_bsz=False,
                                         max_token_len_per_gpu=100, micro_batch_size_per_gpu=8,
                                         use_fused_kernels=False)
        w.profiler = SimpleNamespace(rank=0, check_enable=lambda: False, step=lambda: None)
        w._postprocess_output = lambda output, **kw: tu.get_tensordict(
            tensor_dict={}, non_tensor_dict={"metrics": output["metrics"]})
        engine.train_mode = lambda **kw: nullcontext()
        engine.get_data_parallel_size = lambda: 1
        engine.get_data_parallel_rank = lambda: 0
        engine.scheduler = torch.optim.lr_scheduler.StepLR(engine.optimizer, step_size=1, gamma=.9)
        engine.lr_scheduler_step = lambda: (engine.scheduler.step() or engine.scheduler.get_last_lr()[0])
        if cls is DiagnosticTrainingWorker:
            w.gradient_diagnostics = GradientDiagnostics(engine, tmp_path / "worker.jsonl")
            w.gradient_diagnostics.strict_geometry = False
        return w
    torch.manual_seed(9)
    off = CPUEngine(torch.float64)
    on = copy.deepcopy(off)
    data = torch.cat([batch(torch.float64) for _ in range(4)])
    tu.assign_non_tensor(data, mini_batch_size=8, epochs=1, seed=42,
                         dataloader_kwargs={"shuffle": False}, global_token_num=None)
    a, b = worker(TrainingWorker, off), worker(DiagnosticTrainingWorker, on)
    initial = rng_snapshot()
    a.train_mini_batch(data.clone())
    final = rng_snapshot()
    restore_rng(initial)
    b.train_mini_batch(data.clone())
    assert_equal(off.joint, on.joint)
    assert_equal(off.module.state_dict(), on.module.state_dict())
    assert_equal(off.optimizer.state_dict(), on.optimizer.state_dict())
    assert_equal(off.scheduler.state_dict(), on.scheduler.state_dict())
    assert_equal(final, rng_snapshot())
    assert on.scheduler.last_epoch == 1
    assert off.calls == on.calls == 4
    assert on.backward_calls == 24


@pytest.mark.parametrize("dtype,ceiling", [(torch.float64, 1e-10), (torch.float32, 1e-5)])
def test_two_role_loss_decomposition(dtype, ceiling):
    torch.manual_seed(11)
    model = TinyLoRA(dtype)
    data = [batch(dtype, role) for role in (0, 1)]
    for td in data:
        tu.assign_non_tensor(td, batch_num_tokens=40, dp_size=1, global_batch_size=16)
    initial = rng_snapshot()
    def gradient(fn):
        restore_rng(initial)
        model.zero_grad()
        # This is the single-process reference to role-pure distributed numerators.
        sum(fn(model_output=model(td), data=td)[0] for td in data).backward()
        return [p.grad.clone() for p in model.parameters()]
    joint = gradient(loss_fn())
    repeat = gradient(loss_fn())
    parts = [gradient(component_loss(loss_fn(), r, c)) for r, c in
             ((0, "pg"), (0, "ent"), (1, "pg"), (1, "ent"))]
    result = shard_statistics(["layers.0.lora_A", "layers.0.lora_B"], [*parts, repeat, joint])
    assert result["decomposition_relative_error"] <= ceiling
    assert result["joint_repeat_relative_error"] == 0
    assert result["P_total_norm"] > 0 and result["S_total_norm"] > 0
    assert result["total_cosine"] is not None
