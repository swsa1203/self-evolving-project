#!/usr/bin/env python3
"""
Extract a LoRA-only adapter from a verl FSDP2 sharded actor checkpoint.

verl(video-AZR)의 actor 체크포인트는 PEFT로 감싼 모델 전체를 rank별
DTensor 샤드로 저장한다:

    global_step_<N>/actor/
        fsdp_config.json                      # {"FSDP_version": 2, "world_size": 5}
        model_world_size_5_rank_{0..4}.pt     # DTensor 샤드 (fp32), base+LoRA 전부
        huggingface/                          # config/tokenizer만 (가중치 없음)

이 스크립트는 그중 LoRA 텐서(.lora_A./.lora_B.)만 rank 순서대로 gather해
src/models/lora_projector_loader.py가 읽는 어댑터 체크포인트로 떨군다:

    <output-dir>/
        adapter_model.bin        # LoRA 텐서만
        adapter_metadata.json    # format_version 3, trained_components=["lora"]

즉 산출물은 configs/eval_lora_only/<model>_lora_only.yaml의 adapter_path에
그대로 꽂을 수 있는 VARIANT=lora_only 체크포인트다. base 가중치는 복사하지
않는다 — 학습이 base를 건드리지 않았다는 전제이며, --verify-base-samples가
그 전제를 실제로 확인한다.

실행 환경 (중요)
---------------
샤드는 torch 2.10으로 저장돼 pickle이 torch.distributed._mesh_layout을
참조한다. 평가용 qwen3vl 환경(torch 2.5.1)에서는 unpickle 자체가
ModuleNotFoundError로 실패하므로, **추출은 학습 쪽 환경으로 돌려야 한다**:

    /data/lwi2765/anaconda3/envs/videoazr/bin/python azr/scripts/eval/extract_verl_lora_adapter.py ...

산출물(adapter_model.bin)은 평범한 str->Tensor dict이므로 이후 평가는
qwen3vl 환경에서 그대로 읽힌다.

Examples
--------
# 1) main_2b_video / global_step_100 추출
/data/lwi2765/anaconda3/envs/videoazr/bin/python azr/scripts/eval/extract_verl_lora_adapter.py

# 2) 무결성 검사만 (파일을 쓰지 않는다)
/data/lwi2765/anaconda3/envs/videoazr/bin/python azr/scripts/eval/extract_verl_lora_adapter.py \
    --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

DEFAULT_CHECKPOINT_DIR = Path("/data/lwi2765/repos/motion-understanding/videomaze/azr/checkpoints/arm2-structure/global_step_500/actor")
DEFAULT_OUTPUT_DIR = Path("/data/taesoo270/project/MPU/vlm/checkpoints/qwen3vl_2b_videoazr/checkpoint-step-000500")
DEFAULT_BASE_MODEL_PATH = Path("/data/taesoo270/project/MPU/vlm/checkpoints/Qwen3-VL-2B-Instruct")
DEFAULT_MODEL_FAMILY = "qwen3vl"
DEFAULT_DTYPE = "bfloat16"
DEFAULT_LORA_DROPOUT = 0.0
DEFAULT_VERIFY_SAMPLES = 16
PEFT_KEY_PREFIX = "base_model.model."
DTYPE_CHOICES: Dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

class ExtractError(RuntimeError):
    """Raised when the verl checkpoint cannot be turned into an adapter."""


# --------------------------------------------------------------------------
# DTensor
# --------------------------------------------------------------------------


def _import_dtensor():
    """
    DTensor 심볼을 가져온다.

    샤드 pickle이 torch.distributed._mesh_layout을 참조하므로 구버전
    torch에서는 여기가 아니라 torch.load에서 죽는다. 그래도 import 단계에서
    먼저 확인해 두면 8GB를 읽기 전에 환경 문제를 알 수 있다.
    """
    try:
        from torch.distributed.tensor import DTensor, Replicate, Shard
    except ImportError as error:  # torch < 2.5
        raise ExtractError(
            "torch.distributed.tensor is unavailable "
            f"(torch={torch.__version__}). verl FSDP2 shards were saved "
            "with torch 2.10; run this script with the training env "
            "(/data/lwi2765/anaconda3/envs/videoazr/bin/python)."
        ) from error

    return DTensor, Replicate, Shard


# --------------------------------------------------------------------------
# checkpoint layout
# --------------------------------------------------------------------------


def _read_world_size(checkpoint_dir: Path) -> int:
    path = checkpoint_dir / "fsdp_config.json"

    if not path.is_file():
        raise ExtractError(f"Missing FSDP config: {path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ExtractError(f"Invalid FSDP config JSON: {path}") from error

    world_size = config.get("world_size")

    if not isinstance(world_size, int) or world_size <= 0:
        raise ExtractError(
            f"fsdp_config.json has no positive 'world_size': {config!r}"
        )

    return world_size


def _read_train_meta(checkpoint_dir: Path) -> Dict[str, Any]:
    """
    lora_train_meta.json은 verl이 남기는 {"r", "lora_alpha", "task_type"}이다.
    없는 체크포인트도 있으므로 없으면 빈 dict를 돌려주고, alpha는 CLI에서
    받는다.
    """
    path = checkpoint_dir / "lora_train_meta.json"

    if not path.is_file():
        return {}

    try:
        with path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ExtractError(f"Invalid lora_train_meta.json: {path}") from error

    if not isinstance(meta, dict):
        raise ExtractError(f"lora_train_meta.json root must be an object: {path}")

    return meta


def _shard_path(checkpoint_dir: Path, world_size: int, rank: int) -> Path:
    path = checkpoint_dir / f"model_world_size_{world_size}_rank_{rank}.pt"

    if not path.is_file():
        raise ExtractError(f"Missing FSDP shard: {path}")

    return path


def _load_shard(path: Path) -> Dict[str, Any]:
    # weights_only=False가 필수다: 샤드는 순수 텐서가 아니라 DTensor
    # (DeviceMesh + Placement를 함께 pickle한 객체)를 담고 있다. 읽는 대상은
    # 같은 클러스터에서 우리가 돌린 학습 산출물이다.
    try:
        state_dict = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
    except Exception as error:
        raise ExtractError(
            f"Unable to read FSDP shard {path}: {error}. "
            "If this is ModuleNotFoundError: torch.distributed._mesh_layout, "
            "the shard needs torch >= 2.10 — use the videoazr env."
        ) from error

    if not isinstance(state_dict, dict) or not state_dict:
        raise ExtractError(f"Shard did not contain a non-empty dict: {path}")

    return state_dict


# --------------------------------------------------------------------------
# LoRA key handling  (lora_projector_loader.py의 규약을 그대로 따른다)
# --------------------------------------------------------------------------


def _is_lora_key(name: str) -> bool:
    return ".lora_A." in name or ".lora_B." in name


def _lora_module_path(parameter_key: str) -> str:
    """
    LoRA 파라미터 키 → base 모델 기준 모듈 full path.

    "base_model.model.model.language_model.layers.0.self_attn.q_proj
     .lora_A.default.weight"
        → "model.language_model.layers.0.self_attn.q_proj"
    """
    for marker in (".lora_A.", ".lora_B."):
        if marker in parameter_key:
            module_path = parameter_key.split(marker, 1)[0]
            break
    else:
        raise ExtractError(f"Not a LoRA parameter key: {parameter_key}")

    if module_path.startswith(PEFT_KEY_PREFIX):
        module_path = module_path[len(PEFT_KEY_PREFIX):]

    return module_path


def _base_key(parameter_key: str) -> str:
    """PEFT 프리픽스를 벗겨 base 모델 state_dict 키로 되돌린다."""
    if parameter_key.startswith(PEFT_KEY_PREFIX):
        return parameter_key[len(PEFT_KEY_PREFIX):]

    return parameter_key


# --------------------------------------------------------------------------
# shard gather
# --------------------------------------------------------------------------


def _describe_shard_metadata(
    shard: Dict[str, Any],
    keys: List[str],
) -> Dict[str, Tuple[Any, Tuple[int, ...]]]:
    """
    rank 0 샤드에서 키별 (placements, global shape)를 뽑는다.

    placements가 None이면 DTensor가 아닌 평범한 텐서(모든 rank 동일)라는
    뜻이며, 이 경우 rank 0 값을 그대로 쓴다.
    """
    DTensor, _Replicate, _Shard = _import_dtensor()

    described: Dict[str, Tuple[Any, Tuple[int, ...]]] = {}

    for key in keys:
        value = shard[key]

        if isinstance(value, DTensor):
            mesh_dim_names = value.device_mesh.mesh_dim_names

            # verl의 FSDPModelMerger와 같은 범위만 지원한다. ("ddp","fsdp")
            # 2-D 메시나 TP가 섞인 체크포인트는 여기서 즉시 실패해야 한다 —
            # 조용히 rank 순서로 이어붙이면 가중치가 뒤섞인다.
            if mesh_dim_names != ("fsdp",):
                raise ExtractError(
                    f"Unsupported device mesh {mesh_dim_names} for key {key}. "
                    "Only a 1-D ('fsdp',) mesh is handled; use "
                    "verl.model_merger for FSDP+DDP/TP checkpoints."
                )

            placements = tuple(value.placements)

            if len(placements) != 1:
                raise ExtractError(
                    f"Expected exactly one placement for key {key}, "
                    f"got {placements}."
                )

            described[key] = (placements[0], tuple(value.shape))
        elif torch.is_tensor(value):
            described[key] = (None, tuple(value.shape))
        else:
            raise ExtractError(
                f"Checkpoint entry {key} is neither DTensor nor Tensor: "
                f"{type(value)}"
            )

    return described


def _local_tensor(value: Any) -> torch.Tensor:
    DTensor, _Replicate, _Shard = _import_dtensor()

    if isinstance(value, DTensor):
        return value.to_local()

    if torch.is_tensor(value):
        return value

    raise ExtractError(
        f"Cannot take a local tensor from {type(value)}."
    )


def _gather_selected(
    checkpoint_dir: Path,
    world_size: int,
    select_keys: List[str],
    described: Dict[str, Tuple[Any, Tuple[int, ...]]],
    rank_zero_shard: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    """
    선택한 키만 rank 0..world_size-1에서 모아 full tensor로 합친다.

    샤드는 rank 하나씩 열고 필요한 키만 clone한 뒤 즉시 버린다 — 5개를
    동시에 들고 있으면 8.6GB가 상주하지만, 이 방식이면 피크가 샤드 하나
    (~1.7GB, mmap이라 실제로는 그보다 작다)에 머문다.
    """
    _DTensor, Replicate, Shard = _import_dtensor()

    per_rank: Dict[str, List[torch.Tensor]] = {key: [] for key in select_keys}

    for rank in range(world_size):
        shard = (
            rank_zero_shard
            if rank == 0
            else _load_shard(_shard_path(checkpoint_dir, world_size, rank))
        )

        missing = [key for key in select_keys if key not in shard]

        if missing:
            raise ExtractError(
                f"rank {rank} shard is missing {len(missing)} key(s) present "
                f"in rank 0; e.g. {missing[:3]}"
            )

        for key in select_keys:
            # mmap된 storage를 참조만 하면 샤드를 버려도 파일이 살아 있으므로
            # 문제는 없지만, clone해서 소유권을 끊어야 메모리 회수 시점이
            # 예측 가능해진다.
            per_rank[key].append(_local_tensor(shard[key]).clone())

        del shard

    merged: Dict[str, torch.Tensor] = {}

    for key in select_keys:
        placement, global_shape = described[key]
        shards = per_rank[key]

        if placement is None or isinstance(placement, Replicate):
            tensor = shards[0]
        elif isinstance(placement, Shard):
            tensor = torch.cat(shards, dim=placement.dim).contiguous()
        else:
            raise ExtractError(
                f"Unsupported placement {placement} for key {key}."
            )

        # 합친 결과가 DTensor가 알려준 전역 shape과 다르면 샤드 순서나
        # 패딩 가정이 틀린 것이다. 조용히 넘기면 어댑터가 통째로 오염된다.
        if tuple(tensor.shape) != global_shape:
            raise ExtractError(
                f"Merged shape mismatch for {key}: "
                f"got {tuple(tensor.shape)}, expected {global_shape}."
            )

        merged[key] = tensor

    return merged


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def _infer_lora_rank(lora_state: Dict[str, torch.Tensor]) -> int:
    ranks = {
        int(tensor.shape[0])
        for name, tensor in lora_state.items()
        if ".lora_A." in name
    }

    if len(ranks) != 1:
        raise ExtractError(
            f"LoRA rank must be uniform; found ranks={sorted(ranks)}"
        )

    rank = ranks.pop()

    if rank <= 0:
        raise ExtractError(f"Invalid LoRA rank: {rank}")

    return rank


def _assert_paired_lora_tensors(lora_state: Dict[str, torch.Tensor]) -> None:
    """
    모든 모듈이 lora_A / lora_B 짝을 갖추었는지 본다.

    한쪽만 있으면 PEFT 주입 뒤 strict 로드가 통과하더라도 그 모듈은
    학습된 델타를 잃는다 — 평가 시점이 아니라 여기서 잡아야 한다.
    """
    seen: Dict[str, set] = {}

    for key in lora_state:
        module_path = _lora_module_path(key)
        side = "A" if ".lora_A." in key else "B"
        seen.setdefault(module_path, set()).add(side)

    unpaired = sorted(
        module for module, sides in seen.items() if sides != {"A", "B"}
    )

    if unpaired:
        raise ExtractError(
            f"{len(unpaired)} LoRA module(s) lack an A/B pair; "
            f"e.g. {unpaired[:5]}"
        )


def _read_base_state_keys(base_model_path: Path) -> Dict[str, Path]:
    """
    base 체크포인트의 safetensors 키 → 그 키가 든 파일.

    가중치를 읽지 않고 헤더만 훑으므로 2B든 8B든 비용이 같다.
    """
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise ExtractError(
            "safetensors is required for base-model verification. "
            "Pass --verify-base-samples 0 --skip-target-check to skip it."
        ) from error

    shard_paths = sorted(base_model_path.glob("*.safetensors"))

    if not shard_paths:
        raise ExtractError(
            f"No *.safetensors found in base model dir: {base_model_path}"
        )

    key_to_path: Dict[str, Path] = {}

    for path in shard_paths:
        with safe_open(str(path), framework="pt") as handle:
            for key in handle.keys():
                key_to_path[key] = path

    return key_to_path


def _read_base_tensor(path: Path, key: str) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        return handle.get_tensor(key)


def _check_lora_targets_exist(
    module_paths: List[str],
    base_keys: Dict[str, Path],
) -> None:
    """
    LoRA를 붙일 모듈이 base 모델에 실제로 있는지 확인한다.

    lora_projector_loader가 로드 시점에 하는 검사(named_modules의 nn.Linear
    존재)와 같은 목적이며, 여기서는 모델을 올리지 않고 state_dict 키로 본다.
    """
    absent = sorted(
        module
        for module in module_paths
        if f"{module}.weight" not in base_keys
    )

    if absent:
        raise ExtractError(
            "LoRA target modules do not exist in the base model "
            f"({len(absent)} of {len(module_paths)}); e.g. {absent[:5]}. "
            "This usually means the wrong --base-model-path."
        )


def _select_verification_keys(
    described: Dict[str, Tuple[Any, Tuple[int, ...]]],
    base_keys: Dict[str, Path],
    sample_count: int,
) -> List[str]:
    """
    base와 대조할 non-LoRA 키를 결정적으로 고른다.

    난수를 쓰지 않는 이유는 재실행 시 같은 표본을 봐야 결과를 비교할 수
    있어서다. 정렬된 목록을 균등 간격으로 훑어 vision / language 양쪽이
    골고루 섞이게 한다.
    """
    candidates = sorted(
        key
        for key in described
        if not _is_lora_key(key) and _base_key(key) in base_keys
    )

    if not candidates or sample_count <= 0:
        return []

    if sample_count >= len(candidates):
        return candidates

    step = len(candidates) / sample_count

    return [candidates[int(index * step)] for index in range(sample_count)]


def _verify_base_unchanged(
    sampled: Dict[str, torch.Tensor],
    base_keys: Dict[str, Path],
) -> None:
    """
    표본으로 뽑은 non-LoRA 텐서가 base와 비트 단위로 같은지 본다.

    LoRA-only 추출은 "학습이 base를 건드리지 않았다"에 전적으로 기댄다.
    verl 체크포인트는 base를 fp32로 올려 저장하므로 base dtype으로 되돌린
    뒤 비교한다 (bf16 -> fp32 -> bf16은 손실이 없다).
    """
    mismatched: List[str] = []

    for key in sorted(sampled):
        expected = _read_base_tensor(base_keys[_base_key(key)], _base_key(key))
        actual = sampled[key].to(expected.dtype)

        if actual.shape != expected.shape or not torch.equal(actual, expected):
            mismatched.append(key)

    if mismatched:
        raise ExtractError(
            f"{len(mismatched)} sampled base tensor(s) differ from "
            f"--base-model-path; e.g. {mismatched[:5]}. The run did not train "
            "LoRA only, so a LoRA-only adapter would silently drop those "
            "updates. Use verl.model_merger + MODE=vanilla instead."
        )


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------


def _build_metadata(
    *,
    lora_state: Dict[str, torch.Tensor],
    model_family: str,
    base_model_path: Path,
    lora_rank: int,
    lora_alpha: float,
    lora_dropout: float,
    system_prompt: str | None,
    source_checkpoint: Path,
) -> Dict[str, Any]:
    """
    src/training/checkpoint.py가 쓰는 format_version 3 스키마를 그대로 만든다.

    system_prompt는 기본적으로 넣지 않는다. verl self-play RL은 평가 벤치마크와
    다른 프롬프트로 돌았고, 필드를 채우면 lora_projector_loader가 프롬프트
    불일치로 로드를 거부한다. 필드가 없으면 그 검사는 건너뛴다 — 대신 학습
    프롬프트와 평가 프롬프트가 다르다는 사실은 결과 해석에서 감안해야 한다.
    """
    metadata: Dict[str, Any] = {
        "format_version": 3,
        "model_family": model_family,
        "model_path": str(base_model_path),
        "trained_components": ["lora"],
        "projector_mode": "none",
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "projector_parameter_names": [],
        "lora_parameter_names": sorted(lora_state),
        "trainable_parameter_count": sum(
            tensor.numel() for tensor in lora_state.values()
        ),
        # 아래 두 필드는 로더가 읽지 않는다. 산출물만 보고 출처를 되짚기
        # 위한 기록이다.
        "source_checkpoint": str(source_checkpoint),
        "source_format": "verl_fsdp2_actor",
    }

    if system_prompt is not None:
        metadata["system_prompt"] = system_prompt

    return metadata


def _write_outputs(
    output_dir: Path,
    lora_state: Dict[str, torch.Tensor],
    metadata: Dict[str, Any],
    overwrite: bool,
) -> None:
    adapter_path = output_dir / "adapter_model.bin"
    metadata_path = output_dir / "adapter_metadata.json"
    projector_path = output_dir / "projector_state.pt"

    existing = [path for path in (adapter_path, metadata_path) if path.exists()]

    if existing and not overwrite:
        raise ExtractError(
            f"Output already exists: {[str(path) for path in existing]}. "
            "Pass --overwrite to replace it."
        )

    # trained_components가 ["lora"]인데 projector_state.pt가 남아 있으면
    # 로더가 "선언과 파일이 어긋난 checkpoint"로 판단해 거부한다. 이전
    # 산출물이 남아 있을 수 있는 자리라 미리 확인한다.
    if projector_path.exists():
        raise ExtractError(
            f"A stale {projector_path} would make this LoRA-only checkpoint "
            "unloadable. Remove it first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(lora_state, adapter_path)

    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Gather LoRA tensors from a verl FSDP2 actor checkpoint into a "
            "lora_only adapter checkpoint."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint-dir",
        default=DEFAULT_CHECKPOINT_DIR,
        help="verl actor directory (…/global_step_<N>/actor).",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Adapter checkpoint directory to create.",
    )
    parser.add_argument(
        "--base-model-path",
        default=DEFAULT_BASE_MODEL_PATH,
        help=(
            "Base model the adapter is evaluated on top of. Recorded in "
            "metadata and used for verification. "
            f"(default: {DEFAULT_BASE_MODEL_PATH})"
        ),
    )
    parser.add_argument(
        "--model-family",
        default=DEFAULT_MODEL_FAMILY,
        help=(
            "Adapter family written to metadata: qwen3vl | qwen35 | internvl. "
            f"(default: {DEFAULT_MODEL_FAMILY})"
        ),
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=32,
        help=(
            "LoRA alpha. Defaults to lora_train_meta.json's 'lora_alpha'; "
            "required when that file is absent."
        ),
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=DEFAULT_LORA_DROPOUT,
        help=(
            "Recorded for provenance only — evaluation loads with "
            f"inference_mode. (default: {DEFAULT_LORA_DROPOUT})"
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(DTYPE_CHOICES),
        default=DEFAULT_DTYPE,
        help=(
            "Stored tensor dtype. bfloat16 matches what src/training writes "
            f"and what evaluation runs in. (default: {DEFAULT_DTYPE})"
        ),
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help=(
            "Write 'system_prompt' into metadata. Omit it (the default) "
            "unless the run really used the benchmark prompt — the loader "
            "aborts evaluation on a mismatch."
        ),
    )
    parser.add_argument(
        "--verify-base-samples",
        type=int,
        default=DEFAULT_VERIFY_SAMPLES,
        help=(
            "How many non-LoRA tensors to compare bit-for-bit against "
            "--base-model-path, proving the run trained LoRA only. "
            f"0 disables. (default: {DEFAULT_VERIFY_SAMPLES})"
        ),
    )
    parser.add_argument(
        "--skip-target-check",
        action="store_true",
        help=(
            "Do not check that LoRA target modules exist in the base model. "
            "Only for a base checkpoint this host cannot read."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing adapter checkpoint in --output-dir.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run every check and print the summary, but write no files.",
    )

    return parser.parse_args(argv)


def _resolve_lora_alpha(
    cli_alpha: float | None,
    train_meta: Dict[str, Any],
) -> float:
    """
    alpha는 조용한 폴백 없이 해석한다.

    학습 스케일(alpha/rank)과 다른 값으로 평가되면 대상이 학습된 모델과
    달라지는데도 에러가 나지 않기 때문이다 — lora_projector_loader가 같은
    이유로 alpha를 명시적으로만 받는다.
    """
    meta_alpha = train_meta.get("lora_alpha")

    if cli_alpha is not None and meta_alpha is not None:
        if float(cli_alpha) != float(meta_alpha):
            raise ExtractError(
                f"--lora-alpha={cli_alpha} contradicts "
                f"lora_train_meta.json's lora_alpha={meta_alpha}."
            )

    alpha = cli_alpha if cli_alpha is not None else meta_alpha

    if alpha is None:
        raise ExtractError(
            "lora_alpha is unknown: lora_train_meta.json is absent or has no "
            "'lora_alpha'. Pass --lora-alpha explicitly."
        )

    alpha = float(alpha)

    if alpha <= 0:
        raise ExtractError(f"lora_alpha must be positive, got {alpha}.")

    return alpha


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv)

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    base_model_path = Path(args.base_model_path).expanduser().resolve()

    if not checkpoint_dir.is_dir():
        raise ExtractError(
            f"Checkpoint directory does not exist: {checkpoint_dir}"
        )

    _import_dtensor()

    world_size = _read_world_size(checkpoint_dir)
    train_meta = _read_train_meta(checkpoint_dir)
    lora_alpha = _resolve_lora_alpha(args.lora_alpha, train_meta)
    store_dtype = DTYPE_CHOICES[args.dtype]

    print(
        f"[extract] source={checkpoint_dir}\n"
        f"[extract] world_size={world_size} "
        f"train_meta={train_meta or '(absent)'}"
    )

    rank_zero_shard = _load_shard(_shard_path(checkpoint_dir, world_size, 0))

    all_keys = list(rank_zero_shard.keys())
    lora_keys = sorted(key for key in all_keys if _is_lora_key(key))

    if not lora_keys:
        raise ExtractError(
            f"No '.lora_A.'/'.lora_B.' tensors in {checkpoint_dir}. "
            "This looks like a full-finetune run — merge it with "
            "verl.model_merger and evaluate as MODE=vanilla instead."
        )

    module_paths = sorted({_lora_module_path(key) for key in lora_keys})

    print(
        f"[extract] tensors={len(all_keys)} "
        f"lora={len(lora_keys)} modules={len(module_paths)}"
    )

    base_keys: Dict[str, Path] = {}
    needs_base = (not args.skip_target_check) or args.verify_base_samples > 0

    if needs_base:
        if not base_model_path.is_dir():
            raise ExtractError(
                f"Base model directory does not exist: {base_model_path}"
            )

        base_keys = _read_base_state_keys(base_model_path)
        print(
            f"[extract] base={base_model_path} tensors={len(base_keys)}"
        )

    if not args.skip_target_check:
        _check_lora_targets_exist(module_paths, base_keys)
        print("[extract] target-module check: OK")

    described = _describe_shard_metadata(rank_zero_shard, all_keys)

    verification_keys = _select_verification_keys(
        described=described,
        base_keys=base_keys,
        sample_count=args.verify_base_samples,
    )

    select_keys = lora_keys + verification_keys

    gathered = _gather_selected(
        checkpoint_dir=checkpoint_dir,
        world_size=world_size,
        select_keys=select_keys,
        described=described,
        rank_zero_shard=rank_zero_shard,
    )

    del rank_zero_shard

    if verification_keys:
        _verify_base_unchanged(
            sampled={key: gathered[key] for key in verification_keys},
            base_keys=base_keys,
        )
        print(
            "[extract] base-unchanged check: OK "
            f"({len(verification_keys)} tensors sampled)"
        )
    else:
        print("[extract] base-unchanged check: SKIPPED")

    lora_state = {
        key: gathered[key].to(store_dtype).contiguous()
        for key in lora_keys
    }

    _assert_paired_lora_tensors(lora_state)

    lora_rank = _infer_lora_rank(lora_state)
    meta_rank = train_meta.get("r")

    if meta_rank is not None and int(meta_rank) != lora_rank:
        raise ExtractError(
            f"LoRA rank mismatch: lora_train_meta.json r={meta_rank}, "
            f"tensor-inferred rank={lora_rank}."
        )

    metadata = _build_metadata(
        lora_state=lora_state,
        model_family=args.model_family,
        base_model_path=base_model_path,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=float(args.lora_dropout),
        system_prompt=args.system_prompt,
        source_checkpoint=checkpoint_dir,
    )

    print(
        f"[extract] rank={lora_rank} alpha={lora_alpha:g} "
        f"dtype={args.dtype} "
        f"params={metadata['trainable_parameter_count']:,}"
    )

    if args.dry_run:
        print(f"[extract] DRY-RUN: nothing written to {output_dir}")
        return 0

    _write_outputs(
        output_dir=output_dir,
        lora_state=lora_state,
        metadata=metadata,
        overwrite=args.overwrite,
    )

    print(
        f"[extract] wrote {output_dir}/adapter_model.bin "
        f"and adapter_metadata.json\n"
        f"[extract] point configs/eval_lora_only/"
        f"<model>_lora_only.yaml at:\n"
        f"    adapter_path: {output_dir}\n"
        f"    lora_alpha: {lora_alpha:g}"
    )

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ExtractError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
