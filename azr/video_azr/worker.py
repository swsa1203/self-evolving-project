"""verl 워커 서브클래스 — 학습 도중 LoRA 어댑터만 저장·주입하는 메서드를 더한다.

출처: uroboros src/train/engine.py SelfPlayActorRolloutRefWorker(export_adapter / import_adapter)
@ e229fa7. 벤더 verl 은 수정하지 않는다.

왜 있는가: verl 의 `save_checkpoint` 는 FSDP 샤드 전체(2B 기준 8.2 GB × 스텝 수)를 쓴다.
학습이 base 를 건드리지 않으므로 남길 정보는 LoRA 텐서 35 MB 뿐이고, 지금까지는 런이 끝난 뒤
`azr/scripts/eval/checkpoints_to_adapters.sh` 가 그 샤드를 NFS 에서 다시 읽어(건당 155초 중 141초가
읽기) 어댑터를 뽑고 원본을 지웠다. 여기서는 verl 이 `hf_model` 저장에 쓰는 것과 같은
`get_fsdp_full_state_dict`(rank0 에 CPU 로 수집)로 모은 뒤 `lora_` 키만 쓴다 — 비용은 전체
파라미터 수집 한 번(2B: 수 초).

산출물 형식은 `extract_verl_lora_adapter.py` 가 쓰는 것과 같다(vlm `lora_projector_loader`
format_version 3): `adapter_model.bin`(키에 `base_model.model.` 접두와 `.default.` 유지) +
`adapter_metadata.json`. 그래서 `eval_modirect.sh` / `eval_multi_adapter.sh` 가 그대로 읽는다.
system_prompt 는 넣지 않는다 — 추출 스크립트와 같은 이유로, 학습 프롬프트는 평가 프롬프트와 달라
필드를 채우면 로더가 불일치로 거부한다.

워커 그룹은 클래스의 `@register` 메서드를 훑어 바인딩하므로 서브클래스 메서드도
`trainer.actor_rollout_wg.export_adapter` 로 불린다. main_video_azr 가 role_worker_mapping 의
ActorRollout 을 이 클래스로 바꾼다(gradient_diagnostics 워커는 이 클래스를 상속한다).
"""
from __future__ import annotations

import json
import os

import torch
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.engine_workers import ActorRolloutRefWorker

#: extract_verl_lora_adapter.py 의 PEFT_KEY_PREFIX 와 같다. verl FSDP 모델의 state_dict 키는
#: `base_model.model.<모듈>.lora_A.default.weight` 꼴이고 어댑터 파일도 그 이름을 그대로 쓴다.
PEFT_KEY_PREFIX = "base_model.model."


def find_peft_config(module):
    """FSDP 래핑 안쪽의 PeftModel 설정. FSDP1 은 `_fsdp_wrapped_module` 아래, FSDP2 는 모듈 자체가 peft 모델이다."""
    for cand in (module, getattr(module, "_fsdp_wrapped_module", None)):
        cfg = getattr(cand, "peft_config", None) if cand is not None else None
        if cfg:
            return cfg["default"] if isinstance(cfg, dict) else cfg
    for m in module.modules():
        cfg = getattr(m, "peft_config", None)
        if cfg:
            return cfg["default"] if isinstance(cfg, dict) else cfg
    return None


def lora_tensors(state_dict: dict) -> dict:
    """`lora_` 키만. FSDP/checkpoint 래퍼 접두는 벗기고 `base_model.model.` 접두와 어댑터 이름
    (`.default.`)은 남긴다 — extract_verl_lora_adapter.py 가 쓰는 키 규약(vlm 로더의
    lora_parameter_names)과 같아야 두 경로의 산출물이 서로 바꿔 쓸 수 있다."""
    out = {}
    for k, v in state_dict.items():
        if ".lora_A." not in k and ".lora_B." not in k:
            continue
        name = _param_name(k)
        out[name] = v.detach().cpu().contiguous()
    return out


def _param_name(name: str) -> str:
    return name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")


def adapter_metadata(peft_config, tensors: dict, manifest: dict) -> dict:
    """`adapter_metadata.json`(format_version 3). extract_verl_lora_adapter.py 의 스키마와 필드 단위로 같다."""
    return {
        "format_version": 3,
        "model_family": manifest.get("model_family", ""),
        "model_path": manifest.get("model_path", ""),
        "trained_components": ["lora"],
        "projector_mode": "none",
        "lora_rank": int(peft_config.r),
        "lora_alpha": float(peft_config.lora_alpha),
        "lora_dropout": float(getattr(peft_config, "lora_dropout", 0.0) or 0.0),
        "projector_parameter_names": [],
        "lora_parameter_names": sorted(tensors),
        "trainable_parameter_count": int(sum(t.numel() for t in tensors.values())),
        # 로더가 읽지 않는 출처 기록. 추출 스크립트는 source_format=verl_fsdp2_actor 다.
        "source_checkpoint": manifest.get("source_checkpoint", ""),
        "source_format": "verl_inrun_export",
        "global_step": manifest.get("global_step"),
    }


def lora_key_map(state_dict_keys) -> dict[str, str]:
    """`import_adapter` 용: 어댑터 파일의 키 이름 -> 현재 state_dict 의 원래 키."""
    key_of: dict[str, str] = {}
    for k in state_dict_keys:
        if ".lora_A." not in k and ".lora_B." not in k:
            continue
        stripped = _param_name(k)
        if stripped in key_of:
            raise RuntimeError(f"lora 키 충돌: {stripped!r} ({key_of[stripped]!r} 와 {k!r})")
        key_of[stripped] = k
    return key_of


def validate_lora_import(key_of: dict[str, str], current_shapes: dict[str, tuple],
                         incoming_shapes: dict[str, tuple]) -> None:
    """어댑터(incoming)와 현재 모델의 lora 키 집합·shape 이 정확히 같은지. 일부만 조용히 심으면
    "어댑터를 썼다"는 착각으로 이후 분석이 오염되므로 하나라도 다르면 예외."""
    missing_here = sorted(set(incoming_shapes) - set(key_of))
    extra_here = sorted(set(key_of) - set(incoming_shapes))
    if missing_here or extra_here:
        raise RuntimeError(f"lora 키 집합이 다르다: 어댑터에만 {len(missing_here)}개(예 {missing_here[:3]}), "
                           f"현재 모델에만 {len(extra_here)}개(예 {extra_here[:3]})")
    mismatched = [(k, incoming_shapes[k], current_shapes[key_of[k]])
                  for k in incoming_shapes if incoming_shapes[k] != current_shapes[key_of[k]]]
    if mismatched:
        raise RuntimeError(f"lora shape 불일치 {len(mismatched)}개: {mismatched[:3]}")


def validate_lora_metadata(meta: dict, rank: int, alpha: float) -> None:
    if int(meta["lora_rank"]) != int(rank) or float(meta["lora_alpha"]) != float(alpha):
        raise RuntimeError(f"lora rank/alpha 불일치: 어댑터 {meta['lora_rank']}/{meta['lora_alpha']} "
                           f"vs 현재 모델 {rank}/{alpha}")


class AdapterActorRolloutRefWorker(ActorRolloutRefWorker):
    """ActorRolloutRefWorker + 어댑터 저장/주입. 학습 경로는 상속 그대로다."""

    def _engine_and_module(self):
        engine = self.actor.engine
        return engine, engine.module

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def export_adapter(self, local_path: str, manifest: dict | None = None) -> int:
        """어댑터를 vlm 형식으로 쓴다. 모든 랭크가 부른다(수집이 collective). 저장한 텐서 수를 rank0 이 돌려준다."""
        from verl.utils.fsdp_utils import get_fsdp_full_state_dict, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu

        engine, module = self._engine_and_module()
        offloaded = bool(getattr(engine, "_is_offload_param", False)) or next(module.parameters()).device.type == "cpu"
        if offloaded:
            load_fsdp_model_to_gpu(module)
        state_dict = get_fsdp_full_state_dict(module, offload_to_cpu=True, rank0_only=True)
        n = 0
        if torch.distributed.get_rank() == 0:
            peft_config = find_peft_config(module)
            if peft_config is None:
                raise RuntimeError("peft_config 를 찾지 못했다 — LoRA 모델이 아니다")
            tensors = lora_tensors(state_dict)
            if not tensors:
                raise RuntimeError("state dict 에 lora_ 키가 없다")
            os.makedirs(local_path, exist_ok=True)
            torch.save(tensors, os.path.join(local_path, "adapter_model.bin"))
            with open(os.path.join(local_path, "adapter_metadata.json"), "w", encoding="utf-8") as f:
                json.dump(adapter_metadata(peft_config, tensors, manifest or {}), f, indent=2, ensure_ascii=False)
            if manifest:
                with open(os.path.join(local_path, "manifest.json"), "w", encoding="utf-8") as f:
                    json.dump({**manifest, "n_tensors": len(tensors)}, f, indent=1, ensure_ascii=False)
            n = len(tensors)
            del tensors
        del state_dict
        torch.distributed.barrier()
        if offloaded:
            offload_fsdp_model_to_cpu(module)
        return n

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def import_adapter(self, local_path: str) -> int:
        """`export_adapter` 의 역방향: 어댑터(`adapter_model.bin`)의 LoRA 텐서를 지금 FSDP 모델에 심는다.
        base 가중치는 건드리지 않는다. `fsdp2_load_full_state_dict` 는 broadcast_from_rank0 라 rank0 의
        완전한 state dict 만 있으면 되고 다른 랭크는 빈 dict 를 넘긴다."""
        from verl.utils.fsdp_utils import (fsdp2_load_full_state_dict, get_fsdp_full_state_dict,
                                           load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu)

        engine, module = self._engine_and_module()
        offloaded = bool(getattr(engine, "_is_offload_param", False)) or next(module.parameters()).device.type == "cpu"
        if offloaded:
            load_fsdp_model_to_gpu(module)
        state_dict = get_fsdp_full_state_dict(module, offload_to_cpu=True, rank0_only=True)
        n = 0
        if torch.distributed.get_rank() == 0:
            peft_config = find_peft_config(module)
            if peft_config is None:
                raise RuntimeError("peft_config 를 찾지 못했다 — LoRA 모델이 아니다")
            key_of = lora_key_map(state_dict.keys())
            incoming = torch.load(os.path.join(local_path, "adapter_model.bin"), map_location="cpu", weights_only=True)
            validate_lora_import(key_of, {k: tuple(v.shape) for k, v in state_dict.items()},
                                 {k: tuple(v.shape) for k, v in incoming.items()})
            meta_path = os.path.join(local_path, "adapter_metadata.json")
            if os.path.exists(meta_path):
                with open(meta_path, encoding="utf-8") as f:
                    validate_lora_metadata(json.load(f), int(peft_config.r), float(peft_config.lora_alpha))
            for k, v in incoming.items():
                orig = key_of[k]
                state_dict[orig] = v.to(dtype=state_dict[orig].dtype)
            n = len(incoming)
            del incoming
        torch.distributed.barrier()
        fsdp2_load_full_state_dict(module, state_dict if torch.distributed.get_rank() == 0 else {}, None, None)
        del state_dict
        if offloaded:
            offload_fsdp_model_to_cpu(module)
        return n
