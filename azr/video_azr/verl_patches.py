"""벤더 verl 을 고치지 않고 드라이버 쪽에서 감싸는 패치. 저장소 규약: `azr/verl/` 은 수정하지 않는다.

지금은 하나다 — 길이가 균일한 배치에서 mRoPE position_ids 가 조용히 뒤섞이는 verl 버그의 우회
(`doc/verl-uniform-batch-position-ids.md`, `doc/result_analysis/2026-09-07_uniform_batch_position_ids_ab.md`).
트레이너가 `motion.uniform_batch_workaround`(기본 true)로 시작 시 설치한다. 2026-09-20 에
experiments/solver_replay.py 에서 여기로 옮겼다 — joint 경로가 기본으로 쓰는 것을 실험 모듈에 두지 않는다.
"""
from __future__ import annotations

import sys


def install_uniform_batch_workaround() -> None:
    """균일 seq 길이 배치의 mRoPE position_ids 레이아웃 정규화.

    원래 solver-only replay 전용이었는데(아래 실측), joint ARM2 도 solve 서브배치가 균일해지면 같은
    파손을 겪는 것이 2026-09-07 A/B 로 확인되어 `motion.uniform_batch_workaround`(기본 true)로 모든 런에 건다.

    solver-only 배치는 160행 전부 같은 프롬프트라 응답 길이까지 같아지면
    seq가 완전히 균일해진다. 그러면 driver의 left_right_2_no_padding이
    position_ids(행당 (4, L))를 ragged_idx=1(_values [B*4, L])로 만들고,
    worker의 CUDA unbind가 pytorch#153238(잘못된 차원 split)에 걸려
    `split_with_sizes ... sum exactly to L, got [4,4,...]`로 죽는다
    (잡 203996-203999 실측; verl은 chunk_tensordict에만 이 버그의 우회로를
    갖고 있고 index_select_tensor_dict에는 없다).

    joint ARM2는 propose 응답 길이가 제각각이라 항상 ragged_idx=2였고 이
    경로로 500+ step을 무사히 돌았다. 그래서 여기서는 driver 쪽 변환 직후
    ragged_idx=1로 만들어진 3D nested tensor를 값 동일하게 ragged_idx=2로
    재구성한다 — 수치 no-op, 레이아웃만 joint와 동일화. 벤더 verl은
    수정하지 않고(저장소 규약) ray_trainer가 import한 심볼만 replay 모드
    활성 시 감싼다.
    """
    import torch
    import verl.trainer.ppo.ray_trainer as rt
    from verl.utils.tensordict_utils import nested_tensor_from_tensor_list

    if getattr(rt, "_replay_uniform_workaround", False):
        return
    orig = rt.left_right_2_no_padding

    def _wrapped(data):
        data = orig(data)
        for key, val in list(data.items()):
            if (isinstance(val, torch.Tensor) and val.is_nested
                    and val.dim() == 3
                    and getattr(val, "_ragged_idx", None) == 1):
                data[key] = nested_tensor_from_tensor_list(
                    list(val.unbind()), ragged_idx=2)
        return data

    rt.left_right_2_no_padding = _wrapped
    rt._replay_uniform_workaround = True
    print("[verl-patch] uniform-batch position_ids 레이아웃 워크어라운드 "
          "설치 (ragged_idx 1 -> 2, 값 불변)", file=sys.stderr)


