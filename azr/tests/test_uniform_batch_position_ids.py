"""실험 1 — 길이 균일 배치의 mRoPE position_ids 파손 최소 재현 (CPU).

verl 통합 엔진의 실제 함수를 실제 순서로 호출한다:

    driver  left_right_2_no_padding  ->  chunk_tensordict(dp)  ->  pickle 왕복(Ray 전송)
    worker  maybe_fix_3d_position_ids  ->  chunk_tensordict(micro)  ->  to_padded_tensor

세 조건을 비교한다.
    A. 길이 균일 배치 + 기존 코드           -> 전 행 파손이 기대값
    B. 길이 가변 배치 + 기존 코드           -> 정상
    C. 길이 균일 배치 + 기존 워크어라운드   -> 정상
       (solver_replay.install_uniform_batch_workaround()가 감싸는
        ray_trainer.left_right_2_no_padding 심볼을 그대로 호출)

행 i, 축 a의 position 값은 arange(L_i) + 1000*i + 100*a 로 두어 행·축이 서로
구분되게 한다. 파손되면 다른 행의 값이 보이므로 원인을 눈으로 확인할 수 있다.

    pytest azr/tests/test_uniform_batch_position_ids.py -s
"""

from __future__ import annotations

import pickle

import pytest
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.workers.utils import padding as P

WIDTH = 64


def make_batch(prompt_lens: list[int], resp_lens: list[int], width: int = WIDTH) -> TensorDict:
    """agent loop가 만드는 모양: prompt 좌패딩 + response 우패딩, position_ids (B, 4, W)."""
    B = len(prompt_lens)
    ids = torch.zeros(B, width, dtype=torch.long)
    attn = torch.zeros_like(ids)
    rm = torch.zeros_like(ids)
    pos = torch.zeros(B, 4, width, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompt_lens, resp_lens)):
        s = width - (p + r)
        attn[i, s:] = 1
        rm[i, s + p:] = 1
        ids[i, s:] = torch.arange(p + r) + 1
        for a in range(4):
            pos[i, a, s:] = torch.arange(p + r) + 1000 * i + 100 * a
    return TensorDict(
        {"input_ids": ids, "attention_mask": attn, "response_mask": rm, "position_ids": pos},
        batch_size=[B],
    )


def expected_rows(td: TensorDict) -> list[torch.Tensor]:
    return [td["position_ids"][i][:, td["attention_mask"][i].bool()] for i in range(td.batch_size[0])]


def run_pipeline(td: TensorDict, convert, dp: int, micro: int) -> dict:
    """driver 변환 -> dp 샤드 -> pickle -> worker 복원 -> micro 분할 -> to_padded.

    convert: driver 쪽 변환 함수 (padding.left_right_2_no_padding 또는 워크어라운드가
    감싼 ray_trainer.left_right_2_no_padding).
    """
    B = td.batch_size[0]
    exp = expected_rows(td)
    data = convert(td.clone())
    out = {"driver_ragged_idx": data["position_ids"]._ragged_idx}

    shards = tu.chunk_tensordict(data, dp)
    shards = [pickle.loads(pickle.dumps(s.contiguous().consolidate())) for s in shards]
    out["after_pickle_ragged_idx"] = shards[0]["position_ids"]._ragged_idx

    wrong_rows = 0
    wrong_elems = 0
    total_rows = 0
    first_bad = None
    final_rows: list[torch.Tensor] = []
    for si, sh in enumerate(shards):
        tu.maybe_fix_3d_position_ids(sh)
        if si == 0:
            out["after_fix_ragged_idx"] = sh["position_ids"]._ragged_idx
        mbs = tu.chunk_tensordict(sh, sh.batch_size[0] // micro)
        for mi, mb in enumerate(mbs):
            ids = mb["input_ids"]
            pid = mb["position_ids"]
            max_len = int(ids.offsets().diff().max().item())
            bs = mb.batch_size[0]
            padded = torch.nested.to_padded_tensor(pid, padding=0, output_size=(bs, 4, max_len))
            out.setdefault("padded_shapes", set()).add(tuple(padded.shape))
            for j in range(bs):
                row = si * (B // dp) + mi * micro + j
                L = exp[row].shape[1]
                got = padded[j, :, :L]
                final_rows.append(got)
                total_rows += 1
                # 파손은 값뿐 아니라 펼쳐진 모양(축 크기)까지 바꿀 수 있다.
                # 모양이 다르면 그 행 전체를 틀린 것으로 센다.
                if got.shape != exp[row].shape:
                    wrong_rows += 1
                    wrong_elems += exp[row].numel()
                    if first_bad is None:
                        first_bad = (row, exp[row][0, :6].tolist(),
                                     f"shape {tuple(got.shape)} != {tuple(exp[row].shape)}; "
                                     f"axis0[:6]={got[0, :6].tolist()}")
                    continue
                diff = (got != exp[row]).sum().item()
                if diff:
                    wrong_rows += 1
                    wrong_elems += diff
                    if first_bad is None:
                        first_bad = (row, exp[row][0, :6].tolist(), got[0, :6].tolist())
    out.update(
        wrong_rows=wrong_rows,
        total_rows=total_rows,
        wrong_elems=wrong_elems,
        first_bad=first_bad,
        final_rows=final_rows,
        expected_rows=exp,
    )
    return out


def report(name: str, r: dict) -> None:
    print(
        f"\n[{name}] driver ragged_idx={r['driver_ragged_idx']}  "
        f"after_pickle={r['after_pickle_ragged_idx']}  after_fix={r['after_fix_ragged_idx']}  "
        f"wrong rows={r['wrong_rows']}/{r['total_rows']}  wrong elems={r['wrong_elems']}  "
        f"padded shapes={sorted(r.get('padded_shapes', set()))}"
    )
    if r["first_bad"] is not None:
        row, e, g = r["first_bad"]
        print(f"    first bad row {row}: expected axis0[:6]={e}  got={g}")


UNIFORM = ([30] * 32, [2] * 32)
_rng = torch.Generator().manual_seed(0)
VARIABLE = (
    [int(x) for x in torch.randint(20, 31, (32,), generator=_rng)],
    [int(x) for x in torch.randint(2, 12, (32,), generator=_rng)],
)


def test_A_uniform_existing_code_is_corrupted():
    td = make_batch(*UNIFORM)
    r = run_pipeline(td, P.left_right_2_no_padding, dp=4, micro=4)
    report("A uniform + existing", r)
    assert r["driver_ragged_idx"] == 1, "균일 배치는 torch가 배치 축(1)을 ragged로 잡는다"
    assert r["after_fix_ragged_idx"] == 2, "worker가 _ragged_idx=2를 강제로 써 넣는다"
    assert r["wrong_rows"] > 0
    assert r["wrong_rows"] == r["total_rows"], "모든 행이 옆 행의 값을 받는다"


def test_B_variable_existing_code_is_correct():
    td = make_batch(*VARIABLE)
    r = run_pipeline(td, P.left_right_2_no_padding, dp=4, micro=4)
    report("B variable + existing", r)
    assert r["driver_ragged_idx"] == 2
    assert r["wrong_rows"] == 0
    for got, exp in zip(r["final_rows"], r["expected_rows"]):
        assert torch.equal(got, exp)


def test_C_uniform_with_existing_workaround_is_correct():
    import verl.trainer.ppo.ray_trainer as rt
    from video_azr import verl_patches as solver_replay   # install_uniform_batch_workaround 의 현재 자리

    solver_replay.install_uniform_batch_workaround()
    assert getattr(rt, "_replay_uniform_workaround", False)
    td = make_batch(*UNIFORM)
    r = run_pipeline(td, rt.left_right_2_no_padding, dp=4, micro=4)
    report("C uniform + workaround", r)
    assert r["driver_ragged_idx"] == 2, "워크어라운드가 길이 축 ragged로 재구성한다"
    assert r["after_fix_ragged_idx"] == 2
    assert r["wrong_rows"] == 0
    for got, exp in zip(r["final_rows"], r["expected_rows"]):
        assert torch.equal(got, exp)


@pytest.mark.parametrize("dp,micro", [(1, 32), (8, 4), (4, 1)])
def test_A_corruption_independent_of_sharding(dp, micro):
    """샤드/마이크로배치 기하와 무관하게 균일 배치는 깨진다 (5 GPU/8 GPU 런 모두 해당).

    CPU에서는 기하에 따라 조용한 파손 대신 RuntimeError(split_with_sizes /
    size mismatch)로 터지기도 한다 — 원 문서의 "CPU는 에러 또는 같은 파손".
    둘 다 '정상 아님'으로 센다. GPU는 조용한 파손이다(실험 2에서 확인).
    """
    td = make_batch(*UNIFORM)
    data = P.left_right_2_no_padding(td.clone())
    assert data["position_ids"]._ragged_idx == 1
    try:
        r = run_pipeline(td, P.left_right_2_no_padding, dp=dp, micro=micro)
    except RuntimeError as e:
        print(f"\n[A dp={dp} micro={micro}] RuntimeError: {str(e)[:100]}")
        return
    report(f"A dp={dp} micro={micro}", r)
    assert r["wrong_rows"] > 0


@pytest.mark.parametrize("dp,micro", [(1, 32), (8, 4), (4, 1)])
def test_C_workaround_independent_of_sharding(dp, micro):
    import verl.trainer.ppo.ray_trainer as rt
    from video_azr import verl_patches as solver_replay   # install_uniform_batch_workaround 의 현재 자리

    solver_replay.install_uniform_batch_workaround()
    td = make_batch(*UNIFORM)
    r = run_pipeline(td, rt.left_right_2_no_padding, dp=dp, micro=micro)
    assert r["driver_ragged_idx"] == 2
    assert r["wrong_rows"] == 0
