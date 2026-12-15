# verl 새 엔진의 "길이 균일 배치" position_ids 파손 — 공유용 정리 (2026-09-07)

작성: taesoo270. 대상: videomaze / ARM2 파이프라인을 쓰는 팀원. 요약 한 줄:
**verl(0.8.0 pip, 0.9.0.dev Video-AZR vendored 모두)의 통합 엔진 경로는 배치의 모든 행이 토큰 수까지 같으면 Qwen3-VL 의
mRoPE position_ids 를 GPU 에서 에러 없이 뒤섞는다.** solver 배치처럼 "고정 프롬프트 + 글자 한 개 답" 이면 정확히 이 조건이고, 그 배치의
old log-prob 이 틀려 PPO ratio 가 clip 에 걸리며 **solver 의 정책 gradient 가 사실상 0** 이 된다. 지문은 스텝 1 의 `ppo_kl ≈ −4`.

## 1. 어디서 어떻게 깨지는가

새 엔진(`verl.workers.engine_workers.ActorRolloutRefWorker`)은 패딩된 배치를 드라이버에서 먼저 "패딩 없는" 모양으로 바꾼다.

1. 드라이버 `verl/workers/utils/padding.py::left_right_2_no_padding` — 행마다 attention_mask 로 유효 토큰만 잘라 position_ids 조각 `(4, L_i)` 를
   만들고 `torch.nested.as_nested_tensor(list, layout=jagged)` 로 묶는다.
2. Ray 가 TensorDict 를 pickle 해 워커로 보낸다.
3. 워커 `verl/utils/tensordict_utils.py::maybe_fix_3d_position_ids` — "pickle 뒤 ragged 인덱스가 깨진다" 는 tensordict 문제를 우회하려고
   `position_ids._ragged_idx = 2` 를 **강제로 써 넣는다**.
4. 마이크로배치로 쪼갠 뒤 `torch.nested.to_padded_tensor(..., output_size=(bs, 4, max_len))` 로 펴서 모델에 넣는다.

`as_nested_tensor` 는 조각 길이 `L_i` 가 서로 다르면 길이 축(2)을 ragged 로 잡는다. 그런데 **모든 `L_i` 가 같으면** torch 가 배치 축(1)을 ragged 로
잡은 다른 메모리 배치를 만든다. 3단계가 거기에 `_ragged_idx = 2` 를 덮어쓰면 값 배열과 offsets 의 해석이 어긋나고, CUDA 의 4단계는 에러 없이
틀린 값을 낸다(CPU 는 에러 또는 같은 파손). torch 2.9 / 2.10 모두 같다. upstream verl main 도 미수정이다.

GPU 재현(`/data/taesoo270/tmp/ragged_repro/repro_gpu.py`, RTX 4090, torch 2.9·2.10):

| 배치 | driver ragged_idx | position_ids 틀린 행 |
|---|---|---|
| solve 160행 길이 균일, dp 8, micro 20 | 1 | **160 / 160** |
| propose(가변) + solve(균일) 결합 320행 | 2 | 0 / 320 |
| 균일 solve + 재구성 워크어라운드 | 2 | 0 / 160 |

틀린 모양의 예: 1번 행 temporal 축이 `[1000, 1001, …]` 여야 하는데 `[4, 5, 6, 7, 0, 0]` — 0번 행의 position 이 이어져 들어온다. 행 경계가 무시되고
모든 행의 mRoPE 위치가 옆 행 값으로 채워진다.

## 2. 왜 solver 만, 왜 ppo_kl 로 보이나

- solver 프롬프트는 고정 system/user 이고 응답은 2토큰(글자 + EOS)이라 solve 서브배치 전체가 같은 길이다. propose 는 응답 길이가 제각각이라 안전하다.
- AZR joint 관례상 old log-prob 은 **역할별 서브배치** 로 따로 계산한다(`updates.py` 의 `old_log_prob/{tag}`) → solve 만 깨진 position 으로 계산된다.
  update 는 propose + solve 를 합친 배치라 ragged 여서 정상 position 으로 계산된다.
- 같은 정책인데 두 log-prob 이 다르니 `ratio = exp(new − old)` 가 e^8 ~ e^20 이 되고 PPO clip / dual-clip(3.0) 에 걸린다. solver 토큰 gradient 는 거의 0.
- 증상: 스텝 1(old == new 여야 하므로 정확히 0 이어야 함)에서 `actor/ppo_kl ≈ −4.2`, `pg_clipfrac ≈ 0.2`. 이후 스텝에서도 같은 값이 유지된다.

## 3. 누가 걸렸나 — 로그로 확인한 것

| 파이프라인 | 코드 경로 노출 | 실제 증상 | 대책 |
|---|---|---|---|
| lwi2765 joint ARM2 (shapebias) | 예 (verl 0.9.0.dev 통합 엔진) | **예** — joint 런 전부 스텝 1 부터 | 없음 |
| lwi2765 solver-only PPO replay | 예 | 없음 | `b93f4c5` (replay 초기화에만 적용) |
| mreraser videomaze (B) | 예 (verl 0.8.0, `main_ppo.TaskRunner` → engine_workers) | 없음 — solve 응답이 421~512 토큰으로 가변 | 없음 |
| uroboros | 예 (같은 워커) | arm-2 스모크에서 재현 | 훅 4 + smoke_check (d) |

lwi2765 런의 `joint/actor/ppo_kl`(괄호는 `pg_clipfrac`), 로그 `logs/<job>-*.out` 에서:

| 런 | 종류 | 스텝 1 | 스텝 2 | 스텝 10 |
|---|---|---|---|---|
| 201883 original | joint | −4.23 (0.19) | −4.21 | −4.11 |
| 201884 feedback | joint | −4.21 (0.24) | −4.18 | −3.96 |
| 202169 find_bias | joint | −4.24 (0.25) | −4.26 | −3.92 |
| 202574 control_init | joint | −4.17 (0.18) | −4.22 | −4.19 |
| 205239 nopg | joint | −4.23 (0.19) | −4.18 | −3.85 |
| ariel bias_given | joint | −4.x | | |
| 204138 / 204139 / 204141 / 204170 | solver-only replay | −0.006 ~ +0.001 (≤ 0.016) | | |

읽기: joint 런 6개는 solver 가 배운 것이 거의 없는 상태로 돈 것이고, "joint RL 은 편향을 못 고치고 solver-only replay 는 고친다" 는 결론은 이
파손 위에서 나왔다. replay 런은 `b93f4c5` 워크어라운드 덕에 정상값이다. 그 커밋 메시지는 "joint ARM2 는 proposer 응답이 가변이라 본 적이 없다"
고 적었는데, 그것은 update 배치의 **crash** 에 한한 이야기이고 solve 서브배치 old log-prob 의 **조용한 파손** 은 커밋 이후 런(205239, 9/4)에도 남아 있다.

mreraser B 런 8개(202862 ~ 209339) 는 스텝 1 ppo_kl 이 전부 0.0(207801 만 −0.0007). 형식 B solver 응답이 길고 제각각이라 균일 배치가 생기지 않는다.
**solver 응답을 짧게·고정 형태로 바꾸는 순간(예: 글자만 답하게 상한을 걸면) 같은 방식으로 걸린다.**

uroboros 재현: arm-2 스모크 209836(4 GPU) 에서 훅 적용 후 스텝 1 ppo_kl −0.0003 / clipfrac 0.0007. videomaze 210294(8 GPU) 0.0 / 0.0.

## 4. 어떻게 잡나 (검사)

가장 싼 검사는 **스텝 1 의 `actor/ppo_kl` 과 `actor/pg_clipfrac`** 이다. 스텝 1 은 old policy 와 현재 policy 가 같은 가중치라 ratio 가 정확히 1 이어야
한다. 0 이 아니면 old log-prob 과 update log-prob 이 다른 입력을 봤다는 뜻이다(이 버그든 다른 log-prob 불일치든). uroboros 는
`scripts/test/smoke_check.py` (d) 검사로 두었다(허용 1e-3). 자기 런에서 확인하려면 metrics 의 첫 학습 스텝 줄에서 두 값을 보면 된다.

직접 확인: 드라이버에서 `left_right_2_no_padding` 결과의 `data["position_ids"]._ragged_idx` 가 1 이면 걸린 것이다.

## 5. 어떻게 막나 (대책)

드라이버에서 pickle 전에 길이 축 ragged 로 다시 만들어 두면 워커의 `_ragged_idx = 2` 가 실제 배치와 일치해 무해해진다. 가변 배치는 이미 2 라 아무것도
하지 않는다. uroboros `src/runtime/hooks.py` 훅 4(모든 Ray 워커·드라이버에 sitecustomize 로 걸림):

```python
def fix_uniform_position_ids(data):
    v = data.get("position_ids", None) if hasattr(data, "get") else None
    if v is not None and getattr(v, "is_nested", False) and v.dim() == 3 and v._ragged_idx == 1:
        from verl.utils import tensordict_utils as tu
        data["position_ids"] = tu.nested_tensor_from_tensor_list(list(v.unbind()), ragged_idx=2)
    return data

# verl.workers.utils.padding 이 import 되는 순간 감싼다(ray_trainer 가 from-import 로 이름을 묶기 전에).
def _patch_padding(module):
    original = module.left_right_2_no_padding
    module.left_right_2_no_padding = lambda data: fix_uniform_position_ids(original(data))
```

- 훅 없이: CPU 테스트에서 균일 16행 전부 파손. 훅 있으면 0. (`tests/train/test_hook_uniform_position_ids.py`)
- lwi2765 `b93f4c5` 도 같은 재구성인데 replay 초기화에서만 `ray_trainer` 의 심볼을 감싼다. joint 경로에도 같은 것을 걸면 된다.
- 워커 쪽 `maybe_fix_3d_position_ids` 를 갈아끼우는 방법도 같은 효과지만 호출점이 셋(`engine_workers`, `engine/base` 두 곳)이라 드라이버 한 곳이 단순하다.
- 프레임 입력 방식(PNG / PIL / qwen_vl_utils)과는 무관하다. 조건은 픽셀이 아니라 시퀀스 길이다.

## 6. 참고 파일

- GPU 재현: `/data/taesoo270/tmp/ragged_repro/repro_gpu.py` (+ `repro_gpu.sbatch`, 결과 `repro_gpu*.out`)
- uroboros: `src/runtime/hooks.py` 머리말 "훅 4", `tests/train/test_hook_uniform_position_ids.py`, `scripts/test/smoke_check.py` (d),
  `docs/decisions/ADR-003-decisions.md` #33, 스모크 기록 `docs/runs/209836-arm2-smoke.md`, `docs/runs/210294-smoke.md`
- lwi2765: `/data/lwi2765/repos/motion-understanding/videomaze` 브랜치 `videomaze-shapebias`, 커밋 `b93f4c5`, 로그 `logs/<job>-a2p_*.out`
- mreraser: `/data/mreraser/mpu/motion-understanding/videomaze-azr/runs/train/*/metrics.jsonl`
