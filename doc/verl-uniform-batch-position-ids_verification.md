# verl 균일 배치 position_ids 파손 — 교차 검증 요약 (2026-09-07)

검증 대상: `verl-uniform-batch-position-ids.md` (taesoo270 작성)
검증자: lwi2765

## 결론

문서가 말하는 verl 버그는 실제로 존재하고, 우리 joint 런 다섯 개(201883, 201884,
202169, 202574, 205239)에서 거의 모든 스텝에 발동했다. solver의 old log-prob이 깨진
채 학습이 돌았으므로 solver는 사실상 배우지 못했고, "joint RL은 편향을 못 고치고
solver-only replay는 고친다"는 결론은 무효다.

## 무엇이 깨지는가

Qwen3-VL의 위치 번호표(mRoPE position_ids)는 행마다 `(4, 길이)` 표다. verl이 이걸
nested tensor로 묶어 워커로 보낼 때 모든 행의 길이가 똑같으면 torch가 다른 메모리
배치(ragged 축 1)를 쓴다. 워커의 `maybe_fix_3d_position_ids`는 그걸 확인하지 않고
"길이 축이 ragged"라는 표시(`_ragged_idx = 2`)를 무조건 덮어써서, 펼칠 때 각 행이
옆 행의 번호표를 받는다. GPU에서는 에러 없이 조용히 틀린다. upstream verl main도
같은 코드다.

## 왜 우리 solver가 걸렸는가

- solver 프롬프트 형식 `shapebias_sft`: system 문장과 질문이 모든 행에서 동일.
- 입력 `video` 모드, 버퍼 스펙 2,045개 전부 448×448 프레임 8장 → vision 토큰 수 동일.
- 응답은 글자 하나 + EOS = 2토큰.
- old log-prob은 역할별 서브배치로 따로 계산(`updates.annotate_for_update`) →
  solve 160행이 통째로 균일 → 파손. update는 propose와 합친 배치라 정상.
- 같은 가중치인데 두 log-prob이 다르니 PPO ratio가 clip(1.2)과 dual-clip(3.0)에
  걸려 solver gradient가 사라진다.

## 확인한 근거 세 층

### 1. 코드

- `azr/verl/verl/workers/utils/padding.py:67` — `as_nested_tensor`로 ragged 축을 torch에 맡김.
- `azr/verl/verl/utils/tensordict_utils.py:915` — `_ragged_idx = 2` 무조건 덮어씀.
- 호출점: `engine_workers.py:251, 289`, `engine/base.py:124, 145`.
- 워크어라운드(b93f4c5)는 `trainer.py:252-256`에서 replay 조건 안에서만 설치됨
  → joint 런은 전부 노출 상태.
- GitHub upstream verl main의 `maybe_fix_3d_position_ids`도 동일.

### 2. 독립 재현 (CPU, 실제 verl 함수 순서 그대로)

| 케이스 | 드라이버 ragged_idx | 틀린 행 |
|---|---|---|
| 길이 균일 solve 32행 | 1 | 32 / 32 |
| propose 가변 + solve 균일 64행 | 2 | 0 / 64 |
| 균일 solve + 워크어라운드 | 2 | 0 / 32 |

틀린 모양: 1번 행 위치가 `[1000, 1001, …]`이어야 하는데 `[4, 5, 6, 7, 0, 0]`.
taesoo270의 GPU 결과(`/data/taesoo270/tmp/ragged_repro/repro_gpu_ours.out`)와 동일.

### 3. 실제 런 로그

205239(nopg)는 solve 활성 토큰 지표가 있어 응답 길이를 스텝별로 볼 수 있다.
100스텝 중 96스텝이 토큰/행 = 2.000(균일)이었고 그때 ppo_kl은 −2.5 ~ −4.2.
응답 길이가 흔들린 41~44스텝에서만 ppo_kl이 0 근처로 돌아왔다가 45스텝부터 다시 떨어졌다.

| 스텝 | solve 토큰/행 | ppo_kl | pg_clipfrac |
|---|---|---|---|
| 39, 40 | 2.000 | −2.61, −2.71 | 0.01, 0.02 |
| 41 | 2.825 | +0.088 | 0.044 |
| 42 | 3.881 | +0.148 | 0.065 |
| 43, 44 | 2.306 | +0.036, +0.044 | 0.03 |
| 45, 46 | 2.000 | −2.86, −2.92 | 0.38, 0.39 |

같은 가중치, 같은 코드, 같은 잡 안에서 배치 균일 여부 하나만 바뀌었는데 ppo_kl이
0과 −3 사이를 오갔다.

나머지 런의 스텝 1~100 ppo_kl 범위:

| 런 | 종류 | ppo_kl 범위 | \|kl\| < 0.1인 스텝 |
|---|---|---|---|
| 201883 original | joint | −4.86 ~ −4.04 | 0 / 100 |
| 201884 feedback | joint | −4.84 ~ −3.96 | 0 / 100 |
| 202169 find_bias | joint | −4.60 ~ −3.90 | 0 / 100 |
| 202574 control_init | joint | −4.56 ~ −4.12 | 0 / 100 |
| 205239 nopg | joint | −4.23 ~ +0.15 | 3 / 100 (41~44) |
| 204138 replay (워크어라운드 적용) | solver-only | −0.06 ~ +0.08 | 100 / 100 |

스텝 1은 old와 new가 같은 가중치라 ppo_kl이 0이어야 한다. 0이 아닌 것은 old
log-prob이 다른 입력을 봤다는 뜻이다.

## 직접 재지 못한 것

- solver 토큰별 ratio와 남은 gradient의 정확한 크기는 로그에 없다. 구조에서 추론한 값.
- ppo_kl은 토큰당 차이를 ±20으로 clamp한 뒤 마이크로배치 평균을 낸 값이라 하한이다.
  actor `shuffle=false`라 joint 배치가 propose 앞 / solve 뒤로 나뉘고, 뒤쪽 GPU의
  마이크로배치는 solve만 들어 있다. 따라서 −4.2는 "solve 전용 마이크로배치 ≈ −8과
  propose 쪽 0의 평균"으로 읽는 게 맞다.
- 205239의 41~44스텝에서 solver 정확도가 0.24 → 0.63으로 오른 것은 gradient가 흐른
  효과일 수도 있지만, 그 런은 proposer가 붕괴하던 시기라 문제가 쉬워진 영향과
  분리되지 않는다. 증거로 쓰지 않는다.
- verl 0.8.0 pip, mreraser / uroboros / ariel 런은 확인하지 않았다(문서의 해당
  행은 taesoo270의 로그 판독에 의존).

## 다음 할 일

1. `solver_replay.install_uniform_batch_workaround()`를 replay 조건 밖으로 꺼내
   joint 경로에도 항상 적용한다. 가변 배치에는 영향이 없다.
2. 스텝 1 `joint/actor/ppo_kl`이 0.1을 넘으면 시작을 거부하는 가드를 붙인다.
3. joint ARM2 실험 다섯 개를 다시 돌려 replay 결과와 다시 비교한다.

## 참고 파일

- 원 문서: `verl-uniform-batch-position-ids.md`
- 워크어라운드: `azr/video_azr/solver_replay.py::install_uniform_batch_workaround` (커밋 b93f4c5)
- 로그: `logs/<job>-*.out`, 체크포인트: `azr/checkpoints/arm2p-*/`
- taesoo270 GPU 재현: `/data/taesoo270/tmp/ragged_repro/`

> 후속(2026-09-07 저녁): 세 실험(CPU 재현·실제 모델 log-prob·8 GPU 2스텝 A/B)으로 확정. `doc/result_analysis/2026-09-07_uniform_batch_position_ids_ab.md` 참조.
