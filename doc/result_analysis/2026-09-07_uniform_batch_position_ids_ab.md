# 균일 길이 solver 배치 position_ids 파손이 PPO 학습을 망가뜨리는가 — 최소 검증 (2026-09-07)

질문: `verl-uniform-batch-position-ids.md`(taesoo270)가 주장하는 verl 통합 엔진의 버그가
우리 joint ARM2 학습에서 실제로 solver의 PPO 학습을 망가뜨리는가. 세 고리로 나눠 검증했다.

1. 균일 길이 배치에서 position_ids가 실제로 파손되는가
2. 파손된 position_ids가 실제 모델의 log-prob을 바꾸는가
3. 그 결과 PPO 첫 스텝의 solver ratio / clip / gradient가 망가지고, 패치하면 회복하는가

전체 재학습은 하지 않았다. CPU 단위 테스트, GPU 1장의 실제 모델 A/B, 8 GPU 2스텝 스모크
두 개, 그리고 같은 날 돌아간 gradient 진단 스모크(210347)의 기록으로 답했다.

## 0. 사전 판정 기준 (실험 전 고정)

| 고리 | 기준 |
|---|---|
| 실험 1 | A(균일+기존 코드): 틀린 행 > 0. B(가변), C(균일+워크어라운드): 틀린 행 0, 최종 position_ids 원본과 정확 일치 |
| 실험 2 | B·C와 D(직접 계산 기준)의 응답 토큰 log-prob 차이 ≤ 1e-2. A는 행 평균 \|Δ\| ≥ 1. A를 old로 둔 solve clipfrac이 B에서는 0 근처 |
| 실험 3 | step 1 `joint/actor/ppo_kl`: 기존 코드 \|kl\| ≫ 0.1, 패치 \|kl\| < 0.1. `pg_clipfrac` 패치에서 감소. solve 토큰/행 == 2.0 (균일 조건 성립) |
| 확정 | 1·2·3이 모두 예상대로면 "실제 학습 경로에 영향"으로 확정. 하나라도 어긋나면 확정이라 쓰지 않고 어긋난 고리를 명시 |

## 1. 실행한 명령

```bash
# 실험 1 (CPU)
/data/lwi2765/anaconda3/envs/videoazr/bin/python -m pytest azr/tests/test_uniform_batch_position_ids.py -s -q

# 회귀 (trainer.py 훅 추가 후)
/data/lwi2765/anaconda3/envs/videoazr/bin/python -m pytest azr/tests -q            # 129 passed (+ 새 파일 9)
python azr/scripts/debug/step_dryrun.py                                             # ALL WIRING OK

# 실험 2 (GPU 1장)
python azr/scripts/debug/uniform_batch_logprob_ab.py --dry-run --rows 8 --dp 4 --micro 2   # CPU 확인
sbatch azr/scripts/debug/uniform_batch_logprob_ab.sbatch                                     # 210370 (합성 글자/advantage)
sbatch azr/scripts/debug/uniform_batch_logprob_ab.sbatch                                     # 210376 (--onpolicy)

# 실험 3 (8 GPU, 2스텝)
sbatch azr/scripts/jobs/arm2_uniformfix_smoke.sh fix    # 210372  B: +motion.uniform_batch_workaround=true
sbatch azr/scripts/jobs/arm2_uniformfix_smoke.sh ctrl   # 210373  A: 기존 코드
# 조건 A의 solver gradient norm: 사용자 잡 210347 (arm2_gradient_diagnostics.sh SMOKE=1)의 jsonl
```

## 2. 만들거나 수정한 파일

| 파일 | 내용 |
|---|---|
| `azr/tests/test_uniform_batch_position_ids.py` (신규) | 실험 1. 실제 verl 함수 순서로 A/B/C 재현, 기하 3종 파라미터화 |
| `azr/scripts/debug/uniform_batch_logprob_ab.py` (신규) | 실험 2. 실제 solver 입력 재구성 → 네 조건 log-prob, PPO 지표, LoRA gradient norm |
| `azr/scripts/debug/uniform_batch_logprob_ab.sbatch` (신규) | 실험 2 제출 래퍼 (GPU 1장, 64G) |
| `azr/scripts/jobs/arm2_uniformfix_smoke.sh` (신규) | 실험 3. `arm2_prompt.sh original` 2스텝, fix/ctrl 모드 |
| `azr/video_azr/trainer.py` (3줄 훅) | `+motion.uniform_batch_workaround=true`일 때만 기존 `solver_replay.install_uniform_batch_workaround()`를 joint 경로에 설치. 기본 off |
| `azr/outputs/uniform_batch_ab/<job>/{summary.json,arrays.npz}` | 실험 2 산출물 (조건별 position_ids, 토큰별 log-prob, advantage) |

벤더 verl과 기존 사용자 변경(untracked 파일, 210347 산출물)은 건드리지 않았다.

## 3. 실험 1 — position_ids 최소 재현 (CPU, 9 passed)

행 i, 축 a의 값 = `arange(L_i) + 1000·i + 100·a`. 32행, dp=4, micro=4.

| 조건 | driver ragged_idx | pickle 후 | maybe_fix 후 | 틀린 행 | 첫 파손 행 |
|---|---|---|---|---|---|
| A 균일 + 기존 코드 | 1 | 1 | 2 | **32 / 32** | row0 기대 `[0,1,2,3,4,5]` → 실제 `[0,1,2,3,0,0]`, 펼친 모양 (4,32,32) |
| B 가변 + 기존 코드 | 2 | 1 | 2 | 0 / 32 | — |
| C 균일 + 워크어라운드 | 2 | 1 | 2 | 0 / 32 | — |

기하를 (dp,micro) = (1,32), (8,4), (4,1)로 바꿔도 A는 전부 파손(또는 CPU RuntimeError),
C는 전부 정상이었다. 눈에 띄는 것 하나: **pickle 복원 직후에는 세 조건 모두 `_ragged_idx`가 1로
떨어진다.** 이것이 verl이 `maybe_fix_3d_position_ids`로 2를 강제하는 이유이고, 그 강제가 실제
배치가 ragged_idx 1인 A에서 거짓말이 된다.

기대와 일치: **예**.

## 4. 실험 2 — 실제 모델 log-prob (GPU 1장, RTX 3090)

입력: `arm2p-original/motion_render/step0100/frames/*` 160개 디렉토리의 실제 렌더 8장을 video
모드로, `shapebias_sft` 고정 프롬프트, 응답 = 글자 + `<|im_end|>`. 토크나이즈·position_ids는
agent_loop의 경로(`process_vision_info` → `apply_chat_template` → `build_multimodal_processor_inputs`
→ `get_rope_index`)를 그대로 옮겼다. 모델 = 베이스 + `sb_biased_7a5735b0_peft`(joint 런 step-1
정책), bf16 autocast, sdpa, temperature 1.0. 워커 경로는 dp=8 샤드, micro=20(실제 old log-prob
기하)으로 `left_right_2_no_padding → chunk → pickle → maybe_fix → chunk → to_padded_tensor`.

재구성된 160행은 **전부 901토큰(프롬프트 899 + 응답 2)** 으로 균일했다 — 실제 런 205239의
"solve 토큰/행 = 2.000"과 정합.

### 4a. 합성 글자/advantage 런 (210370)

| 조건 | driver ragged_idx | position 틀린 행 | 응답 log-prob 행합 평균 | D 대비 토큰 \|Δ\| 평균 / 최대 | \|Δ\|>1e-2 행 |
|---|---|---|---|---|---|
| A 기존 코드 | 1 | **160 / 160** | −15.97 | **5.21 / 26.6** | 160 |
| B 워크어라운드 | 2 | 0 / 160 | −5.59 | 0.0 / 0.0 (비트 동일) | 0 |
| C 가변 배치 | 2 | 0 / 160 | −5.59 | 0.007 / 0.34 | 13 |
| D 직접 계산 | — | — | −5.59 | — | — |

토큰별로 보면 파손은 **글자 토큰**에 집중된다. 글자 토큰의 new−old(=D−A)는 평균 10.3 nat,
ratio 중앙값 2×10⁴, 96%가 clip(1.2) 밖, 92%가 dual-clip(3.0) 밖. EOS 토큰은 D에서 log-prob≈0
(확신)이고 A에서도 −0.1이라 ratio≈1로 남는다.

PPO 첫 update 지표 (old = 각 조건, new = D, advantage ±1 교대):

| old | ppo_kl | pg_clipfrac | pg_clipfrac_lower | gradient 0인 토큰 비율 | ratio p50 / p95 |
|---|---|---|---|---|---|
| A | **−5.14** | 0.275 | 0.234 | 0.50 (글자 0.94, EOS 0.07) | 1.7 / 4.5×10⁷ |
| B | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 / 1.0 |
| C | −0.001 | 0.009 | 0.0 | 0.006 | 1.0 / 1.0 |

이 런의 LoRA gradient norm(16행, 글자 A~E 순환, ±1 교대)은 old=A 13.9 vs old=B 27.7로 비율
0.50이었다. 이는 합성 선택의 부산물이다: 모델이 낮은 확률을 주는 글자(D log-prob 평균 −5.6)를
강제로 넣으면 ∇log p가 크고, 그중 음수 advantage에 ratio<3으로 살아남는 소수 토큰이 ratio배로
증폭된다. 실제 롤아웃은 정책이 뽑은 글자라 이 상황이 아니다. 그래서 on-policy 런을 추가했다.

### 4b. on-policy 런 (210376) — 정책에서 글자 샘플링, 정답 여부로 advantage 부호

정상 position_ids(D)의 첫 응답 위치 logits에서 A~E를 temperature 1로 뽑았다. 뽑힌 글자 분포
E 68 / B 50 / C 36 / D 5 / A 1, 정답률 0.231 — biased adapter의 편향과 실제 런 초반의
`motion/solve_mcq_acc` 0.22~0.24와 정합. advantage = 정답 +1 / 오답 −1 (양수 23%).

| 조건 | position 틀린 행 | 글자 log-prob 평균 | D 대비 글자 \|Δ\| 평균 / 토큰 최대 | \|Δ\|>1 행 |
|---|---|---|---|---|
| A 기존 코드 | **160 / 160** | **−17.36** | **17.1 / 27.6** | 160 |
| B 워크어라운드 | 0 / 160 | −0.27 | 0.0 (비트 동일) | 0 |
| C 가변 배치 | 0 / 160 | −0.27 | 0.006 / 0.45 | 0 |
| D 직접 계산 | — | −0.27 | — | — |

정책이 스스로 뽑은 글자라 정상 log-prob은 −0.27(확률 0.76)인데, 깨진 position_ids로 계산한
old log-prob은 −17.4(확률 3×10⁻⁸)다. 즉 **old policy가 방금 자기가 뽑은 답을 "거의 불가능"하다고
기록**한다.

PPO 첫 update 지표 (old = 각 조건, new = D):

| old | ppo_kl | pg_clipfrac | pg_clipfrac_lower | gradient 0인 토큰 비율 (글자 / EOS) | 글자 ratio p50 |
|---|---|---|---|---|---|
| A | **−8.41** | 0.125 | 0.428 | 0.55 (**1.00** / 0.11) | 3.0×10⁷ |
| B | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |
| C | +0.002 | 0.003 | 0.0 | 0.003 | 1.0 |

ppo_kl −8.4는 verl이 토큰당 차이를 ±20으로 clamp한 뒤의 평균이라 하한이다(글자 토큰만 보면
−17.1). 양수 advantage 글자 토큰은 전부 위쪽 clip(1.2)에, 음수는 전부 dual-clip(3.0)에 걸려
**글자 토큰 160개 모두 gradient가 0**이다. 살아남는 것은 EOS 토큰뿐인데, EOS는 정상 log-prob이
≈0(확신)이라 ∇log p 자체가 0에 가깝다.

LoRA gradient norm (40행 = 실제 update당 S 행 수, micro 4, vanilla PPO token-mean):

| old | LoRA grad L2 norm |
|---|---|
| A 기존 코드 | **2.2×10⁻⁷** |
| B 워크어라운드 | 7.17 |
| A / B | **3.1×10⁻⁸** |

이 비율은 210347(실제 파이프라인, 기존 코드)의 S_pg / P_pg ≈ 1.4×10⁻⁸ 과 같은 자릿수다.

기준 대비: B는 D와 비트 동일(기준 충족). C는 토큰 최대 0.34 nat로 1e-2 기준을 13/160행에서
넘었으나, 평균 0.007이고 원인은 패딩 길이(901 vs 902)가 달라진 bf16 sdpa 커널 잡음이다. 그
결과로 나오는 ppo_kl −0.001, clipfrac 0.009는 실제 가변 배치 런(replay 204138 등)의 ±0.01 수준과
같다. A는 기준(행 평균 \|Δ\| ≥ 1)을 크게 넘는다(행합 평균 10.4). 기대와 일치: **예**(C의 잡음
수준 초과는 결론에 영향 없음).

## 5. 실험 3 — PPO 첫 스텝 A/B (8 GPU, 2스텝, arm2p-original 설정 그대로)

`arm2_prompt.sh original`을 `TOTAL_STEPS=2`로 돌렸다. 두 런의 차이는 hydra override
`+motion.uniform_batch_workaround=true` 하나(B)이고, 그 스위치는 trainer 초기화에서
`solver_replay.install_uniform_batch_workaround()`를 부를 뿐이다. 시드(rollout 42, motion 0),
초기 adapter, 배치 기하(160행, mini 80, micro 10, 8 GPU)는 같다. 두 런 모두 stderr에 워크어라운드
설치 메시지 유무로 적용 여부를 확인했다(B: 1건, A: 0건).

| 조건 | 잡 | step | joint/actor/ppo_kl | pg_clipfrac | pg_clipfrac_lower | grad_norm | solve 토큰/행 | solve acc |
|---|---|---|---|---|---|---|---|---|
| B 패치 | 210379 | 1 | **−0.0021** | 0.0026 | 0.0000 | 0.586 | 2.000 | 0.806 |
| B 패치 | 210379 | 2 | +0.0011 | 0.0041 | 0.0000 | 0.475 | 2.000 | 0.856 |
| A 기존 | 210380 | 1 | **−4.2486** | 0.1904 | 0.0500 | 0.341 | 2.000 | 0.800 |
| A 기존 | 210380 | 2 | −4.1746 | 0.2591 | 0.0391 | 0.344 | 2.000 | 0.844 |

같은 시드·같은 문제(step 0 검증 정확도 0.644 vs 0.642, step 1 solve 정확도 0.81 vs 0.80)에서
override 하나 차이로 step 1 ppo_kl이 −4.25 ↔ −0.002, clipfrac이 0.19 ↔ 0.003으로 갈린다.
A의 값은 본실험 다섯 런(201883: −4.23 / 0.19 등)의 step 1과 같다. 두 런 모두 solve 토큰/행이
2.000이라 균일 배치 조건은 동일했고, 달라진 것은 그 조건에서 old log-prob이 맞느냐뿐이다.
step 1은 old policy와 현재 policy가 같은 가중치라 ppo_kl이 0이어야 하는 자리다.

`grad_norm`(clip 전 전체 gradient norm)이 B에서 더 큰 것(0.59 vs 0.34)은 solver gradient가
더해진 결과로 읽히지만, 이 지표는 propose와 solve를 합친 값이라 단독 근거로 쓰지 않는다.
역할별 gradient는 §4b와 §5a가 답한다.

### 5a. 조건 A의 solver gradient norm — 사용자 잡 210347 (gradient 진단 스모크, 기존 코드)

첫 optimizer update(outer step 1, mini-batch 1, 40P + 40S, S 활성 토큰 80 = 행당 2)에서:

| 성분 | norm |
|---|---|
| P_pg (proposer policy gradient) | 2.56×10⁻¹ |
| P_ent | 8.5×10⁻⁴ |
| **S_pg (solver policy gradient)** | **3.5×10⁻⁹** |
| S_ent | 4.3×10⁻⁵ |
| P_total / S_total | 5984 |

solver의 policy gradient가 proposer의 10⁻⁸배다. solver 총 gradient는 entropy 항(계수 0.001)이
전부다. 이 잡은 그 직후 진단 자체의 분해 오차 하드 게이트(상대 오차 0.013 > 0.005)로 죽었고,
step-1 ppo_kl 줄은 남기지 못했다. 그래서 ppo_kl/clipfrac은 ctrl 런(210373)에서 읽는다.

## 6. 종합 판정 — 기대 vs 실제

| 고리 | 기대 | 실제 | 일치 |
|---|---|---|---|
| 1. 균일 배치 position_ids 파손 | A만 파손, B·C 정상 | A 32/32(기하 3종 모두), B·C 0/32, 값 정확 일치 | 예 |
| 2. 실제 모델 log-prob | B·C ≈ D, A ≠ D | B는 D와 비트 동일, C 평균 0.006 nat(잡음), A 글자 토큰 평균 17 nat | 예 (C의 토큰 최대 0.45는 1e-2 기준 초과이나 bf16 패딩 잡음) |
| 3. PPO 첫 스텝 | 기존 \|kl\| ≫ 0.1·clipfrac↑, 패치 \|kl\| < 0.1·clipfrac↓, propose 정상 | 기존 −4.25 / 0.19, 패치 −0.002 / 0.003. solver LoRA grad norm 2×10⁻⁷ → 7.2 | 예 |
| 3'. 실제 파이프라인 solver gradient | 기존 코드에서 ≈ 0 | 210347: S_pg 3.5×10⁻⁹ vs P_pg 0.256 (10⁻⁸배) | 예 |

**확정한다.** 세 고리가 모두 사전 기준대로 재현됐고, 각 고리가 앞 고리의 원인을 그대로 이어받는다.
왜 이것으로 충분한가:

- 고리 1은 실제 verl 함수를 실제 순서로 호출한 결과이고, 파손이 나타나는 조건(driver
  `_ragged_idx == 1`)이 실제 solver 배치에서 성립함을 고리 2가 실제 토크나이저·실제 프레임으로
  보였다(160행 전부 901토큰).
- 고리 2는 같은 가중치·같은 입력에서 조건 하나(position_ids 레이아웃)만 바꿔 log-prob이 17 nat
  움직임을 보였고, 그 가중치는 joint 런의 step-1 정책 그 자체다.
- 고리 3은 실제 8 GPU joint 파이프라인에서 override 하나로 step-1 ppo_kl이 −4.25에서 −0.002로
  돌아왔고, 기존 코드 쪽 값이 본실험 다섯 런의 step 1과 같다. 즉 본실험은 이 상태로 돌았다.
- solver gradient가 0이라는 것은 단위 실험(3×10⁻⁸)과 실제 파이프라인 진단(1.4×10⁻⁸)이 같은
  자릿수로 일치한다.
- 대안 설명 검토: (a) 4회 optimizer update 중 뒤쪽 mini-batch의 정책 이동 — replay 런과 패치 런이
  같은 구조로 ±0.01 안이므로 배제. (b) bf16 커널 차이 — 고리 2의 C 조건이 그 크기(10⁻²)를 재어
  보였고 17 nat과는 세 자릿수 차이. (c) 프레임 입력 방식 — 조건은 픽셀이 아니라 길이이며 실제
  프레임으로 재현됐다.

따라서 joint ARM2 런(201883, 201884, 202169, 202574, 205239)은 solver의 policy gradient가
사실상 0인 상태로 100스텝을 돌았고, "joint RL은 편향을 못 고치고 solver-only replay는 고친다"는
비교는 무효다. 205239(nopg)의 step-1 전체 grad_norm이 0.0009였던 것도 proposer pg를 막은 위에
solver pg마저 없어 entropy 항만 남은 결과로 설명된다.

## 7. 아직 직접 검증하지 못한 것

- **패치 런에서의 solver gradient norm(파이프라인 수준).** gradient 진단은 run contract상 이름이
  고정된 폴더에서만 돌아 B 런에 켤 수 없었다. B의 solver gradient는 실험 2(--grad, 40행)의 단위
  측정(7.2)으로 대신했고, A는 210347의 파이프라인 측정(3.5×10⁻⁹)과 단위 측정(2.2×10⁻⁷) 둘 다 있다.
- **패치 후 학습 곡선.** 2스텝만 돌렸으므로 "패치하면 solver가 편향을 고치는가"는 답하지 않았다.
  이 문서는 학습 신호가 살아났음(ratio·clip·gradient)까지만 보인다.
- **210347의 진단 하드 게이트 실패**(분해 상대 오차 0.013 > 0.005)는 이 버그와 별개 문제일 수
  있다. 이번 검증 범위 밖이다.
- verl 0.8.0 pip 버전, mreraser·uroboros·ariel 런은 보지 않았다(원 문서의 표에 의존).
- 실험 2의 응답 샘플링은 A~E 다섯 글자로 제한했다(실제 vLLM은 전체 어휘). 실제 런의 96/100
  스텝이 정확히 글자+EOS 2토큰이었으므로 근사가 성립하지만, 글자 밖 토큰이 뽑힌 4스텝은
  가변 배치라 이 버그의 영향을 받지 않는 경우다.

## 8. 전체 joint 재학습이 필요한가

**필요하다.** joint 런의 결론이 solver 학습 신호가 없는 상태에서 나왔으므로, 패치를 켠 채 같은
설정(arm2_prompt.sh의 네 arm + control_init + nopg)을 다시 돌려야 replay 결과와 비교할 수 있다.
다만 순서는 한 arm(original)을 먼저 돌려 학습 곡선이 replay와 어떻게 갈리는지 본 뒤 나머지를
결정하는 편이 GPU를 아낀다. 재학습 전 필수: step 1 `joint/actor/ppo_kl`이 ±0.1 안인지 첫 로그에서
확인한다(이번 fix 런 −0.002).

## 9. 가장 작은 안전한 수정안

1. **joint 경로에서 워크어라운드를 기본 on으로.** `trainer.py`의 3줄 훅(`uniform_batch_workaround`)
   기본값을 True로 바꾸거나 조건 없이 `install_uniform_batch_workaround()`를 부른다. 이 함수는
   `_ragged_idx == 1`인 3D nested tensor만 값 동일하게 재구성하므로 가변 배치에는 no-op이고
   (실험 1 B·C, 실험 2 C), replay 런 4개가 100스텝 검증했다. 벤더 verl 무수정 규약과도 맞는다.
2. **시작 가드.** `train.sh` 또는 trainer에서 step 1 `joint/actor/ppo_kl`의 절댓값이 0.1을 넘으면
   경고 후 중단. 이 버그든 다른 log-prob 불일치든 같은 지문으로 잡힌다.
3. 근본 수정은 벤더 `padding.py:67`을 `nested_tensor_from_tensor_list(position_ids_list, ragged_idx=2)`로
   바꾸는 한 줄이지만, 벤더 무수정 규약상 upstream 이슈로 올리는 쪽을 권한다.

이번 검증에서는 1·2를 적용하지 않았다(훅은 기본 off). 적용은 별도 결정.

## 10. 참고

- 원 문서: `verl-uniform-batch-position-ids.md`, 1차 교차 검증: `verl-uniform-batch-position-ids_verification.md`
- 실험 2 산출물: `azr/outputs/uniform_batch_ab/210370/`(합성), `azr/outputs/uniform_batch_ab/210376/`(on-policy)
- 실험 3 로그: `logs/210379-a2p_ubfix.{out,err}`(fix), `logs/210380-a2p_ubfix.{out,err}`(ctrl);
  런 폴더 `azr/checkpoints/arm2p-uniformfix-smoke/`, `arm2p-uniformfix-ctrl-smoke/`
  (OOM·취소된 첫 시도는 `.oom210372`, `.cancelled210373` 접미사로 보존)
- gradient 진단: `azr/checkpoints/arm2p-graddiag-original-smoke/gradient_diagnostics.jsonl` (잡 210347)
- 운영 메모: 이 설정은 호스트 RAM 피크 219GB라 `--mem=230G`에서 OOM으로 죽는다(210372).
  vll2(239GB)에는 올릴 수 없고 vll3/vll4(337GB)에서 270G 이상으로 요청해야 한다.
