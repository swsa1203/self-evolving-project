# ARM 2 디버깅 가이드

ARM 2 파이프라인이 어떻게 돌아가는지 **GPU 1장으로 가볍게** 따라가 보는 방법.
스모크 테스트처럼 몇 스텝만 돌리면서 브레이크포인트로 흐름을 확인한다.

---

## 1. 준비

빈 GPU 번호를 확인한다.

```bash
nvidia-smi
```

메모리가 비어 있는 번호를 기억해 둔다. 잠시 뒤 VSCode가 물어본다.

---

## 2. 실행

1. 보고 싶은 곳에 **브레이크포인트를 먼저 건다** (§4 참고).
2. 디버그 패널에서 **`ARM 2 (구조 패키지) 파이프라인 디버그`** 선택.
3. `F5`.
4. GPU 번호를 묻는 창이 뜨면 §1에서 확인한 번호 입력.
5. 1~3분 기다린다. 터미널에 이 줄이 뜨면 디버거가 자동으로 붙는다.

```
[debugpy] MotionTaskRunner listening on 127.0.0.1:5678
```

이때부터 브레이크포인트가 걸린다.

---

## 3. 무엇이 실행되나

```
F5 → azr/scripts/debug/arm_debug.sh 2
       → azr/scripts/jobs/arm_2b.sh 2      ← 실제 잡이 쓰는 그 스크립트
            → azr/scripts/train.sh
                 → python -m video_azr.main_video_azr
```

ARM 2의 설정(클래스 조건화, 클래스별 버퍼, 클래스별 advantage, 보상 4단, 롤아웃 1회)은
`arm_2b.sh`에서 그대로 온다. 잡과 다른 것은 규모뿐이다.

| | 잡 | 이 디버그 런 |
|---|---|---|
| GPU | 5장 | **1장** |
| 클립 | 160 | 5 |
| 스텝 | 300 | 2 |
| 평가 | 400행 | 5행 |
| 체크포인트 | `arm2-structure` | `arm2-structure-debug` (저장 안 함) |
| wandb | offline | 끔 |

코드 경로는 잡과 같고 숫자만 작다. **흐름을 보는 용도이지 수치를 보는 용도가 아니다.**
시작할 때 `per-class B=1 (<16)` 경고가 뜨는데 정상이다.

스텝 수를 늘리고 싶으면 터미널에서:

```bash
STEPS=5 CUDA_VISIBLE_DEVICES=0 bash azr/scripts/debug/arm_debug.sh 2
```

`listening on ...` 이 뜨면 디버그 패널의 **`Video-AZR: actor에 ATTACH (:5678)`** 로 붙는다.

---

## 4. 어디에 브레이크포인트를 걸까

한 스텝은 `azr/video_azr/trainer.py`의 `_motion_step`(314행)이다. 순서대로.

### 핵심 8곳 — 이것만 걸면 전체 흐름이 보인다

| 위치 | 무슨 일 | 볼 변수 |
|---|---|---|
| `trainer.py:341` | 이번에 풀 문제를 버퍼에서 꺼냄 | `solve_dicts` |
| `trainer.py:366` | 다섯 클래스를 라운드로빈으로 배정 | `targets` |
| `trainer.py:381` | proposer 프롬프트 조립 | `prompts[i][0]["content"]` |
| `trainer.py:394` | **게이트** — 제안 합격/불합격 판정 | `p.outcome`, `p.realized_class` |
| `trainer.py:440` | 난이도 r̄ 계산 | `r_bar` |
| `trainer.py:446` | proposer 보상 | `prop_scalars` |
| `trainer.py:507` | solver 채점 | `grades` |
| `trainer.py:540` | 한 번의 업데이트 | `update_batches` |

### 전체 목록

**초기화 (한 번만)**

| 위치 | 무슨 일 |
|---|---|
| `main_video_azr.py:82` | 최종 config 전체 |
| `trainer.py:164` | 배치 기하 검사 |
| `trainer.py:218` | 버퍼 actor 생성 |
| `trainer.py:239` | 시딩 (`seeding.py:17`) |
| `trainer.py:242` | 학습 전 평가 (`validation.py:66`) |

**1단계 — 문제 꺼내기**

| 위치 | 무슨 일 | 볼 변수 |
|---|---|---|
| `trainer.py:341` | 클래스마다 같은 수씩 꺼냄 | `solve_dicts` |
| `trainer.py:351` | spec으로 복원 | `solve_instances` |

**2단계 — 문제 만들기**

| 위치 | 무슨 일 | 볼 변수 |
|---|---|---|
| `trainer.py:366` | 클래스 배정 | `targets` |
| `trainer.py:374` | 참조 예시 가져오기 | `refs_all[i]` |
| `trainer.py:381` | 프롬프트 조립 (`prompts.py:189`) | `prompts[i][0]["content"]` |
| `trainer.py:387` | 생성 | `prop_batch` |
| `trainer.py:390` | 디코드 | `responses[i]` |

**3단계 — 게이트** (`environment.py:112 parse_and_validate`)

| 위치 | 검사 | 떨어지면 |
|---|---|---|
| `environment.py:117` | JSON 파싱 | 보상 −1 |
| `environment.py:127` | knobs → spec (`knobs.py:175`) | 보상 −1 |
| `environment.py:153` | 배정된 클래스와 맞는지 (`qa.py:81`) | 보상 −0.5 |
| `environment.py:164` | 화면 이탈·속도·대비 (`validate.py:343`) | 보상 −0.5 |
| `environment.py:170` | 통과 | `scored` |

`trainer.py:400`의 `scored`가 살아남은 제안이다.

**4단계 — 난이도 재기**

| 위치 | 무슨 일 | 볼 변수 |
|---|---|---|
| `trainer.py:423` | 렌더 (`render.py:236`) | `frames_of` |
| `trainer.py:425` | 5지선다 생성 (`qa.py:195`) | `score_rows` |
| `trainer.py:436` | 생성 | |
| `trainer.py:438` | 채점 (`qa.py:346`) | `score_grades` |
| `trainer.py:440` | r̄ 계산 (`rewards.py:35`) | `r_bar` |

**5단계 — proposer 보상**

| 위치 | 무슨 일 | 볼 변수 |
|---|---|---|
| `trainer.py:446` | 보상 (`rewards.py:74`) | `prop_scalars` |
| `trainer.py:454` | advantage (`advantage.py:144`) | `prop_adv_stats` |
| `trainer.py:462` | 버퍼에 등록 | `entries` |

**6단계 — 문제 풀기**

| 위치 | 무슨 일 | 볼 변수 |
|---|---|---|
| `trainer.py:485` | 렌더 (대부분 캐시 적중) | |
| `trainer.py:487` | 질문 행 만들기 | `sol_rows[i]` |
| `trainer.py:502` | 생성 | `sol_batch` |
| `trainer.py:507` | 채점 | `grades` |
| `trainer.py:509` | solver 보상 | `sol_scalars` |

**7단계 — 업데이트**

| 위치 | 무슨 일 | 볼 변수 |
|---|---|---|
| `trainer.py:517` | solver advantage (`advantage.py:87`) | `sol_adv_stats` |
| `trainer.py:533` | proposer 배치 주석 (`updates.py:38`) | |
| `trainer.py:537` | solver 배치 주석 | |
| `trainer.py:540` | 합쳐서 한 번 업데이트 (`updates.py:75`) | `update_batches` |

**8단계 — 마무리**

| 위치 | 무슨 일 |
|---|---|
| `trainer.py:553~622` | 지표 계산 |
| `trainer.py:253` | 체크포인트 저장 (디버그 런은 안 함) |

브레이크포인트 없이 진행 상황만 보려면 터미널의 `[motion-trace 12:34:56] ...` 줄을 본다.

---

## 5. 모델 안쪽까지 보려면

가중치 로딩, LoRA 부착, FSDP 샤딩, PPO 손실, 역전파는 **다른 프로세스**에 있다. 접속을 두 번
해야 한다.

1. 디버그 패널에서 **`ARM 2 파이프라인 디버그 (FSDP 워커까지)`** → `F5` → 5678에 붙는다.
2. 터미널에 `[debugpy] FSDP worker(rank0) listening on 127.0.0.1:5679`가 뜬다.
3. **`Video-AZR: FSDP worker에 ATTACH (:5679)`** → `F5` → 5679에 붙는다.

| 위치 | 무슨 일 |
|---|---|
| `engine_workers.py:533` | 워커 시작 |
| `transformer_impl.py:231` | 가중치 로딩 |
| `transformer_impl.py:316` | LoRA 부착 |
| `transformer_impl.py:362` | FSDP 샤딩 |
| `engine_workers.py:722` | `update_actor` |
| `transformer_impl.py:671` | forward / backward |
| `losses.py:58` | PPO 손실 |
| `core_algos.py:1279` | clip |
| `transformer_impl.py:727` | grad clip + optimizer step |

---

## 6. 끝내기

`Ctrl+C` 를 터미널에서 누른다. VSCode의 Disconnect만 눌러서는 학습이 안 죽는다.

안 죽으면 태스크 **`videoazr: 남은 디버그 프로세스 정리`** 를 실행한다.

vLLM 때문에 마지막 스텝 뒤에 프로세스가 안 끝나는 경우가 있는데 정상이다. `Ctrl+C`로 끊는다.

---

## 7. 브레이크포인트가 안 걸릴 때

**F5 누르기 전에 걸었는지 확인한다.** 붙는 순간부터만 유효하다.

**아래 파일에는 원래 안 걸린다.** 다른 프로세스라서다.

| 파일 | 대신 쓸 것 |
|---|---|
| `buffer.py`의 `MotionBufferActor` 메서드 | 디버그 패널의 **`스텝 dry-run (GPU 없이, 가장 빠름)`** |
| `agent_loop.py`, `single_turn_agent_loop.py` | 없음 |
| `engine_workers.py`, `transformer_impl.py`, `losses.py` | §5 (5679 접속) |

`스텝 dry-run`은 GPU 없이 몇 초 만에 끝나고 버퍼 코드에도 브레이크포인트가 걸린다. "이 값이
어디서 오나"만 볼 때는 이쪽이 빠르다.
