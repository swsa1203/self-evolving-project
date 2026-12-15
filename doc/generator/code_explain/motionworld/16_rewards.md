> **R0 세대 기록**: 이 모듈은 2026-08-07 `motionworld/r0/`로 옮겨졌다가 2026-09-20에 삭제됐다. 아래는 당시 코드 해설이다.

# `motionworld/rewards.py` — 보상 산술

원본: [`motionworld/rewards.py`](../../../motionworld/rewards.py) (143줄)

**R0는 학습하지 않는다.** 그런데도 이 파일이 처음부터 있는 이유는, R1이 최적화를 켤 때
그 대상의 분포를 **이미 지켜본 상태**여야 하기 때문이다. 여기 계산되는 값들은 매 스텝
계기판에 기록된다.

---

## `solver_reward` — 세 결과의 값

```python
SOLVER_REWARD = {"correct": 1.0, "wrong": 0.0, "parse_fail": -0.5}

def solver_reward(grade_result):
    try:
        return SOLVER_REWARD[grade_result]
    except KeyError:
        raise ValueError(f"unknown grade {grade_result!r}; expected one of ...")
```

**`parse_fail`이 `wrong`보다 낮은 이유.** 읽을 수 없는 응답은 **읽을 수 있는 오답보다
나쁘다.** 오답은 학습 신호이지만("이 방향이 아니구나") 파싱 불가 문자열은 아무것도 아니다.
0이 아니라 음수를 주어 형식을 지키는 것 자체에 압력을 준다.

**모르는 grade에 0을 주지 않고 실패한다.** 오타나 새 등급이 조용히 "오답"으로 처리되면
보상 분포가 소리 없이 왜곡된다.

---

## `w_shortcut` — 위치가 알려주는 만큼 깎기

```python
def w_shortcut(shortcut_confidence, is_static=False):
    if is_static:
        return 1.0
    return max(0.0, 1.0 - float(shortcut_confidence))
```

**신뢰도가 1.0이면 가중치 0** — 위치만 보면 답이 나오는 clip은 학습에 기여하지 않는다.
**신뢰도가 chance(0.2)면 가중치 0.8** — 위치가 별로 안 알려주면 거의 온전히 센다.

`max(0.0, ...)`는 방어다. 신뢰도가 1.0을 넘을 수는 없지만, 넘더라도 음수 가중치가 되어
**틀린 답에 보상을 주는** 사태는 막는다.

정지 clip이 1.0인 것은 `eval_stub.STATIC_CONFIDENCE`가 chance로 고정된 것과 짝이다
(그 전제에 대한 이견은 [`12_eval_stub.md`](12_eval_stub.md)에).

---

## `loss_weight` — raw reward가 아니라 loss에 곱한다

```python
def loss_weight(qtype, shortcut_confidence, is_static=False, cfg=None):
    w_q = cfg.w_qtype[qtype]              # mcq 1.0 / open 0.7
    return float(w_q) * w_shortcut(shortcut_confidence, is_static)
```

**이 함수의 이름과 docstring이 강조하는 것이 전부다.**

> `w_*`는 raw reward가 아니라 **loss 기여도**에 곱한다.

**왜 구분이 중요한가.** GRPO는 같은 문제의 여러 롤아웃을 한 그룹으로 묶고 **그룹 안에서
advantage를 정규화**한다. 보상 전체에 상수를 곱하면 정규화가 그걸 상당 부분 **상쇄**한다.
즉 보상 쪽에 가중치를 곱하면 의도한 만큼 영향이 안 간다. 샘플의 실제 영향력을 바꾸려면
**loss 항에 곱해야** 한다.

`w_qtype`이 MCQ 1.0 / 서술형 0.7인 것은 서술형이 채점이 덜 확실하기 때문이다(동의어 사전에
의존).

**모르는 질문 유형에는 실패한다** — 조용한 기본값이 없다.

---

## `proposer_reward` — 학습가능성

```python
def proposer_reward(outcome, r_bar=None, cfg=None):
    if outcome == "parse_fail": return -0.5
    if outcome == "rejected":   return 0.0
    if outcome != "scored":     raise ValueError(...)
    if r_bar is None:           raise ValueError("a scored proposal needs r_bar")
    r = float(r_bar)
    if r <= 0.0 or r >= 1.0:    return 0.0
    return 1.0 - r
```

세 결과:

| `outcome` | 뜻 | 보상 |
|---|---|---|
| `parse_fail` | JSON/노브를 못 읽음 | **−0.5** |
| `rejected` | validator가 기각 | 0 |
| `scored` | 실제로 풀렸음 | `1 − r̄`, 단 양끝은 0 |

### 이것은 "50% 목표" 보상이 **아니다**

공식만 보면 `r̄`에 대해 **단조 감소**다. 10번 중 1번 맞으면 0.9, 5번 맞으면 0.5. 유인은
"가능한 한 어렵되 가끔은 풀리는" 쪽을 가리키지 "절반"이 아니다.

### 무엇이 극단으로 가는 것을 막나

proposer가 통제하는 것은 측정된 `r̄`가 아니라 **진짜 난이도 `p`**이고, `r̄ = 0`은 **절벽**이다.
`p = 5%`짜리 문제는 10번 다 실패할 확률이 약 60%라 보상이 0으로 무너진다.

이항분포로 적분하면 단조 공식이 **기대값에서는 텐트**가 된다:

| `n_rollouts` | 최적 `p` | 기대보상 |
|---|---|---|
| 6 | 0.301 | 0.582 |
| **10 (우리)** | **0.225** | **0.697** |
| 12 | 0.202 | 0.731 |
| 20 | 0.145 | 0.811 |

n=10에서 최고점의 90% 이상인 구간은 **p ∈ [0.14, 0.36]**이다.

> **`n_rollouts`는 잡음 설정이 아니라 목표 난이도를 옮기는 파라미터다.** 비용을 아끼려고
> n을 6으로 낮추면 루프가 **더 쉬운 문제를 좇게 된다.** 이 사실을 `config.json` 주석에 값
> 옆에 적어두었다.

프롬프트의 목표 대역 **0.2~0.5**와 계기판의 판정 밴드 **0.1~0.7**이 이 봉우리 아래에 맞춰져
있다.

### GRPO와의 정합

전부 맞히는 문제는 그룹 내 대비가 없어 **gradient가 정확히 0**이다. 쉬운 문제는 solver
훈련에 수학적으로 기여하지 않으므로 그런 문제를 낸 proposer에게 보상을 줄 이유도 없다.
"이미 정복한 땅이 아니라 경계선에 예산을 집중"이라는 커리큘럼 의도와 일치한다.

**테스트가 이 모양을 고정한다** — 절벽 바깥 단조성, n=6/10/12의 봉우리가 0.5보다 아래,
n을 줄이면 봉우리가 쉬운 쪽으로 이동. 누가 50% 중심 텐트로 바꾸면 테스트가 깨진다.

---

## `SampleScore` / `score_sample` — R1에 넘길 한 샘플의 완전한 기록

```python
@dataclass(frozen=True)
class SampleScore:
    qtype: str
    grade: str
    reward: float
    loss_weight: float
    shortcut_confidence: float
    is_static: bool

def score_sample(qtype, grade_result, shortcut_confidence, is_static=False, cfg=None):
    return SampleScore(..., reward=solver_reward(grade_result),
                       loss_weight=loss_weight(qtype, shortcut_confidence, is_static, cfg), ...)
```

**앞의 독립 함수들을 한 번에 부르는 편의 함수**다. 개별 함수를 따로 둔 이유는 테스트가
각각을 독립적으로 검증할 수 있게 하기 위해서고, 묶음을 둔 이유는 호출부가 셋을 따로 부르며
인자를 흘리지 않게 하기 위해서다.

`frozen=True`라 기록된 뒤 변형되지 않는다.

---

## `open_blend` — 아직 잠긴 게이트

```python
open_blend: 0.0    # config.json, PROVISIONAL
```

학습가능성 신호에 서술형을 섞는 비율이다. **0.0으로 잠겨 있고**, 활성 조건은
**probe `parse_fail < 5%`**다.

**왜 게이트가 필요한가.** 대부분 파싱에 실패하는 질문 유형을 섞으면 그게 "어렵다"로 읽혀
proposer를 **답할 수 없는 clip 쪽으로** 끌고 간다. 난이도와 계측 실패를 혼동하는 것이다.

실측으로 `probe_parse_fail = 0.0`이 나왔으므로 조건은 이미 충족한다. 켤지는 R1의 판단이다.
