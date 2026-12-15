# 5단계 solve — 질문, 회전판, 온도

코드: `qa.py`, `prompts.solve_prompt`, `loop_r0._solve_mcq` / `_solve_open`

---

## 1. 질문 컴파일 (`qa.build_questions`)

clip 하나마다 **문항 2개**를 만든다. 정답은 둘 다 같다.

### 정답이 나오는 경로

```
state(spec, t)                      → 숫자 (좌표)
net_displacement_sampled(spec)      → (dx, dy)  ← 관찰창 [0.2s, 3.7s]
direction_label_5(dx, dy, thresh)   → "right" / "left" / "up" / "down" / "does_not_move"
```

**관찰창이 전체 클립이 아니라는 점이 중요하다.** `net_displacement`는 `[0, 4.0s]`를,
`net_displacement_sampled`는 **모델이 실제로 보는 `[0.2s, 3.7s]`**를 잰다. 단일 구간에서는
부호가 같지만 왕복을 해금하면 **정답은 right인데 화면은 left로 보이는** spec이 합법이 된다.
그래서 qa는 후자만 쓴다.

`meta.is_static`은 산술을 무시하고 **무조건 `does_not_move`**다. 태그와 정답이 어긋날 수
없게 한다.

대각선(`|dx|/|dy| ∈ [0.83, 1.2]`)은 **`ValueError`를 던진다.** 현재 노브로는 나올 수 없으니
발생하면 상류 버그이고, 조용히 가까운 축으로 반올림해 틀린 정답을 가르치는 것보다 낫다.

### 원자 연산 체인

```python
CHAIN_DIRECTION = (("window", "first_last"),
                   ("displacement", "obj1"),
                   ("to_label_5", None))
```

질문을 전용 함수가 아니라 **연산 체인**으로 기술한다. 나중의 질문 유형(전환 횟수, 특정
순간의 방향, 가림 중 위치)이 새 배관이 아니라 새 체인이 되게 하기 위해서다. DSL은
아니다 — 파서도 없고 사용자 제공 체인도 없으며 연산은 닫힌 레지스트리다.

---

## 2. MCQ (보상 대상)

```
You are looking at eight frames sampled in order from a short video. They are
evenly spaced in time, half a second apart, and show the same scene. One object
is present. Judge only what the frames show.

Which option correctly describes how the object's position changes?

A. It does not move
B. It moves up
C. It moves to the left
D. It moves to the right
E. It moves down

Answer on a single line with one option letter and nothing else.
```

- 질문 문구는 `phrase_bank.json`의 **16개 중 seed로** 고른다. 검수 기준 세 가지:
  ① 방향을 유도하지 않을 것 ② **움직임을 전제하지 않을 것**(1/5이 정지라 "어느 방향으로
  움직입니까?"는 정지 선택지를 조용히 배제한다) ③ 선택지 목록이 뒤따르는 게 자연스러울 것.
- 선택지 순서는 seed로 섞고 **5개 회전판을 전부 저장**한다.

### 오답 태그

| 정답이 방향일 때 | 정답이 정지일 때 |
|---|---|
| `correct` / `opposite` / `perpendicular` ×2 / `not_moving` | `correct` + 네 방향 이름 그대로 |

정지가 정답이면 어느 방향도 "반대"가 아니므로 태그가 방위명이 된다. 오답 분석에서
"축을 헷갈렸나, 정반대로 갔나, 안 움직인다고 했나"를 구분하는 데 쓴다.

---

## 3. 서술형 (선택지 없음)

```
... (같은 역할 문구)

In one short phrase, describe what the object does.

Answer on a single line with a direction along one axis of the frame, or say
that it stays in place. Answer relative to the frame, not to any object in the
scene. Do not explain and do not describe anything else.
```

**여기 미묘한 균형이 있다.** 처음엔 어휘 제약을 안 뒀더니 실제 모델이
`"moves toward the center of the frame"`이라 답해 **전부 채점 불가**였다. 틀린 게 아니라
못 재는 것이다. 그렇다고 선택지 5개를 알려주면 서술형이 위장 MCQ가 되어
`MCQ − 서술형` gap이 무의미해진다.

그래서 **"축 방향 하나, 또는 제자리"까지만** 알리고 선택지 문구는 재현하지 않는다.
`"does not move"` 대신 `"stays in place"`를 쓴 것도 그래서다 — 둘 다 동의어 사전에 있어
채점되지만, MCQ 선택지 문구를 그대로 옮기지는 않는다.

이 수정 후 probe의 `parse_fail`이 **0.0**이 되었다.

---

## 4. 롤아웃 배분과 온도

```python
for i in range(self.n_rollouts):          # 10
    rot = i % len(question.rotations)     # 5개 회전판에 2회씩
    raw = self.model.ask_video(frames, P.solve_prompt(question, rot),
                               temperature=self.rollout_temperature)   # 1.0
```

### 왜 회전판을 균등 배분하나

`r̄`가 "모델이 B를 좋아함" 같은 **위치 편향을 난이도로 오인**하는 것을 막는다. 회전판을
고정하면 그 편향이 그대로 `r̄`에 들어가 proposer를 잘못 조종한다.

### 왜 온도가 1.0이어야 하나 — 계측의 문제

이것이 R0에서 발견한 가장 중요한 결함이다. 초기 설계는 **solver를 greedy**로 두었고,
근거를 이렇게 적어두었다:

> *"Solving. Greedy by default: we want the model's best answer, not a sample."*

**롤아웃 목적에는 이 논리가 틀렸다.** `r̄`는 난이도 측정값이고, 그러려면 모델의 확률분포에서
뽑아야 한다. greedy로 10번 돌리면 회전판이 5개라 결과가 최대 5가지이고,

```
r̄ = (맞은 회전판 수) / 5  ∈  {0, 0.2, 0.4, 0.6, 0.8, 1.0}
```

즉 **0.2 격자에 갇힌다.** 완료된 50스텝 실행을 확인하니 예측이 정확히 맞았다:

```
721개 clip 전부가 0.2의 배수      (비율 1.000)
74.8%가 0 또는 1
```

`r̄`가 0이나 1이면 **proposer 보상이 정확히 0**이고, GRPO에서도 그룹 내 대비가 없어
**gradient가 0**이다. 학습에 쓸 수 있는 clip이 25%뿐이었고, **원인은 데이터가 아니라
디코딩 설정**이었다.

AZR의 구분이 맞다 — **학습 롤아웃은 샘플링(온도 1.0), 벤치마크 평가는 greedy.**
probe는 평가이므로 `temperature=0.0`을 명시적으로 넘긴다.

### 재현성을 포기한 이유

`torch.manual_seed`는 **프로세스 전역**이다. 샘플링을 재현하려면 모든 샘플 호출을 락
하나로 직렬화해야 하는데, 이제 샘플 호출이 작업의 대부분이라 GPU별 복제본 설계가
무의미해진다. 롤아웃은 본질적으로 확률적 측정이고, **재현이 필요한 곳은 전부 영향받지
않는다** — 렌더링과 정답 계산은 결정론이고 probe는 greedy다.

---

## 5. 병렬 실행

```python
solved = self._map(solve_one, accepted)     # 복제본 수만큼 동시 실행
```

clip은 서로 독립이므로 GPU별 복제본에 나눠 던진다. `_map`은 **결과를 인덱스로 되돌려
순서를 보존**한다 — 채점 코드가 `accepted`와 zip하므로 순서가 섞이면 각 clip의 성적이
엉뚱한 spec에 붙는다.

---

## 6. 채점 (`qa.grade`)

`correct` / `wrong` / **`parse_fail`** 셋을 돌려준다.

**`parse_fail`을 `wrong`과 구분하는 것이 중요하다.** 못 읽은 답은 형식 실패이지 움직임에
대한 주장이 아니다. 합치면 프롬프트 문제가 추론 오류로 위장된다.

- **MCQ**: 선택지 문자(A–E) 또는 선택지 문구를 찾되, **서로 다른 선택지가 복수 매칭되면
  `parse_fail`**. 문자는 독립적으로 서 있어야 인정한다("A yellow circle"의 A를 선택으로
  읽지 않도록).
- **서술형**: `synonyms.json`으로 정규화. **leftmost-longest** 매칭이라
  `"not moving right"`은 확신에 찬 오답이 아니라 `parse_fail`이 된다. 전역 최장 우선으로
  하면 `"moving right"`이 `"not moving"`보다 먼저 먹혀 확신에 찬 오답이 되어버린다.

### 엄격 circular 채점 (probe 전용)

```python
def grade_circular(question, responses):   # 회전판 수만큼의 응답
    if any(g == "parse_fail" for g in grades): return "parse_fail"
    return "correct" if all(g == "correct" for g in grades) else "wrong"
```

**5개 회전판을 전부 맞아야 정답이다.** 선택지 위치를 외운 모델은 최소 한 회전판에서
틀리므로 점수를 못 받는다.
