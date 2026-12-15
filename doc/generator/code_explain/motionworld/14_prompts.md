# `motionworld/prompts.py` — 모델에게 보낼 텍스트 조립

원본: [`motionworld/prompts.py`](../../../motionworld/prompts.py) (249줄)

이 파일은 **문자열만 만든다.** `state()`도 정답도 읽지 않는다 — 정답을 아는 프롬프트는
그것을 흘릴 수 있기 때문이다. 모델 고유의 포맷(chat template 등)도 여기 없다. 그래서 같은
텍스트를 어느 backend로든 보낼 수 있다.

---

## solver 쪽

### `SOLVE_ROLE` — 상황 설명

```
You are looking at eight frames sampled in order from a short video. They are
evenly spaced in time, half a second apart, and show the same scene. One object
is present. Judge only what the frames show.
```

**"half a second apart"를 알려주는 이유.** 모델이 8장을 연속 프레임으로 오해하면 이동량을
잘못 해석한다. **"Judge only what the frames show"**는 배경지식으로 추측하지 말라는 지시다.

### `_MCQ_FORMAT`

```
Answer on a single line with one option letter and nothing else.
```

파싱 실패를 줄이는 것이 목적이다. 실측 `parse_fail = 0.0`.

### `_OPEN_FORMAT` — 가장 미묘한 균형

```
Answer on a single line with a direction along one axis of the frame,
or say that it stays in place.
Answer relative to the frame, not to any object in the scene.
Do not explain and do not describe anything else.
```

**세 번 고쳐졌다.**

**1차 (어휘 제약 없음)**: `"Answer on a single line, naming only the motion."`
실제 모델이 `"The yellow circle moves toward the center of the frame."`라고 답했다.
**틀린 게 아니라 못 재는 것**이다(중앙 쪽으로 = 오른쪽으로가 맞다). 전부 `parse_fail`.

**2차 (선택지 전부 나열)**: 그러면 서술형이 **위장 MCQ**가 되어 `MCQ − 서술형` gap이
무의미해진다. probe가 재려는 것이 정확히 그 gap이다.

**3차 (현재)**: **어휘만 제약한다.** "축 방향 하나, 또는 제자리"까지만 알리고 선택지 문구는
재현하지 않는다.

`"does not move"`가 아니라 **`"stays in place"`**를 쓴 것이 그래서다 — MCQ 선택지 문구
`"It does not move"`를 그대로 옮기지 않으면서, 둘 다 동의어 사전에 있어 채점된다.
테스트가 이걸 고정한다(`OPTION_TEXT`의 어느 문구도 프롬프트에 없어야 함).

`"relative to the frame, not to any object"`는 `"toward the center"` 류의 상대 서술을 막는다.

### `solve_prompt`

```python
def solve_prompt(question, rotation=0):
    if question.qtype == "mcq":
        return f"{SOLVE_ROLE}\n\n{question.prompt}\n\n{question.rendered_options(rotation)}\n\n{_MCQ_FORMAT}"
    return f"{SOLVE_ROLE}\n\n{question.prompt}\n\n{_OPEN_FORMAT}"
```

`rotation`이 인자인 것이 핵심이다. **같은 질문의 다섯 회전판**이 각각 다른 프롬프트가 된다.

---

## proposer 쪽

### `N_REFS = 6`

```python
#: AZR uses 6; sampled uniformly, never by recency.
N_REFS = 6
```

AZR과 같은 값이다. 균등 샘플링인 이유는 [`17_buffer.md`](17_buffer.md).

### `_format_refs` — 참조 목록

```python
def _format_refs(refs):
    if not refs:
        return "(none yet -- this is the first video being designed.)"
    ...
    rbar_txt = "unknown" if rbar is None else f"{float(rbar):.2f}"
```

**빈 목록의 처리가 버그였다.** 예전에는 제목
(`"Here are videos that have already been tried..."`)만 있고 아래가 비어 있어 프롬프트가
**잘려나간 것처럼** 보였다. 시딩 단계가 생긴 뒤로는 콜드 스타트에서만 나온다.

**`r_bar = None`이 `"unknown"`으로 나온다.** 시딩 레코드는 아직 안 풀렸다 — **0.0으로 적으면
"아무도 못 푼 문제"라는 거짓말**이 된다.

### `target_instruction` — 답 클래스 배정

```python
def target_instruction(target):
    if target.get("is_static"):
        return 'This particular video must be one where the object DOES NOT MOVE: ...'
    return f'This particular video must move {d}: set "direction" to "{d}" ...'
```

**왜 필요했나.** 자유롭게 두었더니 제안자가 **721개 중 정지 clip을 0개** 냈다. 다섯 답 중
하나가 self-play 데이터에 통째로 없었고, 고른 방향도 left가 right의 3배였다.

**무엇을 뺏지 않는가.** 방향과 정지 여부만 정해주고 **속력·크기·시작위치·전경·배경은 전부
제안자가 고른다.** 난이도가 실제로 사는 곳은 후자다.

### `propose_prompt` — 다섯 조각

```python
return body + target_instruction(target) + _knob_contract(cfg)
```

`body`는 역할 + 참조 + 모드 지시다.

**모드 둘**:

```
[generate]  Design a new video whose success rate you expect to land between
            0.2 and 0.5. A video the solver always gets right teaches nothing,
            and one it never gets right teaches nothing either.

[mutation]  Pick exactly one of the videos above and change at most two of its
            fields, aiming for a success rate between 0.2 and 0.5.
```

**0.2~0.5가 0.5 중심이 아닌 이유**는 docstring에 유도가 적혀 있다 — 보상 `1−r̄`는 단조
감소이고, `r̄=0`의 절벽 때문에 기대보상이 `n_rollouts=10`에서 `p ≈ 0.22`에 봉우리를 갖는
텐트가 된다. 자세한 것은 [`16_rewards.md`](16_rewards.md).

> **프롬프트에 보상 공식은 적지 않는다.** `1-r_bar`, `reward`, `cliff` 어느 단어도 없다.
> 모델에게 알리는 것은 **목표 대역뿐**이다.

### `_knob_contract` — 계약서

허용 키와 범위, 그리고 **영상이 만족해야 할 제약**을 적는다. 여기가 R0에서 가장 많이
고쳐진 부분이다.

```
- Over the clip the object travels T = "speed_pct" x 36 pixels, and needs that
  much room AHEAD of it. It also needs clearance from the edges:
  C = 30 + 1.6 x "size_px". Place it on the OPPOSITE side from where it is heading:
    right: x from C to (448 - C - T)      left: x from (C + T) to (448 - C)
    down:  y from C to (448 - C - T)      up:   y from (C + T) to (448 - C)
  The other coordinate is free anywhere from C to (448 - C).
  Pick values comfortably inside these ranges, never at the ends.
```

**다섯 번의 수정 이력** (전부 실제 관측이 다음 버전을 만들었다):

| 버전 | 내용 | 관측된 결과 |
|---|---|---|
| 1차 | 규칙만 ("여백 30px") | 8B가 `7% × 4초 = 250px`를 계산 못 해 **전 배치 기각** |
| 2차 | 오른쪽 예시 하나 | "x는 작게"로 일반화 → **좌이동이 x=150에서 출발** |
| 3차 | 네 방향 좌표 전부 명시 | **그대로 베낌.** 721제안 → 44조합, 편법 기준선 **1.000** |
| 4차 | 공식화 (`x from 40 to 400−T`) | **끝값 40을 그대로 집음.** 반지름 무시라 또 기각 |
| **5차** | `C = 30 + 1.6 × size_px` + "끝값 금지" | 수락률 50~70%, 고유 조합 129개 |

**`1.6`은 임의가 아니다.** validator의 실제 경계는 `여백 + bounding_radius`이고
`bounding_radius`는 원 1.0 / 정사각형 1.2533 / **정삼각형 1.5551**배다. 1.6은 모든 도형·크기를
덮는 최소 상한이다(삼각형 size 28에서 필요 73.5 vs 공식 74.8).

마지막에 **복사 금지 지시**가 붙는다:

```
Choose fresh numbers. Do not reuse the values from the videos listed above,
and vary speed, size and position between proposals -- a set of videos that
all share a few values teaches nothing, however well each one is judged.
```

> **교훈**: *베낄 수 있는 예시는 반드시 베껴진다.* 이건 프롬프트 품질 문제가 아니라
> **데이터 다양성 문제**로 나타났고, 계기판이 없었다면 못 잡았을 것이다.

---

## `parse_proposal` — 관대한 JSON 추출

```python
start = text.find("{")
depth = 0; in_str = False; esc = False
for i in range(start, len(text)):
    ch = text[i]
    if in_str:
        if esc: esc = False
        elif ch == "\\": esc = True
        elif ch == '"': in_str = False
        continue
    if ch == '"': in_str = True
    elif ch == "{": depth += 1
    elif ch == "}":
        depth -= 1
        if depth == 0:
            return json.loads(text[start:i+1])
```

**중괄호를 세면서 문자열 상태를 추적한다.** 단순히 첫 `{`와 마지막 `}` 사이를 자르면
`{"a": "}"}` 같은 입력에서 깨진다.

동작:

```python
'```json\n{"a": 1}\n```'          → {"a": 1}
'Sure! {"a": 1} hope that helps'  → {"a": 1}
'{"a": "}"}'                      → {"a": "}"}    ← 문자열 안의 중괄호
'no json here'                    → ValueError
'{unterminated'                   → ValueError
```

**왜 이렇게까지 관대한가.** 파싱 거부는 **제안 하나를 통째로 버리는 일**이다. 코드펜스나
인사말 때문에 배치를 낭비할 이유가 없다. 다만 **객체가 아예 없으면 오류**다 — 그건 루프가
`parse_fail`로 기록하는 정당한 결과이고, 예외로 죽지 않는다.
