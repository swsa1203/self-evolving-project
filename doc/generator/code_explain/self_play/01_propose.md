# 1단계 propose — 버퍼, 시딩, 프롬프트

코드: `loop_r0.py` (`seed_buffer`, `_assign_targets`, `_propose_one`),
`buffer.py`, `prompts.py`, `knobs.py`

---

## 1. 버퍼 (`buffer.py`)

### 무엇을 저장하나

레코드 하나 = **"과거에 낸 문제 하나 + 그게 얼마나 어려웠는지"**.

```python
@dataclass
class Record:
    spec_sha: str      # spec의 sha256 — 이게 키
    spec: Spec         # 완전한 영상 명세
    r_bar: float|None  # solver 정답률. 시딩 레코드는 None
    step: int          # 몇 번째 스텝에서 나왔나
    knobs: dict        # 7개 노브 요약 (프롬프트에 넣을 형태)
```

`r_bar`가 핵심이다. **문제의 난이도를 코드가 측정한 값**이고, proposer에게 돌려주는
유일한 피드백이다. 시딩 단계 레코드는 아직 아무것도 풀지 않았으므로 `None`이고,
프롬프트에 `"unknown"`으로 표시된다 — 측정한 값과 안 잰 값을 섞지 않는다.

### 왜 sha256을 키로 쓰나

```python
def add(self, spec, r_bar, step):
    sha = spec_sha256(spec)
    self._records[sha] = rec        # 같은 spec 재제안 시 덮어씀
```

같은 spec을 두 번 제안하면 새 항목이 생기는 게 아니라 **최신 측정치로 갱신**된다.
중복이 버퍼를 부풀려 "다양한 문제를 많이 냈다"는 착시를 만드는 것을 막는다.
`MAX_RECORDS = 16384`(AZR의 Max Programs)를 넘으면 오래된 것부터 버리지만, 50스텝
실행은 수백 개라 실제로는 걸리지 않는다.

### 참조 추출 — 균등 6개

```python
def sample_refs(self, k, rng):
    idx = rng.choice(len(recs), size=min(k, len(recs)), replace=False)
```

**최신 6개나 최고점 6개가 아니라 균등 무작위 6개**다. AZR도 같은 선택을 했고, 그
근거를 명시한다 — recency 기반 샘플링을 시도했다가 **붕괴 조짐을 관찰**하고 균등으로
정착했다. 최신만 보면 직전 스텝을 계속 베끼고, 최고점만 보면 한 점으로 수렴한다.

### 붕괴 감시 — 노브 거리

spec을 정규화된 벡터로 바꿔 유클리드 거리를 잰다 (`knobs.knob_vector`):

| 성분 | 정규화 |
|---|---|
| `speed_pct` | `(값 − 5.0) / (9.0 − 5.0)` |
| `size_px` | `(값 − 14) / (28 − 14)` |
| `start_xy` | `x/448`, `y/448` |
| `direction` | one-hot 4차원 |
| `foreground` | one-hot 4차원 |
| `background` | one-hot 3차원 |
| `is_static` | 0 또는 1 |

연속 노브를 각자의 밴드 폭으로 나누는 이유는 **"조금 빠름"과 "다른 도형"이 거리에
비슷한 크기로 기여**하게 하기 위해서다. 그래야 한 축이 거리를 독점하지 않는다.

`nearest_distances()`가 각 레코드에서 가장 가까운 다른 레코드까지의 거리를 준다.
**0으로 가면 제안이 서로 겹친다는 뜻**이고, 실제로 이 값이 0.234 → 0.041로 떨어진 것이
첫 실행 붕괴의 신호였다.

### 버퍼에 들어가는 것 / 안 들어가는 것

| | 들어가나 |
|---|---|
| 파싱 실패한 제안 | ✗ |
| validator가 기각한 제안 | ✗ (`rejected.jsonl`에만) |
| 시딩에서 통과한 제안 | ✓ (`r_bar=None`) |
| 통과해서 채점된 제안 | ✓ (`r_bar` 포함) |
| **`r̄`가 0이나 1이어서 보상 0인 제안** | **✓** |

마지막 줄이 AZR과 일치하는 중요한 지점이다. **학습가능성 점수를 못 받아도 검증만
통과하면 버퍼에 쌓인다.** 보상이 0인 것과 참조 가치가 없는 것은 다르다.

**한계**: proposer는 참조로 **성공 사례만** 본다. "이 조합은 경계를 벗어나 버려졌다"는
정보가 프롬프트로 돌아가지 않는다. 지금 `bound` 기각이 배치의 30~50%로 유지되는 이유의
일부일 수 있으나, 검증되지 않은 추측이다.

---

## 2. 시딩 단계 (`seed_buffer`)

빈 버퍼로 step 1을 시작하면 **참조가 하나도 없고, 16개 프롬프트가 전부 동일**하다.
AZR은 이를 정면으로 다루는 시딩 단계를 두고, 우리도 같은 구조를 따른다.

```python
def seed_buffer(self, target_size=None, max_rounds=20):
    target_size = target_size or self.batch_size * SEED_BATCH_FACTOR   # 16×4 = 64
    self.buffer.add(zero_spec(self.cfg, self.render), None, 0)
    for rnd in range(max_rounds):
        if len(self.buffer) >= target_size: break
        for i, target in enumerate(self._assign_targets(self.batch_size)):
            spec, outcome, _ = self._propose_one("generate", rng, -rnd-1, i, target)
            if outcome != "proposed": continue
            if validate(spec, registry=..., cfg=...): continue
            self.buffer.add(spec, None, 0)
```

**핵심은 solve를 건너뛴다는 것이다.** propose + validate만 하므로 **비전 호출이 0**,
렌더링도 0이다. 짧은 텍스트 생성 수백 번이라 거의 공짜다.

### 제로 스펙 (`zero_spec`)

AZR의 `def f(x): return x` + `"Hello World"`에 해당한다. 버퍼가 완전히 빌 때만 쓰이는
손으로 쓴 유효 clip 하나다.

```python
{"direction": "right", "speed_pct": 6.0, "size_px": 20.0,
 "start_xy": [90.0, 224.0], "foreground": "circle",
 "background": "plain", "is_static": False}
```

필수는 아니다 — 모델은 스키마만 보고도 시작할 수 있다. 다만 **차가운 제안자에게 구체적인
합법 예시 하나를 주는 것**이 step 1의 실패 모드를 하나 없앤다.

실제 실행에서 라운드당 9~12개씩 쌓여 6~7라운드에 64개를 채웠다.

---

## 3. 목표 클래스 배정 (`_assign_targets`)

프롬프트를 만들기 **전에** 루프가 16개 제안 각각에 답 클래스를 배정한다.

```python
static_every = round(1 / cfg.static_clip_fraction)   # 0.10 → 10
# right, left, up, down 순환 + 10개마다 하나는 static
```

**왜 필요했나**: 자유롭게 두었더니 **721개 제안 중 정지 클립이 0개**였다. 다섯 개 답 중
하나가 self-play 데이터에 통째로 없었고, 고른 방향도 left가 right의 3배였다.

**무엇을 뺏지 않는가**: 방향과 정지 여부만 정해주고 **속력·크기·시작위치·전경·배경은
전부 proposer가 고른다**. 난이도가 실제로 사는 곳은 후자다.

스텝마다 배정 순서를 회전시켜, 같은 인덱스가 늘 같은 클래스를 받아 generate/mutation
모드와 결합되는 것을 막는다.

**남은 문제**: 배정해도 `up`은 수락률이 0.5%다. 자세한 것은
[08_run_history](08_run_history.md).

---

## 4. 프롬프트 조립 (`prompts.propose_prompt`)

다섯 조각이 순서대로 붙는다.

### 조각 1 — 역할

```
You design short synthetic videos that test whether a vision model can read
the direction an object moves. Each video is defined by a small set of knobs.
```

### 조각 2 — 참조 (버퍼에서 온 6개)

```
Here are videos that have already been tried, with the fraction of attempts
the solver answered correctly:

1. {"background": "texture", "direction": "left", "foreground": "circle",
    "is_static": false, "size_px": 20.0, "speed_pct": 6.0,
    "start_xy": [330.0, 150.0]}
   solver success rate: 0.90
```

버퍼가 비면 `(none yet -- this is the first video being designed.)`가 들어간다.
예전에는 제목만 있고 목록이 비어 프롬프트가 **잘려나간 것처럼** 보였다.

### 조각 3 — 모드 지시 (generate / mutation 1:1)

```
[generate]
Design a new video whose success rate you expect to land between 0.2 and 0.5.
A video the solver always gets right teaches nothing, and one it never gets
right teaches nothing either.

[mutation]
Pick exactly one of the videos above and change at most two of its fields,
aiming for a success rate between 0.2 and 0.5. Keep every other field as it was.
```

버퍼가 비면 mutation은 **강제로 generate로 바뀐다**(고칠 대상이 없으므로).

> **0.2~0.5가 0.5 중심이 아닌 이유** — proposer 보상은 `1 − r̄`이고 이건 단조 감소라
> 수식만 보면 "가능한 한 어렵게"를 가리킨다(10번 중 1번 맞으면 0.9, 5번 맞으면 0.5).
> 이를 막는 것은 **`r̄ = 0`에서 보상이 0으로 떨어지는 절벽**이다. 이항분포로 적분하면
> 기대보상이 텐트 모양이 되고 `n_rollouts=10`에서 봉우리는 **p ≈ 0.225**다.
> 자세한 것은 [05_score](05_score.md).
>
> 프롬프트에 보상 공식 자체는 **적지 않는다.** 알리는 것은 목표 대역뿐이다.

### 조각 4 — 목표 클래스

```
This particular video must move up: set "direction" to "up" and
"is_static" to false.
```

정지면 `This particular video must be one where the object DOES NOT MOVE: ...`

### 조각 5 — 노브 계약서 (`_knob_contract`)

```
Emit a single JSON object with exactly these keys:
  "direction":  one of ['right','left','up','down'], or null when "is_static" is true
  "speed_pct":  number in [5.0, 9.0] -- how far the object moves between
                neighbouring frames, as a percentage of frame width
  "size_px":    number in [14.0, 28.0] -- radius of the object
  "start_xy":   [x, y] in screen pixels; the frame is 448 by 448, x grows to
                the right and y grows downward
  "foreground": one of ['circle','square','triangle','cutout']
  "background": one of ['plain','texture','real_crop']
  "is_static":  true or false

Constraints the video must satisfy, or it is discarded:
  - The object must stay at least 30 pixels inside every edge for the whole
    4 second clip.
  - Over the clip the object travels T = "speed_pct" x 36 pixels, and needs
    that much room AHEAD of it. It also needs clearance from the edges:
    C = 30 + 1.6 x "size_px". Place it on the OPPOSITE side from where it is
    heading:
      right: x from C to (448 - C - T)      left: x from (C + T) to (448 - C)
      down:  y from C to (448 - C - T)      up:   y from (C + T) to (448 - C)
    The other coordinate is free anywhere from C to (448 - C).
    Pick values comfortably inside these ranges, never at the ends.
  - The object must be clearly visible against the background.
  - If "is_static" is true the object must not move at all.

Choose fresh numbers. Do not reuse the values from the videos listed above,
and vary speed, size and position between proposals -- a set of videos that
all share a few values teaches nothing, however well each one is judged.

Reply with the JSON object only. No prose, no code fences.
```

### 이 계약서가 다섯 번 고쳐진 과정

발표에서 가장 흥미로운 부분일 수 있다. 매번 **관측된 실패**가 다음 버전을 만들었다.

| 버전 | 내용 | 관측된 결과 |
|---|---|---|
| 1차 | 규칙만 ("여백 30px 안에 머물 것") | 8B가 "7% × 4초 = 250px"를 계산 못 해 **전 배치 경계 이탈 기각** |
| 2차 | 오른쪽 예시 하나 ("x는 100 이하") | "x는 작게"로 일반화 → **좌이동이 x=150에서 출발**, 갈 곳 없음 |
| 3차 | 네 방향 좌표 전부 명시 | **그대로 베낌.** 721제안 → 44조합, 속력 7.0이 65%, 편법 기준선 **1.000** |
| 4차 | 공식화 (`x from 40 to 400−T`) | **범위 끝값 40을 그대로 집음.** 40은 반지름 무시라 또 기각 |
| **5차** | 크기 반영 여유 `C = 30 + 1.6 × size_px` + "끝값 금지" | 수락률 50~70%, 고유 조합 129개 |

`1.6`은 임의가 아니다. validator의 실제 경계는 `여백 + bounding_radius`이고
`bounding_radius`는 원 1.0배 / 정사각형 1.2533배 / **정삼각형 1.5551배**다. 1.6은
모든 도형·크기를 덮는 최소 상한이다(삼각형 size 28에서 필요 73.5 vs 공식 74.8).

> **교훈**: *베낄 수 있는 예시는 반드시 베껴진다.* 이건 프롬프트 품질 문제가 아니라
> **데이터 다양성 문제**로 나타났고, 계기판(`knob_entropy`, `nearest_dist`)이 없었다면
> 못 잡았을 것이다.

---

## 5. 모델 호출

```python
raw = self.model.ask_text(prompt)     # 온도 1.0, top-p 1.0
```

**proposer와 solver 둘 다 온도 1.0으로 샘플링한다.** 초기에는 결정론을 위해 둘 다
greedy였는데, 빈 버퍼인 step 1에서 프롬프트가 동일하므로 **16개 제안이 바이트 단위로
같았다**. 계기판의 `knob_entropy 0.0`, `nearest_dist 0.0`이 즉시 드러냈다.

샘플링은 **의도적으로 seed를 주지 않는다.** `torch.manual_seed`가 프로세스 전역이라
재현성을 지키려면 모든 샘플 호출을 락 하나로 직렬화해야 하고, 그러면 GPU별 복제본
설계가 무의미해진다. 재현이 필요한 곳(렌더·정답·probe)은 전부 결정론이거나 greedy다.

---

## 6. 응답 파싱 (`prompts.parse_proposal`)

코드펜스나 잡담이 붙어도 살리도록 **첫 번째 균형 잡힌 JSON 객체**를 문자열 상태를
추적하며 뽑는다(따옴표 안의 `}`를 중괄호로 세지 않음).

```python
'```json\n{"a": 1}\n```'          → {"a": 1}
'Sure! {"a": 1} hope that helps'  → {"a": 1}
'{"a": "}"}'                      → {"a": "}"}    # 문자열 안의 중괄호
'no json here'                    → ValueError → parse_fail로 기록
```

**파싱 실패는 예외로 죽지 않고 결과로 기록된다.** 실제 50스텝 실행에서 `parse_fail`은
0건이었다.

---

## 7. 노브 → spec 전개 (`knobs.spec_from_knobs`)

### proposer가 고르는 것 / seed에서 파생되는 것

| proposer가 고름 | seed에서 파생 |
|---|---|
| 방향, 속력, 크기, 시작위치, 전경종류, 배경종류, 정지여부 | 색(7색 팔레트), cutout 에셋 id, 배경 사진 id, 텍스처 종류, 카메라, 구간 배치 |

이 분리 덕분에 **"노브 + seed → 픽셀"이 완전한 결정론**이다. spec 파일 하나면 영상이
재현된다.

시작위치는 **화면 좌표(0~448)로 받아 내부에서 월드 좌표로 +224 변환**한다. 모델이
추론하기 쉬운 좌표계로 받고 변환은 코드가 한다.

> `start_xy`는 **반드시 모델이 제시해야 한다.** 없으면 `KnobError`다. `knobs.py`는
> `sample_start_xy`를 호출하지 않는다 — 위치를 고르는 것이 곧 난이도 손잡이이기 때문.

### "못 쓰는 것"과 "나쁜 것"의 구분

```python
# 구조적으로 불가능 → KnobError (제안 자체가 무효)
{"direction": "sideways"}   {"speed_pct": "fast"}   {"start_xy": "middle"}

# 나쁘기만 함 → 그대로 통과시켜 validator가 판정
{"speed_pct": 99.0}   → spec 생성됨 → 2단계에서 'speed'/'bound'로 기각
```

**의도적 설계다.** 여기서 값을 조용히 조정(clamp)하면 proposer가 봐야 할 기각 사유가
사라진다. 나쁜 제안은 **보고되어야지 수리되어서는 안 된다.**

---

## 8. 실패의 기록

기각된 제안은 노브째로 `rejected.jsonl`에 남는다.

```json
{"step": 3, "knobs": {"direction": "up", "speed_pct": 7.0, "size_px": 20.0,
 "start_xy": [224.0, 120.0], ...}, "rejections": [{"rule": "bound", ...}]}
```

**수락이 0인 스텝은 제안을 적어두지 않으면 진단이 불가능하다.** 실제로 이 로그가
4차 프롬프트의 "끝값 40" 문제와 `up` 방향 문제를 즉시 특정해 주었다.
