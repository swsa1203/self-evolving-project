# `motionworld/eval_stub.py` — 위치 편법 기준선

원본: [`motionworld/eval_stub.py`](../../../motionworld/eval_stub.py) (384줄)

이 파일은 하나의 질문에 답한다: **"움직임을 전혀 안 보고, 한 장면의 위치만으로 정답을
얼마나 맞힐 수 있나?"**

그 답이 self-play 보상의 기준선이 된다.

---

## 왜 이 파일이 존재하나

단방향 clip에서 물체가 4초 동안 화면의 40~72%를 가로지르는데 화면 밖으로 못 나가면,
**오른쪽으로 갈 물체는 반드시 왼쪽에서 출발**해야 한다. 이건 샘플러의 버그가 아니라
"고정 방향 + 긴 이동 + 경계"가 곱해진 **기하학적 강제**다.

self-play에서 이게 치명적인 이유는 **루프가 주는 보상을 정확히 그대로 최대화**하기
때문이다. raw accuracy를 보상으로 주면 solver는 움직임을 하나도 이해하지 못한 채 편법
천장까지 올라가고, 계기판에는 "성능이 올랐다"고 찍힌다.

**이 누수는 단방향에서 구조적으로 제거할 수 없다.** 속력을 낮추면 안 보이고, 경계를 풀면
누수가 마지막 프레임으로 이사한다. 그래서 R0의 선택은 *없애기*가 아니라 **재서 보상에서
빼기**다.

---

## 상수들

```python
DIRECTIONS = LABELS               # qa에서 가져옴, 5개
CHANCE = 1.0 / 5 = 0.2
STATIC_CONFIDENCE = CHANCE        # 정지 clip의 신뢰도를 chance로 고정
MIN_REFERENCE_N = 50              # 이보다 적으면 "모른다"고 답함
```

**라벨을 qa에서 가져오는 이유.** 두 파일이 각자 라벨 목록을 들면 언젠가 어긋난다.
편법 측정은 "정답을 위치로 맞히기"이므로 **정답의 정의는 qa 소관**이다.

---

## `_auto_bins` — 격자를 표본에 맞춘다

```python
def _auto_bins(n: int) -> int:
    return max(4, min(20, int((max(n, 1) / 8.0) ** 0.5)))
```

칸당 약 8개가 되도록 격자 크기를 정한다.

```
n=100  → 4×4  =  16칸
n=2000 → 15×15 = 225칸
n=8000 → 20×20 = 400칸
```

**고정 격자는 양쪽 끝에서 틀린다.**

- **너무 촘촘하면**: 훈련점이 각자 칸을 차지해 held-out 점이 **빈 칸**에 떨어지고 다수결
  fallback을 탄다. 기준선이 **실제보다 낮게** 나온다. 실측: 200표본을 12×12(144칸)에 넣으면
  **0.33**, 맞는 격자로는 **0.51**.
- **너무 성기면**: 실제로 다른 위치가 한 칸에 뭉개진다.

표본 수에 묶어두면 **크기가 다른 probe 부분집합끼리도 값이 비교 가능**해진다. 고친 뒤
n=60/200/1000에서 전부 0.53으로 안정됐다.

---

## `_Histogram` — 위치로 답을 예측하는 분류기

```python
class _Histogram:
    def __init__(self, feat, labels, bins):
        self.lo = feat.min(0); hi = feat.max(0)
        self.span = np.where(hi > self.lo, hi - self.lo, 1.0)   # 0으로 나누기 방어
        counts = np.zeros((bins, bins, 5))
        for (a, b), l in zip(self._cell(feat), labels):
            counts[a, b, l] += 1
        self.majority = int(np.bincount(labels, minlength=5).argmax())

    def predict(self, feat):
        c = self.counts[cells[:,0], cells[:,1]]         # (n, 5)
        total = c.sum(1)
        pred = np.where(total > 0, c.argmax(1), self.majority)
        conf = np.where(total > 0, c.max(1) / max(total,1), CHANCE)
        return pred, conf
```

**격자를 훈련 데이터의 범위로 정규화한다** — 절대 픽셀 좌표가 아니라 "이 배치에서 어느
쯤"이다.

**빈 칸의 처리가 중요하다.** 예측은 전체 다수결로 fallback하고, **신뢰도는 chance**를 준다.
"이 칸에 대해 아는 게 없다"를 1.0이 아니라 0.2로 표현해야 뒤의 가중치가 망가지지 않는다.

**신뢰도 = 칸의 최빈 클래스 비율.** 칸에 오른쪽 8개·왼쪽 2개가 있으면 0.8이다. "위치가
이 정도로 답을 알려준다"는 뜻이다.

---

## `_heldout_histogram_accuracy` — 정직한 측정

```python
tr, te = _split(len(labels), seed)      # 절반씩
hist = _Histogram(feat[tr], labels[tr], bins)
pred, _ = hist.predict(feat[te])
return float((pred == labels[te]).mean())
```

**같은 행으로 fit하고 평가하면 누수가 아니라 암기를 재게 된다.** 칸마다 답을 외운 뒤 그
답을 맞히는 것은 아무것도 증명하지 않는다. 절반으로 학습하고 나머지 절반으로 평가한다.

---

## `position_shortcut_accuracy` — 8프레임 전부에서 재고 최댓값

```python
per_frame = tuple(_heldout_histogram_accuracy(pos[:, k, :], labels, ...)
                  for k in range(8))
best_k = argmax(per_frame)
```

**왜 첫 프레임만 보지 않나.** 모델은 **가장 잘 새는 프레임**을 쓸 수 있다. 첫 프레임만
재는 것은 관대하다. `best_single_frame_accuracy`가 **적대적 상한**이고, 보상에서 빼야 할
값이다.

**`chance`는 모듈 상수가 아니라 배치에서 읽는다.** `1 / (배치에 실제로 등장한 라벨 수)`다.
`static_fraction=0`으로 뽑은 배치에는 클래스가 4개뿐이라 chance가 0.25인데, 여기에 5지용
상수 0.2를 찍으면 chance를 낮게 보고해 누수를 과대평가하게 된다.

실측 (2000 clip, 정지 20% 포함):

```
chance 0.2 | first 0.517 | best 0.547 (frame 37)
per-frame: [0.517, 0.516, 0.543, 0.478, 0.457, 0.537, 0.546, 0.547]
```

**중간 프레임(0.457)이 가장 덜 새고 양 끝이 가장 많이 샌다.** 궤적의 중간은 방향별로 위치가
겹치지만 시작과 끝은 갈리기 때문이다.

`ShortcutReport`는 이 값들을 전부 담아 돌려준다 — 나중에 "어느 프레임이 문제인가"를 물을 수
있게.

---

## `classify_position_shortcut` — clip 하나하나의 신뢰도

```python
def classify_position_shortcut(specs, train_specs=None, *, frame=0, bins=None):
    ref = train_specs if train_specs else specs
    if len(ref) < MIN_REFERENCE_N:
        return ([DIRECTIONS[_label_index(s)] for s in specs], [CHANCE] * len(specs))
    hist = _Histogram(ref_feat, ref_lab, bins)
    pred, conf = hist.predict(feat)
    confs = [STATIC_CONFIDENCE if s.meta.is_static else float(c) for s, c in zip(specs, conf)]
```

**배치 API와 샘플 API의 차이.** 위 함수는 "이 배치 전체에서 위치가 몇 % 맞히나"를 주고,
이 함수는 **"이 clip 하나의 답을 위치가 얼마나 알려주나"**를 준다. 후자가 `loss_weight`로
들어간다.

**참조가 50개 미만이면 chance를 돌려준다.** 이게 실제 버그를 고친 부분이다. 16개를 4×4
격자에 넣으면 **칸마다 하나씩**이라 모든 칸이 "100% 순수"로 읽힌다. 신뢰도가 1.0이 되고
`w_shortcut = 1 − 1.0 = 0`이 되어 **첫 스텝의 모든 샘플이 loss weight 0**이 된다. 실제 실행
step 1이 정확히 그랬다(`shortcut_conf 1.0`, `loss_weight 0.0`).

**희소성에서 확신을 만들어내지 않는다** — 모르면 "모른다"고 답하고 가중치를 온전히 남긴다.

**`train_specs`를 따로 받는 이유.** 제안 배치는 16개뿐이라 자기 자신으로는 히스토그램을
못 세운다. 루프는 **버퍼 전체**를 참조로 넘긴다.

### 정지 clip의 pin — 지시대로 했지만 이견을 기록해 둠

R0 지령은 "정지 clip은 위치로 판정 불가 → 신뢰도 0.2"를 요구했고 그대로 구현했다.
**다만 전제가 틀렸다**: 정지 clip만 화면 중앙에서 출발할 수 있다(이동 clip은 도움닫기
공간이 필요해 기하학적으로 불가). 즉 **중앙 위치는 오히려 "정지"의 강한 단서**다.
0.2 고정은 편법 크기를 **과소평가**한다. 이 점을 코드 주석과 README에 남겼다.

---

## `evaluate_solver` — lift

```python
solver_acc = (pred == truth).mean()
baseline = position_shortcut_accuracy(specs).best_single_frame_accuracy
return {"solver_accuracy": ..., "shortcut_baseline": baseline,
        "lift": solver_acc - baseline, ...}
```

**`lift`가 진짜 신호다** — 움직임을 읽어야만 얻는 부분. 검증된 동작:

| solver | 정확도 | lift |
|---|---|---|
| 완벽 | 1.00 | **+0.29** |
| 위치만 읽음 | 0.68 | **−0.03** |
| 무작위 | 0.25 | −0.46 |

위치만 읽는 solver가 **정확도 0.68을 받고도 lift ≈ 0**인 것이 이 설계의 요점이다.

---

## `sample_direction_batch` — 에셋 없이 도는 최소 배치

```python
def sample_direction_batch(n, *, cfg=None, render=None, seed=0,
                           static_fraction=0.0, directions=None):
```

**M2 sampler의 임시 대역이다.** plain 배경 + primitive만 쓰므로 에셋 레지스트리가 없어도
돈다. 테스트와 probe 빌드가 이걸 쓴다.

**실제 생성기와 같은 `sample_start_xy`를 쓴다.** 이게 중요하다 — 다른 방식으로 시작 위치를
뽑으면 **재려는 편법이 재현되지 않는다.**

`static_fraction`으로 정지 clip을 섞어 5-class가 된다. 정지 clip은 이동량이 0이라 **시작
위치 제약이 없다** — 중앙을 포함해 어디서든 시작할 수 있는 유일한 종류다.

`directions`로 한 방향만 뽑을 수 있다. probe 빌드가 클래스별로 채울 때 쓴다.

불가능한 노브 조합(`sample_start_xy`의 `ValueError`)은 `continue`로 재샘플한다.

---

## CLI

```bash
python -m motionworld.eval_stub --n 8000
```

배치를 만들어 편법 기준선을 출력한다. 마지막 줄이 실질적인 요약이다:

```
A solver's real signal is (its accuracy) - 54.7%.
```
