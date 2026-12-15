# probe — 동결 평가 세트

코드: `scripts/make_probe.py`, `loop_r0.run_probe`

---

## 1. 왜 필요한가

제안 배치는 스텝마다 바뀌므로 그 위에서 잰 정확도는 **모델이 나아진 것인지 문제가 쉬워진
것인지 구분할 수 없다.** probe는 움직이지 않는 자다.

## 2. 구성

```
1,000개 spec = 5개 클래스 × 200개
  right / left / up / down / does_not_move
```

- 클래스별로 정확히 200개. **5-class 균등**이라 정확도를 0.2 기준선과 비교할 수 있고,
  "정지를 한 번도 답하지 않는" 모델이 평균에 묻히지 않고 한 클래스가 통째로 0이 되어
  드러난다.
- 전경·배경·속력·크기는 셀 안에서 균등.
- `sha256`으로 동결. 두 실행이 같은 clip을 채점했는지 확인할 수 있다.

### 저장 순서를 섞는다

```python
rng = np.random.default_rng(np.random.SeedSequence(seed))
order = rng.permutation(len(specs))
return [specs[i] for i in order]
```

**이것이 없어서 실제로 버그가 났다.** 루프는 회전하는 **연속 구간**을 평가하는데, 클래스
순서대로 저장하면 200개 subset이 **전부 한 클래스**가 된다. 정확도가 한 클래스 얘기가
되고, 단일 클래스는 무엇으로든 완벽히 예측되므로 **편법 기준선이 1.0**으로 나온다.
빌드 시점에 run seed로 한 번 섞어 저장 순서를 고정했다.

## 3. 평가 방식

```python
n = min(self.probe_subset, len(self._probe))          # 200
idx = [(cursor + i) % len(probe) for i in range(n)]   # 회전
```

10스텝마다 200개씩, 커서를 돌려가며 평가한다. 50스텝이면 5회 × 200개 = 1,000개로
전체를 한 바퀴 돈다.

- **MCQ는 5개 회전판 전부**를 물어 `grade_circular`로 엄격 채점한다(전부 맞아야 정답).
- **온도 0.0 (greedy).** 학습 롤아웃과 달리 평가는 재현 가능해야 한다.
- 평가가 끝나면 렌더한 프레임을 지운다.

### 비용

200 spec × (MCQ 5회전 + 서술형 1) = **1,200회 비전 호출**. 8 GPU로 15~20분. 이것이
`probe_every=10`인 이유다.

## 4. 기준선 보류

```python
if len(subset) >= self.MIN_BASELINE_N:   # 50
    base = position_shortcut_accuracy(subset).best_single_frame_accuracy
    row["probe_shortcut_baseline"] = ...
    row["probe_lift"] = ...
```

표본이 격자보다 적으면 히스토그램이 산술적 이유로 1.0을 내놓는다. **의미 없는 수치를
계기판에 싣느니 빈칸으로 둔다.**

## 5. 재현성 확인

두 독립 실행(178519, 178679)의 probe 결과가 **소수점까지 동일**했다.

```
step 10:  MCQ 0.565  open 0.680  gap −0.115  base 0.53  lift +0.035
step 50:  MCQ 0.665  open 0.780  gap −0.115  base 0.58  lift +0.085
```

이건 이상 징후가 아니라 **설계가 작동한다는 증거**다 — 고정 세트 + greedy + 결정론 렌더라
학습이 없는 한 값이 변할 이유가 없다.

**따라서 probe 수치의 스텝 간 변동을 "학습"으로 읽으면 안 된다.** subset이 매번 다르므로
(기준선이 0.47~0.58로 흔들리는 게 그 증거) 변동은 subset 잡음이다.

## 6. 임시 세트임을 명시

이 probe는 **train split에서 뽑는다.** 정식 held-out 세트는 M2에서 동결 asset split과 함께
온다. R0가 안정된 자를 갖기 위한 임시물이며 `probe.json`의 `"interim": true`와 README에
기록되어 있다.

## 7. 알려진 한계 — 배경이 전부 단색이다

`make_probe.py`는 asset registry를 넘기지 않고 `sample_direction_batch`를 부르므로, 나오는
spec은 **배경이 `plain`, 전경이 primitive 도형뿐**이다. 실측(`probe.json`, sha
`b5528b0e...`): 배경 `plain` 1000개, 전경 원 336 / 삼각형 326 / 사각형 338, cutout 0개.

**즉 평가가 훈련보다 쉬운 조건이다.** 훈련 clip은 texture·real_crop 배경과 cutout 전경을
쓰는데 평가에는 하나도 없다. 근거가 하나 더 있다 — validator가 대비 부족으로 기각한 30건이
**전부 cutout 또는 texture**였다. 배경이 어려운 쪽이 실제로 더 어렵다는 뜻이고, 그 조건이
평가에서 빠져 있다. 그래서 `probe_mcq_acc`(실측 0.63)는 **관대한 추정치로 읽어야 한다.**

**지금 고치지 않는 이유는 지문이 바뀌기 때문이다.** 배경 구성을 바꾸면 `sha256`이 달라져
지금까지의 실행들과 비교가 끊긴다. 잣대를 바꾸는 것은 M2에서 정식 held-out 세트를 만들 때
한 번에 하는 것이 맞다. 그때 [`08_run_history.md`](08_run_history.md)의 수치들은 새 잣대
기준으로 다시 재야 한다.
