# 2·3단계 validate와 배치 충전

코드: `validate.py`, `loop_r0.run_step`

---

## 1. 다섯 규칙

`validate(spec)`은 예외로 첫 문제에서 멈추지 않고 **모든 기각 사유를 리스트로** 돌려준다.
사유별 히스토그램을 만들 수 있어야 하기 때문이다.

| 코드 | 규칙 | 무엇을 보나 |
|---|---|---|
| `PARSE_FAIL` | `schema` | PoC 잠금: 물체 1개, 구간 1개, 카메라 정지, 회전·성장 0 |
| `CONTENT_REJECT` | `bound` | **41개 프레임 시각 전부**에서 여백 30px 침범 |
| `CONTENT_REJECT` | `speed` | 7개 인접 샘플 간격이 5~9% 밴드 안인지 |
| `CONTENT_REJECT` | `transition_outside_window` | 구간 전환이 `[0.7, 3.2]` 안인지 |
| `CONTENT_REJECT` | `contrast` | CIELAB ΔE76 평균≥25 **와** 5퍼센타일≥12 |
| `CONTENT_REJECT` | `asset` | 미등록 id / eval 에셋 누수 |

`validate()`는 스키마 실패 시 **조기 반환**한다 — 내용 규칙은 형식이 온전한 spec을
전제하기 때문이다.

## 2. 짚어둘 세 가지

**경계는 `size_px`가 아니라 `bounding_radius()`로 잰다.** 삼각형은 1.5551배라, 순진하게
`size_px`를 쓰면 조용히 잘린 채 통과한다.

**대비는 배경 레이어만 렌더해서 잰다.** 물체를 그린 최종 프레임을 보면 그건 픽셀에서
GT를 역산하는 것이 된다. 물체 색은 spec(primitive) 또는 manifest(cutout)에서 온다.
8개 샘플 중 **가장 나쁜 것**이 판정을 지배한다 — 한 프레임이라도 안 보이면 과제가 깨진다.

**전환 창 규칙은 지금 휴면 상태다.** PoC가 구간을 1개로 잠그므로 전환이 없다. 왕복을
해금하는 순간 자동으로 작동하며, 모델이 못 보는 앞뒤 꼬리(0~0.2초, 3.7~4.0초)에 사건을
숨기는 경로를 막는다. 이 규칙은 `validate()`가 스키마 실패 시 조기 반환하기 때문에
**공개 함수 `check_transitions()`로 노출**되어 있다 — 구간 잠금과 독립적으로 테스트할
유일한 방법이다.

## 3. 기각의 기록

```python
if rej:
    reject_counts.update(_rejection_counts(rej))
    self._log_reject(step, knobs_from_spec(spec), [...])   # rejected.jsonl
else:
    accepted.append(spec)
```

계기판에는 사유별 카운트가, `rejected.jsonl`에는 **노브 전체**가 남는다. 한 spec이
두 규칙에 걸리면 카운트는 둘 다 오르지만 `content_reject`는 1이다.

---

## 4. 배치 충전 (top-up)

```python
topped_up = 0
if len(accepted) < self.batch_size and len(self.buffer):
    pool = [r.spec for r in self.buffer.records]
    shortfall = self.batch_size - len(accepted)
    pick = rng.choice(len(pool), size=min(shortfall, len(pool)), replace=False)
    accepted += [pool[i] for i in pick]
    topped_up = len(accepted) - n_fresh
```

**왜 필요한가**: 통과분이 8~11/16이면 배치가 의도한 크기의 50~70%로 돈다. GPU 절반이
놀고 통계도 얇아진다. AZR도 같은 처리를 한다 — 유효 태스크가 B보다 적으면 과거
검증된 것에서 균등 샘플링해 채운다.

**낭비가 아닌 이유**: 오래된 clip을 다시 푸는 것은 **그 clip의 `r̄` 재측정**이다.
결과가 버퍼에 반영되어 난이도 추정이 갱신된다. 온도 1.0으로 샘플링하므로 같은 clip이라도
매번 다른 롤아웃이 나온다.

계기판은 `accepted`(새로 만든 것)와 `topped_up`(버퍼에서 가져온 것)을 **따로 기록**한다.
`valid_rate`는 새로 만든 것만으로 계산하므로 top-up이 제안 품질을 가리지 않는다.

실측: 50/50 스텝 전부 16개로 채워졌고, 평균 `fresh 8.6 + topped 7.4`였다.
