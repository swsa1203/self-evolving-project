> **R0 세대 기록**: 이 모듈은 2026-09-20 R0 삭제 때 살아남아 `motionworld/canonicalize.py`로 돌아왔다. 아래 경로 표기는 R0 시절 기준이다.

# `motionworld/canonicalize.py` — 픽셀이 아니라 spec을 변환한다

원본: [`motionworld/canonicalize.py`](../../../motionworld/canonicalize.py) (72줄)

가장 짧은 모듈이지만 담긴 원칙이 크다.

---

## 하는 일

```python
def canonicalize(spec: Spec, transform: str) -> Spec:
```

`spec`을 D4 변환(좌우반전·회전 등)한 **새 spec**을 돌려준다. 렌더 결과를 사후에 돌리는 게
아니다.

---

## 왜 픽셀을 안 돌리나

렌더된 이미지를 뒤집으면 **정답이 따라오지 않는다.** 오른쪽으로 가던 물체를 좌우반전하면
왼쪽으로 가는데, 저장된 정답은 여전히 `"right"`이다. 정답을 따로 뒤집는 코드를 쓰면 그건
**두 곳에서 같은 변환을 관리**하는 일이고, 언젠가 어긋난다.

**spec을 변환하면 그런 문제가 없다.** 새 spec에서 `state()`가 새 좌표를 내고, `qa`가 그
좌표로 새 정답을 만들고, 렌더러가 새 픽셀을 만든다. **셋이 자동으로 일치한다.**

---

## 무엇을 변환하나

```python
start_xy                  → d4_point
segments[].velocity_xy    → d4_vector        (평행이동 항 없이)
camera.start_center_xy    → d4_point
camera.segments[].velocity_xy → d4_vector
meta.canonicalize         → 적용한 변환을 리스트에 append
```

**점과 벡터를 다르게 다루는 것**이 핵심이다. 위치는 평행이동을 받지만 속도는 받지 않는다.

**`seed`는 바꾸지 않는다.** 좌우반전한 clip은 **같은 clip을 다른 시점에서 본 것**이지 새
clip이 아니다. seed를 바꾸면 색과 에셋이 달라져 그 관계가 깨진다.

---

## 절차 텍스처를 재파라미터화하지 않는 이유

배경이 `texture`일 때, "줄무늬 각도를 90도 돌린다" 같은 **파라미터 수정**으로 처리하고
싶어진다. 하지만:

- `stripes.angle_deg`는 D4에 닫혀 있지 않다(대각 반사에서 표현이 안 되는 경우가 생긴다).
- perlin의 **순열 테이블**은 아예 회전 개념이 없다.

그래서 **배열 자체를 `d4_array`로 변환**한다. 파라미터는 그대로 두고 생성된 픽셀을 돌린다.
재파라미터화는 버그 농장이 된다.

---

## 테스트가 잡는 것

```
render(canonicalize(spec, T)) == d4_array(render(spec), T)      # 픽셀 정확 일치
```

**6개 변환 전부 × 삼각형 × stripes 배경**으로 검사한다. 문서가 예시로 든
"flip_h + 원 1케이스"는 **이 버그들 중 아무것도 못 잡는 유일한 구성**이다 — 원은 모든 D4
변환에 대칭이고, `flip_h`는 위 꼭짓점 삼각형에도 대칭이다.

실제로 이 테스트가 앞서 말한 **다각형 법선 방향 버그**를 잡았다.

합성 검사도 있다: `flip_h`를 두 번 하면 원본과 같아야 한다.
