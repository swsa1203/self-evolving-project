# `motionworld/textures.py` — 결정론 절차 배경

원본: [`motionworld/textures.py`](../../../motionworld/textures.py) (215줄)

5종 배경(`checkerboard`, `stripes`, `dot_grid`, `gradient`, `perlin`)을 **seed에서만** 만든다.
이미지 파일을 안 쓰므로 저장 공간이 0이고, 파라미터가 spec에 기록되므로 재현된다.

---

## 두 단계로 나뉘는 이유

```python
derive_texture_params(kind, rng) -> dict      # ① seed에서 파라미터를 뽑고
render_texture(kind, params, w, h) -> array   # ② 파라미터로 픽셀을 만든다
```

**왜 한 번에 안 하나.** ①의 결과가 **`spec.background.texture_params`에 기록**되기 때문이다
(`resolve_spec`이 부른다). 그래야 spec 파일만 보고 배경을 재현할 수 있고, "같은 spec →
같은 픽셀"이 생성기 내부 상태에 의존하지 않는다.

②는 파라미터만 받으므로 **난수를 안 쓴다.** 순수 함수다.

---

## 공간 파라미터는 월드 픽셀 단위

`checkerboard`의 칸 크기, `stripes`의 주기 같은 값을 **정규화 비율이 아니라 월드 픽셀**로
표현한다. 생성기가 내부에서 `w / world_w`로 스케일한다.

**왜 중요한가.** 슈퍼샘플링 때문이다. 배경을 1792²로 그린 뒤 896²로 줄이는데, 파라미터가
"화면 폭의 1/20"처럼 상대값이면 **1792에서 그린 것과 896에서 그린 것이 다른 텍스처**가 된다.
월드 픽셀로 고정하면 1792 버전은 **같은 텍스처의 고해상도 판**이고, 슈퍼샘플링이 순수한
품질 개선이 된다.

---

## Perlin — 의존성 없이 결정론

### 순열 테이블: 명시적 Fisher–Yates

```python
def _perm_table(perm_seed):
    ...
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i + 1))
        p[i], p[j] = p[j], p[i]
```

**`rng.permutation`을 안 쓴다.** NumPy는 `PCG64` 비트스트림과 `integers`의 재현성은 보장하지만
**`permutation`의 내부 알고리즘은 버전 간 보장하지 않는다.** NumPy를 올리면 배경이 조용히
바뀔 수 있다.

손으로 쓴 Fisher–Yates는 `integers`만 쓰므로 **재현성이 NumPy 버전이 아니라 우리 코드의
성질**이 된다.

### 그래디언트: 45° 간격 8방향

부동소수 단위벡터 대신 **8개 고정 방향**을 쓴다. 부동소수 정규화가 플랫폼마다 마지막
비트에서 달라질 수 있는 것을 피한다.

### fBm 정규화: 해석적 최대 진폭

여러 옥타브를 더한 뒤 [0,1]로 정규화해야 하는데, **관측된 min/max로 정규화하면 안 된다.**
그러면 같은 파라미터라도 **해상도가 바뀌면 정규화 상수가 달라진다**(1792에서 본 극값과
896에서 본 극값이 다르다).

대신 **해석적 최대 진폭의 합**(`Σ persistence^i`)으로 나눈다. 해상도와 무관하다.

---

## `_mix` / `_grid` — 공통 유틸

```python
def _grid(w, h):  return np.meshgrid(...)         # 좌표 격자
def _mix(mask, a, b):  return a + mask[..., None] * (b - a)   # 두 색 보간
```

`_mix`가 마스크(0~1)로 두 색을 섞는다. `checkerboard`는 마스크가 0/1이고 `gradient`는
연속이다. 같은 함수로 처리된다.

---

## 색 선택

```python
def _rand_color(rng):  return [int(rng.integers(0, 256)) for _ in range(3)]
```

배경 색 두 개를 무작위로 뽑는다. **물체 색과의 대비는 여기서 보장하지 않는다** —
`validate._check_contrast`가 판정하고 나쁘면 기각한다. 여기서 미리 조정하면 기각 사유가
사라진다(같은 원칙이 `knobs.py`에도 있다).

---

## `render_texture` — 디스패치

```python
def render_texture(kind, params, w, h):
    if kind == "checkerboard": ...
    elif kind == "stripes": ...
    ...
    else: raise ValueError(f"unknown texture kind {kind!r}")
```

모르는 종류는 조용히 기본값으로 가지 않고 실패한다. spec에 오타가 있으면 **배경이 조용히
회색이 되는** 대신 즉시 드러난다.
