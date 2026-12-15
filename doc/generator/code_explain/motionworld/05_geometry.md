# `motionworld/geometry.py` — 도형 수학과 대칭

원본: [`motionworld/geometry.py`](../../../motionworld/geometry.py) (320줄)

세 가지를 담는다: **도형의 실제 크기**(경계 검사용), **D4 대칭군**(정준화용),
**해석적 래스터화**(픽셀 그리기).

---

## `BOUNDING_RADIUS_K` — `size_px`가 거짓말하는 만큼

```python
_SQRT_PI = math.sqrt(math.pi)
BOUNDING_RADIUS_K = {
    "circle":   1.0,
    "square":   _SQRT_PI * math.sqrt(2.0) / 2.0,                    # ≈ 1.25331
    "triangle": math.sqrt(4.0 * math.pi / (3.0 * math.sqrt(3.0))),  # ≈ 1.55512
}
```

**어디서 나온 값인가.** `size_px`는 **등면적 원의 반지름**이다. 세 도형을 면적 `π·r²`로
맞추면 각자의 외접반경이 달라진다.

- **정사각형**: 면적 `π·r²`이려면 변 `= √π·r`. 외접반경은 `변 × √2/2 = √π·√2/2·r ≈ 1.2533r`
- **정삼각형**: 면적 `π·r²`인 정삼각형의 외접반경 `= √(4π / (3√3))·r ≈ 1.5551r`

```python
def bounding_radius(shape, size_px):
    return BOUNDING_RADIUS_K[shape] * float(size_px)   # 모르는 shape면 ValueError
```

**경계 검사는 반드시 이걸 써야 한다.** `size_px`를 쓰면 삼각형이 **56% 더 뻗는데도 통과**해
화면 가장자리에서 조용히 잘린다. docstring이 이걸 명시한다.

`size 22`일 때: 원 22.0, 정사각형 27.57, **삼각형 34.21**.

이 값이 프롬프트의 여유 공식 `C = 30 + 1.6 × size_px`의 근거이기도 하다 — **1.6이 세 배수를
모두 덮는 최소 상한**이다.

---

## D4 군 — 왜 6개가 아니라 8개인가

```python
D4_TRANSFORMS = ("identity", "flip_h", "flip_v", "rot90", "rot180", "rot270",
                 "transpose", "anti_transpose")        # ← 8개

CANONICAL_TRANSFORMS = ("identity", "flip_h", "flip_v", "rot90", "rot180", "rot270")  # 문서의 6개
```

**문서가 요구한 변환은 6개인데 그 6개는 합성에 닫혀 있지 않다.** 정사각형의 대칭군 D4는
8원소이고, 문서의 6개는 **대각 반사 둘(`transpose`, `anti_transpose`)이 빠진** 부분집합이다.

`flip_h` 다음 `rot90`을 하면 **대각 반사**가 나오는데 그 6개 집합에는 이름이 없다.

**두 가지 결과가 따라온다:**

1. 내부 표현은 **8원소 전체**를 갖는다. 합성이 항상 이름을 갖는다.
2. `meta.canonicalize`는 합성된 라벨 하나가 아니라 **적용한 변환의 리스트**를 저장한다.
   그래야 6개 어휘로도 자기기술적이다.

### 아핀 표로 구현

```python
# (u, v) → (m00·u + m01·v + b0,  m10·u + m11·v + b1),  정규화 좌표 [0,1]²
_D4_AFFINE = {
    "identity":       (1,  0,  0,  1,  0, 0),
    "flip_h":         (-1, 0,  0,  1,  1, 0),
    "rot90":          (0, -1,  1,  0,  1, 0),      # 화면 기준 시계방향 90도
    ...
}
_AFFINE_TO_NAME = {v: k for k, v in _D4_AFFINE.items()}
```

**정수 행렬만 쓴다.** 부동소수 회전 행렬을 쓰면 `rot90`을 네 번 해도 정확히 원점으로 안
돌아온다. 정수면 **합성이 정확**하다.

**`_AFFINE_TO_NAME` 역방향 표**가 `d4_compose`의 핵심이다 — 두 변환의 행렬을 곱한 뒤 이 표에서
이름을 찾는다. 결과가 표에 없으면 그건 D4 밖이라는 뜻이고, 8원소를 다 넣었으므로 그럴 일이 없다.

**`rot90`이 시계방향인 것**을 명시해 둔 이유는, 화면 좌표계가 y를 아래로 두므로 수학 관례의
반시계와 반대이기 때문이다.

### 파생 함수들

```python
swaps_axes(t)      # rot90/rot270/transpose/anti_transpose면 True (가로세로가 바뀜)
d4_point(p, t)     # 점 하나를 변환
d4_vector(v, t)    # 벡터(속도)를 변환 — 평행이동 항 b를 빼고 적용
d4_compose(a, b)   # 두 변환의 합성 이름
d4_compose_all(ts) # 리스트 전체의 합성
d4_inverse(t)      # 역변환
d4_array(arr, t)   # numpy 배열(이미지)을 변환
```

**`d4_point`와 `d4_vector`가 다른 이유.** 점은 평행이동을 받지만 **벡터는 받지 않는다.**
속도 `(58, 0)`을 `flip_h`하면 `(−58, 0)`이어야지 `(1−58, 0)`이면 안 된다.

**`swaps_axes`가 필요한 곳**: 정준화가 `out_w ≠ out_h`인 경우 화면 크기도 바꿔야 하고, 텍스처
파라미터 중 방향성 있는 것을 다룰 때 쓴다.

---

## `coverage` — 해석적 래스터화

```python
def coverage(shape, size_px, angle_deg, ...):
    # 픽셀 중심 (i+0.5, j+0.5)에서 부호거리 sd를 구하고
    # coverage = clip(0.5 - sd, 0, 1)
```

**`PIL.ImageDraw`를 안 쓰는 이유가 셋이다.**

1. **결정론.** Pillow의 그리기 결과는 릴리스마다 미세하게 바뀔 수 있다. 부호거리 계산은
   우리 코드이므로 우리가 통제한다. Pillow는 **I/O 전용**이 된다.
2. **품질.** 14px 물체에서는 2배 슈퍼샘플링만으로 가장자리가 거칠다. 부호거리 기반
   커버리지는 픽셀 단위로 **부분 덮임**을 계산하므로 훨씬 매끄럽다.
3. **테스트.** 정준화 테스트가 **픽셀 정확 일치**를 요구한다. Pillow 경로로는 불가능하다.

### 원과 다각형

```python
# 원: sd = sqrt((x-cx)² + (y-cy)²) - r
# 다각형: 각 변의 바깥 법선에 대한 최대 부호거리
```

**다각형 법선의 방향 버그**가 실제로 있었다. 처음에는 변 벡터 `(ex, ey)`에서 법선을
`(ey, -ex)`로 잡았는데, 이건 **시계방향 감김을 가정**한 것이다. D4 반사는 감김을 뒤집으므로
반사된 도형이 **여집합으로 그려졌다**(안팎이 뒤집힘).

수정: 법선이 도형 바깥을 향하는지 확인해 뒤집는다.

```python
if nx * ax + ny * ay < 0:      # 앵커에서 멀어지는 방향이 아니면
    nx, ny = -nx, -ny          # 뒤집는다
```

이제 감김 방향과 무관하게 맞다.

### `CoveragePatch`

물체 주변의 **작은 사각 영역만** 계산해 담는다. 448² 전체에 대해 부호거리를 구하면 낭비다.
합성할 때 이 패치를 해당 위치에 얹는다.

---

## `composite` — 알파 합성

```python
def composite(canvas, patch, alpha, color): ...
```

커버리지(0~1)를 알파로 써서 배경 위에 물체 색을 섞는다. cutout이면 에셋의 알파 채널을 쓴다.

**정수 연산으로 유지하는 것**이 뒤의 다운샘플과 함께 bit-exact 결정론을 만든다.
