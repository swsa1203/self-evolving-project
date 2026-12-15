# `motionworld/knobs.py` — 제안자가 다루는 좁은 언어

원본: [`motionworld/knobs.py`](../../../motionworld/knobs.py) (233줄)

**문제**: 완전한 `Spec`은 중첩이 깊고 대부분 잠긴 필드다. 8B 모델에게 그걸 통째로 쓰게 하면
스키마 버전을 바꾸거나 카메라를 건드리는 등 엉뚱한 실패가 난다.

**해법**: 제안자는 **7개 노브의 평평한 딕셔너리**만 낸다. 이 파일이 그걸 완전한 spec으로
펼친다.

---

## 계약 — 7개 노브

```python
KNOB_FIELDS = ("direction", "speed_pct", "size_px", "start_xy",
               "foreground", "background", "is_static")

DIRECTIONS  = ("right", "left", "up", "down")
SHAPES      = ("circle", "square", "triangle")
FOREGROUNDS = SHAPES + ("cutout",)
BACKGROUNDS = ("plain", "texture", "real_crop")
```

**제안자가 고르는 것 / seed에서 파생되는 것**:

| 제안자가 고름 | seed에서 파생 |
|---|---|
| 방향, 속력, 크기, 시작위치, 전경종류, 배경종류, 정지여부 | 색(7색 팔레트), cutout 에셋 id, 배경 사진 id, 텍스처 종류, 카메라, 구간 배치, `spec_version` |

이 분리 덕분에 **"노브 + seed → 픽셀"이 완전한 결정론**이다. spec 파일 하나면 영상이
재현되고, 제안자는 잠긴 필드를 만질 수 없다.

---

## `KnobError` — "구조적으로 못 씀"

```python
class KnobError(ValueError):
    """A knob dictionary that cannot be turned into a spec at all."""
```

**`SpecParseError`와 역할이 같고 대상이 다르다.** 전자는 완전한 spec JSON의 스키마 위반,
후자는 노브 딕셔너리의 구조 위반이다. 둘 다 루프에서 `parse_fail`(보상 −0.5)로 집계된다.

---

## `knobs_from_spec` — spec을 노브로 되돌리기

```python
vx, vy = obj.segments[0].velocity_xy
pct = render.px_per_s_to_pct(math.hypot(vx, vy))       # px/s → %
if spec.meta.is_static or (vx == 0.0 and vy == 0.0):
    direction = None
elif abs(vx) >= abs(vy):
    direction = "right" if vx > 0 else "left"
else:
    direction = "down" if vy > 0 else "up"

ox = render.world_w / 2.0 - render.out_w / 2.0          # 224
start_xy = [obj.start_xy[0] - ox, obj.start_xy[1] - oy] # 월드 → 화면
```

**어디에 쓰나.** 버퍼 레코드의 `knobs` 필드와 프롬프트의 참조 목록이다. 제안자에게 과거
사례를 보여줄 때 **그가 쓸 수 있는 언어로** 보여줘야 한다.

**좌표를 화면 기준으로 되돌린다.** 제안자는 화면 좌표로 생각하므로 참조도 화면 좌표여야
한다.

**왕복 검증**: `knobs → spec → knobs`가 원본과 정확히 일치한다(반올림 자릿수까지 맞춰 둠).

---

## `spec_from_knobs` — 노브를 spec으로

### 설계의 핵심: "못 쓰는 것"과 "나쁜 것"의 구분

```python
# 구조적으로 불가능 → KnobError (제안 자체가 무효)
{"direction": "sideways"}   → KnobError: direction must be one of (...)
{"speed_pct": "fast"}       → KnobError: speed_pct must be a number: ...
{"start_xy": "middle"}      → KnobError: start_xy must be [x, y] in screen pixels
{"size_px": -3.0}           → KnobError: size_px must be positive and finite

# 나쁘기만 함 → 그대로 통과시켜 validator가 판정
{"speed_pct": 99.0}         → spec 생성됨 → validate()가 'speed'/'bound'로 기각
```

**이것이 의도적이다.** docstring에 명시되어 있다:

> Values that are merely *bad* -- out of band, off screen, low contrast -- are
> deliberately left alone so the validator judges them and the rejection is reported
> with a reason; silently clamping here would hide exactly the signal the proposer
> needs.

여기서 값을 조용히 조정(clamp)하면 제안자가 봐야 할 **기각 사유가 사라진다.** 나쁜 제안은
**보고되어야지 수리되어서는 안 된다.**

### `start_xy`는 반드시 제안자가 준다

```python
start = _require(knobs, "start_xy")        # 없으면 KnobError
```

**이 파일은 `sample_start_xy`를 호출하지 않는다.** 시작 위치를 고르는 것이 곧 난이도
손잡이이기 때문이다 — 자동으로 채워주면 제안자가 그 축을 못 쓴다.

좌표는 **화면 좌표(0~448)로 받아 내부에서 월드로 +224 변환**한다. 모델이 추론하기 쉬운
좌표계로 받고 변환은 코드가 한다.

### 정지 clip

```python
if not is_static:
    if direction not in _DIR_VEC: raise KnobError(...)
    v = render.pct_to_px_per_s(float(_require(knobs, "speed_pct")))
    velocity = (dxu * v, dyu * v)
else:
    velocity = (0.0, 0.0)                  # 정확히 0
```

정지면 `direction`과 `speed_pct`를 아예 요구하지 않는다. 속도는 **정확히 0**이어야 validator의
`is_static` 검사를 통과한다.

### seed 파생 필드

```python
rng = derive_rng(seed, "sampler")
colour = list(cfg.color(palette[rng.integers(0, len(palette))]))

if foreground == "cutout":
    if registry is None: raise KnobError("foreground 'cutout' needs an asset registry")
    ids = registry.list("fg_cutout", "train")
    appearance = AppearanceSpec(type="cutout", shape="circle", asset_id=ids[...], ...)
```

**cutout일 때 `shape="circle"`을 넣는 이유.** cutout은 도형이 없지만 `bounding_radius`는
`shape`를 본다. 원(배수 1.0)으로 두면 경계 검사가 `size_px`를 그대로 쓰게 되고, 이는
정사각 패딩된 스티커에 맞는 근사다.

**레지스트리 없이 cutout/real_crop을 요구하면 `KnobError`**다 — 조용히 plain으로 바꾸지 않는다.

---

## `knob_vector` / `knob_distance` — 다양성 척도

```python
parts = [
    (speed_pct - cfg.speed_pct_min) / (cfg.speed_pct_max - cfg.speed_pct_min),
    (size_px   - cfg.size_px_min)   / (cfg.size_px_max   - cfg.size_px_min),
    start_xy[0] / out_w,
    start_xy[1] / out_h,
]
parts += one_hot(direction, 4)
parts += one_hot(foreground, 4)
parts += one_hot(background, 3)
parts += [1.0 if is_static else 0.0]        # 총 16차원
```

**연속 노브를 각자의 밴드 폭으로 나누는 이유.** 그래야 **"조금 빠름"과 "다른 도형"이 거리에
비슷한 크기로 기여**한다. 정규화 없이 원시 값을 쓰면 `start_xy`(0~448)가 거리를 독점하고
`speed_pct`(5~9)는 무시된다.

`knob_distance`는 두 벡터의 L2 거리다. 버퍼가 이걸로 붕괴를 감시한다 — 자세한 것은
[`17_buffer.md`](17_buffer.md).

**`cfg`가 필요한 이유**를 여기서 볼 수 있다. 밴드 폭이 정규화 분모이므로, config가 바뀌면
같은 spec의 벡터가 달라진다. 그래서 버퍼는 벡터를 저장하지 않고 로드할 때 재계산한다.
