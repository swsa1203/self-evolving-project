# `motionworld/state.py` — 유일한 진리원

원본: [`motionworld/state.py`](../../../motionworld/state.py) (184줄)

이 프로젝트에는 **게임 루프도 물리 시뮬레이션도 없다.** "지금 물체가 어디 있나"를 프레임마다
갱신하는 대신, **임의의 시각 `t`의 위치를 닫힌 수식으로 직접 계산**한다. 이 파일이 그 수식이고,
렌더러·정답·검증이 전부 여기서 값을 읽는다.

---

## 담는 그릇 — `ObjectState` / `WorldState`

```python
@dataclass(frozen=True)
class ObjectState:
    id: str
    center_world: tuple[float, float]      # 월드 좌표
    center_screen: tuple[float, float]     # 화면 좌표 (카메라 반영)
    size_px: float
    bounding_radius: float                 # 경계 검사용, 도형별 배수 반영
    angle_deg: float
    visible: bool = True                   # 가림용 seam, PoC에선 항상 True
    occluded_by: tuple[str, ...] = ()

@dataclass(frozen=True)
class WorldState:
    t: float
    camera_center_world: tuple[float, float]
    viewport_wh: tuple[int, int]
    objects: tuple[ObjectState, ...]
    def by_id(self, object_id) -> ObjectState   # 없으면 KeyError
```

**`frozen=True`인 이유.** 한 번 만들면 못 바꾼다. GT가 중간 코드에서 실수로 변형되는 것을
막는다 — 정답이 조용히 달라지는 버그는 찾기가 매우 어렵다.

**`center_world`와 `center_screen`을 둘 다 담는 이유.** 지금은 카메라가 고정이라 둘이
`−224`만큼만 차이 나지만, 카메라가 움직이는 레벨에서는 **"세계 기준으로 어느 쪽"**과
**"화면에 보이기로 어느 쪽"**이 갈린다. 문서가 이 둘을 별개 문항으로 구분하므로 두 값을
모두 들고 다닌다.

**`by_id`가 인덱스가 아니라 id로 찾는 이유.** 물체가 여럿이 되면 리스트 순서에 의존하는
코드가 조용히 틀리기 때문이다. 없는 id를 물으면 `KeyError`로 즉시 실패한다.

---

## 심장 — `_integrate_velocity`

```python
def _integrate_velocity(segments, t):
    x = y = 0.0
    for s in segments:
        if t <= s.t0:            # 아직 시작 안 한 구간이면 멈춤
            break
        dt = min(t, s.t1) - s.t0 # 이 구간에서 흐른 시간
        x += s.velocity_xy[0] * dt
        y += s.velocity_xy[1] * dt
    return x, y
```

**무엇을 돌려주나.** **변위**(px)다. 속도가 아니다. 그래서 시작 위치에 **더할 수 있다.**

**`min(t, s.t1) - s.t0`이 하는 일.** `t`가 어떤 구간의 중간에 있으면 그 구간은 **흐른
만큼만** 센다. 이 한 줄 덕분에 구간이 몇 개든 같은 코드가 돈다.

**따라가 보기.** 왕복 spec(구간1 `[0,3]`에서 +58, 구간2 `[3,4]`에서 −97)의 `t=3.5`:

| 구간 | `dt` | 기여 |
|---|---|---|
| `[0, 3]` | `min(3.5, 3.0) − 0 = 3.0` | `58 × 3.0 = +174` |
| `[3, 4]` | `min(3.5, 4.0) − 3.0 = 0.5` | `−97 × 0.5 = −48.5` |

합 `+125.5`. 시작 300에 더해 **425.5**.

`_integrate_scalar`는 같은 구조로 **회전각**(`angular_velocity`)과 **크기 변화**(`radius_rate`)를
적분한다. 지금은 둘 다 0으로 잠겨 있지만 코드는 이미 있다.

---

## 조립 — `state(spec, t)`

```python
def state(spec, t):
    t = min(max(float(t), 0.0), duration)              # 범위 밖 방어

    cam0 = spec.camera.start_center_xy                 # 미해결이면 ValueError
    cam_dx, cam_dy = _integrate_velocity(spec.camera.segments, t)
    cam = (cam0[0] + cam_dx, cam0[1] + cam_dy)         # ① 카메라 위치

    origin_x = cam[0] - out_w / 2.0                    # ② 화면 좌상단의 월드 좌표
    origin_y = cam[1] - out_h / 2.0

    for o in spec.objects:                             # ③ 물체마다
        dx, dy = _integrate_velocity(o.segments, t)
        wx, wy = o.start_xy[0] + dx, o.start_xy[1] + dy
        objs.append(ObjectState(
            center_world=(wx, wy),
            center_screen=(wx - origin_x, wy - origin_y),
            bounding_radius=bounding_radius(o.appearance.shape, size), ...))
```

세 단계다: **카메라 위치 → 화면 원점 → 물체 위치를 화면 좌표로**.

**실제 값** (시작 월드 300, 속도 57.97 px/s, 카메라 월드 중앙 448):

| `t` | `center_world` | `center_screen` |
|---|---|---|
| 0.0 | 300.00 | 76.00 |
| 0.2 | 311.59 | 87.59 |
| 2.0 | 415.94 | 191.94 |
| 3.7 | 514.49 | 290.49 |
| 4.0 | 531.88 | 307.88 |

`screen = world − 224`인 것이 보인다(카메라 448 − 화면절반 224).

### 두 가지 방어

**미해결 spec을 거부한다.**

```python
if spec.camera.start_center_xy is None:
    raise ValueError("spec is unresolved (camera.start_center_xy is None); "
                     "call resolve_spec first")
```

렌더러가 빠진 값을 스스로 지어내면 같은 파일이 다른 영상을 낼 수 있다. 그래서
`resolve_spec`을 거치지 않은 spec은 여기서 막힌다.

**`t`에서 직접 계산하고 누적하지 않는다.** 프레임 0→1→2…로 더해 나가면 37번 프레임이
37번의 반올림을 물려받는다. 항상 `t`에서 새로 적분하므로 **어느 프레임도 앞선 오차를
상속하지 않는다.** 이것이 "같은 spec → 픽셀까지 동일"의 근거다.

---

## `bounding_radius` — 경계 검사에 반드시 써야 하는 값

`size_px`는 **등면적 원의 반지름**이므로 도형마다 실제로 차지하는 반경이 다르다.

| 도형 | size 22일 때 | 배수 |
|---|---|---|
| circle | 22.000 | 1.0000 |
| square | 27.573 | 1.2533 |
| triangle | **34.213** | **1.5551** |

`ObjectState`가 이 값을 미리 계산해 담는 이유는, 경계 검사를 하는 곳에서 `size_px`를 쓰는
실수를 줄이기 위해서다. 삼각형에서 `size_px`를 쓰면 **12px씩 잘린 채 통과**한다.

---

## 창구 함수들 — 다른 모듈이 실제로 부르는 것

```python
state_at_frame(spec, i)          # t = i / fps
states_at_samples(spec)          # 모델이 보는 8프레임의 state
frame_times(spec)                # 40개 프레임 시각
sample_screen_positions(spec)    # 8프레임의 화면 좌표만
```

**`states_at_samples`가 특히 자주 쓰인다.** 모델이 보는 것과 우리가 재는 것을 일치시키는
단 하나의 창구다.

### `net_displacement` vs `net_displacement_sampled` — 헷갈리면 안 되는 둘

```python
net_displacement(spec)          # t=0 → t=4.0     (전체 클립)
net_displacement_sampled(spec)  # 첫 샘플 → 끝 샘플 (t=0.2 → t=3.7)
```

같은 spec에서:

```
전체    231.88 px
관찰창  202.90 px       ← 57.97 × 3.5초
```

**정답은 반드시 `net_displacement_sampled`를 쓴다.** 단일 구간에서는 부호가 같아서 차이가
크기뿐이지만, **왕복을 해금하면 부호가 갈릴 수 있다**:

```
구간1 [0, 0.2] 속도 +1000  (모델이 못 보는 앞 꼬리)
구간2 [0.2, 4] 속도 −50

전체 [0, 4.0]      = +10.0   → "오른쪽"
관찰창 [0.2, 3.7]  = −175.0  → 화면에는 왼쪽으로 보임
gap 속력           = 5.58% ×7 → 전부 밴드 안, 속력 규칙이 못 잡음
```

**정답이 "오른쪽"인데 영상은 왼쪽으로 가는 것이 보인다.** 그래서 `net_displacement`의
docstring에 "qa 정답용 아님"이라고 못박혀 있고, `validate.check_transitions`가 전환 시점을
`[0.7, 3.2]`로 제한해 이 경로를 스키마 수준에서 봉인한다.

### `sample_gap_displacements_pct` — 속력 규약의 유일한 창구

```python
def sample_gap_displacements_pct(spec, object_id="obj1"):
    pts = sample_screen_positions(spec, object_id)
    return tuple(hypot(b−a) / spec.render.out_w * 100.0
                 for a, b in zip(pts, pts[1:]))     # 7개
```

속력 6.47%짜리 spec에서 `[6.47] × 7`이 나온다. **validator와 캘리브레이션이 이 함수를
통해서만 속력을 읽는다** — 각자 다시 계산하면 규약이 두 곳으로 갈라진다.

**한계도 여기서 나온다.** 이 함수는 **샘플 프레임 사이 7구간만** 잰다. 앞 꼬리 `[0, 0.2]`와
뒤 꼬리 `[3.7, 4.0]`은 **속력 규칙의 시야 밖**이다. 위의 왕복 예시에서 속력이 전부 5.58%로
정상인데 앞 꼬리에 1000 px/s가 숨어 있는 이유다.

---

## N구간 일반형으로 써 둔 이유

PoC validator는 구간을 1개로 잠그지만, 이 파일의 적분은 처음부터 **N구간 + 회전 + 크기변화 +
카메라 이동**을 계산한다. 네 줄 더 쓰는 대가로, M2/M3 해금이 **"새 수학을 쓰는 일"이 아니라
"validator 규칙을 푸는 일"**이 된다. 잠긴 필드가 렌더러와 어긋날 여지가 없다.
