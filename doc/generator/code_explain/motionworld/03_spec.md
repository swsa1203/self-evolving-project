# `motionworld/spec.py` — 세계 설계도

원본: [`motionworld/spec.py`](../../../motionworld/spec.py) (489줄)

이 파일이 정의하는 것은 **clip 하나를 완전히 재현하는 데 필요한 모든 값**이다. 영상도,
정답도, 검증 결과도 전부 이 `Spec` 하나의 순수 함수다. 그래서 이 파일에는 강박이 둘 있다 —
**직렬화가 정준적일 것**(같은 spec은 같은 해시), **파생값이 암묵적으로 남지 않을 것**.

---

## `SAMPLE_FRAME_INDICES` — 모든 숫자의 기준점

```python
SAMPLE_FRAME_INDICES: tuple[int, ...] = (2, 7, 12, 17, 22, 27, 32, 37)
```

**무엇인가.** 40개 프레임 중 **모델이 실제로 보는 8개**의 인덱스다.

**왜 이 값인가.** 40프레임 ÷ 10fps = 4.0초. 이 여덟 개는 정확히 5프레임 = **0.5초 간격**이고
사이에 **7개의 간격**이 생긴다. 속력 규약이 "간격당 이동량"으로 정의되므로 이 배치가 곧
속력의 정의를 결정한다.

```
v_px_per_s = pct/100 × out_w / 0.5  =  pct × 8.96      (out_w = 448)
```

**무엇이 여기에 딸려 있나.** 이 튜플을 바꾸면 속력 밴드의 의미, 정답을 재는 창
(`net_displacement_sampled`), 전환 허용 창 `[0.7, 3.2]`, 편법 기준선의 프레임 수가 **전부**
따라 바뀐다. 그래서 상수를 코드 곳곳에 뿌리지 않고 여기 한 곳에서 가져다 쓴다.

---

## `SpecParseError` — "형식이 틀렸다"와 "내용이 나쁘다"를 가르는 선

```python
class SpecParseError(ValueError):
    def __init__(self, message: str, field_path: str = ""):
        super().__init__(f"{field_path}: {message}" if field_path else message)
        self.field_path = field_path
```

**무엇인가.** JSON이 스키마를 어겼을 때 던지는 예외다. 평범한 `ValueError`에 **"어느
필드에서"**를 얹은 것이 전부다.

**왜 필드 경로를 따로 들고 다니나.** 두 소비자가 서로 다른 것을 원한다.

- 사람은 읽을 수 있는 한 줄을 원한다 → `str(e)`
- 코드는 **기계 판독 가능한 위치**를 원한다 → `e.field_path`

`super().__init__`에 경로를 앞에 붙여 넣으므로 메시지 하나로 둘 다 만족시키면서, 경로는
속성으로도 따로 남는다.

```python
e = SpecParseError("missing required field 'start_xy'", "$.objects[0]")
str(e)          # "$.objects[0]: missing required field 'start_xy'"
e.field_path    # "$.objects[0]"

e2 = SpecParseError("invalid JSON")     # 경로가 없으면
str(e2)         # "invalid JSON"        ← 콜론이 안 붙는다
e2.field_path   # ""
```

**왜 `ValueError`를 상속하나.** 호출부가 `except ValueError`만 써도 잡히게 하기 위해서다.
스키마 위반은 "값이 잘못됐다"의 한 종류이지 새로운 오류 범주가 아니다.

**어디서 던져지나.** 파싱 경로 전체에 흩어져 있고, 경로 문자열이 **JSONPath 스타일로
누적**된다. 실제 출력:

| 상황 | 메시지 |
|---|---|
| 버전 불일치 | `$.spec_version: unsupported spec_version '0.2', expected '0.3'` |
| 필수 필드 누락 | `$: missing required field 'seed'` |
| 물체 시작점 누락 | `$.objects[0]: missing required field 'start_xy'` |
| 좌표 형태 오류 | `$.objects[0].start_xy: expected [x, y], got 'middle'` |
| 좌표가 숫자 아님 | `$.objects[0].start_xy: non-numeric coordinates ['a', 'b']` |

경로가 `$` → `$.objects[0]` → `$.objects[0].start_xy`로 **깊어지는 것**에 주목한다.
파서가 재귀할 때마다 `f"{path}.velocity_xy"` 식으로 이어 붙이기 때문이다. 세 개의 작은
헬퍼가 그 일을 한다:

```python
_need(d, key, path)         # 키가 없으면 SpecParseError
_as_xy(v, path)             # [x, y] 형태와 숫자 변환 가능성 검사
_segment_from_dict(d, path) # 위 둘을 써서 Segment 하나를 만듦
```

**어디서 잡히나 — 이게 존재 이유다.** `validate.validate_dict`가 이 예외를 **`Rejection`으로
번역**한다.

```python
def validate_dict(d, **kw):
    try:
        spec = resolve_spec(spec_from_dict(d))
    except SpecParseError as e:
        return [Rejection("PARSE_FAIL", "schema",
                          {"field": e.field_path, "why": str(e)})]
    return validate(spec, **kw)
```

실제 결과:

```
PARSE_FAIL / schema / {'field': '$.objects[0]',
                       'why': "$.objects[0]: missing required field 'start_xy'"}
```

**여기서 self-play와 연결된다.** 루프의 보상 체계가 이 둘을 다르게 취급한다:

| | 뜻 | proposer 보상 |
|---|---|---|
| `PARSE_FAIL` | 제안이 **형식을 못 지켰다** | **−0.5** |
| `CONTENT_REJECT` | 형식은 맞는데 **영상이 나쁘다** | 0 |

형식을 못 지킨 것이 더 나쁘다 — 최소한 읽을 수는 있어야 판단이라도 한다. 이 구분이
`SpecParseError`가 별도 클래스로 존재하는 최종 이유다.

> **주의**: R0 루프는 이 경로를 거의 안 탄다. 제안자는 완전한 spec JSON이 아니라 **7개 노브**를
> 내고, 그건 `knobs.spec_from_knobs`가 `KnobError`로 검사한다. `SpecParseError`는 **디스크에서
> spec을 읽는 경로**(probe 로딩, `cli.py`, 테스트)에서 주로 쓰인다.

---

## `derive_rng` — 난수 스트림을 목적별로 격리

```python
_PURPOSE_IDS = {"texture": 1, "sampler": 2, "qa": 3, "asset": 4}

def derive_rng(seed: int, purpose: str) -> np.random.Generator:
    pid = _PURPOSE_IDS[purpose]        # 없으면 ValueError
    return np.random.default_rng(
        np.random.SeedSequence(entropy=int(seed), spawn_key=(pid,)))
```

**무엇인가.** 하나의 `seed`에서 **서로 독립인 난수 스트림 4개**를 뽑는다.

**왜 필요한가.** 전역 난수 하나를 공유하면 텍스처를 하나 더 뽑는 순간 그 뒤의 모든 난수가
밀린다. 그러면 **"텍스처 배경을 골랐더니 MCQ 선택지 순서가 바뀐다"** 같은 결합이 생기고,
이건 한참 뒤에 "이상한 상관관계"로만 드러난다. 목적별로 `spawn_key`를 다르게 주면 스트림이
구조적으로 분리된다.

**실제로 얼마나 다른가.** 같은 seed=42에서 첫 5개 정수:

```
texture  →  [ 74, 467, 182,  46, 656]
sampler  →  [703,  71, 771, 710, 106]
qa       →  [899, 763, 921, 971, 116]
asset    →  [955,  17, 817, 991, 350]
```

**오타는 조용히 넘어가지 않는다.**

```python
derive_rng(42, "typo")
# ValueError: unknown rng purpose 'typo'; known: ['asset', 'qa', 'sampler', 'texture']
```

기본값으로 넘어가게 두면 두 목적이 **같은 스트림을 공유하게 되고**, 그건 바로 이 함수가
막으려던 사고다.

---

## 스키마 dataclass 트리

`Spec`은 중첩 dataclass다. 각각이 무엇을 담고 왜 그 자리에 있는지.

### `RenderSpec` — 시간·해상도 규약

```python
out_w=448, out_h=448        # 모델이 보는 화면
world_w=896, world_h=896    # 그 바깥까지 있는 월드
fps=10, duration_s=4.0      # → n_frames = 40
frames_sampled=8
```

**왜 월드가 화면의 2배인가.** 카메라가 움직이는 레벨(M3)에서 화면 밖 영역이 필요하다.
PoC에서는 카메라가 월드 중앙에 고정되므로 화면은 월드의 `[224, 672]²` 구간이다.

편의 속성 셋이 규약을 코드로 못박는다:

```python
n_frames    = round(duration_s * fps)              # 40
sample_dt_s = (7 - 2) / fps                        # 0.5  ← 상수가 아니라 계산
pct_to_px_per_s(pct) = pct/100 * out_w / 0.5       # 속력 변환
```

`sample_dt_s`를 `0.5`로 박지 않고 `SAMPLE_FRAME_INDICES`에서 **계산**하는 것이 핵심이다.
샘플 인덱스를 바꾸면 속력 변환이 자동으로 따라온다.

### `BackgroundSpec`

```python
type: "plain" | "texture" | "real_crop"
gray: int             # plain일 때만 의미
texture_kind: str     # texture일 때만
texture_params: dict  # ← 문서 스키마에 없던 추가 필드
asset_id: str         # real_crop일 때만
```

`texture_params`가 **추가한 필드**다. 원 문서는 "텍스처 파라미터를 spec에 기록하라"고
요구하면서 필드를 정의하지 않았다. 이게 없으면 spec이 자기기술적이지 않고 "같은 spec →
같은 픽셀"이 파일이 아니라 **생성기 내부 상태**에 의존한다.

### `AppearanceSpec`

```python
type: "primitive" | "cutout"
shape: "circle" | "square" | "triangle"
color: [255, 220, 0]
size_px: 22.0        # ★ 등면적 원의 "반지름"
```

**`size_px`가 지름이 아니라 반지름**이라는 것이 반복해서 사고를 부르는 지점이다. 세 도형을
면적 `π·size_px²`로 맞춰 시각적 현저성을 동등하게 한다. 그 결과 **외접 반경은 도형마다
다르다** — 원 1.0배, 정사각형 1.2533배, 정삼각형 **1.5551배**. 경계 검사에 `size_px`를 쓰면
삼각형이 조용히 잘린 채 통과한다.

### `Segment` — 운동의 단위

```python
t0: float; t1: float; velocity_xy: [float, float]
```

"이 시각부터 저 시각까지 이 속도로". `state()`가 이 리스트를 적분한다. PoC는 구간을 1개로
잠그지만 **자료구조는 처음부터 리스트**다 — 왕복을 해금할 때 스키마를 안 바꿔도 되게.

### `CameraSpec`

```python
segments: list[Segment]
start_center_xy: [float,float] | None   # ← 추가한 필드
```

원 문서의 카메라에는 중심이 없는데 `state()`가 화면 좌표를 만들려면 중심이 반드시 필요하다.
**값은 어차피 존재한다** — 문제는 그것이 기록되느냐 암묵적이냐뿐이다.

### `MetaSpec`

```python
condition: "selfplay" | "uniform" | "heldout"
canonicalize: list[str]      # ← 스칼라가 아니라 리스트
is_static: bool
```

`canonicalize`가 **리스트인 이유**가 재미있다. 원 문서의 변환 6개
`{identity, flip_h, flip_v, rot90, rot180, rot270}`는 D4 군 8원소 중 6개이고 **합성에 닫혀
있지 않다** — `flip_h` 다음 `rot90`은 대각 반사인데 그 집합에 이름이 없다. 적용한 변환들의
**리스트**로 저장하면 이 문제를 피하면서 자기기술적이다.

---

## `spec_from_dict` — JSON을 dataclass로

**설계 원칙 둘.**

**① 버전을 가장 먼저 검사한다.**

```python
if version != SPEC_VERSION:
    raise SpecParseError(f"unsupported spec_version {version!r}, ...", "$.spec_version")
```

낡은 spec을 절반쯤 읽다가 이상한 곳에서 실패하는 것보다 문 앞에서 막는 편이 낫다.

**② 기본값은 관대하되 필수는 엄격하다.**

```python
out_w    = int(r.get("out_w", 448))                 # 없으면 기본값
seed     = int(_need(d, "seed", "$"))               # 없으면 SpecParseError
start_xy = _as_xy(_need(o, "start_xy", p), ...)     # 없거나 형태가 틀리면 오류
```

기준은 **"이 값이 없으면 픽셀이 달라지는가"**다. `out_w`는 사실상 항상 448이니 기본값을
주지만, `seed`와 `start_xy`는 없으면 영상 자체가 성립하지 않으므로 강제한다.

**호환 처리 하나**: `canonicalize`가 문자열로 오면 리스트로 승격한다.

```python
if isinstance(raw_canon, str):
    raw_canon = [] if raw_canon == "identity" else [raw_canon]
```

원 문서의 스칼라 표기를 **입력에서는 받아주되 출력은 항상 리스트**로 통일한다.

---

## 직렬화 — `spec_to_json` / `spec_sha256`

```python
def spec_to_json(spec, *, indent=2):
    return json.dumps(spec.to_dict(), sort_keys=True, indent=indent, ensure_ascii=False)

def spec_sha256(spec):
    canonical = json.dumps(spec.to_dict(), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
```

**`to_dict`가 `dataclasses.asdict`가 아니라 손으로 쓰여 있는 이유.** `asdict`는 필드 순서를
리플렉션으로 뽑으므로 나중에 필드를 추가하거나 순서를 바꾸면 **해시가 조용히 바뀐다.**
동결 토큰이 그렇게 흔들리면 "이 실행과 저 실행이 같은 데이터를 썼는가"를 확인할 수 없다.

**`sort_keys=True`**가 두 번째 방어선이다. 딕셔너리 삽입 순서가 달라도 같은 JSON이 나온다.

해시에는 **`separators=(",", ":")`** — 공백 없는 최소 표기를 쓴다. 사람이 읽을 파일은
`indent=2`지만 해시는 서식에 흔들리면 안 된다.

`spec_sha256`이 self-play에서 하는 일: **버퍼의 키**다. 같은 spec을 두 번 제안하면 새
항목이 아니라 기존 항목의 갱신이 된다. 그리고 렌더 출력의 clip id(앞 16자)이기도 하다.

---

## `resolve_spec` — 암묵적 값을 없애는 관문

```python
def resolve_spec(spec: Spec) -> Spec:
    out = replace(spec)                       # 얕은 복사, 원본 불변

    if out.camera.start_center_xy is None:
        out.camera = replace(out.camera,
            start_center_xy=[out.render.world_w / 2.0, out.render.world_h / 2.0])

    if out.background.type == "texture" and out.background.texture_params is None:
        kind = out.background.texture_kind
        if kind is None:
            raise SpecParseError("background.type == 'texture' requires texture_kind", ...)
        params = textures.derive_texture_params(kind, derive_rng(out.seed, "texture"))
        out.background = replace(out.background, texture_params=params)

    return out
```

**무엇을 하나.** "픽셀에 영향을 주는데 생략된 값"을 **seed에서 결정론적으로** 채운다.
지금은 둘 — 카메라 중심(월드 중앙)과 텍스처 파라미터.

**왜 이게 중요한가.** `render.py`가 **미해결 spec에서 실행을 거부**하기 때문이다.

```python
if spec.camera.start_center_xy is None:
    raise ValueError("spec is unresolved; call resolve_spec first")
```

이 거부가 **"디스크의 spec이 픽셀을 완전히 결정한다"를 강제하는 장치**다. 렌더러가 빠진
값을 스스로 지어내면 같은 파일이 생성기 버전에 따라 다른 영상을 낼 수 있다.

**멱등이다.** 이미 채워진 spec을 다시 넣어도 `is None` 검사에 안 걸려 그대로 나온다.
JSON으로 저장했다 읽어도 값이 안 바뀐다.

`replace()`를 쓰므로 **입력 spec은 변경되지 않는다.** 호출자가 원본을 계속 들고 있어도 안전하다.

---

## `total_travel_px` — 경계 타당성의 입력

```python
def total_travel_px(spec, obj_index=0):
    obj = spec.objects[obj_index]
    return sum(np.hypot(*s.velocity_xy) * (s.t1 - s.t0) for s in obj.segments)
```

전 구간의 **경로 길이**(변위가 아니라 이동 거리의 합)다. 왕복이면 왕복한 거리를 다 더한다.

속력 6.47%, 4초짜리 단일 구간이면 `57.97 × 4.0 = 231.9px`. 이 값이 시작 위치의 가용 범위를
결정한다 — 오른쪽으로 232px 가려면 오른쪽에 232px의 여유가 있어야 한다.

---

## `sample_start_xy` — 조건부 시작 위치 (편향의 발생 지점)

```python
for disp, vp_lo, extent in ((dx, vp_x0, out_w), (dy, vp_y0, out_h)):
    lo = vp_lo + cfg.margin_px + br              # 화면 안에 머물 수 있는 최소
    hi = vp_lo + extent - cfg.margin_px - br     # 최대
    lo_eff = lo - min(disp, 0.0)                 # 왼쪽으로 가면 왼쪽 여유를 남김
    hi_eff = hi - max(disp, 0.0)                 # 오른쪽으로 가면 오른쪽 여유를 남김
    if hi_eff < lo_eff:
        raise ValueError("infeasible: ...")
    out.append(rng.uniform(lo_eff, hi_eff))
```

**무엇을 하나.** 방향·속력·크기가 정해진 뒤, **그 궤적이 화면 안에 머무는 시작 위치**를
균등하게 뽑는다. 두 축을 도는 반복문이므로 x·y 모두 같은 규칙을 받는다.

**왜 조건부인가.** 화면 전체에서 자유롭게 뽑고 벗어나면 버리는 방식은 **72.5%를 버린다**
(빠르고 큰 물체 코너에서는 6.7%만 산다). 이동축 좌표를 미리 좁혀 뽑으면 기각률이
**1.3%**로 떨어진다. 결과 분포는 "자유롭게 뽑고 버리기"와 **수학적으로 동일**하다 — 유효
집합 위의 균등분포라는 점에서 같고, 40배 싸다.

**여기가 위치 편법이 태어나는 곳이다.** 오른쪽으로 갈 물체는 `[lo, hi − 232]`에서만, 왼쪽으로
갈 물체는 `[lo + 232, hi]`에서만 뽑힌다. 두 구간은 **겹치지 않는다.** 즉 **시작 위치가
방향을 알려준다.**

이건 **이 함수의 버그가 아니다.** "한 방향 고정 이동 + 긴 이동거리 + 화면 밖 금지" 세 규칙이
곱해진 기하학적 강제이고, 어떤 샘플링을 써도 못 피한다. 자세한 것은
[`../self_play/05_score.md`](../self_play/05_score.md).

**불가능한 조합은 조용히 넘어가지 않는다.**

```
ValueError: infeasible: shape=triangle size_px=28.0 (bounding_radius=43.5)
            displacement=322.6 leaves no admissible start (span 261.0px < |displacement|)
```

메시지에 **왜 불가능한지의 산술**이 들어 있다. 삼각형 + 최대 크기 + 최고 속력 조합은 구조적으로
배치가 불가능하고(전체의 3.8%), 재샘플로 해결되지 않으므로 재시도가 아니라 오류다.

> R0 루프는 이 함수를 쓰지 않는다. 시작 위치는 **제안자가 고르는 난이도 손잡이**이기
> 때문이다. `eval_stub`의 배치 생성과 probe 빌드에서만 쓴다.
