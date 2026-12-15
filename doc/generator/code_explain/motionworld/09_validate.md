# `motionworld/validate.py` — 나쁜 clip을 걸러내는 문

원본: [`motionworld/validate.py`](../../../motionworld/validate.py) (359줄)

이 파일이 답하는 질문은 하나다: **"이 spec으로 만든 영상이 과제로 쓸 만한가?"**
쓸 만하지 않은 이유는 여러 가지일 수 있고, **그 이유들을 전부 기계 판독 가능하게** 돌려주는
것이 이 파일의 설계 목표다.

---

## `Rejection` — 예외가 아니라 값으로 돌려주는 이유

```python
@dataclass(frozen=True)
class Rejection:
    code: str      # "PARSE_FAIL" | "CONTENT_REJECT"
    rule: str      # "schema" | "bound" | "speed" | "contrast" | "asset" | "transition_outside_window"
    detail: dict   # 기계 판독 가능
```

**왜 예외가 아닌가.** 예외를 던지면 **첫 번째 문제에서 멈춘다.** 그런데 우리가 실제로 알고
싶은 것은 "이 배치가 어떤 이유로 얼마나 기각됐나"라는 **분포**다. 계기판의
`reject_bound`, `reject_contrast` 같은 컬럼이 그 분포다. 그래서 위반을 리스트로 모아 돌려준다.

**`detail`이 딕셔너리인 이유.** 사람이 읽을 문자열만 있으면 나중에 파싱해야 한다.
실제 내용:

```python
{'object': 'obj1', 'frame': 12, 'center_screen': [401.3, 224.0],
 'bounding_radius': 34.21, 'margin_px': 30}
```

"12번 프레임에서 x가 401.3인데 외접반경 34.21이라 오른쪽 여백 30을 침범"이라는 것이
숫자로 남는다. 프롬프트를 고칠 때 이 값들이 근거가 됐다.

**두 코드의 구분이 self-play 보상으로 직결된다.**

| `code` | 뜻 | proposer 보상 |
|---|---|---|
| `PARSE_FAIL` | 형식·스키마 위반 | **−0.5** |
| `CONTENT_REJECT` | 형식은 맞고 내용이 나쁨 | 0 |

---

## `validate()` — 다섯 규칙의 조립

```python
def validate(spec, *, registry=None, cfg=None, check_contrast=True):
    out = validate_schema(spec, cfg)
    if out:
        return out                      # ← 조기 반환
    out += _check_bounds(spec, cfg)
    out += _check_speed(spec, cfg)
    out += check_transitions(spec, cfg)
    out += _check_assets(spec, registry)
    if check_contrast and not out:
        out += _check_contrast(spec, cfg, registry)
    return out
```

**조기 반환이 중요하다.** 스키마가 깨진 spec에 내용 규칙을 돌리면 엉뚱한 곳에서 터진다.
내용 규칙들은 **형식이 온전한 spec을 전제**한다.

**대비 검사만 `not out` 조건이 붙은 이유.** 대비 검사는 **배경을 실제로 렌더**해야 하므로
다른 규칙보다 훨씬 비싸다. 이미 다른 이유로 기각될 spec에 그 비용을 쓸 이유가 없다.

---

## `validate_schema` — PoC 잠금

```python
def bad(field_path, why, **extra):
    out.append(Rejection("PARSE_FAIL", "schema", {"field": field_path, "why": why, **extra}))
```

검사 항목: `env_tag == "E1"`, `level_tag == "L0"`, 배경 종류와 연관 필드의 일관성
(`real_crop`이면 `asset_id`가 있어야 하고 아니면 없어야 함), 물체 정확히 1개, occluder 없음,
maze null, 회전·성장 0, **구간 정확히 1개가 전체 clip을 덮을 것**, 카메라 속도 0과 월드 중앙.

**잠금을 필드 삭제가 아니라 값 제약으로 하는 이유.** 스키마는 동결 후 additive-only다.
`segments`를 지웠다가 M2에서 되살리면 그건 스키마 변경이다. 필드는 남겨두고 **validator가
값만 제약**하면, 해금이 "규칙 한 줄 삭제"가 된다.

**`is_static`의 우회로 봉인.**

```python
if spec.meta.is_static:
    for o, s in ...:
        if s.velocity_xy != (0.0, 0.0):
            bad(..., "meta.is_static requires exactly zero velocity")
```

속력 규칙은 `is_static`이면 면제된다. 그러면 "느린 clip에 `is_static` 붙이기"로 속력 하한을
피할 수 있다. 그래서 **태그가 붙으면 속도가 정확히 0인지 별도로 강제**한다.

---

## `_check_bounds` — 41개 시각 전부에서

```python
for idx in range(spec.render.n_frames + 1):      # 0..40 → 41개
    st = state_at_frame(spec, min(idx, n_frames))
    for o in st.objects:
        r = o.bounding_radius                     # ★ size_px가 아니다
        x, y = o.center_screen
        if x - r < m or x + r > w - m or y - r < m or y + r > h - m:
            out.append(Rejection(...))
            return out                            # 첫 위반이면 충분
```

**왜 8개 샘플이 아니라 41개인가.** 등속에서는 양 끝점만 봐도 충분하다. 하지만 **다구간을
해금하면 중간에 튀어나올 수 있고**, 41회 평가는 싸다. 지금 필요 없는 촘촘함을 미리 넣어
해금 시점에 규칙을 다시 쓰지 않게 한다.

**`bounding_radius`를 쓰는 것이 핵심이다.** 삼각형은 `size_px`보다 **56% 더** 뻗는다.
`size_px`로 검사하면 삼각형이 조용히 잘린 채 통과한다.

**첫 위반에서 `return`하는 이유.** 경계 위반은 "얼마나 많이 위반했나"가 의미 없다. 한 번
벗어나면 그 clip은 못 쓴다. 41 × 프레임을 끝까지 도는 비용을 아낀다.

R0 실행에서 **가장 흔한 기각 사유**가 이것이다. 제안자가 `T = speed × 36` 산술을 정확히
못 해서 물체가 화면 밖으로 나간다.

---

## `_check_speed` — 7개 간격

```python
if spec.meta.is_static:
    return []                                    # 면제 (단, 위에서 속도 0을 강제)

pcts = sample_gap_displacements_pct(spec, o.id)  # 7개
for k, pct in enumerate(pcts):
    if pct < cfg.speed_pct_min - eps or pct > cfg.speed_pct_max + eps:
        out.append(Rejection(..., {"gap": k, "pct": ..., "band": [5.0, 9.0]}))
        break                                     # 물체당 하나면 충분
```

**`eps = 1e-6`이 붙은 이유.** 밴드 경계값(정확히 5.0%)이 부동소수 오차로 기각되는 것을
막는다. `pct_to_px_per_s`를 거쳐 온 값은 정확히 5.0이 아닐 수 있다.

**속력을 직접 계산하지 않고 `state`의 함수를 부르는 것**이 중요하다. 규약이 두 곳으로
갈라지지 않는다.

**시야의 한계**: 이 함수는 **샘플 프레임 사이 7구간만** 본다. 앞 꼬리 `[0, 0.2]`와 뒤 꼬리
`[3.7, 4.0]`은 검사되지 않는다. 그 빈틈을 다음 규칙이 막는다.

---

## `check_transitions` — 채점 창 밖 사건 봉인

```python
lo, hi = cfg.transition_window          # [0.7, 3.2]
for j, s in enumerate(segments):
    for edge, t in (("t0", s.t0), ("t1", s.t1)):
        if abs(t) <= eps or abs(t - duration) <= eps:
            continue                     # clip의 시작/끝은 전환이 아니다
        if not (lo - eps <= t <= hi + eps):
            out.append(Rejection("CONTENT_REJECT", "transition_outside_window", ...))
```

**무엇을 막나.** 모델이 못 보는 앞뒤 꼬리에 사건을 숨기는 것이다. 구체적인 공격:

```
구간1 [0, 0.2] 속도 +1000   ← 모델이 못 봄
구간2 [0.2, 4] 속도 −50

전체 변위   = +10   → 정답 "오른쪽"
관찰창 변위 = −175  → 화면에는 왼쪽으로 보임
gap 속력    = 5.58% ×7 → 속력 규칙 통과
```

**정답과 화면이 반대**가 되는데 기존 규칙 어느 것도 못 잡는다. 전환을 `[0.7, 3.2]`
(첫·끝 샘플에서 각각 한 간격 안쪽)로 제한하면 이 경로가 막힌다.

**왜 공개 함수(`_` 없음)인가.** `validate()`가 스키마 실패 시 조기 반환하는데, PoC는 구간을
1개로 잠근다. 즉 2구간 spec은 **항상 스키마에서 먼저 걸려** 이 규칙까지 도달하지 못한다.
**구간 잠금과 독립적으로 이 규칙만 시험할 유일한 방법**이 직접 호출이라, 공개로 두고
그 이유를 docstring에 적었다.

**지금은 휴면 상태다.** 구간이 1개면 전환이 없다. 왕복을 해금하는 순간 자동으로 작동한다.

---

## `_check_contrast` — 물체가 보이는가

가장 복잡하고, 가장 많은 판단이 들어간 규칙이다.

### 임계가 둘인 이유

```python
worst_mean < cfg.contrast_mean_delta_e_min   # 25.0
worst_p5   < cfg.contrast_p5_delta_e_min     # 12.0
```

평균만 보면 **분산이 큰 배경에 뚫린다.** 흑백 체커보드는 평균이 중간 회색이라 노란 물체와
멀어 보이지만, **흰 칸 위에서는 실제로 안 보인다.** 픽셀별 ΔE의 **5퍼센타일**이 텍스처와
사진 배경을 잡는 실질적 방어선이다.

### 물체 색을 픽셀에서 읽지 않는다

```python
if app.type == "primitive":
    obj_rgb = np.array(app.color)                        # spec에서
else:
    obj_rgb = np.array(registry.get(app.asset_id).mean_rgb)   # manifest에서
```

렌더된 물체 픽셀을 읽으면 그건 **픽셀에서 GT를 역산하는 것**이다. 배경만 렌더해서
`_background_ss`로 가져오고, 물체 색은 spec 또는 manifest에서 온다. 사진 배경에는 닫힌
형태가 없으므로 배경을 렌더하는 것 자체는 정당하다.

### 환형 패치

```python
r_in  = st.bounding_radius
r_out = r_in * cfg.contrast_annulus_outer_factor          # 2.0
ring  = (d2 >= r_in²) & (d2 <= r_out²)
```

물체 **바로 바깥의 고리**를 본다. 화면 전체 평균을 보면 물체가 놓인 곳의 국소 대비를
놓친다.

### 8프레임 중 최악이 지배

```python
worst_mean = min(worst_mean, mean_de)
worst_p5   = min(worst_p5, percentile(per_px, 5))
```

**한 프레임이라도 안 보이면 과제가 깨진다.** 평균이 아니라 최솟값을 쓴다.

### 1배 해상도로 렌더하는 최적화

```python
bg = _background_ss(spec, registry, 1)    # 1792²가 아니라 896²
```

대비는 **영역에 대한 통계**라 해상도가 바뀌어도 값이 거의 같다. 그런데 이 검사가 기각
샘플링 루프에서 매번 불린다 — 1792²로 렌더하면 4배 비싸진다. 실제로 이걸 안 고쳤을 때
전수 스캔이 30분 걸렸다.

---

## `_check_assets` — 평가 세트 누수 방지

```python
split = registry.split_of(asset_id)                       # 없으면 KeyError
if split == "eval" and spec.meta.condition != "heldout":
    out.append(Rejection(..., "eval asset in train spec"))
```

세 가지를 본다: **레지스트리가 없는데 asset을 쓰는가**, **등록되지 않은 id인가**,
**eval split 에셋이 held-out이 아닌 spec에 들어갔는가**.

마지막이 실질적 방어다. 평가용 에셋이 학습 데이터에 새면 평가가 무의미해지는데, 그 사고는
**조용히** 일어난다.

---

## `srgb_to_lab` / `delta_e76` — 왜 RGB 거리를 안 쓰나

```python
srgb_to_lab: 0–255 sRGB → 선형 RGB → D65 XYZ → CIELAB
delta_e76:   Lab 두 점의 유클리드 거리
```

RGB 공간의 거리는 **지각과 어긋난다.** 초록 영역에서는 큰 RGB 차이가 눈에 잘 안 보이고,
파랑 영역에서는 작은 차이도 잘 보인다. CIELAB은 그 왜곡을 상당 부분 편 공간이라,
"사람 눈에 얼마나 다른가"를 재려면 여기서 재야 한다.

ΔE76은 가장 단순한 공식(ΔE94, ΔE2000이 더 정확)이지만, **임계값을 사람 눈 캘리브레이션으로
정할 것**이므로 공식의 절대 정확도보다 일관성이 중요하다.

---

## `validate_dict` — JSON에서 바로

```python
def validate_dict(d, **kw):
    try:
        spec = resolve_spec(spec_from_dict(d))
    except SpecParseError as e:
        return [Rejection("PARSE_FAIL", "schema", {"field": e.field_path, "why": str(e)})]
    return validate(spec, **kw)
```

`SpecParseError`를 `Rejection`으로 번역하는 곳이다. 이 함수 덕분에 호출자는 **파싱 실패와
내용 기각을 같은 방식으로** 다룰 수 있다 — 둘 다 `Rejection` 리스트다.
