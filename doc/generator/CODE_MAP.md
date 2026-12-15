# 코드 구조 지도 — motionworld

> **주의**: 이 지도는 생성기 v0.3 시점에 쓰였다. 줄 수와 일부 모듈 설명은 낡았을 수 있으니 코드와 교차 확인한다.

_이 문서는 코드베이스를 처음 보는 사람이 **어디에 무엇이 있고 왜 그렇게
되어 있는지**를 빠르게 파악하도록 만든 지도입니다. 진행 상황과 설계 배경은
`doc/generator/PROGRESS.md`, 원 스펙은 `doc/generator/03_mission_direction_poc.md`에 있습니다._

전체 약 8,000줄 / 코어 패키지 `motionworld/`는 4,777줄.

**심볼 단위 상세 해설은 [`code_explain/`](code_explain/)에 있습니다** — 파일별 31개 문서로,
"이 클래스가 뭘 위한 거고 어떻게 도는지"를 실제 값과 함께 서술합니다. 이 문서는 그
지도이고, 빠르게 훑을 때 씁니다.

---

## 0. 한 문장 요약

JSON 스펙 하나에서 **비디오·정답·질문**이 픽셀 단위로 재현 가능하게 나오는 결정론적
합성 비디오 생성기. VideoLLM의 이동 방향 이해를 self-play로 훈련·평가하기 위한 환경.

## 1. 지켜야 할 단 하나의 규칙

> **`state(spec, t)`가 유일한 진리원이다. 렌더된 픽셀에서 정답을 역산하는 코드는 금지.**

렌더러와 정답(GT)은 **형제**다. 둘 다 같은 spec을 읽지만 서로를 모른다. 이 분리가
깨지면 정답이 픽셀과 어긋나기 시작하고, 사진 배경처럼 닫힌 형태가 없는 경우 GT를
아예 만들 수 없다.

```
                     spec (JSON)
                    ╱          ╲
        render(spec)            state(spec, t)
             │                       │
       video (8 PNG)         숫자(좌표·각도·크기)
             │                       │
             │                  qa 규칙(숫자 → 라벨)
             │                       │
             │                 정답 "right" / 1 / (x,y)
             ▼                       │
    solver(video, 질문) ──── 비교 ────╯ ──▶ 보상
        (spec을 절대 못 봄)
```

## 2. 파일 트리

```
motionworld/                 — 코어 패키지 (RL 트레이너가 읽는 표면)
├── spec.py           489    스키마 dataclass, JSON 왕복, resolve, 시작위치 샘플링
├── eval_stub.py      384    위치 편법 기준선 (self-play 보상 통제)
├── validate.py       359    스키마 잠금 + 내용 기각 5규칙
├── geometry.py       320    도형 수학, D4 대칭군, 해석적 래스터라이저
├── qa.py             315    질문 컴파일 + 채점 (숫자 → 라벨)
├── render.py         251    state → 픽셀 → PNG/mp4
├── prompts.py        249    solver·proposer 프롬프트 조립
├── knobs.py          233    7개 노브 ↔ spec
├── textures.py       215    결정론 절차 텍스처 5종
├── assets.py         186    에셋 레지스트리, train/eval 분리
├── state.py          184    ★ state(spec,t) — 유일한 진리원
├── buffer.py         152    제안 버퍼 + 다양성 감시
├── config.py          81    config.json 로더 (frozen dataclass)
├── __init__.py        13
└── canonicalize.py         spec 수준 D4 변환 (R0 루프 motionworld/r0/는 2026-09-20 삭제)

azr/                          — RL 학습 스택 (Video-AZR): 진입점·런처 체인·import
                              그래프·한 스텝 흐름은 azr/README.md가 지도
tests/               1,500줄+ — 생성기 테스트 + 실험 캠페인 테스트 (azr/tests/는 트레이너)
tools/                         에셋 임포트·검증, 소스 번들
config.json                   튜닝 상수 (코드 아님, 데이터; azr/data가 심링크로 공유)
assets/                       manifest.json + splits.json + 전경/배경
```

---

## 3. 모듈별 역할과 공개 API

### `state.py` (163줄) — ★ 여기부터 읽으세요

물체·카메라의 시각 `t`에서의 상태를 **닫힌 수식으로** 계산한다. 프레임을 누적하지
않고 항상 `t`에서 직접 계산하므로, 37번 프레임이 37번의 반올림을 물려받지 않는다.

```python
@dataclass(frozen=True) class ObjectState:
    id; center_world; center_screen; size_px; bounding_radius; angle_deg
    visible = True; occluded_by = ()          # 가림용 seam (PoC 미사용)

@dataclass(frozen=True) class WorldState:
    t; camera_center_world; viewport_wh; objects
    def by_id(object_id) -> ObjectState

_integrate_velocity(segments, t) -> (dx, dy)  # 구간 리스트를 적분 → 변위(px)
_integrate_scalar(segments, t, rate) -> float # 회전각·크기변화용
state(spec, t) -> WorldState                  # 조립: 카메라 → 화면원점 → 물체
state_at_frame(spec, frame_idx) -> WorldState # t = idx / fps
states_at_samples(spec) -> tuple[WorldState]  # 모델이 보는 8프레임
net_displacement(spec, object_id) -> (dx, dy) # t=0 vs t=끝의 월드 변위(px)
sample_screen_positions(spec, ...) -> tuple   # 8프레임의 화면 좌표
sample_gap_displacements_pct(spec, ...) -> tuple  # 7구간의 속력(%) — 속력 규약의 창구
```

**중요**: 적분은 **N구간 일반형**으로 작성되어 있다. 왕복·회전·크기변화·카메라이동은
`state()`가 이미 계산할 수 있고, PoC는 **validator가 막고 있을 뿐**이다. 즉 M2/M3는
새 수학을 쓰는 게 아니라 **validator 규칙을 푸는 것**으로 해금된다.

### `spec.py` (489줄) — 스키마와 샘플링

```python
SAMPLE_FRAME_INDICES = (2,7,12,17,22,27,32,37)   # 모델이 보는 8프레임
derive_rng(seed, purpose)          # 목적별 독립 난수 스트림
class RenderSpec    out_w/h=448, world_w/h=896, fps=10, duration_s=4.0
                    .n_frames=40, .sample_dt_s=0.5, .pct_to_px_per_s(pct)
class BackgroundSpec  type=plain|texture|real_crop, gray, texture_kind, texture_params
class AppearanceSpec  type=primitive|cutout, shape=circle|square|triangle, color, size_px
class Segment         t0, t1, velocity_xy
class ObjectSpec      id, appearance, start_xy, segments[], angular_velocity, radius_rate
class CameraSpec      segments[], start_center_xy
class MetaSpec        condition=selfplay|uniform|heldout, canonicalize[], is_static
class Spec            seed, env_tag, level_tag, primitive_tag, render, background,
                      objects[], camera, occluders[], maze, meta, spec_version="0.3"

spec_from_dict / spec_to_json / save_spec / load_spec / spec_sha256
resolve_spec(spec)              # seed에서 파생 필드를 채움 (멱등). 미해결 spec은 렌더 거부
total_travel_px(spec)
sample_start_xy(cfg, rng, shape, size_px, velocity_xy, render) -> [x, y]
```

`sample_start_xy`가 **조건부 시작위치 샘플러**다. 이동축 좌표를 `[lo, hi−이동량]`에서
균등 샘플해 기각률을 72.5%→1.3%로 낮춘다. **이 함수가 위치 편향의 발생 지점이지만
버그가 아니다** — 기하학적 강제의 결과다 (§6 참조).

### `geometry.py` (320줄) — 도형과 대칭

```python
bounding_radius(shape, size_px)   # circle 1.0 / square 1.2533 / triangle 1.5551 배
swaps_axes(transform) -> bool
d4_point / d4_vector / d4_compose / d4_compose_all / d4_inverse / d4_array
class CoveragePatch
coverage(...)   # 부호거리 기반 해석적 래스터라이저 (PIL.ImageDraw 안 씀)
composite(...)
```

**함정**: 경계 검사는 `size_px`가 아니라 `bounding_radius()`를 써야 한다. 삼각형은
1.555배라, 순진하게 `size_px`를 쓰면 조용히 잘린 채 통과한다.

### `validate.py` (319줄) — 기각 규칙

```python
@dataclass class Rejection: code, rule, detail   # detail은 기계판독 가능
validate_schema(spec, cfg)   # PARSE_FAIL: PoC 잠금(구간 1개, 카메라 정지, 회전 0 …)
_check_bounds   (a) 41개 프레임 시각 전부에서 여백 30px 침범 검사
_check_speed    (b) 7개 인접 샘플 간격이 5~9% 밴드 안인지. is_static이면 면제
_check_contrast (c) CIELAB ΔE76: 평균≥25 AND 5퍼센타일≥12, 8프레임 중 최악이 지배
_check_assets   (d) 미등록 id / eval 에셋이 non-heldout spec에 쓰였는지
check_transitions (e) 구간 전환이 채점 창 [0.7,3.2] 안인지 (왕복 해금 대비, 현재 휴면)
validate(spec, registry) -> list[Rejection]      # 빈 리스트 = 통과
srgb_to_lab / delta_e76
```

### `eval_stub.py` (280줄) — 편법 기준선 (self-play 보상의 핵심)

```python
DIRECTIONS = LABELS  # qa에서 가져온 5개;  CHANCE = 0.2
MIN_REFERENCE_N = 50                          # 참조가 이보다 적으면 chance를 반환
sampled_positions(spec) -> ndarray (8,2)
classify_position_shortcut(specs, train_specs) -> (labels, confidences)
class ShortcutReport: n, chance, first_frame_accuracy,
                      best_single_frame_accuracy, best_frame_index, per_frame_accuracy
position_shortcut_accuracy(specs) -> ShortcutReport   # held-out 히스토그램 분류기
evaluate_solver(specs, predictions) -> dict           # solver / baseline / **lift**
sample_direction_batch(n, seed=...) -> list[Spec]     # 에셋 없이 도는 최소 배치
```

`lift = solver_accuracy − shortcut_baseline`가 **진짜 학습 신호**다. 위치만 읽는
solver는 lift ≈ 0을 받는다(검증됨: 완벽 +0.29 / 위치만 −0.03 / 무작위 −0.46).

**5-class로 전환됐다** — `does_not_move`가 다섯 번째 답이고 chance는 0.2다.

### `render.py` (251줄) — 픽셀 생성

```python
render_frame(...) / render_frames(spec) -> ndarray (40,H,W,3)
write_sample_pngs(frames, out_dir) -> 8개 경로  (f02.png … f37.png)
write_mp4(frames, path, fps, profile="lossless_rgb")
render_clip(...) -> RenderResult
```

배경은 클립당 1회 생성 후 캐시(PoC 카메라 정지). 카메라가 움직이면 `_background_ss`가
`NotImplementedError`를 던져 **조용히 낡은 배경을 재사용하지 않고 요란하게 실패**한다.
다운샘플은 정수 박스 평균(`(합 + 2) // 4`)이라 플랫폼·버전 무관하게 bit-exact.

### 나머지

- `textures.py` — checkerboard / stripes / dot_grid / gradient / perlin. 공간 파라미터는
  월드 픽셀 단위라 해상도를 바꿔도 같은 텍스처의 고해상도 버전이 된다. perlin 순열
  테이블은 `rng.permutation`이 아니라 명시적 Fisher–Yates(NumPy 버전 독립성).
- `assets.py` — `Registry`, `load_registry`, `cutout_anchor_offset`(알파 무게중심),
  `load_bg_rgb`. split은 `splits.json`을 **읽기만** 한다(재유도하면 eval이 train으로 샘).
- `canonicalize.py` — `canonicalize(spec, transform)`. 픽셀이 아니라 **spec을 변환**해
  GT가 자동으로 따라오게 한다.
- `config.py` / `config.json` — 여백 30px, 속력 5~9%, 크기 14~28px, 대비 25/12, 7색 팔레트.

---

## 4. 재유도 금지 — 확정된 규약

- **시간/샘플링**: 40프레임 @ 10fps = 4.0초. 모델은 8프레임만 봄(인덱스 2,7,…,37).
  인접 샘플 간격 = 0.5초, 8샘플 사이 7구간. `v(px/s) = pct × 8.96`. 밴드 5~9% = 44.8~80.6 px/s.
- **`size_px`** = **등면적 원의 반지름**(지름 아님). 세 도형을 면적 `π·size_px²`로 통일.
- **좌표계**: viewport 448², world 896², 카메라 기본 중심 (448,448). 화면 좌표는
  `월드 − (카메라중심 − 화면절반)`. **y가 커지는 쪽이 아래.**
- **변위 vs 속도**: 코드의 `dx, dy`는 **변위(px)**, `velocity_xy`는 **속도(px/s)**.

## 5. 무엇이 되어 있고 무엇이 아닌가

**완료 (M1)**: spec / state / geometry / textures / assets / render / canonicalize /
validate + 에셋 파이프라인 + 테스트 83개 통과 + 마이크로월드 + `eval_stub`.

**미구현 (M2)**: `sampler.py`(정식 배치 생성기, 정지 클립), **`qa.py`(질문·정답 컴파일러)**,
`generate.py`(생성 CLI), 왕복 운동, 동결 held-out 세트, 문서의 테스트 6~10.

> 지금 "숫자 → 라벨" 변환은 `eval_stub.direction_label` 하나뿐이다. 정식 `qa.py`는 없다.

## 6. 알려진 문제 (읽고 시작할 것)

1. **위치 편법**: 단방향 클립에서 **첫 프레임의 물체 위치만으로 방향을 75% 맞힐 수 있다**
   (찍기 25%). 원인은 "한 방향 고정 + 긴 이동거리 + 화면 밖 금지"의 기하학적 강제.
   속력 낮추기·경계 풀기는 둘 다 실패했고(후자는 역효과), 진짜 해법은 왕복운동.
   PoC에서는 `eval_stub`의 기준선을 보상에서 빼는 것으로 대응한다. 상세는 `PROGRESS.md` §4.
2. **`net_displacement`의 측정 구간**: `[0, 4.0초]`를 재는데 모델이 보는 건 `[0.2, 3.7초]`다.
   속력 규칙도 샘플 간 7구간만 검사해서 앞뒤 꼬리(0~0.2, 3.7~4.0)는 **무검사**다.
   단일 구간에서는 부호가 같아 문제없지만, **왕복을 해금하면 "정답은 right인데 영상은
   left로 보이는" 스펙이 합법이 된다**(실측 확인됨). M2 착수 전 수정 필요.
3. **`direction_label`의 미처리 경우**: 정지(dx=dy=0)를 `"left"`로, 45° 대각선을 가로로
   라벨링한다. 정지 클립(`static_clip_fraction: 0.10`)이나 대각선을 켜는 순간 오답이 된다.

## 7. 작업별 진입점

| 하려는 일 | 볼 파일 |
|---|---|
| 물체가 언제 어디 있는지 | `state.py:69` `state()` |
| 정답을 라벨로 바꾸는 법 | `eval_stub.py:64` `direction_label()` |
| 스펙에 필드 추가 | `spec.py` dataclass + `spec_from_dict` + `to_dict` |
| 기각 규칙 바꾸기 | `validate.py` — 임계값은 `config.json` |
| 왕복 해금 | `validate.py:70` `validate_schema`의 구간 잠금 해제 (state는 이미 지원) |
| 편법 측정 | `python -m motionworld.eval_stub --n 8000` |
| 전체 테스트 | `pytest tests/ -q` (약 2분, 렌더 포함) |
