# `motionworld/render.py` — 픽셀 만들기

원본: [`motionworld/render.py`](../../../motionworld/render.py) (251줄)

`state()`가 준 좌표로 실제 이미지를 그린다. **이 파일에는 궤적 수학이 한 줄도 없다** —
위치는 전부 `state`에서 온다.

---

## 파이프라인

```
① 슈퍼샘플 배경 준비 (1792², 클립당 1회 캐시)
② state_at_frame으로 물체 위치 계산
③ primitive coverage 또는 cutout alpha 합성
④ 카메라 viewport crop
⑤ 정수 box 평균으로 448×448 downsample
```

---

## `_background_ss` — 배경 캐시와 요란한 실패

```python
def _background_ss(spec, registry, ss):
    if any(v != 0 for s in spec.camera.segments for v in s.velocity_xy):
        raise NotImplementedError("moving camera needs a per-frame background")
    ...
```

**배경을 클립당 한 번만 만들고 40프레임이 공유한다.** PoC는 카메라가 고정이므로 배경이
프레임마다 같다. 이게 렌더의 가장 큰 절약이다.

**카메라가 움직이면 예외를 던진다.** 이게 설계다 — M3에서 카메라를 해금할 때 캐시가
**조용히 낡은 배경을 재사용**하면 영상이 미묘하게 틀리고 원인을 찾기 어렵다. 요란하게
실패시키면 그 시점에 반드시 고치게 된다.

`ss` 인자로 배율을 받는다. 렌더는 2를, **대비 검사는 1**을 넘긴다 — 대비는 영역 통계라
해상도가 무관한데, 검사가 기각 샘플링 루프에서 매번 불리므로 4배 비용을 아낀다.

---

## `render_frame` — 한 장

```python
st = state_at_frame(spec, idx)                    # ← 위치는 state에서만
for o in st.objects:
    if primitive:
        patch = geometry.coverage(shape, size, angle, ...)
        geometry.composite(canvas, patch, color)
    else:
        sticker = resize_cached(asset, target_px)
        offset = cutout_anchor_offset(...)        # 알파 무게중심 보정
        alpha_composite(canvas, sticker, cx - offset, cy - offset)
```

**cutout 리사이즈가 유일한 Pillow 호출**이다. 그래서 `requirements.txt`가 Pillow 버전을
고정하고, `(asset_id, target_px)` 캐시를 둔다 — 같은 크기를 40프레임 내내 다시 만들지 않는다.

`meta.canonicalize`의 D4 변환을 **에셋·텍스처 배열에 렌더 시 적용**한다.

---

## `render_frames` — 40장

```python
def render_frames(spec, *, registry=None, cfg=None) -> np.ndarray:   # (40, 448, 448, 3)
```

배경을 한 번 만들고 40번 물체만 얹는다.

---

## 다운샘플 — 정수 박스 평균

```python
(a + b + c + d + 2) // 4
```

**`PIL.Image.resize`를 안 쓰는 이유.** BOX/LANCZOS 커널은 **Pillow 릴리스 간 수치가 바뀌고**
float로 누적한다. 정수 박스 평균은 플랫폼·버전·SIMD와 무관하게 **bit-exact**다.

`+2`는 반올림이다(`round-half-up`). 파이썬의 `round()`는 banker's rounding이라 안 쓴다.

**`np.mean`도 안 쓴다** — 리덕션 순서가 보장되지 않아 부동소수 결과가 미세하게 달라질 수 있다.

---

## `write_sample_pngs` — 8장이 1차 산출물

```python
def write_sample_pngs(frames, out_dir) -> tuple[Path, ...]:
    # f02.png, f07.png, f12.png, ... f37.png
```

**파일명이 0~7이 아니라 실제 프레임 인덱스**다. `f02.png`를 보면 "40프레임 중 2번"임을 알 수
있어 off-by-one이 눈에 띈다.

`optimize=False`, `pnginfo` 없음 — Pillow의 최적화 휴리스틱이 릴리스마다 바뀌므로 끄고,
메타데이터는 넣지 않는다(타임스탬프가 들어가면 바이트 비교가 깨진다).

**PNG가 학습·평가의 1차 산출물이고 mp4는 검수용**이다.

---

## `write_mp4` — 두 프로파일

```python
"lossless_rgb": libx264rgb -crf 0 -pix_fmt rgb24 -fflags +bitexact -map_metadata -1
"compat":       libx264 yuv420p
```

**기본이 무손실 RGB인 이유가 둘이다.**

1. **YUV 4:2:0 크로마 서브샘플링을 피한다.** 채도 높은 노란 물체의 가장자리가 번져 색·모양
   질문의 정답성을 해친다.
2. **디코드 왕복이 픽셀 일치**한다. 테스트가 이걸 검증한다.

**바이트 동일성은 주장하지 않는다.** 링크된 x264 빌드와 libavformat 메타데이터에 의존하므로
일반적으로 달성 불가다. 그래서 테스트가 **PNG는 바이트 비교, mp4는 디코드된 프레임 비교**를
한다.

`-fflags +bitexact -map_metadata -1`이 인코더 버전·타임스탬프 같은 비결정 메타데이터를 뺀다.

---

## `render_clip` — 편의 함수

```python
def render_clip(spec, out_root, clip_id, *, registry=None, cfg=None,
                write_video=True) -> RenderResult:
```

`frames/{clip_id}/f*.png`와 `clips/{clip_id}.mp4`를 쓴다. 루프는 `write_video=False`로 부른다 —
mp4는 사람이 볼 때만 필요하다.

`RenderResult`는 `clip_id`, `frame_paths`, `video_path`, `n_frames`를 담는다.

---

## 결정론 체크리스트

이 파일에서 지키는 규칙들:

- `float32` 금지 (float64만)
- 다운샘플 경로에 `np.mean` 금지
- 파이썬 `round()` 금지
- Pillow는 cutout 리사이즈에만, 버전 고정
- 미해결 spec 거부(`UnresolvedSpecError`)

**"같은 spec → 픽셀까지 동일"은 기록된 툴체인에 상대적일 때만 의미가 있다.** 그래서
`requirements.txt`가 버전을 정확히 고정하고 manifest에 툴체인 버전을 기록한다.
