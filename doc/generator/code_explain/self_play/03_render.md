# 4단계 render

코드: `render.py`, `loop_r0.run_step`

---

## 1. 루프에서의 렌더

```python
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(render_clip, s, root, spec_sha256(s)[:16],
                           registry=..., cfg=..., write_video=False): s
               for s in accepted}
```

- **`write_video=False`** — mp4는 사람이 볼 때만 만든다. 루프는 PNG 8장만 쓴다.
- **clip id는 spec의 sha256 앞 16자** — 같은 spec은 같은 디렉터리에 떨어진다.
- 스레드 병렬. 렌더는 numpy 연산이라 GIL을 상당 부분 놓는다.
- 스텝이 끝나면 `_cleanup`이 프레임을 지운다(`--keep-frames`로 보존 가능).
  50스텝 × 16클립 × 8장 = 6,400장이 쌓이는 것을 막는다.

## 2. 렌더 파이프라인

```
supersampled 배경 준비 (1792², 클립당 1회 캐시)
 → state_at_frame으로 물체 위치 계산
 → primitive coverage 또는 cutout alpha 합성
 → 카메라 viewport crop
 → 정수 box 평균으로 448×448 downsample
```

## 3. 결정론 장치

self-play에서 이게 중요한 이유는, **같은 spec이 매번 같은 픽셀을 내야 `r̄` 재측정이
난이도 변화가 아니라 모델 변동만 반영**하기 때문이다.

- **해석적 래스터화** — `PIL.ImageDraw` 대신 부호거리 기반 coverage. Pillow를 픽셀
  경로에서 제거하고, 14px 물체의 가장자리 품질을 확보한다.
- **정수 박스 다운샘플** (`(합 + 2) // 4`) — `PIL.Image.resize`는 릴리스마다 수치가
  바뀌고 float로 누적된다.
- **프레임별 `t`에서 직접 계산** — 37번 프레임이 37번의 반올림을 물려받지 않는다.
- **카메라가 움직이면 요란하게 실패** — 배경 캐시가 조용히 낡은 값을 재사용하지 않도록
  `_background_ss`가 `NotImplementedError`를 던진다.

## 4. 비용

렌더는 루프에서 지배적이지 않다. 스텝당 16클립 × 40프레임을 1792²에서 그려 축소하는데,
CPU 12코어에서 몇 초다. 비용은 5단계 비전 호출이 지배한다.
