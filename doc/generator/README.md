# Motion World Generator

> 2026-09-20 까지 저장소 루트의 README 였던 생성기 문서다(한국어 뒤에 영어 원문). 저장소 전체의 입구는 루트 `README.md` 와 `DEVELOPMENT.md`, 트레이너는 `azr/README.md`. R0 self-play 절이 가리키는 `motionworld/r0/` 와 `scripts/slurm_r0.sh` 등은 같은 날 삭제됐다(git 이력에 있다).

VideoLLM의 **운동 방향 이해**를 진단하고 훈련하기 위한 결정적 합성 비디오 생성기.
JSON 하나가 비디오와 정답과 질문 묶음을 함께 만들어 내며, 그 사슬 어디에도 물리 시뮬레이션이나
픽셀 기반 추론이 없다.

그 위에 **R0 self-play 루프**가 얹혀 있다. 모델이 스스로 문제를 제안하고(proposer), 스스로
풀고(solver), 채점 결과가 다시 제안 쪽으로 돌아간다. Absolute Zero(arXiv 2505.03335)의
구조를 비디오 운동 영역으로 옮긴 개념 증명이다.

PoC 범위는 **E1(열린 들판) × L0(방향 읽기)**. 미로, 1인칭 시점, 카메라 운동, 다중 물체,
가림은 스키마에 잠긴 필드로만 존재한다.

- 지배 설계 문서: [`doc/generator/03_mission_direction_poc.md`](doc/generator/03_mission_direction_poc.md)
- R0 지령서: [`doc/generator/04_mission_r0_selfplay.md`](doc/generator/04_mission_r0_selfplay.md)
- **코드 상세 해설: [`doc/generator/code_explain/`](doc/generator/code_explain/)** — 파일·심볼 단위 21편,
  self-play 단계 단위 10편. "이 함수가 왜 있고 어떻게 도는가"를 알고 싶으면 여기부터.

---

# 한국어

## 환경 구축

재현성이 이 프로젝트의 전제다. "같은 spec → 같은 픽셀"이라는 보장은 도구 사슬을 고정했을
때만 의미가 있으므로, 버전은 전부 정확히 못 박혀 있고 생성되는 모든 manifest에 그대로
기록된다.

### 검증된 조합

| 항목 | 값 |
|---|---|
| OS | Linux (커널 5.15, x86-64) |
| conda | 24.11.3 |
| Python | 3.12.13 |
| numpy / Pillow / imageio | 2.1.3 / 11.0.0 / 2.36.1 |
| (self-play만) torch | 2.5.1+cu121 |
| (self-play만) transformers | 5.12.1 |
| GPU | NVIDIA RTX 3090 24GB × 8 |

### 1단계 — 생성기만 쓸 경우

```bash
git clone https://github.com/swsa1203/self-evolving-project.git && cd self-evolving-project

conda env create -f environment.yml     # "videomaze"라는 이름의 환경이 생긴다
conda activate videomaze

pytest tests/ -q                        # 202개, 약 4분. 비디오를 실제로 렌더한다
```

이걸로 렌더·검증·정답 생성·`--model stub` 드라이런이 전부 된다. **torch는 필요 없다.**

### 2단계 — self-play 루프를 실제 모델로 돌릴 경우

```bash
pip install -r requirements-selfplay.txt   # 같은 환경 안에, requirements.txt 다음에
```

CUDA 12.1 빌드라 `--extra-index-url`이 파일 안에 박혀 있다. 이 줄이 없으면 pip가 다른 CUDA
변종을 골라 오고, 그러면 고정한 버전 번호가 아무 의미도 없어진다.

**의존성을 두 파일로 나눈 것은 실수가 아니라 설계다.** 생성기는 numpy/Pillow/imageio 밖으로
나가면 안 된다는 절대 제약이 있고, `model_client.py`는 torch를 `LocalHFModel` 안에서
**지연 import**한다. 그래서 이 두 번째 설치를 건너뛴 클론도 데이터 생성은 멀쩡히 된다.

모델 가중치는 별도로 준비한다 (레포에 포함되지 않는다). 쓴 것은
**Qwen3-VL-8B-Instruct**이며, 경로는 `--model-path`로 넘긴다:

```bash
python -m motionworld.r0.loop_r0 --model local --model-path /경로/Qwen3-VL-8B-Instruct ...
```

**주의:** `model_client.DEFAULT_LOCAL_MODEL`이 개발 장비의 경로
(`/data/mreraser/models--Qwen--Qwen3-VL-8B-Instruct`)로 하드코딩되어 있다. 다른 기계에서는
`--model-path`를 **반드시** 넘겨야 하고, 안 넘기면 없는 경로를 찾다가 실패한다.

### 3단계 — 확인

```bash
python scripts/verify_assets.py         # assets/를 sha256으로 대조 (선택)

python -m motionworld.r0.cli render   doc/generator/example_spec.json --out out/
python -m motionworld.r0.cli preview  specs/examples/e1_cutout_down.json --out preview.png
python -m motionworld.r0.cli validate specs/examples/e1_translate_right.json

python -m motionworld.eval_stub --n 8000    # 위치 편법 대조 지표
```

출력 위치: `out/frames/{clip_id}/f{02,07,...,37}.png` 와 `out/clips/{clip_id}.mp4`.

### 알아 둘 것

- 모든 명령은 **저장소 루트에서** 실행한다. 설치 단계도 `pyproject.toml`도 없고
  `motionworld`는 작업 디렉터리에서 import되므로, 다른 곳에서 돌리면
  `ModuleNotFoundError: No module named 'motionworld'`로 죽는다.
- **에셋은 레포에 함께 들어 있다** (`assets/`, 약 20MB, `manifest.json`과 `splits.json` 포함).
  갓 클론한 상태에서 컷아웃과 실사 배경이 바로 렌더된다. `scripts/import_assets.py`는
  원본 COCO/Places365 아카이브에서 `assets/`를 **재생성**하는 관리자용 도구다. 로컬 디스크에
  그 아카이브가 있어야 하고 없으면 실패한다. 클론을 "설정"하려고 실행하지 말 것.
- `conda activate` 대신 `conda run -n videomaze ...`를 쓰면 `conda run`이 `--n`을 자기
  `--name`으로 착각해 삼킨다. 환경을 활성화하거나 `--n=8000`처럼 붙여 쓸 것.

## 단 하나의 불변식

`state(spec, t)`가 임의 시각의 세계 상태 전부를 닫힌 형태로 계산하고, **렌더링·정답·검증이
모두 여기서 읽어 간다.** 렌더된 프레임을 들여다봐서 상태를 되찾는 코드는 어디에도 없다.
생성기가 진화해도 정답이 픽셀에서 어긋나지 않게 붙들어 주는 것이 이것이고, `render.py`에
자체 궤적 수식이 한 줄도 없는 이유도 이것이다.

## 스키마 (spec_version 0.3)

```jsonc
{
  "spec_version": "0.3", "seed": 8841,
  "env_tag": "E1", "level_tag": "L0", "primitive_tag": "translation",
  "render":     { "out_w": 448, "out_h": 448, "world_w": 896, "world_h": 896,
                  "fps": 10, "duration_s": 4.0, "frames_sampled": 8 },
  "background": { "type": "plain|texture|real_crop", "asset_id": null, "gray": 120,
                  "texture_kind": null, "texture_params": null },
  "objects":    [{ "id": "obj1",
                   "appearance": { "type": "primitive|cutout",
                                   "shape": "circle|square|triangle",
                                   "color": [255,220,0], "asset_id": null,
                                   "size_px": 22 },
                   "start_xy": [280, 470],
                   "segments": [{ "t0": 0.0, "t1": 4.0, "velocity_xy": [58, 0] }],
                   "angular_velocity": 0, "radius_rate": 0 }],
  "camera":     { "segments": [{ "t0": 0.0, "t1": 4.0, "velocity_xy": [0,0] }],
                  "start_center_xy": [448.0, 448.0] },
  "occluders": [], "maze": null,
  "meta": { "condition": "selfplay|uniform|heldout", "canonicalize": [], "is_static": false }
}
```

좌표는 **월드** 좌표이며 x는 오른쪽, y는 아래가 양수다. 뷰포트는 896×896 월드의 중앙
448×448 창, 즉 월드 `[224, 672]²`이다.

문서의 JSON에 세 필드를 더했다. 스키마는 동결 후 추가만 가능하므로 지금 넣지 않으면
영원히 못 넣는다.

| 필드 | 이유 |
|---|---|
| `background.texture_params` | 문서는 텍스처 파라미터를 spec에 기록하라면서 필드를 정의하지 않았다. 이게 없으면 spec이 자기 자신을 설명하지 못하고 "같은 spec → 같은 픽셀"이 생성기 내부 사정에 의존하게 된다. |
| `camera.start_center_xy` | 문서의 카메라에는 중심이 없는데, `state()`는 중심 없이 화면 좌표를 만들 수 없다. 값은 어차피 존재한다. 문제는 그것을 적어 두느냐뿐이다. 기본값은 월드 중심. |
| `meta.canonicalize`를 **리스트로** | 문서의 여섯 변환은 D4 8원소 중 6개이고 **합성에 대해 닫혀 있지 않다.** `flip_h` 다음 `rot90`은 그 여섯에 이름이 없는 대각 반사다. 적용된 변환의 리스트로 두면 추가에 안전하고 자기 설명적이다. |

### 살아 있는 여섯 노브

1. **방향** — 좌 / 우 / 상 / 하. `velocity_xy`의 축과 부호로 결정
2. **속력** — 샘플 간격당 뷰포트 너비의 5.0–9.0 % *(잠정)*
3. **물체 크기** — `size_px` 14–28 px *(잠정)*
4. **시작 위치** — 궤적 전체가 30 px 여백을 확보하는 곳이면 어디든
5. **전경** — `primitive`(3도형 × 7색) 또는 `cutout`(에셋)
6. **배경** — `plain` / `texture`(5종) / `real_crop`(에셋)

클립의 10 %는 정지다 (`velocity 0`, `meta.is_static = true`). 속력 하한의 명시적 예외이며,
`is_static`은 빠져나갈 구멍이 아니다. 검증기가 속도가 정확히 0인지 따로 확인한다.

PoC 값으로 잠겨 있지만 스키마에는 존재하는 것들: 물체 하나, 클립 전체를 덮는 구간 하나,
정지 카메라, `angular_velocity = radius_rate = 0`, 빈 `occluders`, null `maze`. 마일스톤을
푼다는 것은 검증 규칙 하나를 완화한다는 뜻이다. `state()`는 회전과 성장을 포함한 일반
N구간 경우를 **이미 구현해 두었다.**

## 시간과 샘플링 규약

수치라는 수치는 전부 여기에 맞물린다. **40 프레임** @ 10 fps = 4.0 초이고, 모델이 보는 것은
`[2, 7, 12, 17, 22, 27, 32, 37]`번 여덟 장이다. 정확히 5프레임 = **0.5초** 간격이며
**7개의 간격**을 만든다.

속력은 px/s가 아니라 **샘플 간격당 뷰포트 너비의 비율**로 정의한다. 드문드문 샘플링하는
모델이 실제로 겪는 양이 px/s가 아니기 때문이다:

```
v_px_per_s = pct/100 × out_w / 0.5   =   pct × 8.96      (out_w = 448일 때)
```

따라서 5–9 % 대역은 **44.8–80.6 px/s**이고, 문서의 예시 `velocity_xy: [58, 0]`은 6.47 %다.

**PNG가 주 산출물이다.** 샘플된 여덟 장은 무손실로 기록되고 훈련·평가가 소비하는 것이 이것이다.
mp4는 눈으로 확인하고 데모하기 위한 것이다.

> **이식성 주의.** 간격당 변위는 *샘플러에 의존한다*. 같은 비디오를 8장이 아니라 16장으로
> 샘플링하는 모델은 간격당 변위를 절반으로 본다. 샘플러 불변량은 클립 전체 이동량(여기서는
> 뷰포트 너비의 40–72 %)이다. 다른 샘플링 예산에서 이 데이터를 평가한다면 5–9 %가 그대로
> 옮겨간다고 가정하지 말고 대역을 다시 유도할 것.

## 결정성

같은 spec → 바이트 단위로 같은 PNG. 단, 고정된 도구 사슬 위에서만이다 (`requirements.txt`에
기록되고 모든 manifest에 복사된다). 이를 성립시키는 조치들이고, 하나하나가 그럴듯해 보이지만
결정성을 깨뜨렸을 대안을 밀어낸 결과다:

- **해석적 래스터화** (`geometry.coverage`) — `PIL.ImageDraw` 대신. Pillow를 픽셀 경로에서
  치워 두고, 14 px에서 가장자리가 더 좋으며, canonicalize 테스트가 허용오차가 아니라
  정확 비교가 된다.
- **정수 박스 다운샘플** — `PIL.Image.resize` 대신. Pillow의 커널은 릴리스 사이에 수치가
  바뀐 적이 있고 float에 누적된다.
- **명시적 Fisher–Yates** — `rng.permutation` 대신. NumPy가 보장하는 것은 `PCG64` 스트림과
  `integers`이지 `permutation`의 내부 알고리즘이 아니다.
- 축소 경로에 `float32` 없음, `np.mean` 없음, 파이썬 `round()` 없음.

**mp4의 바이트 동일성은 주장하지 않는다.** 링크된 x264 빌드와 컨테이너 메타데이터에 달렸다.
다만 기본 `lossless_rgb` 프로파일은 디코드된 프레임이 원본 배열과 비트 단위로 같음을
보장하며, 테스트가 확인하는 것도 그것이다. 이 프로파일은 YUV 4:2:0 크로마 서브샘플링도
피하는데, 그것은 채도 높은 물체 가장자리를 번지게 해 색·모양 질문을 오염시킨다.

## 도형과 `size_px`

`size_px`는 **같은 넓이를 갖는 원의 반지름**이다. 모든 도형이 `π·size_px²`를 덮으므로 시각적
현저성이 비교 가능하다. 모든 도형은 외심에 고정되고 외심은 무게중심과 일치한다. 정답 검증
테스트가 픽셀 무게중심을 `state()`와 도형별 보정 없이 바로 비교할 수 있는 이유다.

경계 검사는 `size_px`가 아니라 **`bounding_radius()`**를 쓴다. 같은 넓이의 삼각형은 자기
`size_px`의 **1.555배**까지 뻗는다. `size_px`로 짠 검사는 삼각형이 검증을 통과하면서
뷰포트를 잘라먹게 놔둔다.

## 샘플링 실현 가능성

`start_xy`를 속력·크기와 독립으로 뽑는 것 — "노브 여섯 개를 각각 균등하게"의 순진한 해석 —
은 뽑은 것의 **80 % 이상을 기각한다.** 빠르고 큰 구석에서는 쓸 수 있는 중심 폭
(`388 − 2·bounding_radius`)이 9 %에서 이동하는 322.6 px를 겨우 넘기 때문이다.
`spec.sample_start_xy()`는 축 방향 좌표를 실제 변위에 조건부로 뽑아 기각률을 **약 2 %**로
떨어뜨리면서, 방향·속력·크기의 주변분포는 정확히 균등하게 유지한다.

회귀 테스트가 기각률을 5 % 아래로 못 박아 두었다. 무조건 샘플링으로 되돌리면 조용히 40배의
계산을 태우는 대신 테스트가 빨갛게 된다.

## 검증

`validate(spec)`은 유형이 붙은 기각 목록을 돌려준다. 비어 있으면 통과다.

| 코드 | 규칙 | 무엇을 잡는가 |
|---|---|---|
| `PARSE_FAIL` | `schema` | 스키마 위반과 PoC 잠금 위반 |
| `CONTENT_REJECT` | `bound` | 41개 프레임 시각 중 어디서든 30 px 여백을 침범 |
| `CONTENT_REJECT` | `speed` | 7개 간격 변위 중 하나라도 대역 밖 |
| `CONTENT_REJECT` | `contrast` | 물체가 주변과 구별되지 않음 |
| `CONTENT_REJECT` | `asset` | 모르는 에셋, 또는 held-out이 아닌 spec에 평가용 에셋 |
| `CONTENT_REJECT` | `transition_outside_window` | 구간 전환이 `[0.7, 3.2]` 밖 — 모델이 보지 못하는 머리·꼬리에 숨은 사건을 봉인한다. 왕복이 풀리는 순간 살아난다 |

대비 규칙은 **CIELAB ΔE76**을 두 개의 문턱으로 쓴다. 평균만으로는 분산이 큰 배경에 당한다.
흑백 체커보드는 평균이 중간 회색이라 노랑에서 멀어 보이지만, 정작 노란 물체는 흰 칸 위에서
보이지 않는다. 그래서 픽셀별 **5퍼센타일** 문턱이 평균과 나란히 돌고, 샘플된 여덟 프레임 중
**가장 나쁜 것**이 판정한다. 물체 색은 spec이나 에셋 manifest에서 오지 렌더된 물체 픽셀에서
오지 않는다. 배경 층만 샘플링하는데, 사진에는 닫힌 형태가 없으므로 이는 정당하다.

## 위치 편법 — 측정된 값

이 데이터셋에는 구조적 누수가 있다. 방향이 고정되고 이동 거리가 길고 여백이 있으면,
오른쪽으로 갈 물체는 **왼쪽에서 출발할 수밖에 없다.** 기하가 강제한다.

`eval_stub`이 이것을 잰다. 단일 프레임의 위치만으로 (8,000 클립, seed 0):

| 명령 | 첫 프레임 | **최강 단일 프레임** | 찍기 |
|---|---|---|---|
| `--n=8000` (4지, 정지 없음) | 70.8 % | **72.9 %** | 25 % |
| `--n=8000 --static-fraction=0.1` (5지) | 62.7 % | **64.6 %** | 20 % |

빼야 할 값은 첫 프레임이 아니라 **최강 단일 프레임**이다. 편법을 쓰는 solver가 가장 많이
새는 프레임을 고르지 않을 이유가 없다.

**이것은 없앨 수 없다.** 단방향 클립에서 지렛대는 세 개뿐이고 — 더 느리게, 여백을 풀기,
왕복 — 앞의 둘은 측정해 보니 역효과였다. 여백을 풀면 첫 프레임 누수는 56 %에서 48 %로
내려가지만 **마지막 프레임 누수가 63.5 %로 올라간다.** 물체를 벽에서 떼면 반대쪽 벽에
붙게 될 뿐이다. 실제로 듣는 것은 왕복뿐이고, 그건 PoC 잠금 밖이다.

그래서 R0는 편법을 제거하는 대신 **보상에서 중화한다.** 자세한 것은 아래.

## 에셋

로컬에 이미 있던 원본에서 만들었다. 내려받는 것은 없다:

| 출력 | 원본 | 개수 |
|---|---|---|
| `assets/fg_cutout/` | `/data/dataset/vlm_direction/coco_cutouts.tar` | COCO 30개 클래스에 걸쳐 117개 |
| `assets/bg_real/` | `/data/dataset/vlm_direction/place365_val.tar` | 365개 장면 범주에 걸쳐 730개 |

컷아웃은 클래스당 **4개로 상한**을 둔다. 상한이 없으면 집합의 약 40 %가 `person`이 되고
컷아웃 조건이 의미 클래스 하나로 무너진다.

배경은 **원본 바이트 그대로** 저장한다. Places365 val 이미지는 이미 256×256이라 중앙 크롭과
리사이즈가 무연산이고, 무손실 PNG로 다시 인코딩하면 11 MB가 73 MB로 부풀면서 이중 인코딩만
한다. 그래서 저장된 파일은 아카이브 안의 원본과 해시가 같다.

배경은 월드 캔버스 전체가 아니라 **뷰포트**를 덮도록 스케일하고 바깥으로 가장자리 확장한다.
카메라가 정지해 있는 동안 보이는 것은 뷰포트뿐이고, 896 월드 전체를 덮으면 원본 해상도의
절반을 버리게 된다. 256 px Places365 이미지가 1.75배가 아니라 3.5배 확대로 화면에 도달할
것이다. `render._background_ss`는 카메라가 움직이면 예외를 던져, M3에서 이것이 조용히
틀려지지 않게 한다.

학습/평가는 파일 목록 수준에서 70/30으로 나눠 `assets/splits.json`에 한 번 쓰고 **다시
유도하지 않고 거기서 읽는다.** 다시 유도하면 에셋 개수가 변할 때 섞임이 달라져 held-out
에셋이 조용히 학습으로 새어 들어간다.

### 라이선스

모든 컷아웃 파일명이 COCO 어노테이션 id라 출처가 완전히 복원 가능하다.
`scripts/trace_licenses.py`가 분포를 보고한다. 컷아웃은 라이선스 **4, 5, 7, 8**(CC-BY 계열)로
거른다. NonCommercial은 제외했고, NoDerivs(3, 6)도 제외했다. 물체를 오려내 합성하는 것은
명백히 2차적 저작물이기 때문이다.

**문서는 퍼블릭 도메인/CC0만 쓰라고 하지만 이 원본에서는 불가능하다.** 라이선스 7과 8을
합쳐 컷아웃 **8개**뿐이다. CC-BY 집합은 2,049개를 덮고 30개 클래스 전부에 닿는다. 에셋별
라이선스, 라이선스 URL, Flickr 원본 URL이 `assets/manifest.json`에 기록되어 저작자 표시
요건을 만족한다.

**Places365 배경은 비영리 연구용 라이선스**이며 이것도 문서 문구에서 벗어난다. 얼버무리지
않고 에셋별로 기록해 두었다. 이 데이터셋을 공개 배포하게 되면 배경을 교체해야 한다.
COCO val2017이 로컬에 있고 같은 방식으로 라이선스 추적이 가능하다.

## 보정 (미완)

`config.json`의 상수 셋은 **잠정값**이고, 원리에서 논증하는 것이 아니라 사람 눈으로 정하도록
되어 있다:

1. **속력 하한** — 하한 5 %인 클립 10개를 프레임 8장으로만 보여 준다. 사람의 방향 정확도가
   95 % 미만이면 하한을 올린다.
2. **최소 크기** — 14 px 컷아웃이 아직 물체로 식별되는지 확인한다.
3. **대비 문턱** — ΔE76 25.0(평균)과 12.0(p5)은 출발값이다.

보정은 `config.json`만 고치며 코드 변경은 필요 없다.

## R0 — self-play 배관

**이 단계에서 학습은 없다.** R0가 하는 일은 회로를 닫는 것이다 — 제안, 검증, 렌더, 풀이,
채점 — 그리고 계기판을 보고하는 것이다. R1이 최적화하게 될 수치들을 옵티마이저가 손대기
전에 먼저 눈으로 봐 두자는 것이다.

```bash
python scripts/make_probe.py --out probe/            # 1,000 spec 동결 잣대

python -m motionworld.r0.loop_r0 --steps 3 --model stub --out runs/dry     # GPU 불필요

python -m motionworld.r0.loop_r0 --steps 50 --model local --probe probe/probe.json \
       --model-path /path/to/Qwen3-VL-8B-Instruct --n-gpus 8 --out runs/r0
```

SLURM으로 던지려면 [`scripts/slurm_r0.sh`](scripts/slurm_r0.sh)를 참고한다. 노드와 GPU 수를
고쳐 `sbatch scripts/slurm_r0.sh`.

백엔드는 셋이다. `stub`(정해진 응답), `local`(transformers로 Qwen3-VL을 프로세스 안에서),
`openai`(OpenAI 호환 엔드포인트 아무거나, `MW_API_BASE` / `MW_API_KEY` / `MW_TEXT_MODEL` /
`MW_VIDEO_MODEL`로 설정). torch를 import하는 것은 `local`뿐이고 그것도 지연 import다.
`spec → 픽셀`은 닫힌 형태이고 GPU가 필요 없는 채로 남는다.

### 한 스텝이 하는 일

1. **propose** — 버퍼에서 참조 spec **6개를 균등 무작위로** 뽑아 proposer에게 보여 주고
   새 노브 묶음을 JSON으로 받는다. 최근 것이 아니라 균등 무작위인 이유는 AZR이 최근성
   편향에서 붕괴를 관찰했기 때문이다. 첫 스텝의 빈 버퍼는 **zero-spec**(손으로 쓴 최소
   예시)으로 시작하고, 별도의 시딩 단계가 `batch_size × 4`개를 먼저 채운다.
2. **validate** — 위 규칙표대로 기각. 통과분이 `batch_size`에 모자라면 버퍼에서 무작위로
   **끌어와 채운다**(top-up). 배치가 비는 것보다 낫다.
3. **render** — 샘플 프레임 8장. 비디오는 쓰지 않는다.
4. **solve** — 클립마다 질문 두 개. 5지선다는 **회전판 5개**에 균등 배분해
   `n_rollouts`번 굴리고, 서술형은 한 번.
5. **score** — 채점하고 보상을 계산해 버퍼에 `r̄`와 함께 기록한다.

### 질문과 보상

클립마다 질문 두 개가 컴파일되고 둘 다 `net_displacement_sampled`로 답한다 — 클립 전체가
아니라 **모델이 실제로 보는 창 `[0.2s, 3.7s]`**다. 5지선다(네 방향 + "움직이지 않는다")가
보상 목표이고, 짝을 이루는 서술형이 "선택지를 받았기 때문에 얻은 점수"가 얼마인지를 잰다.

MCQ 채점은 **엄격**하다. 선택지 순서를 회전시킨 5판 전부를 맞혀야 정답이다. `parse_fail`은
`wrong`과 끝까지 구분한다 (−0.5 대 0.0). 읽을 수 없는 응답과 틀린 응답은 다른 병이다.

편법 보정은 raw 보상이 아니라 **손실 기여도**에 곱한다:

```
loss_weight = w_qtype × (1 − 편법_신뢰도)
```

GRPO의 그룹 정규화가 보상 스케일을 상쇄해 버리므로, 보상에 곱하면 아무 일도 일어나지 않는다.

proposer 보상은 `1 − r̄`이며 양 끝(모두 맞히거나 모두 틀리면)은 0이다. **주의: `1 − r̄`은
단조 감소 함수이지 0.5를 목표로 하는 함수가 아니다.** 실효 봉우리는 `r̄ = 0`의 절벽과 이항
잡음이 만드는데, `n_rollouts = 10`에서 p ≈ 0.225다. 즉 **`n_rollouts`가 잡음만이 아니라
목표 난이도 자체를 움직인다.**

### 계기판 읽는 법 (`runs/{id}/metrics.csv`)

| 컬럼 | 무엇을 말하는가 |
|---|---|
| `valid_rate`, `reject_*` | 제안 배치가 얼마나 살아남았고 나머지는 왜 죽었는가 |
| `knob_entropy_*` | 수락된 배치의 다양성. 0으로 떨어지면 proposer가 붕괴한 것 |
| `nearest_dist_mean/p10` | 이전 제안 중 최근접까지의 거리. 줄어들면 중복 |
| `r_bar_mean`, `r_bar_in_band` | 풀이 성공률과 0.1–0.7에 드는 비율. 0.5가 아니라 proposer 보상의 실효 봉우리(≈0.22) 아래에 놓았다 |
| `proposer_reward_mean` | 학습 가능성. `1 − r̄`, 모두가 맞히거나 아무도 못 맞히는 클립은 0 |
| **`shortcut_baseline_recent`** | **최근 `--shortcut-window`개 제안에서 위치만으로 얻는 점수. 봐야 할 그래프이고, 내려가야 한다.** 배치 하나가 아니라 창으로 잰다 — `batch_size`개짜리 히스토그램은 아무것도 말하지 않는다 |
| `batch_shortcut_conf_mean` | 클립별 편법 신뢰도. 손실 가중치로 들어간다 |
| `solver_reward_mean`, `loss_weight_mean` | 계산하고 기록만 한다. 아직 최적화하지 않는다 |
| `probe_mcq_acc` | 엄격 회전 채점. 다섯 판 전부 맞아야 한다 |
| `probe_open_acc`, `probe_gap` | 서술형 정확도와 `MCQ − 서술형` |
| `probe_parse_fail` | 읽을 수 없는 응답. `open_blend`의 게이트이며 5 % 아래로 내려가야 한다 |
| `probe_lift` | `정확도 − 편법 기준선`. **운동을 읽어야만 얻는 부분** |
| `probe_tag_*` | 오답이 고른 distractor: 정반대 / 수직 / 안 움직임 |

표본이 `LoopRunner.MIN_BASELINE_N`보다 작으면 기준선을 **찍지 않고 비워 둔다.** 셀보다 적은
점으로 만든 히스토그램은 산술적인 이유로 1.0을 내놓고, 그러면 lift가 재앙처럼 보인다.
**빈칸은 "0"이 아니라 "재지 않았음"이다.**

probe 세트는 **임시**다. R0가 안정적인 잣대를 갖도록 학습 split에서 뽑는다. 진짜 동결
held-out 세트는 M2와 함께 온다.

### 실행 하나가 남기는 것 (`runs/{id}/`)

| 파일 | 내용 |
|---|---|
| `metrics.csv` | 계기판. 스텝당 한 줄, 44컬럼 |
| `buffer.json` | 수락된 모든 clip의 spec·노브·`r̄`·step |
| `rejected.jsonl` | 기각된 제안의 노브 전체와 사유 |
| `records.jsonl` | 훈련 clip 하나당 한 줄 — rollout별 채점·원본 응답 |
| `probe_records.jsonl` | 평가 clip 하나당 한 줄 — 회전판별 채점·원본 응답 |

**렌더된 프레임은 채점이 끝나면 지운다** (`--keep-frames`로 남길 수 있다). spec만 있으면
바이트 단위로 같은 PNG가 다시 나오므로, 클립을 저장하는 대신 **레시피를 저장한다.**

**뒤의 두 jsonl은 계기판이 요약해 버린 것을 보존한다.** `r̄` 0.5는 rollout 다섯 개를
깔끔하게 맞힌 것일 수도 열 번의 동전 던지기일 수도 있는데 평균만으로는 구별되지 않고,
probe의 `wrong`도 회전판 다섯 중 넷을 맞힌 것인지 전부 틀린 것인지 말해 주지 않는다.
원본 응답은 300자에서 자른다. 각각 실행당 1MB 미만이다.

### 실행 결과 (50스텝, RTX 3090 × 8)

| | |
|---|---|
| 배치 충족 | 50스텝 전부 16/16 (새로 통과 8.6 + 버퍼에서 7.4) |
| `r_bar_mean` | 0.712 |
| `r_bar_in_band` | 0.149 |
| `shortcut_baseline_recent` | 0.901 → 0.938 |
| `loss_weight_mean` | 0.154 |
| 버퍼 | 496 레코드 |
| probe MCQ / 서술형 | 0.565–0.685 / 0.675–0.780 |
| `probe_lift` | +0.035 – +0.190 |
| `probe_parse_fail` | 0.0 |
| 오답 태그 | 정반대 0 %, 수직 ≈50 %, 안 움직임 ≈50 % |

**회로는 닫힌다.** 파싱 실패가 0이고 lift가 양수이며 배치가 매 스텝 채워진다.

**아직 안 풀린 것 셋:**

1. **`up` 방향이 거의 안 나온다** — 제안 200개 중 1개(0.5 %). 모델이 "위쪽 = 위에서 출발"로
   이해해 여백 규칙에 계속 걸린다. `target_instruction`에 자연어 출발 구역 힌트를 넣는 것이
   후보 수정이고 아직 검증하지 않았다.
2. **문제가 너무 쉽다** — `r̄` 0.712는 목표 봉우리 0.225에서 한참 위다.
3. **편법 기준선이 내려가는 게 아니라 올라간다** — proposer가 위치로 맞히기 쉬운 쪽으로
   수렴하고 있다는 뜻이다. 학습이 없는 R0에서는 예상 범위지만 R1에서 반드시 뒤집혀야 한다.

오답 태그의 모양이 말해 주는 것도 있다. **정반대로는 절대 틀리지 않는다.** 축을 헷갈리거나
"안 움직인다"고 답한다. 이것은 위치 편법의 혼동 구조와 정확히 같은 모양이다.

## 파일 구성

```
motionworld/
  config.py        config.json에서 읽는 상수
  spec.py          스키마, JSON 왕복, resolve_spec, sample_start_xy
  geometry.py      도형 규약, D4 군, 해석적 래스터라이저
  state.py         state(spec, t) — 유일한 진리원
  textures.py      결정적 절차 배경 5종
  assets.py        레지스트리, split, sha256 manifest
  render.py        프레임, PNG, mp4
  canonicalize.py  spec 수준 D4 증강
  validate.py      유형이 붙은 기각 규칙
  cli.py           render / preview / validate
  eval_stub.py     위치 편법 기준선과 분류기
  qa.py            질문 컴파일러, 5지선다 회전판, 채점
  knobs.py         노브 ↔ spec 변환, 엔트로피, 거리
  prompts.py       proposer/solver 프롬프트와 응답 파서
  buffer.py        (spec_sha, spec, r̄, step) 레코드 저장소
  r0/              R0 standalone self-play 전용 (RL 트레이너는 import하지 않음)
    rewards.py       R0 보상, 손실 가중치
    model_client.py  stub / local(Qwen3-VL) / openai 백엔드
    loop_r0.py       루프 오케스트레이션과 계기판
    cli.py           render / preview / validate
    canonicalize.py  spec 수준 D4 증강
azr/               R1: Video-AZR RL 학습 스택 (verl 기반 GRPO self-play).
                   진입점·런처 체인·import 그래프는 azr/README.md 참조
scripts/           import_assets, trace_licenses, verify_assets,
                   make_probe, build_microworld, bundle_source, slurm_r0
tests/             202개 + azr/tests (루트에서 `pytest` 한 번으로 전체 실행)
doc/               설계 문서 5편 + code_explain/ 31편
```

`geometry.py`, `canonicalize.py`, `config.py`는 문서의 파일 목록에 없다. 도형 수학은 state,
validate, render, canonicalize가 함께 쓰므로 중복시키는 쪽이 진짜 과잉 설계다. `canonicalize`는
이름이 명시된 마일스톤 산출물이고, 문서는 문턱값을 config로 분리하라고 요구한다.

## 현재 상태

- **M1 완료** — 스키마, `state()`, 렌더러, 텍스처, 에셋, 검증기, canonicalize
- **R0 완료** — QA 컴파일러, self-play 배관, 계기판, probe. 8 GPU에서 50스텝 완주 2회
- **테스트 202개 통과**
- **R1 진행 중** — `azr/`의 Video-AZR: verl 기반 GRPO self-play (LoRA, Qwen3-VL
  8B/2B 캠페인). 구조와 실행 경로는 `azr/README.md` 참조
- **다음 (M2)** — `sampler.py`, `generate.py`, 정식 동결 held-out 세트, 테스트 6–10

---

# English

## Environment setup

Reproducibility is a premise of this project. "Same spec → same pixels" only means
something relative to a recorded toolchain, so versions are pinned exactly and echoed
into every generated manifest.

### Verified combination

| Item | Value |
|---|---|
| OS | Linux (kernel 5.15, x86-64) |
| conda | 24.11.3 |
| Python | 3.12.13 |
| numpy / Pillow / imageio | 2.1.3 / 11.0.0 / 2.36.1 |
| (self-play only) torch | 2.5.1+cu121 |
| (self-play only) transformers | 5.12.1 |
| GPU | NVIDIA RTX 3090 24GB × 8 |

### Step 1 — generator only

```bash
git clone https://github.com/swsa1203/self-evolving-project.git && cd self-evolving-project

conda env create -f environment.yml     # creates the env named "videomaze"
conda activate videomaze

pytest tests/ -q                        # 202 tests, ~4 min; renders video
```

That covers rendering, validation, ground truth and a `--model stub` dry run.
**No torch required.**

### Step 2 — running the self-play loop against a real model

```bash
pip install -r requirements-selfplay.txt   # same env, after requirements.txt
```

It is a CUDA 12.1 build, so the `--extra-index-url` is baked into the file. Without
that line pip resolves a different CUDA variant and the pinned version numbers stop
meaning anything.

**Splitting the dependencies across two files is deliberate.** The generator is under
an absolute constraint not to reach past numpy/Pillow/imageio, and `model_client.py`
imports torch **lazily**, inside `LocalHFModel`. A clone that skips this second install
still generates data perfectly well.

Model weights are supplied separately (not in the repo). The one used is
**Qwen3-VL-8B-Instruct**; point at it with `--model-path`:

```bash
python -m motionworld.r0.loop_r0 --model local --model-path /path/to/Qwen3-VL-8B-Instruct ...
```

**Note:** `model_client.DEFAULT_LOCAL_MODEL` is hard-coded to the development machine's
path (`/data/mreraser/models--Qwen--Qwen3-VL-8B-Instruct`). On any other machine you
**must** pass `--model-path`, or the run fails looking for a path that does not exist.

### Step 3 — check

```bash
python scripts/verify_assets.py         # optional: re-check assets/ against sha256

python -m motionworld.r0.cli render   doc/generator/example_spec.json --out out/
python -m motionworld.r0.cli preview  specs/examples/e1_cutout_down.json --out preview.png
python -m motionworld.r0.cli validate specs/examples/e1_translate_right.json

python -m motionworld.eval_stub --n 8000    # position-shortcut control metric
```

Output layout: `out/frames/{clip_id}/f{02,07,...,37}.png` and `out/clips/{clip_id}.mp4`.

### Things to know

- Everything runs **from the repository root**. There is no install step and no
  `pyproject.toml`: `motionworld` is imported from the working directory, so running
  from anywhere else fails with `ModuleNotFoundError: No module named 'motionworld'`.
- **Assets ship with the repository** (`assets/`, ~20MB, plus `manifest.json` and
  `splits.json`), so a fresh clone renders cutout and photographic backgrounds with no
  extra step. `scripts/import_assets.py` **rebuilds** `assets/` from the original
  COCO/Places365 archives and is for maintainers only — it needs those archives on
  local disk and will fail without them. Do not run it to "set up" a clone.
- If you use `conda run -n videomaze ...` instead of activating, note that `conda run`
  swallows `--n` (it collides with its own `--name`); activate the environment, or pass
  the flag as `--n=8000`.

## The one invariant

`state(spec, t)` computes the full world state at any time in closed form, and
**rendering, ground truth, and validation all read from it**. Nothing recovers state by
inspecting rendered frames. This is what keeps ground truth from drifting away from
pixels as the generator evolves, and it is why `render.py` contains no trajectory maths
of its own.

## Schema (spec_version 0.3)

See the JSON block in the Korean section above — it is identical.

Coordinates are **world** coordinates, x right and y down. The viewport is the centre
448×448 window of the 896×896 world, i.e. world `[224, 672]²`.

Three fields were added to the doc's JSON. The schema is additive-only after freeze, so
they had to go in now or never:

| field | why |
|---|---|
| `background.texture_params` | The doc requires texture parameters be recorded in the spec but defines no field. Without it the spec is not self-describing and "same spec → same pixels" would depend on generator internals. |
| `camera.start_center_xy` | The doc's camera has no centre, yet `state()` cannot produce screen coordinates without one. The value exists either way; the only question is whether it is written down. Defaults to the world centre. |
| `meta.canonicalize` as a **list** | The doc's six transforms are 6 of D4's 8 elements and are *not closed under composition* — `flip_h` then `rot90` is a diagonal reflection with no name in that set. A list of applied transforms stays additive-safe and self-documenting. |

### The six live knobs

1. **Direction** — left / right / up / down, via the sign and axis of `velocity_xy`
2. **Speed** — 5.0–9.0 % of viewport width per sample gap *(provisional)*
3. **Object size** — `size_px` 14–28 px *(provisional)*
4. **Start position** — anywhere the whole trajectory clears a 30 px margin
5. **Foreground** — `primitive` (3 shapes × 7 palette colours) or `cutout` (asset)
6. **Background** — `plain` / `texture` (5 kinds) / `real_crop` (asset)

10 % of clips are static (`velocity 0`, `meta.is_static = true`), a tagged exception to
the speed floor. `is_static` is not a loophole: the validator separately requires the
velocity to be exactly zero.

Locked to their PoC values but present in the schema: one object, one segment spanning
the clip, static camera, `angular_velocity = radius_rate = 0`, empty `occluders`, null
`maze`. Unlocking a milestone means relaxing a validator rule — `state()` already
implements the general N-segment case with rotation and growth.

## Timing and sampling convention

Everything numeric keys off this. **40 frames** at 10 fps = 4.0 s; the model sees the
eight frames `[2, 7, 12, 17, 22, 27, 32, 37]`, which are exactly 5 frames = **0.5 s**
apart, bounding **7 gaps**.

Speed is defined as displacement per sample gap as a fraction of viewport width, never
in px/s, because px/s is not what a sparsely-sampling model experiences:

```
v_px_per_s = pct/100 × out_w / 0.5   =   pct × 8.96      (at out_w = 448)
```

So the 5–9 % band is **44.8–80.6 px/s**, and the doc's example `velocity_xy: [58, 0]` is
6.47 %.

**PNG is the primary artifact.** The eight sampled frames are written losslessly and are
what training and evaluation consume; the mp4 exists for inspection and demos.

> **Portability caveat.** Per-gap displacement is *sampler-dependent*: a model that
> samples 16 frames instead of 8 sees half the displacement per gap on the same video.
> The sampler-invariant quantity is total travel over the clip (here 40–72 % of viewport
> width). If this data is ever evaluated under a different sampling budget, re-derive the
> band rather than assuming 5–9 % transfers.

## Determinism

Same spec → byte-identical PNGs, on a pinned toolchain (recorded in `requirements.txt`
and echoed into every manifest). The measures that make this true, each of which replaced
a plausible-looking alternative that would have broken it:

- **Analytic rasterisation** (`geometry.coverage`) instead of `PIL.ImageDraw` — keeps
  Pillow off the pixel path, gives better edges at 14 px, and makes the canonicalize test
  exact rather than tolerance-based.
- **Integer box downsampling** instead of `PIL.Image.resize` — Pillow's kernels have
  changed numerically between releases and accumulate in float.
- **Explicit Fisher–Yates** instead of `rng.permutation` — NumPy guarantees the `PCG64`
  stream and `integers`, not `permutation`'s internal algorithm.
- No `float32`, no `np.mean` on the reduction path, no Python `round()`.

**mp4 byte-identity is not claimed** — it depends on the linked x264 build and container
metadata. The default `lossless_rgb` profile does guarantee that decoded frames equal the
source array bit-for-bit, which is what the tests assert. It also avoids YUV 4:2:0 chroma
subsampling, which would smear saturated object edges and corrupt colour and shape
questions.

## Shapes and `size_px`

`size_px` is the **radius of the equal-area circle**: all shapes cover `π·size_px²` so
their visual salience is comparable. Every shape is anchored at its circumcentre, which
coincides with its centroid — that is what lets the GT test compare a pixel centroid
against `state()` with no per-shape correction.

Boundary checks use `bounding_radius()`, never `size_px`. An equal-area triangle extends
**1.555×** its `size_px`; a check written against `size_px` would let triangles clip the
viewport while passing validation.

## Sampling feasibility

Drawing `start_xy` independently of speed and size — the naive reading of "six knobs,
each uniform" — rejects **over 80 %** of draws, because at the fast/large corner the
usable centre span (`388 − 2·bounding_radius`) barely exceeds the 322.6 px travelled at
9 %. `spec.sample_start_xy()` conditions the along-axis coordinate on the actual
displacement, which drops rejection to **~2 %** while leaving the marginals of direction,
speed and size exactly uniform.

A regression test pins the rejection rate below 5 %, so reverting to unconditional
sampling turns the suite red instead of quietly burning 40× the compute.

## Validation

`validate(spec)` returns a list of typed rejections; empty means pass.

| code | rule | what it catches |
|---|---|---|
| `PARSE_FAIL` | `schema` | schema violations and PoC-lock violations |
| `CONTENT_REJECT` | `bound` | trajectory breaches the 30 px margin at any of 41 frame times |
| `CONTENT_REJECT` | `speed` | any of the 7 gap displacements outside the band |
| `CONTENT_REJECT` | `contrast` | object indistinguishable from its surroundings |
| `CONTENT_REJECT` | `asset` | unknown asset, or an eval asset in a non-held-out spec |
| `CONTENT_REJECT` | `transition_outside_window` | a segment transition outside `[0.7, 3.2]` — seals the head and tail the model never sees against hidden events. Goes live the moment reversal is unlocked |

The contrast rule uses **CIELAB ΔE76** with two thresholds. The mean alone is defeated by
high-variance backgrounds: a black-and-white checkerboard averages to mid-gray, which
reads as far from yellow, while the yellow object is invisible over the white squares. So
a **5th-percentile** per-pixel threshold runs alongside the mean, and the worst of the 8
sampled frames governs. Object colour comes from the spec or the asset manifest, never
from rendered object pixels; only the background layer is sampled, which is legitimate
because a photograph has no closed form.

## The position shortcut — measured

This dataset has a structural leak. With a fixed direction, a long travel distance and a
margin, a rightward mover **has to start on the left**. Geometry forces it.

`eval_stub` measures it. From single-frame position alone (8,000 clips, seed 0):

| command | first frame | **best single frame** | chance |
|---|---|---|---|
| `--n=8000` (4-way, no static) | 70.8 % | **72.9 %** | 25 % |
| `--n=8000 --static-fraction=0.1` (5-way) | 62.7 % | **64.6 %** | 20 % |

The number to subtract is the **best single frame**, not the first: a solver exploiting
the shortcut has no reason to pick anything but the leakiest frame.

**It cannot be removed.** For single-direction clips there are exactly three levers —
go slower, relax the margin, allow reversal — and the first two backfire when measured.
Relaxing the margin drops first-frame leakage from 56 % to 48 % but **raises last-frame
leakage to 63.5 %**: pulling the object off one wall only pins it against the opposite
one. Only reversal actually works, and that is outside the PoC lock.

So R0 does not remove the shortcut; it **neutralises it in the reward**. See below.

## Assets

Built from existing local sources — nothing is downloaded:

| output | source | count |
|---|---|---|
| `assets/fg_cutout/` | `/data/dataset/vlm_direction/coco_cutouts.tar` | 117 across 30 COCO classes |
| `assets/bg_real/` | `/data/dataset/vlm_direction/place365_val.tar` | 730 across 365 scene categories |

Cutouts are capped at **4 per class**; without the cap the set is ~40 % `person` and the
cutout condition collapses to a single semantic class.

Backgrounds are stored as the **verbatim source bytes**. Places365 val images are already
256×256, so the centre crop and resize are no-ops; re-encoding them as lossless PNG would
inflate 11 MB to 73 MB and double-encode for nothing. Each stored file therefore hashes
identically to its source inside the archive.

Backgrounds are scaled to cover the **viewport**, not the whole world canvas, and
edge-extended outward. Only the viewport is visible while the camera is static, and
covering the full 896 world would throw away half the source resolution — a 256 px
Places365 image would reach the screen as a 3.5× upscale instead of 1.75×.
`render._background_ss` raises on a moving camera so this cannot silently become wrong
in M3.

Train/eval is split 70/30 at file-list level, written once to `assets/splits.json`, and
**read from there rather than re-derived** — re-deriving would reshuffle if the asset
count ever changed, quietly leaking held-out assets into training.

### Licensing

Every cutout filename is a COCO annotation id, so provenance is fully recoverable;
`scripts/trace_licenses.py` reports the distribution. Cutouts are filtered to licences
**4, 5, 7, 8** (CC-BY family). NonCommercial is excluded, and NoDerivs (3, 6) is excluded
because cutting an object out and compositing it is unambiguously a derivative work.

**The doc asks for public-domain/CC0 only, and that is not achievable from this source**:
licences 7 and 8 cover **8 cutouts in total**. The CC-BY set covers 2,049 and reaches all
30 classes. Per-asset licence, licence URL and Flickr source URL are recorded in
`assets/manifest.json` to satisfy attribution.

**Places365 backgrounds are licensed for non-commercial research**, which also departs
from the doc's wording. This is recorded per asset rather than glossed over. If the
dataset is ever publicly distributed, backgrounds must be replaced — COCO val2017 is
available locally and is licence-traceable the same way.

## Calibration (pending)

Three constants in `config.json` are **provisional** and are meant to be set by human
inspection, not argued from first principles:

1. **Speed floor** — show 10 clips at the 5 % floor as 8 frames only. If human direction
   accuracy is below 95 %, raise the floor.
2. **Minimum size** — confirm a 14 px cutout is still identifiable as an object.
3. **Contrast thresholds** — ΔE76 25.0 (mean) and 12.0 (p5) are starting values.

Calibration edits `config.json` only; no code change is required.

## R0 — self-play plumbing

**Nothing is trained at this stage.** R0 closes the circuit — propose, validate, render,
solve, score — and reports a dashboard, so the quantities R1 will optimise have been
watched before an optimiser touches them.

```bash
python scripts/make_probe.py --out probe/            # 1,000 spec frozen yardstick

python -m motionworld.r0.loop_r0 --steps 3 --model stub --out runs/dry     # no GPU

python -m motionworld.r0.loop_r0 --steps 50 --model local --probe probe/probe.json \
       --model-path /path/to/Qwen3-VL-8B-Instruct --n-gpus 8 --out runs/r0
```

For SLURM, see [`scripts/slurm_r0.sh`](scripts/slurm_r0.sh); edit the node and GPU count
and `sbatch scripts/slurm_r0.sh`.

Backends are `stub` (canned responses), `local` (Qwen3-VL in-process via transformers)
and `openai` (any OpenAI-compatible endpoint, configured through `MW_API_BASE` /
`MW_API_KEY` / `MW_TEXT_MODEL` / `MW_VIDEO_MODEL`). Only `local` imports torch, and only
lazily: `spec -> pixels` stays closed-form and GPU-free.

### What one step does

1. **propose** — draw **6 reference specs uniformly at random** from the buffer, show them
   to the proposer, take back a new knob bundle as JSON. Uniform rather than recent
   because AZR observed collapse under a recency bias. The empty buffer at step 1 starts
   from a **zero-spec** (a hand-written minimal example), and a separate seeding stage
   fills `batch_size × 4` records first.
2. **validate** — reject per the rule table above. If survivors fall short of
   `batch_size`, **top up** at random from the buffer: better than a short batch.
3. **render** — 8 sampled frames. No video is written.
4. **solve** — two questions per clip. The five-way MCQ is rolled `n_rollouts` times,
   distributed evenly across **5 option rotations**; the open-ended twin once.
5. **score** — grade, compute rewards, write the record to the buffer with its `r̄`.

### Questions and rewards

Two questions are compiled per clip, both answered from `net_displacement_sampled` — the
window the model actually sees, `[0.2s, 3.7s]`, never the whole clip. A five-way MCQ (four
directions plus "it does not move") is the reward target; an open-ended twin measures how
much of the score depends on being handed the options.

MCQ grading is **strict**: all five option rotations must be right. `parse_fail` stays
distinct from `wrong` throughout (−0.5 vs 0.0) — an unreadable answer and a wrong answer
are different diseases.

The shortcut correction multiplies the **loss contribution**, not the raw reward:

```
loss_weight = w_qtype × (1 − shortcut_confidence)
```

GRPO's group normalisation cancels reward scale, so multiplying the reward would do
nothing at all.

The proposer reward is `1 − r̄`, zeroed at both ends (everyone right, or nobody right).
**Note that `1 − r̄` is monotonically decreasing, not a function targeting 0.5.** Its
effective peak comes from the cliff at `r̄ = 0` plus binomial noise, and sits at p ≈ 0.225
for `n_rollouts = 10`. That means **`n_rollouts` moves the target difficulty itself, not
just the noise.**

### Reading the dashboard (`runs/{id}/metrics.csv`)

| Column | What it says |
|---|---|
| `valid_rate`, `reject_*` | How much of the proposal batch survived, and why the rest did not |
| `knob_entropy_*` | Variety of the accepted batch; falling to 0 means the proposer collapsed |
| `nearest_dist_mean/p10` | Distance to the nearest earlier proposal; shrinking means duplicates |
| `r_bar_mean`, `r_bar_in_band` | Solver success rate, and the share landing in 0.1–0.7 — placed under the proposer reward's effective peak (~0.22), not centred on 0.5 |
| `proposer_reward_mean` | Learnability: `1 − r̄`, zero for clips everyone or nobody gets |
| **`shortcut_baseline_recent`** | **What position alone scores over the last `--shortcut-window` proposals. The graph to watch — it should fall.** Measured over a window, not one batch: a histogram over `batch_size` clips says nothing. |
| `batch_shortcut_conf_mean` | Per-clip shortcut confidence; feeds the loss weight |
| `solver_reward_mean`, `loss_weight_mean` | Computed and logged, not yet optimised |
| `probe_mcq_acc` | Strict circular scoring: all five option rotations must be right |
| `probe_open_acc`, `probe_gap` | Open-ended accuracy and `MCQ − open` |
| `probe_parse_fail` | Unreadable answers. Gates `open_blend`; must fall under 5 % |
| `probe_lift` | `accuracy − shortcut baseline` — the part that required reading motion |
| `probe_tag_*` | Which distractor wrong answers fall for: opposite, perpendicular, not-moving |

A baseline is withheld rather than printed when the sample is smaller than
`LoopRunner.MIN_BASELINE_N`; a histogram over fewer points than cells reads 1.0 for
arithmetic reasons and would make lift look catastrophic. **A blank cell means "not
measured", not "zero".**

The probe set is **interim** — it draws from the train split so R0 has a stable yardstick.
The real frozen held-out set arrives with M2.

### What one run leaves behind (`runs/{id}/`)

| file | contents |
|---|---|
| `metrics.csv` | the dashboard: one row per step, 44 columns |
| `buffer.json` | every accepted clip's spec, knobs, `r̄` and step |
| `rejected.jsonl` | the full knobs of every rejected proposal, with the reason |
| `records.jsonl` | one line per training clip — per-rollout grades and raw replies |
| `probe_records.jsonl` | one line per probe clip — per-rotation grades and raw replies |

**Rendered frames are deleted once scored** (`--keep-frames` retains them). A spec
reproduces byte-identical PNGs, so the run stores the recipe rather than the pixels.

**The two jsonl files preserve what the dashboard summarised away.** An `r̄` of 0.5
may be five clean wins or ten coin flips, and the mean cannot tell you which; a probe
`wrong` does not say whether four rotations out of five were right. Raw replies are
truncated at 300 characters. Each file stays under 1 MB per run.

### Run results (50 steps, 8× RTX 3090)

| | |
|---|---|
| Batch filled | 16/16 on all 50 steps (8.6 freshly accepted + 7.4 topped up) |
| `r_bar_mean` | 0.712 |
| `r_bar_in_band` | 0.149 |
| `shortcut_baseline_recent` | 0.901 → 0.938 |
| `loss_weight_mean` | 0.154 |
| Buffer | 496 records |
| probe MCQ / open | 0.565–0.685 / 0.675–0.780 |
| `probe_lift` | +0.035 – +0.190 |
| `probe_parse_fail` | 0.0 |
| Wrong-answer tags | opposite 0 %, perpendicular ≈50 %, not-moving ≈50 % |

**The circuit closes**: parse failures are zero, lift is positive, the batch fills every
step.

**Three open problems:**

1. **`up` almost never gets proposed** — 1 in 200 (0.5 %). The model reads "up" as "start
   at the top" and keeps hitting the margin rule. A natural-language start-zone hint in
   `target_instruction` is the candidate fix, not yet verified.
2. **The problems are too easy** — `r̄` 0.712 sits far above the 0.225 target peak.
3. **The shortcut baseline rises instead of falling** — the proposer is converging on
   clips that position alone solves. Expected in an R0 with no training, but R1 must
   invert it.

The shape of the wrong-answer tags says something too: the model **never** picks the exact
opposite direction. It confuses the axis, or says "it does not move" — the same confusion
structure the position shortcut has.

## Layout

```
motionworld/
  config.py        constants loaded from config.json
  spec.py          schema, JSON round-trip, resolve_spec, sample_start_xy
  geometry.py      shape conventions, D4 group, analytic rasteriser
  state.py         state(spec, t) — the single source of truth
  textures.py      5 deterministic procedural backgrounds
  assets.py        registry, splits, sha256 manifest
  render.py        frames, PNG, mp4
  canonicalize.py  spec-level D4 augmentation
  validate.py      typed rejection rules
  cli.py           render / preview / validate
  eval_stub.py     position-shortcut baseline and classifier
  qa.py            question compiler, 5-way rotations, grading
  knobs.py         knobs <-> spec, entropy, distance
  prompts.py       proposer/solver prompts and response parsers
  buffer.py        (spec_sha, spec, r-bar, step) record store
  r0/              the R0 standalone self-play loop (never imported by the RL trainer)
    rewards.py       R0 rewards, loss weight
    model_client.py  stub / local (Qwen3-VL) / openai backends
    loop_r0.py       loop orchestration and dashboard
    cli.py           render / preview / validate
    canonicalize.py  spec-level D4 augmentation
azr/               R1: the Video-AZR RL training stack (verl-based GRPO self-play).
                   Entrypoint, launcher chain and import graph: azr/README.md
scripts/           import_assets, trace_licenses, verify_assets,
                   make_probe, build_microworld, bundle_source, slurm_r0
tests/             202 tests + azr/tests (one `pytest` from the root runs both)
doc/               5 design docs + code_explain/ (31 documents)
```

`geometry.py`, `canonicalize.py` and `config.py` are not in the doc's file list. Shape
maths is shared by state, validate, render and canonicalize — duplicating it would be the
real over-engineering; `canonicalize` is a named milestone deliverable; and the doc
requires thresholds be split into a config.

## Status

- **M1 complete** — schema, `state()`, renderer, textures, assets, validator, canonicalize
- **R0 complete** — QA compiler, self-play plumbing, dashboard, probe. Two 50-step runs
  finished on 8 GPUs
- **202 tests passing**
- **R1 in progress** — Video-AZR under `azr/`: verl-based GRPO self-play (LoRA,
  Qwen3-VL 8B/2B campaigns). Structure and execution path: `azr/README.md`
- **Next (M2)** — `sampler.py`, `generate.py`, the real frozen held-out set, tests 6–10
