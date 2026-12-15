# 임무: Motion World Generator — Direction PoC 전용 최종판 (E1, L0-translation)

## 목적
VideoLLM의 이동 방향(direction) 이해에 대한 self-play 실험 환경.
world spec(JSON) → 비디오 + 정답 + 질문묶음을 결정론적으로 생성한다.
이 코드는 (1) self-play 훈련 루프의 환경, (2) 균등 샘플링 통제 조건의 데이터 소스,
(3) 동결 평가 세트의 생성기를 겸한다. PoC 범위는 E1(Open Field) × L0(방향 판독)뿐이다.
미로·카메라·다물체·가림은 스키마에 잠금 필드로만 존재한다.

## 절대 제약
- 의존성: numpy, Pillow, imageio(+imageio-ffmpeg)만. torch/게임엔진 금지.
- 완전 결정론: 모든 무작위성은 spec.seed에서만. 같은 spec → 픽셀 단위 동일 출력.
- spec 주도: 모든 산출물은 JSON spec에서 생성. 하드코딩 클립 금지.
- 해석적 GT: 임의 시각 t의 상태(물체 위치·크기, 카메라 중심)를 spec에서 닫힌 형태로
  계산하는 `state(spec, t)` 하나가 렌더·정답·검증을 전부 담당.
  렌더된 프레임에서 GT를 역산하는 코드 금지.

## 시간·샘플링 규약 (모든 수치 정의의 기준)
- 40프레임(10fps, 4.0초). 모델 입력은 균등 8샘플: 인덱스 [2, 7, 12, 17, 22, 27, 32, 37].
- "속력"은 px/s가 아니라 **인접 샘플 간(0.5초) 변위가 출력 화면 폭(448px)의 몇 %인가**로 정의.
- 렌더러는 mp4와 함께 위 8개 인덱스 프레임을 무손실 PNG로 저장한다.
  훈련·평가 입력은 PNG 8장이 기본이고 mp4는 검수·시연용이다.

## Spec 스키마 (spec_version "0.3", dataclass + JSON)
```json
{"spec_version":"0.3","seed":8841,
 "env_tag":"E1","level_tag":"L0","primitive_tag":"translation",
 "render":{"out_w":448,"out_h":448,"world_w":896,"world_h":896,
           "fps":10,"duration_s":4.0,"frames_sampled":8},
 "background":{"type":"plain|texture|real_crop","asset_id":null,"gray":120,"texture_kind":null},
 "objects":[{"id":"obj1",
   "appearance":{"type":"primitive|cutout","shape":"circle|square|triangle",
                 "color":[255,220,0],"asset_id":null,"size_px":22},
   "start_xy":[280,470],
   "segments":[{"t0":0.0,"t1":4.0,"velocity_xy":[58,0]}],
   "angular_velocity":0,"radius_rate":0}],
 "camera":{"segments":[{"t0":0.0,"t1":4.0,"velocity_xy":[0,0]}]},
 "occluders":[],"maze":null,
 "meta":{"condition":"selfplay|uniform|heldout","canonicalize":"identity","is_static":false}}
```
- PoC 잠금: segments는 1구간만 허용, camera 속도 (0,0) 고정, angular_velocity/radius_rate 0,
  occluders 빈 배열, maze null. 필드 삭제 금지(추후 해금용).
- 스키마 확정 후에는 additive-only(필드 추가만 허용, 기존 필드 의미 변경 금지).

## 살아 있는 노브 (proposer/샘플러가 조작하는 전부)
1. 방향: 좌/우/상/하 4방향 (velocity_xy의 부호·축으로 표현)
2. 속력: 인접 샘플 간 변위 5.0~9.0% (화면 폭 기준) — 초기값, 사람 눈 검증으로 확정
3. 물체 크기: 반지름 14~28px — 초기값, 검증으로 확정
4. 시작 위치: 궤적 전체가 여백 30px을 침범하지 않는 범위에서 자유
5. 전경: primitive(shape 3종 × 색 팔레트 8색) 또는 cutout(에셋 번호)
6. 배경: plain(회색) / texture(합성 무늬) / real_crop(실사 조각)
- 정지 클립: 전체의 10%는 velocity (0,0) + meta.is_static=true (속력 하한 규약의 태그된 예외)

## 렌더러 (render.py + textures.py)
- 프레임 파이프라인: state()로 좌표 계산 → 배경 → 물체 → viewport crop.
- **2배 슈퍼샘플링**: 월드 캔버스를 2배(1792²)로 그린 뒤 절반 축소(가장자리 품질).
- texture 배경: numpy로 seed 결정론 생성 — checkerboard, stripes, dot-grid, gradient,
  perlin-noise 5종. texture_kind와 파라미터는 spec에 기록.
- cutout 전경: 투명 PNG 스티커를 size_px에 맞게 리사이즈 후 합성.
- real_crop 배경: 에셋 사진 조각을 월드 캔버스 크기로 리사이즈.

## 에셋 레지스트리 (assets.py)
- 버전 고정 폴더: assets/fg_cutout/ (투명 PNG 수십 장), assets/bg_real/ (사진 조각 수십 장).
  라이선스 문제없는 출처만(퍼블릭 도메인/CC0 이미지, 공개 세그멘테이션 데이터의 객체 크롭 등).
  다운로드·전처리 스크립트를 포함하되 결과 폴더의 sha256 해시를 manifest에 기록.
- **훈련/평가 분리**: 에셋을 train(70%)/eval(30%)로 파일 목록 수준에서 분할 고정.
  eval 에셋은 meta.condition이 "heldout"이 아닌 spec에 등장하면 validator가 기각.

## 정준화 증강 (canonicalize)
`canonicalize(spec, transform)`: {identity, flip_h, flip_v, rot90, rot180, rot270}을
spec 수준에서 적용(좌표·속도 변환, 에셋은 렌더 시 동일 변환 적용) 후 새 spec 반환.
픽셀 변환 금지 — spec을 변환해야 GT가 자동으로 따라온다.

## Validator (validate.py — 순수 규칙 코드, 실패 유형 반환)
- PARSE_FAIL: JSON 스키마 위반.
- CONTENT_REJECT 사유:
  (a) 경계: 궤적이 여백 30px 침범 / 구간 시간 오류
  (b) 속력: 5~9% 범위 밖 (is_static 태그 예외)
  (c) 대비: 물체 영역 vs 주변 배경 패치의 평균 색 차이가 임계 미만
      (임계 상수는 config로 분리 — 사람 눈 검수로 캘리브레이션 예정)
  (d) 에셋 규정: eval 에셋의 훈련 사용
- 균등 샘플러 `sample_uniform_spec(rng)` (sampler.py): 노브 6개를 각 범위에서 독립 균등 샘플,
  validator 기각 시 재샘플(rejection sampling). 기각률을 사유별로 로깅·리포트.

## QA Compiler (qa.py)
내부 표현 요구사항: 질문을 "원자 연산 트리"(구간선택→방향읽기 등)로 표현하고
현재 카탈로그는 고정 트리로 인스턴스화한다 (추후 L1+ 확장 시 리팩토링 방지 목적).

질문 4종 (해당 조건에서만 생성):
1. **방향 MCQ** (이동 클립): 4지선다, 선택지 순서 seed 셔플 + 4회전판 전부 저장.
   오답 태그: opposite(정반대) / perpendicular(수직 2개) — 축-부호 분해 분석용.
2. **방향 서술형** (이동 클립): 동의어 정규화 사전(right/rightward/to the right/… → right)으로 채점.
   사전 미매칭 응답은 오답이 아니라 **parse_fail로 별도 집계**.
3. **외형 질문** (primitive 전경만): 색/모양. 정답은 appearance에서.
4. **모션 존재 질문**: 모든 정지 클립(정답 "no") + 동수의 무작위 이동 클립(정답 "yes")에 부여
   — yes/no 균형 유지 (존재 질문의 답 분포가 한쪽으로 쏠리면 안 됨).
- 문구 은행: 유형당 10~20개 패러프레이즈를 phrase_bank.json 고정 파일로 포함
  (오프라인 1회 생성·검수 완료본; 런타임 생성 금지). 문구 선택은 spec.seed로 결정론.
- 연속값(각도) 형식은 이번 PoC 제외.
- 각 질문 객체: {qid, qtype, question_text, mcq{options, answer, rotations}, open{answer_key},
  distractor_tags, phrase_id}

## 동결 held-out 세트
`python -m motionworld.generate --heldout --freeze`:
- 구성: 전경 2종 × 배경 3종 = 6칸 × 150클립 = 900 + 정지 100 = 총 1,000.
- eval 에셋만 사용, 시작-끝 궤적은 훈련 샘플러 범위에서 제외 목록으로 관리
  (전작의 held-out trajectory 방식), 칸 내 노브 균등.
- manifest에 전체 sha256 기록(동결 증빙).

## 생성 CLI (generate.py)
- `--uniform N --out data/train/` : 균등 샘플 N개 (warm-up·균등 통제 조건용)
- `--heldout --freeze` : 위 동결 세트
- `--from-specs dir/` : 외부 spec 디렉토리(→ self-play proposer 출력) 일괄 렌더
- `--preview {spec.json}` : 8샘플 프레임의 2×4 몽타주 PNG (육안 검수용)
- 출력: clips/{id}.mp4, frames/{id}/f{idx}.png ×8, specs/{id}.json, qa/{id}.json, manifest.csv

## 평가 스텁 (eval_stub.py)
- manifest 순회, `ask(frame_paths: list[str], question: str) -> str` 추상 함수 하나로 모델 분리
  (OpenAI 호환 endpoint / 로컬 HF 자리 표시, 키·모델명은 환경변수). 입력은 PNG 8장.
- MCQ는 4회전 전부 질의(circular). 결과 CSV: 칸 좌표(전경/배경), qtype, 회전별 답,
  distractor_tag, parse_fail 여부.
- 집계 스크립트: 칸별 정확도, circular 일치율, 축-부호 분해(축 정답률 vs 부호 정답률),
  parse_fail 비율.

## 마일스톤 (순서 엄수)
- M1: spec.py + state.py + render.py/textures.py + validate.py + canonicalize + 테스트 1~5
- M2: assets.py + qa.py + sampler.py + generate.py + held-out freeze + eval_stub.py + 테스트 6~10
(미로/1인칭/카메라/가림 구현은 이번 범위 아님 — 스키마 잠금 필드로만 존재)

## 테스트 (tests/, 전부 통과 필수)
1. 결정론: 같은 spec 2회 렌더 → mp4 프레임과 PNG 전부 픽셀 동일
2. GT 일치: 렌더 프레임에서 색/템플릿 매칭으로 물체 중심 검출 vs state() 오차 ≤ 2px
3. 경계·속력 규약: 균등 샘플 500개 전수에서 validator 통과 항목 실검증
4. 샘플 인덱스: 저장된 PNG가 정확히 [2,7,12,17,22,27,32,37]번 프레임과 일치
5. canonicalize: flip_h spec의 렌더 = 원본 렌더의 좌우반전 (픽셀 비교, 1케이스)
6. QA 정합: 무작위 spec 30개에서 MCQ 정답을 state()로 재계산해 일치, 오답에 정답 미포함
7. 존재 질문 균형: 생성 배치에서 yes/no 비율이 45~55% 내
8. 에셋 분리: eval 에셋이 train condition spec에서 기각되는지
9. 대비 검사: 저대비 합성 케이스가 기각되는지 (인위적 동색 케이스 1개)
10. parse_fail 경로: 사전 미매칭 응답이 오답이 아닌 parse_fail로 집계되는지

## 완료 기준
- `--uniform 200` 실행 후 `--preview`로 각 (전경×배경) 칸 몽타주 1장씩 총 6장 출력.
- **사람 눈 검증 절차 README에 명시**: (1) 속력 하한 5% 클립 10개를 8프레임만 보고
  사람이 방향 판정 → 정답률 95% 미만이면 하한 상향, (2) 반지름 14px cutout의 형체 식별
  가능 여부 확인, (3) 대비 임계 캘리브레이션. 세 항목의 확정값을 config에 반영하는
  절차까지가 M2 완료 조건.
- README: 스키마 설명, 노브 6개와 잠금 필드, 시간·샘플링 규약, 에셋 준비 방법 각 1~2문단.
- 구조: motionworld/(spec.py, state.py, render.py, textures.py, assets.py, validate.py,
  qa.py, sampler.py, generate.py) + eval_stub.py + tests/. 과도한 추상화 금지,
  함수 + dataclass 우선.