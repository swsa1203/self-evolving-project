# 임무: Motion World Generator v0.2 — (E,L) 격자 지원 합성 비디오 생성기

## 배경
VideoLLM의 모션 이해 진단·훈련용 생성기. 환경 축 E1(Open Field)/E2(탑다운 미로)/E3(1인칭 미로)와
질문 레벨 축 L0(판독)/L1(집계)/L2(교차결합)/L3(잠재추론)의 격자에서 비디오+정답+질문묶음을 만든다.
일회용 스크립트가 아니라 이후 self-play 훈련 루프의 환경이 되므로 구조 요구사항을 엄수하라.

## 절대 제약
- 의존성: numpy, Pillow, imageio(+imageio-ffmpeg)만. 게임엔진/torch 금지.
- 완전 결정론: 모든 랜덤은 spec 안의 seed에서만. 같은 spec → 픽셀 동일 영상.
- spec 주도: 모든 영상은 JSON 직렬화 가능한 spec에서 생성. 하드코딩 클립 금지.
- 해석적 GT: 임의 시각 t의 전체 상태(물체 위치·각도·크기, 카메라 중심, 가림 여부)를
  spec에서 닫힌 형태로 계산하는 `state(spec, t)` 하나가 렌더·GT·검증을 전부 담당한다.
  프레임을 렌더해서 GT를 역산하는 코드는 금지.

## 렌더 공통 규약
- 월드 캔버스 896×896, 출력 viewport 448×448, 10fps. E1은 4.0초 고정, E2/E3는 경로 길이 따라 4~10초.
- 배경 회색(120,120,120), 물체1 노랑(255,220,0), 물체2 파랑(60,110,255), 벽/가림막 진회색(70,70,70).
- 카메라 = viewport 중심의 이동(pan)으로 구현.
- 속도 규약: "모델이 샘플할 프레임"(E1=균등 8장, E2/E3=균등 16장) 기준,
  인접 샘플 간 변위가 화면 폭의 5~9%가 기본 속도 범위. px/s로 직접 정하지 말 것.
- 회전 규약: 샘플 인접 프레임 간 회전각 < 90° (aliasing 방지). 회전체는 스포크(바큇살) 4개를 그려 회전이 보이게.

## Spec 스키마 (dataclass + JSON, spec_version "0.2")
필수 필드: seed, env_tag(E1|E2|E3), level_tag(L0|L1|L2|L3), primitive_tag(translation|speed|rotation|approach|null),
render{...}, objects[], camera{...}, occluders[], maze(E2/E3만: {grid_n, maze_seed, path, cell_px}), meta{...}
- objects[i].segments: 구간별 등속 {t0,t1,velocity_xy} 외에 다음 지원:
  - angular_velocity (deg/s, 회전 primitive용)
  - radius_rate (px/s, 접근/후퇴 primitive용 — 반지름 증감으로 구현)
- occluders: 정적 사각형 {x,y,w,h}. 물체별 가림 구간 [t_in, t_out]은 state()에서 해석적으로 계산.
- E2/E3: maze는 DFS로 생성(maze_seed 결정론), path는 셀 인덱스 열, 에이전트는 셀당 0.4초 등속 이동.

## 정준화 증강 (canonicalization)
`canonicalize(spec, transform)` 함수: transform ∈ {identity, flip_h, flip_v, rot90, rot180, rot270}을
spec 수준에서 적용(좌표·속도·카메라·미로 전부 변환)해 새 spec을 반환. 픽셀 변환 금지 — spec을 변환해야
GT가 자동으로 따라온다. 생성 CLI에 --canonicalize random 옵션.

## Validator (순수 규칙 코드, 실패 유형 코드 반환)
- PARSE_FAIL: JSON 스키마 위반
- CONTENT_REJECT 사유: (a) 경계 침범(여백 30px, 의도된 occlusion 제외), 구간 시간 겹침
  (b) 속도·회전 규약 위반 (c) level_tag 요구 요소 부재(예: L1 누적인데 구간 1개, L2 카메라분리인데 카메라 정지)
  (d) E2/E3 경로 무효(벽 통과, 미연결)
- 배치 제약 헬퍼 `enforce_antishortcut(specs)`: L1 누적 spec 묶음에서
  net 방향 ≠ 마지막 구간 방향 비율을 계산하고, 50% 미만이면 위반 유형("net==last") spec을
  거절 목록으로 반환해 재샘플을 유도. 판정은 state()의 산술로만 수행.

## QA Compiler — 클립당 다중 레벨 질문 묶음 (순수 템플릿 코드)
spec을 받아 성립 가능한 모든 레벨의 질문을 생성한다 (spec의 level_tag는 "target" 표시일 뿐, 질문은 전 레벨).
질문 카탈로그 (해당 요소가 spec에 있을 때만 생성):
- L0: 구간 방향("t초 부근에 어느 쪽?"), 속력 3단(정지/느림/빠름), 회전 방향(CW/CCW), 접근/후퇴
- L1: net 방향(4/8방위+각도), 방향 전환 횟수(정수), 전/후반 속력 비교(2지선다)
- L2: 세계 기준 방향 vs 화면 기준 방향(별도 2문항), 카메라 이동 방향, 두 물체 속력 비교, 추월 여부
- L3: 가림 중 시점의 위치(좌표, 허용반경 24px), 재등장 동일성(가능/불가 타이밍),
  E2/E3: 좌/우회전 횟수, 출발점 기준 현재 heading(8방위), 출발점 기준 출구 방위(8방위)
각 질문 객체: {level, qid, mcq{질문, 선택지4, 정답, 4회전 배열}, open{질문, 정답 키워드}, continuous{정답 수치, 허용오차}}
- MCQ distractor 규칙(무작위 금지): 방향류 문항의 오답 3개는 [정반대 방향, 마지막 구간 방향,
  화면(apparent) 기준 방향]에서 우선 선출하고, 중복·정답과 일치 시 인접 방위로 대체.
  각 오답에 distractor_type 태그를 기록해 오답 선택 분석이 가능하게 한다.
- 문구 패러프레이즈 뱅크: 질문 유형마다 동일 의미의 문구 템플릿 3종 이상을 두고 seed로 선택
  (표현 과적합 방지; 뱅크는 고정 목록 — 생성 모델 사용 금지).
- 정답은 전부 state()에서 계산. "화면 기준(as seen on screen)"과 "세계 기준(in the world)" 문구를 명시 구분.

## 생성 CLI
- `python -m motionworld.generate --grid E1:L0,L1 --per-cell 50 --out data/calib/` : 격자 셀별 균등 생성
- `python -m motionworld.generate --heldout --freeze` : held-out 세트 생성 후 manifest에 sha256 해시 기록(동결 증빙)
- `python -m motionworld.generate --preview {spec.json}` : 3×3 프레임 몽타주 PNG (육안 검수)
- 출력 구조: clips/{id}.mp4, specs/{id}.json, qa/{id}.json, manifest.csv(격자 좌표·조건 컬럼 포함)

## 평가 하네스 스텁 (eval_stub.py)
manifest 순회, 추상 함수 ask(video_path, question)->str 하나로 모델 호출 분리
(OpenAI 호환 endpoint / 로컬 HF 자리만; 키·모델명은 환경변수). MCQ는 4회전 전부 질의.
결과 CSV에 격자 좌표(env, level, 질문 level)와 선택된 distractor_type 포함 —
"같은 클립에서 L0 정답 ∧ L1 오답" 집계 및 오답 유형 분포 스크립트 포함.

## 마일스톤 (순서 엄수, 각 단계 테스트 통과 후 다음으로)
- M1: spec 스키마 + state() + E1 렌더(병진·속력·다구간·카메라·가림·회전·접근) + validator + canonicalize + 테스트
- M2: QA Compiler(다중 레벨 묶음) + 생성 CLI + E1 calibration 세트(격자 셀당 50개) + preview
- M3: E2 탑다운 미로(DFS 생성, 추적 viewport, 미로용 L1/L3 질문)
- M4: E3 raycasting 1인칭(벽 기둥을 거리 기반 높이로 그리는 고전 방식; 텍스처 불필요, 벽면 방위별 명도 차이만) + eval_stub + held-out freeze
- E3가 막히면 M4는 스텁 상태로 두고 보고할 것. M1~M3가 우선.

## 테스트 (tests/, 반드시 통과)
1. 결정론: 같은 spec 2회 렌더 → 전 프레임 픽셀 동일
2. GT 일치: 렌더 프레임에서 색 기반 물체 중심 검출 vs state() 예측 오차 ≤ 2px (E1)
3. 경계·속도·회전 규약: 생성 spec 전수에서 validator 통과 항목 실검증
4. 가림 구간: state()가 계산한 [t_in,t_out]과 렌더상 실제 소실 프레임 일치
5. canonicalize: 변환 spec의 렌더가 원본 렌더의 픽셀 변환과 일치 (flip_h 1케이스)
6. E2 경로: path가 벽을 통과하지 않고 입구→출구 연결
7. QA 정합: 무작위 spec 20개에서 continuous 정답을 state()로 재계산해 일치
8. distractor 규칙: 방향류 MCQ 전수에서 오답에 정답이 섞이지 않고 distractor_type 태그가 유효

## 완료 기준
- README: 스키마 설명, (E,L) 격자 개념 2문단, 셀 확장 방법
- 패키지 구조 motionworld/ (spec.py, state.py, render_e1.py, render_maze.py, render_ego.py, validate.py, qa.py, generate.py) + eval_stub.py + tests/
- 과도한 추상화 금지. 클래스 계층 대신 함수 + dataclass 우선.