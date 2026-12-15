# 임무: R0 패키지 — Self-Play 무학습 배관 테스트 (motionworld 확장)

## 목적
기존 motionworld(M1 완료: spec/state/render/validate/canonicalize/assets/eval_stub) 위에
self-play 루프의 배관을 완성하고, **gradient 없이** 루프를 돌려 계기판 수치를 뽑는다.
학습(RL)은 다음 패키지(R1/R2). 이번 산출물: 코드 수정 4건 + qa.py + prompts.py +
buffer.py + loop_r0.py + probe 세트 + 테스트.

## 전제 (재유도 금지)
CODE_MAP.md의 확정 규약 전부 유지. 특히: state()가 유일한 진리원, 픽셀에서 GT 역산 금지,
샘플 인덱스 [2,7,12,17,22,27,32,37], 결정론(모든 난수는 spec.seed 파생 스트림).

## Part A — 선행 코드 수정 4건 (다른 작업 전에 완료·테스트)

A1. **정답 기준 창 통일.** 정답 계산의 기준을 [0, 4.0s]가 아니라 모델이 보는 샘플 창
    [t=0.2s, t=3.7s]로 통일한다. `state.py`에 `net_displacement_sampled(spec, object_id)`
    (첫 샘플 vs 끝 샘플의 변위) 추가, qa는 이것만 사용. 기존 `net_displacement`는 유지하되
    docstring에 "qa 정답용 아님" 명시.
A2. **방향 라벨 함수 승격+안전화.** `eval_stub.direction_label`을 qa.py로 옮기며 5-class로:
    `direction_label_5(dx, dy, static_threshold)` → right/left/up/down/**does_not_move**.
    is_static spec은 무조건 does_not_move. 움직이는 spec에서 |dx|≈|dy| (비율 0.83~1.2)인
    대각선은 ValueError (현행 노브에선 발생 불가 — 발생하면 상류 버그이므로 요란하게 실패).
A3. **편법 분류기의 샘플 단위 API.** `eval_stub`에
    `classify_position_shortcut(specs, train_specs=None) -> (labels, confidences)` 추가 —
    spec별 위치 기반 예측 라벨과 신뢰도(해당 히스토그램 셀의 최빈 클래스 비율).
    5-class 지원: 정지 클립은 위치로 판정 불가 → 신뢰도 0.2(균등). 기존 배치 API 유지.
A4. **채점 창 밖 사건 봉인 (tail sealing).** `validate.py`에 규칙 추가:
    모든 물체·카메라의 **구간 경계(t0/t1 중 클립의 시작 0.0과 끝 4.0이 아닌 모든 전환
    시점)는 채점 창 안, 즉 [첫 샘플 0.2s + 0.5s, 끝 샘플 3.7s − 0.5s] = [0.7s, 3.2s]
    범위에만 허용**한다. 위반 시 CONTENT_REJECT(사유 "transition_outside_window").
    목적: 모델이 못 보는 앞뒤 꼬리(0~0.2s, 3.7~4.0s)와 그 인접 구간에 사건을 숨겨
    정답과 무관한 교란을 주입하는 경로를 스키마 수준에서 봉인. 현행 단방향(구간 1개)
    spec은 전환이 없으므로 이 규칙에 걸리지 않는다 — 왕복 해금 시 자동 작동.

## Part B — qa.py (QA Compiler)

내부 표현: 문항을 원자 연산 체인으로 기술
(예: window(first,last) → displacement(obj1) → to_label_5). PoC는 고정 체인 2개.

**문항 1: 방향 MCQ (5지선다) — reward_target**
- 선택지 5개: 4방향 + "it does not move". 정답은 direction_label_5(net_displacement_sampled).
- 오답 태그: correct / opposite / perpendicular(×2) / not_moving. (정지 클립이 정답이면
  4방향 전부가 오답이고 태그는 방위명.)
- 선택지 순서: seed 셔플 + **5회전판 전부 저장** (circular 평가용).
- 문구: phrase_bank.json의 "direction_mcq" 16개 중 seed 선택.

**문항 2: 방향 서술형**
- 같은 정답, 선택지 없음. phrase_bank "direction_open" 16개.

**phrase_bank.json**: 유형당 16개 영어 패러프레이즈, 이 지령 수행 중 1회 생성하여 파일로
포함(런타임 생성 금지). 생성 후 각 문구가 (a) 방향을 유도하지 않고 (b) 5지선다와 서술형
각각에 자연스러운지 자체 검수 주석을 남길 것.

**grade(question, raw_response) -> "correct" | "wrong" | "parse_fail"** (공개 API, 훈련·평가 공용)
- MCQ: 응답에서 선택지 문자(A–E) 또는 선택지 문구 탐색. 둘 다 없으면 parse_fail.
  서로 다른 선택지가 복수 매칭되면 parse_fail.
- 서술형: 동의어 정규화 사전(synonyms.json — 엄격 모드: right/rightward/to the right/
  moves right/leftward/... 축 방향 표준 표현 + does not move/stationary/no movement/still).
  사전 미매칭 = parse_fail (오답 아님). 사전 파일에 "갱신은 런 사이에만" 주석 명시.

## Part C — prompts.py + buffer.py

- `solve_prompt(question)` : 역할 태그 + 형식 지시("답은 한 줄, 선택지 문자 또는 방향 단어").
- `propose_prompt(refs, mode)` : generate 모드(참조 K=4 spec 요약 + 각 r̄ + "성공률 0.3~0.7
  예상 spec을 JSON으로, 자유 노브: direction/speed_pct/size_px/start_xy/foreground/background/
  is_static") / mutation 모드("참조 중 1개에서 최대 2개 필드 수정").
- buffer.py: (spec_sha, spec, r̄, step) JSON 저장·로드, K개 무작위 참조 추출,
  최근접 노브 거리(정규화 L2) 계산 함수.

## Part D — loop_r0.py (무학습 루프 러너)

스텝 구조 (B=16, 총 50스텝 기본, 전부 CLI 인자화):
1. propose: 모델 호출(추상 `ask_text`) B회 (generate:mutation = 1:1) → JSON 파싱
2. validate: PARSE_FAIL / CONTENT_REJECT / 통과 집계 (사유별 — A4의
   transition_outside_window 포함)
3. render: 통과 spec → PNG 8장 (기존 render_clip 재사용, 병렬)
4. solve: reward_target(MCQ)은 n=12 rollout, 서술형은 1 rollout — 추상 `ask_video(frames, prompt)`
5. 채점·기록: r̄(MCQ), grade 결과, 편법 신뢰도(A3), 버퍼 갱신
- 모델 호출은 `ask_text`/`ask_video` 두 추상 함수로 분리 (OpenAI 호환 endpoint 구현체 1개
  포함, 키·모델명 환경변수. 로컬 HF 자리표시).
- **보상 계산 모듈(rewards.py)**: 아직 학습엔 안 쓰지만 수치는 R0부터 계산·로깅 —
  solver_reward = grade→{1, 0, −0.5(parse_fail)},
  loss_weight = w_qtype(MCQ 1.0 / open 0.7, config) × w_shortcut(= 1 − 편법 신뢰도, 정지 클립은 1.0),
  proposer_reward = {파싱실패 −0.5, 내용기각 0, r̄∈{0,1} → 0, 그 외 1−r̄} (r̄는 MCQ만).
  주석 명시: "w_*는 raw reward가 아니라 loss 기여도에 곱한다 (GRPO 그룹 정규화가 보상 스케일을
  상쇄하므로)". learnability의 서술형 혼합은 게이트 상수(config: open_blend=0.0,
  활성 조건 'probe parse_fail < 5%' 주석)로만 자리 마련.

## Part E — Probe 세트 (임시 동결)

`make_probe.py`: seed 고정으로 1,000 spec — 5-class 균등(4방향 × 200 + 정지 200),
전경·배경·속력·크기는 셀 내 균등. sample_direction_batch를 정지 지원하도록 확장.
manifest에 sha256. loop_r0가 매 10스텝마다 probe 평가(비용상 서브셋 200개 순환)를 돌려
아래 지표를 기록. (정식 held-out은 M2에서 교체 — 이 세트는 interim임을 README에 명시.)

## Part F — 계기판 (metrics.csv, 매 스텝)

- spec 유효율(파싱/내용 사유별), 노브별 엔트로피, 버퍼 최근접 거리 분포(중복 감시)
- r̄ 히스토그램 (0.2~0.8 질량 비율)
- **제안 배치의 편법 기준선** (classify API로 배치 평균 — 스텝에 따라 하락하는지가 핵심 그림)
- probe: MCQ 정확도(circular 일치 기준) / 서술형 정확도 / **gap = MCQ − 서술형** /
  parse_fail 비율 / lift(= 정확도 − 편법 기준선) / 오답 태그 분포(opposite vs perpendicular
  vs not_moving)

## 테스트 (tests/에 추가, 전부 통과)

1. A1: 다구간 spec(테스트 내 임시 생성, validator 우회)에서 net_displacement와
   net_displacement_sampled가 달라지는 케이스 확인 (창 수정의 회귀 방지)
2. A2: 정지 spec → does_not_move, 대각선 인위 케이스 → ValueError
3. A4: 전환 시점이 0.5s(창 밖 인접)인 2구간 spec → transition_outside_window로 기각,
   전환 1.5s(창 안)인 spec → 이 규칙으로는 통과(구간 잠금 규칙과는 독립 확인),
   단일 구간 spec → 규칙 비적용 확인
4. 5지 MCQ: 정답 미포함 오답 4개, option_tags 유효, 5회전판이 순환 시프트인지
5. grade: 정답/오답/parse_fail 3경로 각각 (MCQ 복수 매칭 → parse_fail 포함)
6. phrase_bank/synonyms: JSON 로드, 유형당 16개, 사전 표준 라벨이 5-class와 일치
7. A3: 알려진 spec 집합에서 classify 신뢰도가 [0,1], 정지 클립 신뢰도 0.2
8. loop_r0 드라이런: ask_* 를 스텁(고정 응답)으로 갈아끼운 3스텝 실행이 metrics.csv를
   올바른 스키마로 생성

## 완료 기준
- 스텁 모델로 loop_r0 3스텝 드라이런 성공 + 실제 endpoint 1개로 1스텝 실전 확인.
- README 갱신: R0의 목적, 계기판 각 지표의 의미 1줄씩, "이 단계에서 학습은 없다" 명시.
- config.json에 신규 상수(w_qtype, open_blend=0.0, static_threshold, B, n_rollouts=12,
  transition_window=[0.7, 3.2]) 추가, 전부 PROVISIONAL 표시.