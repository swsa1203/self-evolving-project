# Complicated Motion Understanding: 진단–개입–전이 실험 계획서 (v0.3)

> 상태: 팀 내부 초안. v0.2 대비 변경점 — (1) "complicated motion"의 정의를 추상적 합성 축 5개에서 **비디오 노브(V) × 질문 연산(Q)의 2차원 그리드**로 재정의, (2) Phase 1을 독립 연구 단계에서 **생성기 calibration 게이트**로 격하·재정의, (3) 전작 실측 수치를 반영하고 **축–부호 분해 분석** 추가, (4) **속도(speed)를 미개척 제2 primitive로 식별**, (5) 전작과의 TOMATO 사용 범위 중복 이슈와 경계 명시. 수치 임계값과 일정은 파일럿 후 갱신한다.

---

## 1. 연구 배경: 우리는 어디서 출발하는가

이 연구는 우리 연구실의 전작 "Which Way Did It Move? Diagnosing and Overcoming Directional Motion Blindness in Video-LLMs" (arXiv:2605.22823)에서 출발한다. 전작이 밝힌 내용을 요약하면 다음과 같다.

첫째, 현재의 Video-LLM들은 노란 원 하나가 왼쪽/오른쪽/위/아래로 움직이는 단순한 합성 영상에서, 어느 방향으로 움직였는지(signed motion direction)를 4지선다로 물었을 때 대부분 chance(25%) 근처의 성능을 보인다. 실측치: LLaVA-Video-7B 25.9%, Video-LLaVA-7B 27.2%, InternVL-2.5-4B 31.4%, GPT-4o 43.3%, Qwen3-VL-4B 49.7%, VideoLLaMA3-7B 50.3%, Gemini 2.5 Flash 53.5%. chance를 넘는 경우도 전작의 분석에 따르면 대체로 특정 답을 선호하는 예측 편향(prediction bias)에 기인하며, 진짜 방향 이해가 아니다. 전작은 이 실패를 directional motion blindness라 명명했다.

둘째, 실패의 위치가 특정되었다. 방향 정보 자체는 vision encoder, projector, LLM hidden state까지 선형적으로 읽어낼 수 있는 형태로 존재하지만, 그 신호를 최종 언어 답변에 연결(binding)하는 데 실패한다(direction binding gap). 즉 "신호가 없어서"가 아니라 "있는 신호를 읽어내지 못해서"다.

셋째, 처방과 그 한계가 확인되었다. DeltaDirect — 인접 프레임의 projector feature 차이로부터 **정규화된(normalized)** 2D 모션 벡터를 예측하는 training-only 보조 objective — 로 primitive 방향 판단은 크게 개선되었다(MoDirect-SynBench 25.9% → 85.4%, RealBench +21.9pt). 그러나 장면이 시각적으로 복잡해지면 내부 방향 신호의 크기가 약해지고(magnitude deficit) out-of-domain 일반화가 제한된다.

본 연구는 다음 질문을 다룬다: **primitive를 고친 모델은, primitive들이 결합된 복잡한(complicated) 모션과 복잡한 실세계 장면도 이해하게 되는가?**

## 2. 연구 질문과 가설

**중심 연구 질문(RQ):** primitive 수준의 모션 인지가 수리된 Video-LLM은, 그 primitive들이 결합된 복잡한 모션 구조와 복잡한 실세계 장면에서도 모션을 올바르게 이해하는가? 그렇지 않다면, 결합 능력을 직접 겨냥하는 self-evolving synthetic motion world 훈련으로 그 간극을 메울 수 있는가?

- **H1 (결합 병목 가설).** primitive를 고치는 것과 primitive들을 결합해 쓰는 것은 별개의 병목이다. DeltaDirect류의 primitive 수리를 받은 모델도, 비디오 노브와 질문 연산의 난이도가 올라가면 성능이 vanilla 수준으로 수렴할 것이다. Phase 2에서 검증한다.
- **H2 (커리큘럼 개입 가설).** 결합 실패는 노브와 연산을 명시적으로 통제하는 합성 세계 훈련으로 개선 가능하며, 개선은 unseen 조합과 외부 실세계 벤치마크로 전이된다.
- **H3 (failure-driven 진화 가설).** 모델이 현재 무엇을 틀리는지에 따라 커리큘럼을 적응시키는 self-evolving 방식이, 같은 예산의 고정 커리큘럼보다 효율적이고 최종 성능이 높다.
- **H4 (propose 전이 가설).** 문제를 푸는(solve) 훈련에 문제를 내는(propose) 훈련을 더하면 solve 성능이 추가로 오른다. 좋은 spec을 제안하려면 렌더 결과를 역방향으로 상상해야 하므로 propose가 world modeling 연습이 된다는 직관이며, propose+solve vs solve-only(동일 데이터) ablation으로 검증한다.

## 3. "Complicated Motion"의 정의: 비디오 노브(V) × 질문 연산(Q)

복잡한 모션을 느낌으로 두지 않기 위해, 난이도의 원천을 두 개의 직교하는 축으로 분리한다. **영상 자체를 복잡하게 만드는 요인(비디오 노브)**과, **같은 영상에 대해 모델에게 요구하는 계산(질문 연산)**은 서로 다른 종류의 난이도이며, 이 둘을 한 단어로 뭉치면 실패의 출처를 특정할 수 없다.

### 3.1 비디오 노브 (V축) — 생성기가 조작하는 영상의 성질

- **V1. 방향 전환.** 물체가 한 방향으로만 가지 않고 궤적이 구조를 갖는다: 구간 수(방향 전환 횟수), 왕복, 루프. 파라미터: 구간 수, 구간별 방향/길이.
- **V2. 속도.** 빠르기와 그 변화: 등속/가감속, 구간별 속도 차이, 물체 간 속도 차이. 파라미터: 픽셀/프레임 속도, 가속도.
- **V3. 카메라 이동.** pan/zoom/추적 등으로 화면상 움직임(apparent motion)이 물체의 실제 움직임과 달라진다. 성격: 모션 신호의 **변형**. 파라미터: 카메라 궤적, 유형.
- **V4. 물체 수.** 2개 이상의 물체가 있고 교차·추월·접근·이탈이 발생한다. 성격: 추적·구별해야 할 신호가 **여러 개**. 파라미터: 물체 수, 외형 유사도, 궤적 간섭.
- **V5. 가림(occlusion).** 물체가 occluder 뒤로 사라졌다 재등장한다. 성격: 모션 신호의 **결손**. 파라미터: 가림 시점/길이/횟수.
- **V6. 장면 복잡도.** 배경 텍스처, 대비, distractor 밀도. 이는 전작이 발견한 magnitude deficit(신호 크기 약화)의 축으로, 원칙적으로 전작 팀의 영역이며 본 연구에서는 통제 변수로만 사용한다.

V3과 V5는 같은 층위의 노브지만 성격이 다르다는 점을 명시한다: V3은 신호를 변형시키고, V5는 신호를 지운다. (기존 초안에서 occlusion이 "상위 개념처럼" 느껴졌던 이유가 이 성격 차이다.)

### 3.2 질문 연산 (Q축) — 같은 영상에 대해 요구하는 계산

- **Q1. 그대로 읽기.** "지금(이 구간에서) 어느 쪽으로 움직여?", "빨라, 느려?" — primitive의 단순 판독.
- **Q2. 합치기(누적).** "영상 전체적으로 어느 쪽으로 이동했어?", "출발 위치 기준 지금 어디야?" — 구간별 판독의 시간축 누적.
- **Q3. 세기(카운팅).** "방향을 몇 번 바꿨어?", "같은 지점을 몇 번 지나갔어?" — 이벤트 검출 결과의 개수 집계. *주: 카운팅은 영상의 성질이 아니라 질문이 요구하는 연산이다. 같은 반복 영상에 Q1을 물으면 카운팅 없이 풀린다.*
- **Q4. 비교하기.** "둘 중 누가 빨라?", "앞 구간과 뒤 구간 중 언제 더 빨랐어?" — 두 개 이상의 판독 값 사이의 관계 판단.
- **Q5. 기준 바꿔 답하기(좌표 변환).** "화면 기준 말고 세계 기준으로는 어느 방향이야?", "저 사람 입장에서 왼쪽이야 오른쪽이야?" — 카메라 모션의 소거, egocentric/allocentric 변환.
- **Q6. 이어 맞추기(외삽·identity).** "가려져 있던 동안 어디쯤 있었을까?", "다시 나타난 게 아까 그 물체야?" — 결손 구간의 상태 외삽과 identity 유지.

### 3.3 그리드의 사용법

"complicated motion"은 V×Q 그리드에서 (복잡도 0 영상)×Q1을 벗어나는 모든 칸으로 정의된다. 기존 초안의 추상어와의 대응: 시간적 합성 = V1×Q2, 참조계 합성 = V3×Q5, 주기적 합성 = V1×Q3, 객체 간 합성 = V4×{Q2,Q4}, 가림 하 지속 = V5×Q6.

그리드의 힘은 대각선 밖의 칸에 있다. 예를 들어 V3(카메라 이동) 영상에 Q1(그대로 읽기)만 묻는 칸은, V3×Q5의 실패가 "변환 계산을 못 해서"인지 "카메라 이동만으로 이미 primitive 판독이 오염돼서"인지를 가르는 통제 조건이 된다. 반대로 영상을 고정하고 Q1→Q6을 모두 묻는 열은, 실패가 질문 연산에서 오는지 영상 노브에서 오는지를 분리한다. Phase 2의 모든 결과는 이 그리드 좌표로 보고한다.

### 3.4 미개척 제2 primitive: 속도

전작은 signed direction이라는 primitive만 진단·수리했다. DeltaDirect가 예측하는 것은 **정규화된** 모션 벡터, 즉 크기를 버린 방향뿐이므로, **속도(모션 벡터의 크기)는 진단도 수리도 되지 않은 상태다.** "빠른가 느린가"(V2×Q1)조차 현재 Video-LLM이 푸는지 확인된 바 없다. 따라서 calibration 단계(Phase 1)에서 방향 primitive와 나란히 속도 primitive를 측정한다. 속도 판독이 chance 수준이면 이는 제2의 motion primitive 발견이며, scope 측면에서도 direction은 전작 영역이지만 speed는 본 연구의 영역이다. TOMATO의 velocity & frequency 태스크가 이 능력을 직접 요구한다.

## 4. VideoMaze: V×Q 그리드를 한 몸에 담는 통합 환경 패밀리

교수님 원안의 maze 아이디어는 **미로 주행을 비디오로 렌더한 환경(VideoMaze)**으로 편입한다. 탑다운(카메라가 에이전트 추적) 버전과 1인칭(ego-view) 버전을 둔다. 미로 주행 하나에 그리드의 주요 칸이 자연스럽게 들어간다: 코너를 돌 때마다 V1이 쌓이고("출구는 출발점 기준 어느 쪽?" = Q2), ego-view에서는 카메라가 곧 에이전트라 V3이 내장되며("화면상 좌회전, 세계 기준으로는?" = Q5), 벽이 occluder라 V5가 자연 발생하고(landmark 추적 = Q6), "좌회전 몇 번 했어?"가 Q3, 미로 안에 다른 에이전트를 넣으면 V4까지 확장된다. "지금까지 본 것으로 미로 지도를 그려라"는 egocentric 관찰에서 allocentric 지도를 복원하는 상위 태스크로, VSI-Bench의 cognitive map 프로토콜과 직결된다.

**역할과 경계.** VideoMaze는 Phase 3 self-play의 주 무대이자 여러 칸이 동시에 요구되는 통합(held-out) 평가 환경이다. Phase 2의 진단은 미로가 아닌 일반 motion world(칸별로 분리된 통제 자극)로 수행한다. 진단은 칸별 분리가 생명이고, 진단까지 미로로 하면 "미로 분포 과적합" 반론에 취약해지기 때문이다.

## 5. 실험 인프라: Motion World Generator

### 5.1 설계 원칙: 진화하는 것은 비디오가 아니라 specification이다

모든 샘플은 world specification(spec) — 씬 그래프, 물체별 파라메트릭 궤적, 카메라 정책, occluder 배치, 장면 파라미터를 담은 JSON — 으로 기술되고, 렌더러는 spec→비디오의 **결정론적 함수**다. 이유: (1) 프레임별 위치·변위·카메라 pose·가림 타이밍·이벤트 카운트 등 GT가 spec에서 계산되므로 라벨 노이즈가 원리적으로 없다. (2) 커리큘럼 조정 = spec 분포의 이동이므로 진화가 재현·로깅 가능하다. (3) 같은 spec에서 단일 요인만 바꾼 counterfactual pair(카메라 모션만 반전 등)를 정확히 만들 수 있다. spec 스키마는 처음부터 **렌더러-독립적**으로 설계한다(아래 버전들이 같은 spec을 공유).

### 5.2 왜 비디오 생성형 world model을 생성기 코어로 쓰지 않는가

(1) 순환성: 현 비디오 생성 모델의 대표 약점이 모션 코히런스인데, 그 능력이 결여된 시스템을 정답 원천으로 쓸 수 없다. (2) GT 부재: 생성 영상의 실제 모션은 tracking으로 재추출해야 하며 그 순간 pseudo-label이 된다. (3) 조합적 spec 제어 불가, (4) 생성 비용이 진화 루프의 대량 생성 요구와 양립 불가.

### 5.3 버전 로드맵

- **v0 — 자체 2D 렌더러 (Python: numpy로 spec→프레임 상태 계산, PIL/OpenCV로 드로잉, ffmpeg 인코딩).** 도형/스프라이트, 다구간 궤적, viewport 이동으로 구현한 카메라 pan, occluder, 배경 노브. **2D 탑다운 maze도 v0 범위다**: maze 토폴로지 생성기(DFS/Wilson)를 붙이고 viewport가 에이전트를 따라가게 하면 된다. Phase 1–2는 전부 v0로 수행한다.
- **v0.5 — Raycasting ego-view (2.5D).** 3D 엔진 없이 Wolfenstein식 raycasting으로 1인칭 복도 시점을 얻는다. 순수 Python으로 구현 가능하고 결정론성과 GT가 유지된다. Q5(기준 변환)를 본격적으로 다루는 것은 이 단계부터다.
- **v1 — Kubric (Blender 기반) 3D.** 깊이 모호성, 6DoF 카메라, 3D occlusion이 필요해지는 시점에 도입.
- **v2 — 리얼리즘 층 (선택).** 엔진이 구조(모션·기하·GT)를 결정하고, 엔진 출력(depth/segmentation)을 조건으로 하는 conditional video generation이 외관만 입힌다. 재렌더 영상에 optical flow / point tracking을 돌려 엔진 GT 궤적과의 편차가 임계 이하인 샘플만 통과시키는 **flow-consistency 감사 필터**를 필수로 둔다(tracking은 GT 생성이 아니라 GT 보존 검증에만 사용).

### 5.4 평가 프로토콜 (전 Phase 공통)

MCQ 단독 평가는 금지한다(전작의 prediction bias 발견, VGenST-Bench의 MCQ 과대평가 보고). 모든 평가는 (i) 선택지 순환 circular MCQ, (ii) open-ended 서술형, (iii) 연속값 출력(변위 벡터·방향 각도·속도 직접 예측, 각도/상대 오차 채점)의 3중으로 하고, 세 형식이 일관될 때만 능력으로 인정한다. 질문은 world-frame / camera-frame / agent-frame 변형을 포함한다.

**축–부호 분해.** 4방향 direction 문제에서 정확도를 축(수평 vs 수직) 정확도와 부호(왼/오, 위/아래) 정확도로 분해해 보고한다. 근거: 전작의 상위권 vanilla 수치(~50%)는 "축은 맞히고 부호는 찍는" 모델의 기대 정확도와 정확히 일치한다. 편향 기인이라는 전작 해석과 "축은 풀고 부호만 못 푼다"는 해석은 다른 주장이며, 후자라면 primitive 실패가 signed 성분에 국한된다는 뜻이므로 개입 설계가 달라진다. 3중 프로토콜(특히 연속값 각도 예측)이 이 둘을 분리한다.

## 6. 실험 단계

### Phase 0 — 사전 정리 (즉시, 병렬)

**Scope 경계 합의(교수님).** 전작 팀 = primitive 수준 perception/binding과 아키텍처·objective. 본 팀 = 결합(composition) 수준 reasoning과 커리큘럼·environment generation. 추가로 명시할 것: **TOMATO 사용 범위의 구분.** 전작의 MoDirect-RealBench는 이미 TOMATO에서 403개 direction 샘플을 발췌해 평가에 사용했다. 본 연구의 TOMATO 사용은 결합 수준(rotation/count/velocity 서브셋, 다구간·camera-confound 분석)으로 한정하여 중복을 피한다.

**백본 확정.** 주력 Qwen3-VL(8B급): RL 파인튜닝 생태계(verl/EasyR1 등 GRPO 프레임워크)와 비디오 입력 지원이 가장 성숙해 Phase 3 self-play의 공학 리스크가 최소. 검증용 InternVL3.5: 다른 아키텍처 계열로서 일반성 주장에 필요. Molmo2: pointing/tracking 특화라 연속값 평가와 궁합이 좋으나 RL 생태계가 얇아 **평가 전용 제3 모델**로 사용. 전작이 평가한 모델 중 하나(예: Qwen 계열)와 겹치게 하여 calibration 비교가 가능하게 한다. 전작의 훈련 백본은 LLaVA-Video-7B였음(우리와 다름)을 기록해 둔다.

**전작 자산 비의존 원칙.** 코드·체크포인트·데이터를 받지 않는 것을 전제로 한다. MoDirect급 데이터는 우리 생성기의 노브 전부 0 설정과 동치이고, DeltaDirect는 논문 기술로 재구현 가능하며 필요한 GT 모션 벡터는 우리 생성기에서 나온다.

### Phase 1 — 생성기 v0 구축 + Calibration 게이트 (1–2주차, 게이트 자체는 며칠)

**v0.2까지의 계획에서 격하된 단계다.** 전작이 이미 "vanilla가 primitive에서 chance 근처"임을 보였으므로, 이를 재증명하는 독립 연구 단계는 불필요하다. 그러나 다음 네 가지 목적의 **calibration 게이트**는 스킵할 수 없으며, 복잡도-0 칸은 어차피 Phase 2 그리드의 첫 열이므로 추가 비용도 거의 없다.

1. **생성기 검증.** 우리 v0 클립(노브 전부 0)에서 전작과 유사한 수치가 재현되는지 확인한다. 재현되지 않으면(예: vanilla가 70%) 우리 자극의 물체 속도·크기·프레임 샘플링이 전작과 다르다는 신호이며, 이를 보정하지 않으면 Phase 2 그리드 전체의 해석이 무너진다. 복잡도-0 칸은 그리드의 앵커다.
2. **우리 백본·우리 프로토콜 기준 baseline 확보.** 전작 수치는 그쪽 백본(LLaVA-Video-7B 등)과 셔플 MCQ 프로토콜 기준이다. 우리 백본(Qwen3-VL 8B급, InternVL3.5)과 우리 3중 프로토콜에서의 수치는 별도로 필요하다.
3. **축–부호 분해 + 속도 primitive 측정.** 상위권 모델의 ~50%가 편향인지 "축은 풀고 부호만 못 푸는" 부분 능력인지 분해한다(5.4절). 동시에 속도 primitive(V2×Q1)를 최초 측정한다(3.4절). 두 분석 모두 그 자체로 논문 분석 절의 재료가 될 수 있다.
4. **DeltaDirect 재구현 여부 게이트.** 우리 백본이 primitive에서 여전히 chance 근처면 → Phase 2의 primitive-fixed 조건을 위해 재구현이 필요하다(1인 1–2주 규모, 3주차 전 완료). 반대로 우리 백본(특히 8B급 최신 모델)이 primitive를 상당 수준 풀면 → 그 모델 자체를 primitive-fixed 조건으로 쓰고 재구현은 스킵하거나 보강 실험용으로 축소한다. **재구현은 이 게이트가 열릴 때만 착수한다 — 지금은 하지 않는다.**

### Phase 2 — 메인 진단: 결합 전이(composition transfer) 실험 (3–5주차)

**모델 조건.** (1) Vanilla 백본, (2) Primitive-fixed(Phase 1 게이트 결과에 따라 DeltaDirect 재구현 또는 이미-잘하는 백본), (3) Primitive-only instruction tuning(objective 효과와 데이터 노출 효과의 분리용). DeltaDirect 재구현체는 baseline 지위이며, 원 논문 수치와의 직접 비교를 논점으로 삼지 않는다. 우리 주장은 "primitive 수리만으로는 결합이 안 된다"이므로 재구현이 primitive를 잘 고칠수록 논증이 강해진다 — 성의껏 잘 만든다.

**평가 축.** V×Q 그리드. 특히 (a) 통제 칸: V3×Q1(카메라 이동이 primitive 판독 자체를 오염시키는가), V1×Q1(다구간 영상에서 특정 구간만 묻기), (b) 핵심 칸: V1×Q2(다구간 누적), V3×Q5(카메라 소거), V1×Q3(카운팅), V2×Q4(속도 비교), V5×Q6(가림 외삽), (c) 복합 칸: V1+V3 동시 등. 장면 복잡도(V6)는 별도 축으로 두고, **어떤 실패를 결합 실패로 분류하려면 V6=0에서도 그 실패가 나타나야 한다**(전작의 magnitude deficit과의 분리 규칙).

**병행 probing.** 전작의 파이프라인 단계별 linear probe / concept vector 방법론을 결합된 양(composed quantity)으로 확장: 다구간 영상에서 구간별 방향과 net displacement/누적 heading 각각의 선형 디코딩 가능성을 encoder/projector/LLM 단계별로 측정.

**외부 검증셋.** TOMATO의 rotation/count/velocity 서브셋과 direction 중 다구간·camera-confound 샘플(전작의 RealBench 403샘플과 겹치지 않게 필터), MotionBench, 가능하면 VGenST-Bench. 오직 평가 전용.

**사전 결정 규칙 (pre-registration).**
- **S1 — 기대 (H1 지지):** primitive-fixed의 이득이 낮은 난이도 칸에 국한되고 그리드의 결합 칸에서 vanilla로 수렴. 판정 초안: 복잡도-0 칸에서 이득 ≥ +20pt이면서 핵심 결합 칸 평균 이득 ≤ +5pt. → 결합 병목 확정, Phase 3 진행.
- **S2 — H1 기각:** primitive-fixed가 결합 칸에서도 이득 유지. → self-evolving world의 존재 이유 약화. 남는 병목은 V6(전작 영역)이므로 결과를 왜곡 해석하지 않고 즉시 교수님 보고, 방향 재고.
- **S3 — 칸별 분화 (가장 유력):** V×Q 칸별로 병목이 갈림. → 그 분화 자체가 taxonomy 기여이며, 칸별 실패율이 Phase 3 커리큘럼 배분과 critic 초기 분류 체계를 직접 결정.
- **Probing 교차 해석:** (a) 결합된 양이 디코딩되는데 답이 틀리면 composite 수준 binding gap → readout/binding supervision으로 개입. (b) 디코딩 자체가 안 되면 표현 수준에서 결합 계산 부재 → 커리큘럼으로 계산 유도. Phase 3 supervision 설계가 갈리므로 분리 보고.

### Phase 3 — 개입: VideoMaze 위의 Absolute-Zero식 Self-Play (6주차~)

**중심 루프 (단일 모델, 역할 2개).** AZR 구조를 이식한다. 하나의 VideoLLM이 프롬프트/역할 토큰으로 구분되는 proposer와 solver 역할을 겸하며, 결정론적 렌더링 엔진이 AZR의 code executor 역할(검증과 정답 제공)을 한다. 모델을 둘로 쪼개지 않는 이유: H4는 같은 가중치 안에서의 역할 간 전이를 묻는 가설이므로 단일 모델이어야 검증 가능하다. 별도 모델 co-evolution(R-Zero식)은 ablation으로만 둔다.

1. **Propose.** 모델이 텍스트 JSON spec을 생성(미로 토폴로지, 궤적, 카메라 정책, occluder, 장면 파라미터). proposer는 비디오가 아니라 텍스트를 생성하므로 VideoLLM의 언어 헤드로 충분하다.
2. **Render + Verify.** 엔진의 spec validator가 무효 spec(막힌 미로, 불가능한 궤적)을 기각하고, 유효 spec을 결정론적으로 렌더하여 GT와 QA를 자동 산출.
3. **Solve.** 같은 모델이 렌더된 비디오로 QA를 푼다.
4. **Reward.** solver는 정답 보상. proposer는 AZR식 learnability 보상 — solver 정답률이 ~100%도 ~0%도 아닌 학습 경계선의 spec일수록 높은 보상 — 에 spec 공간 diversity 보상과 유효율 보상을 더한다.

**구조적 이점 (논문 클레임 후보).** R-Zero류 self-evolution은 난이도 상승과 함께 self-label 정확도가 무너진다(79%→63% 보고). 우리는 정답이 모델이 아니라 엔진에서 나오므로 **label 열화가 원리적으로 없다.** "검증 가능한 환경 위의 Absolute Zero의 멀티모달 확장"으로 포지셔닝한다.

**훈련 형태.** role-conditioned multi-task GRPO. rollout이 spec 생성과 QA 풀이 두 종류이므로 계산 비용은 solve-only 대비 약 1.5–2배로 산정한다.

**비교 조건 (H3).** 동일 예산에서: (1) 정적 균등 커리큘럼, (2) 비적응 easy→hard 스케줄, (3) critic-driven 진화(PAIRED식: 외부 critic이 V×Q 칸별 실패를 분류하고 실패율 높은 spec 영역과 counterfactual pair 증식), (4) **proposer-driven self-play(AZR식, 헤드라인)**.

**필수 ablation.** structured state supervision 유무(출력 형식 효과 분리 — 교수님 원안의 우려), propose+solve vs solve-only(H4), V×Q 칸별 커리큘럼 제거(leave-one-cell-out 인과 확인), symbolic(텍스트 maze) 사전 단계 유무(교수님 원안 Stage 1 기여분), camera/object 분리 샘플 유무.

**성공 판정.** (a) 훈련에 없던 spec 조합(held-out V×Q 칸, held-out VideoMaze 구성) 일반화, (b) 외부 벤치마크 zero-shot 전이, (c) 일반 비디오 이해(VideoMME 등) 비열화 — 셋 동시 만족. 외부 벤치마크를 critic/proposer의 어떤 신호로도 쓰지 않았음을 방법 절에 명시.

### Phase 4 — Real Transfer (Phase 3와 부분 병렬)

v2 리얼리즘 층(엔진 조건부 재렌더 + flow-consistency 감사 필터)으로 훈련 분포를 실세계로 이동시키고 실세계 모션 벤치마크에서 최종 검증. 소규모 real instruction tuning을 추가하더라도 synthetic-only 조건과의 비교를 유지해 합성 세계 자체의 기여를 분리 보고한다.

## 7. 예상 반론과 방어 요약

1. **"구조화된 출력 형식 효과 아닌가."** state supervision ablation으로 분리.
2. **"벤치마크 분포에 커리큘럼을 맞춘 것 아닌가."** 외부 벤치마크는 평가 전용 격리, 진화 신호는 자체 synthetic validation world에서만.
3. **"합성에서만 되는 것 아닌가."** held-out spec 조합 + Phase 4 real transfer, 제한 시 정직 보고.
4. **"MCQ 허수 아닌가."** 3중 프로토콜 + 축–부호 분해.
5. **"미로 과적합 아닌가."** 진단은 일반 그리드, VideoMaze는 훈련 무대·통합 평가로만.
6. **"전작과 뭐가 다른가."** 전작 = primitive(그마저 direction만)의 진단·수리. 본 연구 = (a) 속도라는 제2 primitive, (b) V×Q 결합 수준의 진단, (c) label 열화 없는 self-play 커리큘럼. TOMATO 사용 범위도 상호 배타적으로 구분.
7. **재구현 DeltaDirect 수치가 원 논문과 다를 경우.** 원 수치와 직접 비교를 전면에 세우지 않고 우리 세팅 내 상대 비교로만 사용(연구실 내부 관계 고려).

## 8. 리스크와 중단/피벗 기준

- **S2(H1 기각) 시:** 현 계획 중단, 교수님 보고. 피벗 후보: primitive-fixed로도 남는 실패 칸(예: V5×Q6 장기 외삽)으로 축소 재정의, 또는 V6 축 robust perception(전작 팀과 scope 재조율 필수).
- **Phase 3에서 커리큘럼 4조건 전부가 held-out 결합 칸에서 임계 이하 개선일 경우 (신규 게이트):** 병목이 데이터가 아니라 아키텍처 수준일 가능성. 개입 층위를 한 단계 내려, 전작의 DeltaDirect에 대응하는 **composite용 보조 objective**(구간 경계를 넘는 누적 상태 예측, state token, temporal memory 모듈)를 우리 world의 GT로 훈련하는 방향으로 전환한다. 이 경우 논문 스토리는 "결합은 커리큘럼만으로는 안 되고 아키텍처 지원이 필요함을 보였다"가 되며, 이 역시 유효한 기여다.
- **Self-play가 비적응 스케줄 대비 무이득일 경우:** H3만 기각, H2로 범위 축소. "self-evolving" 제목 제외 결정 지점.
- **전작 팀과의 territory 충돌 징후:** 즉시 교수님 에스컬레이션, Phase 0 합의 기록을 근거로.

## 9. 기대 기여 (논문 클레임 초안)

1. **진단 기여.** (a) 속도라는 미측정 제2 motion primitive의 최초 진단(+ 방향의 축–부호 분해), (b) primitive 수리가 V×Q 결합 수준으로 자동 전이되지 않으며 실패가 칸별로 상이한 병목(표현 수준 결합 부재 vs composite binding gap)으로 분해된다는 체계적 증거.
2. **방법 기여.** 정답이 결정론적 엔진에서 보장되어 label 열화가 없는 멀티모달 proposer–solver self-play 프레임워크와 VideoMaze 환경 패밀리.
3. **결과 기여.** 합성 훈련만으로 실세계 복합 모션 벤치마크의 유의미한 전이 개선과, 개선의 인과적 출처(어떤 V×Q 칸, 어떤 supervision)를 특정하는 ablation.

## 10. 즉시 실행 항목

**토요일 — 데모 제작.** v0 렌더러 프로토타입(PIL/matplotlib 수준): ① 노브-0 클립(단일 도형 단조 이동) 5개, ② V1 클립(2구간 방향 전환) 5개, ③ V3 클립(카메라 pan confound) 5개, ④ 탑다운 미니 VideoMaze 주행 2–3개. **속도 클립(V2: 같은 방향, 다른 빠르기) 3개 추가** — 제2 primitive의 첫 정성 확인. 모델 1개(Qwen3-VL 로컬 또는 API)로 정성 평가, 실패 스크린샷 확보.

**일요일 — 문서·발표물.** 미팅 슬라이드 4–5장: (1) 전작→우리 질문, (2) V×Q 그리드 한 장(taxonomy가 곧 프로젝트 지도), (3) VideoMaze + self-play 루프 다이어그램, (4) scope 경계 제안(TOMATO 사용 범위 구분 포함), (5) 요청사항(컴퓨트/역할/방향 승인). AZR reward 섹션 정독.

**월요일 미팅에서 받을 결정.** (1) scope 경계 승인(primitive+direction = 전작 팀 / 결합+speed = 우리, TOMATO 분할 포함), (2) 백본·컴퓨트 확정, (3) VideoMaze self-play 헤드라인 방향 승인.

**차기 갱신(v0.4) 조건.** Phase 1 calibration 결과로 결정 규칙 임계값 확정, DeltaDirect 재구현 게이트 판정 기록, 담당자·일정 확정.