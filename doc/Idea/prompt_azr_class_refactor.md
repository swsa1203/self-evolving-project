## 배경

이 저장소는 AZR(Absolute Zero Reasoner)을 VideoLLM에 적용한 self-evolving 파이프라인이야.
proposer가 모션 클립 스펙(JSON)을 제안 → renderer가 비디오+정답 생성 → solver(VideoLLM)가
5지선다로 풀이. 클래스는 right/left/up/down/stationary 5개.

이번 작업은 **AZR 원논문의 태스크 유형 처리 구조를 그대로 이식**하는 리팩터링이다.
AZR의 "3개 태스크 유형(deduction/abduction/induction)"이 우리의 "5개 모션 클래스"에 대응한다.

---

## 왜 바꾸는가 (관측된 문제)

100스텝 실험 3회(Qwen3-VL-2B)에서 일관되게 나타난 현상:

- proposer의 stationary 제안 비율이 **전 구간 정확히 0%**. 초기 buffer에 stationary를
  8개 넣어준 실험에서도 48스텝 동안 0개.
- 제안이 끊긴 클래스의 평가셋 정답률 붕괴 (stationary 60% → 2%).
- solver 클래스별 정답률 극단화: right 93% / left 86% / down 43% / up 22%.
- direction entropy 1.42 → 1.61 (5클래스 균등값 2.32).

**진단**: proposer 보상(learnability = 1−r̄, r̄∈{0,1}이면 −0.5)이 "클래스 선택" 결정까지
지배하고 있다. stationary는 solver가 못 풀어 r̄≈0 → zero-cliff −0.5 → proposer가 회피 학습
→ solver가 영영 못 배움 → r̄ 더 하락 (자기강화 고리). 게다가 proposer의 사전 확률 자체가
stationary에 거의 0이라(학습 전 cold 모델이 만든 시드 39개 중 stationary 0개),
**보상 설계로는 고칠 수 없다** — RL은 샘플링된 적 없는 행동에 그래디언트를 줄 수 없다.

**근본 원인**: proposer가 (a) 어떤 클래스를 만들지 와 (b) 그 클래스 안에서 어떻게 만들지를
한 보상으로 결정하고 있다. learnability는 (b)에는 적합하지만 (a)에는 부적합하다.
5개 클래스는 교환 가능한 선택지가 아니라 각각 확보해야 할 능력의 축이기 때문.

**AZR 원본 확인 결과**: AZR의 proposer는 태스크 유형을 한 번도 스스로 고르지 않는다.
§3.2 원문 — "As a proposer, AZR is **conditioned on the task type α = deduction** and K
reference examples from the deduction buffer D_deduction". Algorithm 1도 `for α ∈ {ded, abd}`로
매 배치 항목마다 모든 유형을 순회한다. 즉 클래스를 proposer가 고르게 한 것이 우리가 AZR에서
벗어난 부분이고, 이번 작업은 원본으로 되돌리는 것이다.

---

## AZR 원본 구조 (근거)

**Algorithm 1**
```
for t ← 1 to T do
    for b ← 1 to B do                         ▷ PROPOSE PHASE
        p ∼ D_abd ∪ D_ded                      ▷ induction용 프로그램
        {i_π}, m_π ← π_propose(ind, p)
        if ValidateAndConstruct(...) then D_ind ← D_ind ∪ (...)
        for α ∈ {ded, abd} do
            {p_k,i_k,o_k}^K ∼ D_α              ▷ 같은 유형 버퍼에서 예시 K개
            (p_π, i_π) ← π_propose(α, {...})
            if ValidateAndConstruct(...) then D_α ← D_α ∪ (...)
    for all α ∈ {ded, abd, ind} do             ▷ SOLVE PHASE
        (x, y*) ← SamplePrepareTasks(D_α, B, t)
        y_π ∼ π_solve(x)
    Reward / RL update (TRR++)
```

**§3.3.1 버퍼 초기화**: `|D_seed| = B × S`, S=4. 유형별로 동일 크기.

**§3.3.2 버퍼 사용**: "for the proposer of abduction and deduction tasks, we **uniformly sample
K past triplets from the buffer**" / 배치 미달 시 "**uniformly sampling from the corresponding
task buffer**". 버퍼 성장은 "whenever π propose a valid triplet, **regardless if it gets any
task reward**".

**§3.3.5 TRR++**: `A^norm = (r − μ_{task,role}) / σ_{task,role}`, 6개 구성(3 유형 × 2 역할).

**Table 3 하이퍼파라미터**: Train Batch Size `64 * 6` (구성당 64), Total Steps 500,
K References 6, **N Rollouts 1**, N Samples to Estimate Task Accuracy 8,
Entropy Coefficient 0.001, PPO Epochs 1, KL Loss False, KL Reward False.

---

## 구현할 변경사항

전부 config 플래그로 감싸서 기존 동작을 재현할 수 있게 할 것 (A/B 비교용).
제안 플래그: `azr.class_conditioned`, `azr.per_class_buffer`, `azr.solver_rollouts`,
`azr.advantage_grouping`.

### 1. 배치 의미 변경 (중요 — 설정 파일 호환성 주의)

현재: batch = 스텝당 총 클립 수(10), solver는 클립당 10 rollout.
변경: **B = 클래스당 개수**, 총 클립 = B × 5, solver는 문제당 **1 rollout**.

한 스텝의 결과물:

| 항목 | 개수 | 학습 사용 |
|---|---|---|
| proposer 제안 | B × 5 | ✅ proposer 학습 행 |
| 측정용 solver 응답 (제안 채점) | 최대 B × 5 × G | ❌ 버림 |
| 학습용 solver 응답 (버퍼 추출) | B × 5 | ✅ solver 학습 행 |
| **총 학습 행** | **B × 10** | |

G(측정 rollout 수)는 현재 10 

시작값 B = 16 권장(총 클립 80, 학습 행 160). 스텝 시간 실측 후 32까지 고려.
참고: solver rollout이 10 → 1로 줄어 학습 행이 오히려 감소하므로(현재 110행 → B=16에서 160행)
계산량 증가폭이 크지 않을 것으로 예상.

### 2. 클래스를 z(조건 변수)로 이동

- 매 제안마다 환경이 target_class를 배정. **확률적 샘플링이 아니라 결정론적 순회**
  (AZR의 `for α ∈ {...}`에 대응). B × 5 제안이면 클래스당 정확히 B개.
- proposer 프롬프트에 target_class를 명시 (예: "Generate a clip where the object does not move.").
  proposer는 여전히 속도·크기·시작위치·모양·배경을 자유롭게 설계한다. 방향/정지 여부만 주어진다.
- **주의**: 이건 "프롬프트로 다양성을 부탁하는" 것과 다르다. 클래스가 보상으로 평가되는 행동에서
  아예 빠지는 것이므로, 지시를 무시하도록 학습될 여지가 없다.

### 3. 클래스 준수 검증 (신규 gate)

이게 없으면 위 변경이 무의미하다(stationary를 지시받고 right를 만들어도 통과되므로).

- JSON 파싱 후 knob 값에서 **실제 클래스를 역산**한다. 역산 함수가 없으면 신규 작성.
  정지 판정 임계값은 렌더링 검증의 최소 변위 기준과 반드시 일치시킬 것.
- realized_class != target_class → 기각. 신규 사유 `class_mismatch`로 로깅, 보상은 gate B와
  동일하게 −0.5.
- 클래스별 mismatch 비율 로깅 (stationary에서 초반에 높을 것으로 예상, 학습 진행 시 하락해야 정상).

### 4. 버퍼를 클래스별로 분리

- 단일 버퍼 → 클래스당 1개씩 5개.
- **참조 예시 K개는 target_class의 버퍼에서만 추출** (AZR §3.3.2). 현재는 단일 풀에서
  `max_new`로 뽑는데, 풀이 right에 쏠려 있어 proposer가 right를 베끼는 부익부 고리가 있다.
  이 분리가 그 고리를 구조적으로 끊는다.
- K = 4 → **6**으로 (AZR 값).
- **추출 전략을 `max_new`에서 균등(uniform)으로 변경** (AZR §3.3.2의 "uniformly sample").
- **solver 학습 배치도 5개 버퍼에서 B개씩 균등 추출.** 이게 누락되면 solver는 여전히
  right 위주로 학습한다.
- 유효 제안은 보상과 무관하게 버퍼에 추가 (AZR §3.3.2).
- 클래스 버퍼가 B개 미만이면 복원추출 또는 시드 보충으로 처리하고, 발생 빈도를 로깅.
- 용량 제한(현재 총 2048)은 클래스당 쿼터로 변환.

### 5. solver rollout 1회 + 선지 순서 처리

- solver 학습은 문제당 **1 rollout** (AZR N Rollouts = 1). 현재 10 → 1.
- 현재 10 rollout의 목적 중 하나가 선지 5회전을 통한 글자 편향 제거인데, 이걸 잃게 된다.
  **해법: 회전을 클립 안이 아니라 클립들 사이에서 수행.** 클립마다 선지 순서를 하나씩
  (무작위 또는 순환) 배정하면, 클래스당 B(=16~32)개 클립 안에서 순서가 골고루 섞여
  배치 수준에서 편향이 동일하게 상쇄된다.
- 배정된 선지 순서를 로깅해서 실제로 균등하게 섞였는지 확인 가능하게 할 것.

### 6. Advantage를 (클래스 × 역할)별로 정규화

AZR의 6개 구성(3 유형 × 2 역할)이 우리에겐 **10개 구성(5 클래스 × 2 역할)**이 된다.
각 구성에 B행씩 들어간다.

- **proposer**: `(r − μ_{class,propose}) / (σ_{class,propose} + ε)`.
  무효 제안(gate A/B/class_mismatch)은 **μ, σ 계산에서 제외**하고 advantage를 고정값으로
  직접 배정 (통계에 섞으면 정상 제안의 advantage가 오염됨).
- **solver**: `(r − μ_{class,solve}) / (σ_{class,solve} + ε)` — AZR 그대로가 기본값.
  - 단, `advantage_grouping: mean_only` 스위치를 추가해 σ 나누기를 끌 수 있게 할 것.
    근거: solver 보상이 실질적으로 2값({+1, −0.5}, 형식 실패는 0.1% 수준)이라 σ가 μ의
    함수이고, 나누면 정답률이 극단인 클래스에서 드문 사건이 과증폭된다. 또한 평균만 빼면
    그래디언트 총량이 p(1−p)에 비례해 경계 난이도 클래스에 학습이 더 몰린다.
    (계산 예: right 93% 클래스에서 오답 advantage가 σ 나눗셈 시 −3.6까지 튐)
  - ablation 항목으로 남기고 기본은 AZR 충실.
- **ε 가드 필수**: 한 클래스가 한 배치에서 전부 정답/전부 오답이면 σ→0.
- 유효 행 수가 임계값(예: 4) 미만인 구성은 이전 스텝 baseline 또는 통합 baseline으로 폴백하고,
  폴백 발동 횟수를 로깅.

### 7. 초기 버퍼 균형

- AZR의 Seed Batch Factor S=4를 따라 **클래스당 B × 4개**로 초기화 (B=16이면 클래스당 64개).
- 속도·크기·시작위치·모양·배경은 클래스와 무관하게 같은 분포에서 추출 (특정 클래스만 겉모습이
  다르면 solver가 움직임 대신 그걸 읽는다).
- 프로그램으로 생성하되 제안과 동일한 검증을 통과시킬 것.

### 8. 로깅

기존 지표를 유지하면서 아래를 **클래스별로** 추가:
제안 수 / valid 비율 / gate 사유별 분해(class_mismatch 포함) / r̄ / μ,σ / advantage 평균 /
zero-cliff 비율 / solver 정답률 / 버퍼 크기 / baseline 폴백 발동 횟수 / 선지 순서 분포

---

## 변경하지 말 것

- **zero-cliff(r̄∈{0,1} → −0.5) 유지.** 지금은 이게 "어려운 클래스 회피"를 유발하지만,
  클래스가 주어지면 같은 보상이 "더 쉬운 stationary 클립을 만들자"는 **클래스 내 커리큘럼
  신호**로 바뀐다. 의도된 것이다.
- shortcut 관련 보상 — 별도 논의 중, 이번 범위 밖.
- open-ended 질문 — 여전히 0개, MCQ만.
- KL 계수 — 현재 0.04 유지 (AZR은 KL을 안 쓰지만 이번엔 건드리지 않음).
- loop_r0.py — 공통 코드를 건드리게 되는 경우가 아니면 범위 밖.

---

## 진행 방식

1. 먼저 관련 코드를 읽고 **짧은 구현 계획**을 제시해줘. 특히 다음을 확인해서 알려줘:
   - JSON knob에서 클래스를 역산하는 함수가 이미 있는지 (없으면 신규 작성 필요)
   - 현재 solver가 클립당 몇 개의 학습 행을 만드는지, 그 행들이 같은 프롬프트의 반복
     샘플인지 선지 순서가 다른 별개 프롬프트인지
   - 버퍼 자료구조를 클래스별로 쪼갤 때 영향받는 호출부 전체 목록
   - advantage 계산 코드에서 그룹핑 축을 추가할 지점
   - 배치 의미 변경(총합 → 클래스당)이 영향을 주는 설정 파일과 코드 경로
2. 계획 확인 후 구현.
3. 구현 후 **학습 없이 1스텝 dry-run**으로 검증:
   - 클래스당 정확히 B개씩 제안되는가
   - 참조 예시가 같은 클래스 버퍼에서만 오는가
   - class_mismatch 검증이 실제로 걸러내는가 (일부러 어긋난 JSON을 넣어 테스트)
   - solver 학습 배치가 클래스당 B개씩 균등한가
   - advantage가 10개 그룹으로 나뉘어 계산되는가
   - 선지 순서가 클립들 사이에 균등 분포하는가
   - 클래스별 로깅이 전부 찍히는가
4. dry-run 통과 후 **스텝 시간 실측** (B=16, 가능하면 B=32도). 이 숫자로 최종 B를 정한다.
