# Video-AZR v1 — 파이프라인 스펙 (2026-07-23)

> v0 loss 예시 문서(현재 저장소에 없음)의 loss 골격은 유지하고, 데이터 생성·검증·rollout 절차를 구체화한 버전.
> v0 대비 변경: ① 버퍼 시딩 절차 신설 ② 목표 클래스 외부 배정(조건부 proposer) ③ MCQ 5지선다(+does_not_move) ④ circular MCQ ×10 + 서술형 ×1 ⑤ 서술형 규칙 기반 채점 및 learnability 가중 합산.

---

## 0. 노브(knob) 정의

| 노브 | 값 공간 | 비고 |
|---|---|---|
| 방향 | right / left / up / down / **does_not_move** | does_not_move는 클래스 배정에서만 발생 (10%) |
| 속도 | 5~9% | 화면 크기 대비, ⚠️ 단위(프레임당/초당) 확정 필요. 정지 시 0 |
| 크기 | 14~28 px | fg 객체 크기 |
| 시작점 | 화면 내 좌표 | 이동 경로 전체가 화면 안에 있도록 검증(§3) |
| foreground | 도형 3종(circle, square, triangle) × 팔레트 7색 = 21조합 + cutout 에셋 | cutout 에셋 소스 TBD |
| background | plain, texture(checkerboard, stripes, dot_grid, gradient, perlin), real_crop | real_crop 소스 TBD |

---

## 1. 버퍼 시딩 (1회, 학습 시작 전)

- **batch_size × 4 = 64개** spec을 생성 → §3 검증 통과분만 버퍼에 적재.
- 목적: step 1의 propose 단계에서 버퍼로부터 **무작위 n개를 뽑아 in-context 예시**로 제공 (v0의 $z$에 해당). n은 하이퍼파라미터 (기본 2~4 제안).
- 시딩 spec은 노브 공간에서 프로그램적으로 균등 샘플해도 되고(권장: 클래스·bg 균형 보장), 모델 생성 + 검증 필터로 채워도 됨. **시딩분은 proposer 보상 대상이 아님** (v0의 replay 원칙과 동일: proposer 공로 아님).

## 2. 목표 클래스 배정 + Propose

- batch_size = **16**을 right → left → up → down **순환 배정**, 이후 각 슬롯을 **10% 확률로 does_not_move로 교체** (기대값: 배치당 ~1.6개).
- 배정된 클래스로 역할 프롬프트를 생성하고, proposer가 (버퍼 예시 n개 + "다르게 만들라" 지시 + 목표 클래스) 조건 하에 spec JSON을 생성.
- **v0과의 구조적 차이**: proposer는 방향을 스스로 고르지 않는 **조건부 출제자**. 클래스 균형이 시스템에 의해 강제되므로 방향 mode collapse가 원천 차단되고, learnability 보상은 나머지 노브(속도·크기·시작점·fg·bg)의 탐색을 유도하는 데 집중된다.

## 3. 검증 (2단 게이트)

**게이트 A — parse_fail → 보상 −1 (고정, 통계 미경유)**

- ModelError (생성 자체 실패)
- 파싱 실패: 출력에 JSON 객체 없음
- 노브 누락 / 노브 값이 값 공간 밖 (스키마 위반)

**게이트 B — 검증탈락 → 보상 −0.5 (고정, 통계 미경유)**

- **화면 이탈**: 시작점 + 방향 × 속도 × duration 시뮬레이션으로 경로 전체가 화면 안인지 확인
- **속도 이상**: 렌더 후 인지 가능 범위(너무 빠름/느림) 밖
- **지각가능성**: fg가 bg에 묻힘 — fg/bg 대비(색상·텍스처) 임계값 미달 (v0의 지각가능성 검증 축 유지, 예: 회색 삼각형 on 회색 배경)

통과분만 렌더로 진행. 배치 미달 시 버퍼 replay로 충전 (v0 규칙: replay는 풀이 항에만 포함).

## 4. 렌더 + QA 생성

- spec → 결정론적 렌더 → 비디오 $x_t$.
- 질문은 템플릿 기반 2형식, 정답 $y^\star_t$는 spec 파라미터에서 도출:
  - **MCQ**: "객체는 어느 방향으로 이동하는가?" — 5지선다 {up, down, left, right, does_not_move}
  - **서술형**: 같은 내용을 자유 서술로 답하게 하는 개방형 질문

## 5. Solver rollout

인스턴스당:

- **Circular MCQ × 10**: 선택지 순서를 회전(circular permutation)시켜 10회 독립 rollout → **position bias 제거** + 채점용 표본 확보. 채점은 이진 매칭 $r^{mcq}_{t,i} \in \{0,1\}$.
- **서술형 × 1**: 규칙 기반 채점 $r^{desc}_t \in \{0,1\}$ —
  - 방향 어휘 사전 매칭 (예: right → "right", "rightward", "east", "오른쪽" 등 동의어 확장)
  - 복수 방향 언급·모순 시 오답, 방향 언급 없음 시 오답, does_not_move는 정지 표현 사전으로 매칭
  - *(v1.1 열어둔 옵션: LLM judge 채점으로 교체/병행 — 채점 노이즈와 비용 추가를 감수할 때)*

## 6. Reward & 업데이트 (AZR 식, PPO)

### 6.1 Learnability (proposer 보상 재료)

MCQ와 서술형의 **가중 합산**:

$$\bar{r}_t = \frac{\sum_{i=1}^{10} r^{mcq}_{t,i} + \lambda_{desc}\, r^{desc}_t}{10 + \lambda_{desc}}$$

- 기본값 $\lambda_{desc} = 1$ (rollout 수 비례, 서술형 비중 1/11). ⚠️ 서술형 비중을 키우려면 $\lambda_{desc}$ 상향 — 가중치 확정 필요.
- Proposer 보상은 AZR 식 그대로: parse_fail −1 / 검증탈락 −0.5 / 유효 & $\bar{r}=0$ → 0 (절벽) / 유효 & $\bar{r}>0$ → $1-\bar{r}$.

### 6.2 Advantage

- **Solver-MCQ**: 인스턴스별 그룹(10개), 평균만 빼기 — $\hat{A}^{mcq}_{t,i} = r^{mcq}_{t,i} - \bar{r}^{mcq}_t$ (v0 식 3 유지; σ로 나누지 않는 논거 동일).
- **Solver-서술형**: 인스턴스당 1회라 자기 그룹 baseline이 성립하지 않음(그룹 크기 1 → advantage 항등 0). **baseline 방식은 미확정으로 열어둠** — 후보:
  - (a) **통합 11-그룹**: MCQ 10개와 합쳐 인스턴스당 한 그룹으로 취급, 그룹 평균 빼기. 구현 최단순, learnability(§6.1, $\lambda_{desc}=1$)와 일관. 단 두 형식의 정답률 격차만큼 서술형 baseline이 왜곡됨 (오답 벌/정답 상의 비대칭, 커리큘럼 가중이 MCQ 난이도를 반영).
  - (b) **형식별 배치 baseline**: 배치 내 서술형 16개 평균을 baseline으로 (TRR++의 task-type별 baseline 정신). 형식 간 난이도 격차에 강건, 대신 인스턴스별 난이도가 baseline에 안 잡힘.
  - (c) **서술형 다회 rollout**: 인스턴스당 2~4회로 늘려 진짜 그룹 구성. 가장 깔끔하나 rollout 비용 증가.
  - 판단 재료로 **형식별 정답률 격차 $\bar{r}^{mcq} - \bar{r}^{desc}$를 학습 로그에 상시 기록**해두고, 초기 실험 결과로 확정한다.
- **Proposer**: 유효 제안들만의 배치 통계로 $(R - \mu^{prop})/(\sigma^{prop}+\varepsilon)$, 벌점 조는 고정 배정 (v0 식 4 유지).

### 6.3 Loss

v0 식 (5)(6) 그대로 — 토큰 수준 clipped surrogate (PPO, $\epsilon=0.2$) + 출제 항($\lambda=1$) + 풀이 항(MCQ 10 + 서술형 1) + KL 닻($\beta=0.04$, $\pi_{ref}$ 동결). 풀이 항의 정규화 분모는 $T \times 11$.

---

## 7. v0 → v1 변경 요약

| 항목 | v0 | v1 |
|---|---|---|
| 출제 방향 | proposer 자유 선택 | 시스템 순환 배정 + 10% 정지 (조건부 출제) |
| MCQ | 4지선다 | 5지선다 (+does_not_move), circular 회전 |
| Rollout | $G=8$ MCQ | MCQ ×10 (circular) + 서술형 ×1 |
| 서술형 | 없음 | 규칙 기반 채점, learnability 가중 합산 ($\lambda_{desc}$) |
| 버퍼 | 개념만 | 시딩 절차 명시 (batch×4=64, 검증 통과분) |
| 노브 | 방향·속도·색·배경 (느슨) | 6개 노브 값 공간 확정 (§0) |

## 8. 미확정 사항 (다음 논의)

1. 속도 단위: 화면 크기 대비 %가 **프레임당**인지 **초당**인지 (+ fps, duration 기본값)
2. $\lambda_{desc}$ 가중치: 1(자연 비례) vs 서술형 강조값
3. **서술형 advantage baseline 방식**: §6.2의 (a) 통합 11-그룹 / (b) 형식별 배치 baseline / (c) 다회 rollout 중 미확정 — 형식별 정답률 격차 로그를 보고 결정
4. cutout 에셋·real_crop 배경의 소스 데이터셋
5. in-context 예시 수 n, 버퍼 크기 상한/eviction 정책
6. 서술형 동의어 사전의 커버리지 검증 (오채점률 측정 → LLM judge 전환 판단 기준)
7. does_not_move 인스턴스의 proposer learnability — 정지 클래스가 체계적으로 쉬우면 $1-\bar{r}\approx0$로 해당 슬롯 보상 소멸 (모니터링 필요)