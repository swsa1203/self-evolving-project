# 계기판 읽는 법 (`runs/{id}/metrics.csv`)

44개 컬럼. 스텝마다 한 줄.

---

## 1. 제안 건전성

| 컬럼 | 의미 |
|---|---|
| `proposed` | 시도한 제안 수 (= `batch_size`) |
| `parse_fail` | JSON/노브로 못 읽은 수 |
| `content_reject` | validator가 기각한 spec 수 |
| `accepted` | **새로 만들어 통과한** 수 |
| `topped_up` | 버퍼에서 가져와 채운 수 |
| `valid_rate` | `accepted / proposed` — top-up은 포함하지 않는다 |
| `reject_{bound,speed,contrast,asset,transition_outside_window,schema}` | 사유별 카운트 |

`accepted + topped_up = batch_size`가 정상이다. `valid_rate`가 제안 품질이고,
`topped_up`이 크면 제안이 자주 기각된다는 뜻이다.

**한 spec이 두 규칙에 걸리면** 사유 카운트는 둘 다 오르지만 `content_reject`는 1이다.
그래서 사유 합계가 `content_reject`보다 클 수 있다.

## 2. 붕괴 감시

| 컬럼 | 의미 | 위험 신호 |
|---|---|---|
| `knob_entropy_direction` | 방향의 Shannon 엔트로피 (bits) | 0에 가까움. 최대 log₂5 ≈ 2.32 |
| `knob_entropy_foreground` | 전경 종류 | 위와 같음 |
| `knob_entropy_background` | 배경 종류 | 최대 log₂3 ≈ 1.58 |
| `nearest_dist_mean` | 버퍼 내 최근접 노브 거리의 평균 | **0으로 수축** |
| `nearest_dist_p10` | 그 분포의 10퍼센타일 | 0이면 중복 덩어리 존재 |
| `buffer_size` | 누적 레코드 수 | — |

`nearest_dist_mean`이 0.234 → 0.041로 떨어진 것이 첫 실행 붕괴의 신호였다.
엔트로피는 한 범주만 있을 때 `-0.0`이 아니라 `0.0`으로 보고한다(부호 없는 0).

## 3. 난이도와 보상

| 컬럼 | 의미 |
|---|---|
| `r_bar_mean` | clip별 MCQ 정답률의 배치 평균 |
| `r_bar_in_band` | `r̄ ∈ [0.1, 0.7]`인 clip의 비율 |
| `proposer_reward_mean` | 학습가능성. `1−r̄`, 양끝은 0 |
| `solver_reward_mean` | correct 1 / wrong 0 / parse_fail −0.5의 평균 |
| `loss_weight_mean` | **실제로 학습에 쓰일 무게** |

**밴드가 0.1~0.7인 이유**는 proposer 보상의 실효 봉우리(p ≈ 0.22)가 0.5보다 훨씬 아래에
있기 때문이다. 0.5 중심 밴드를 쓰면 목표에서 벗어난 배치를 "정상"으로 읽게 된다.

`loss_weight_mean`이 0에 가까우면 **"이 데이터는 가르칠 게 없다"는 보고**다. 고장이 아니라
편법 보정이 작동한 결과다.

## 4. 편법 — 핵심 그림

| 컬럼 | 의미 |
|---|---|
| `shortcut_baseline_recent` | **최근 N개 제안에서 위치만으로 얻는 정답률** |
| `shortcut_recent_n` | 그 계산에 들어간 표본 수 |
| `batch_shortcut_conf_mean` | clip별 편법 신뢰도의 평균 (loss weight로 들어감) |

**이 값이 내려가야 루프가 뭔가 하고 있는 것이다.** 5-class 찍기는 0.2다.

배치 하나가 아니라 **최근 `--shortcut-window`(기본 200)개**에 대해 잰다. 배치는
`batch_size`개뿐이고 16개짜리 히스토그램은 아무것도 말해주지 않는다 — 스텝 단위로 재던
초기 버전은 조건이 영원히 거짓이라 **컬럼이 통째로 비어 있었다.**

## 4-1. 답을 어느 갈래로 읽었나

| 컬럼 | 의미 |
|---|---|
| `mcq_by_letter` | 선택지 문자만으로 읽음 (`"D"`) |
| **`mcq_by_phrase`** | **문자 없이 방향 문구만으로 읽음** (`"It moves to the right"`) |
| `mcq_by_both` | 문자와 문구가 둘 다 있고 일치 |
| `mcq_conflict` | 문자와 문구가 서로 다른 답을 가리킴 → `parse_fail` |
| `mcq_unreadable` | 아무것도 못 찾음 → `parse_fail` |
| `probe_mcq_by_phrase` | probe에서의 문구 전용 답변 수 |

앞의 다섯은 합이 항상 `(accepted + topped_up) × n_rollouts`다. 모든 응답이 정확히 한
갈래에 배정된다는 뜻이고, 테스트가 이 합을 못 박고 있다.

**`mcq_by_phrase`가 이 묶음의 이유다.** `grade`는 선택지 문자 없이 문구만 있는 응답도
정답으로 인정하는데, 그러면 5지선다가 부분적으로 서술형이 되어 `probe_gap`이 재려던 차이가
압축된다. 문자를 요구하도록 바꿀지는 이 값이 실제로 얼마나 큰지에 달려 있고, 그걸 몰라서
넣은 계측이다.

`conflict`와 `unreadable`은 `parse_fail`을 처음으로 두 원인으로 쪼갠다 — 서로 다른 선택지를
둘 말한 것과, 아무 말도 안 한 것.

## 5. probe (10스텝마다)

| 컬럼 | 의미 |
|---|---|
| `probe_step` | 이 행에서 probe가 돌았는지 표시 |
| `probe_mcq_acc` | **5회전 전부 정답이어야 정답** (엄격) |
| `probe_open_acc` | 서술형 정확도 |
| `probe_gap` | `MCQ − 서술형` |
| `probe_parse_fail` | 읽을 수 없는 응답 비율. **`open_blend` 게이트 조건 (<5%)** |
| `probe_shortcut_baseline` | probe 세트의 편법 기준선 |
| `probe_lift` | `probe_mcq_acc − probe_shortcut_baseline` |
| `probe_tag_{opposite,perpendicular,not_moving}` | 오답이 고른 distractor 분포 |

`probe_lift`가 **"움직임을 읽어야만 얻는 부분"**이다. 0 근처면 모델이 위치 이상을
읽지 못했다는 뜻이다.

오답 태그는 실패 모드를 구분한다. 실측에서 `opposite`는 **0%**였고 `perpendicular`와
`not_moving`이 반반이었다 — 정반대 방향으로는 절대 안 틀리고, 축을 헷갈리거나 "안
움직인다"고 답한다. 이는 위치 편법의 혼동 구조와 같은 모양이다.

## 6. 기타

| 컬럼 | 의미 |
|---|---|
| `step` | 1부터 |
| `wall_s` | 이 스텝의 벽시계 시간. probe가 도는 스텝은 크게 튄다 |

## 7. 비어 있는 칸의 의미

빈칸은 "0"이 아니라 **"재지 않았음"**이다.

- `shortcut_baseline_recent` — 버퍼가 `MIN_BASELINE_N=50`에 못 미침
- `probe_*` — 이 스텝에 probe가 안 돌았음
- `r_bar_mean` — 수락된 clip이 없음

**의미 없는 수치를 채워 넣느니 비워 둔다.** 표본이 격자보다 적을 때 히스토그램은 산술적
이유로 1.0을 내놓고, 그러면 lift가 재앙처럼 보인다.

## 8. 부속 산출물

| 파일 | 내용 | 언제 쓰나 |
|---|---|---|
| `metrics.csv` | 위 컬럼들. 스텝당 한 줄 | 추세를 볼 때 |
| `buffer.json` | 실행 끝에 저장. 모든 레코드의 spec·knobs·`r̄`·step | 클립을 되살릴 때 |
| `rejected.jsonl` | 기각된 제안의 **노브 전체**와 사유 | 수락률이 낮을 때 |
| `records.jsonl` | 훈련 clip 하나당 한 줄 | **요약이 이상할 때 근거를 볼 때** |
| `probe_records.jsonl` | 평가 clip 하나당 한 줄 | 어떤 clip을 틀렸는지 볼 때 |

`rejected.jsonl`이 없으면 수락 0인 스텝을 진단할 수 없다. 실제로 이 로그가 프롬프트의
"끝값 40" 문제와 `up` 방향 문제를 특정해 주었다.

**`records.jsonl`과 `probe_records.jsonl`은 계기판이 요약해 버린 것을 보존한다.**
`metrics.csv`는 스텝의 **요약**이고, 이 둘은 그 요약이 **무엇으로 만들어졌는지**다.
`r̄` 0.5는 rollout 다섯 개를 깔끔하게 맞힌 것일 수도 열 번의 동전 던지기일 수도 있는데,
평균만으로는 구별되지 않는다. probe의 `wrong`도 회전판 다섯 중 넷을 맞힌 것인지 전부
틀린 것인지 말해 주지 않는다.

| | 보존하는 것 |
|---|---|
| `records.jsonl` | rollout별 채점·채점 출처·원본 응답, 서술형 결과, 편법 신뢰도와 예측, `from_buffer`(새 제안인지 재측정인지) |
| `probe_records.jsonl` | 회전판별 채점·출처·원본 응답, 엄격 채점 결과, 서술형 결과, 오답이 고른 태그 |

**원본 응답은 300자에서 자른다.** 형식을 지킨 답은 한 글자지만 추론형 모델의 답은 그렇지
않고, 스텝당 176개를 그대로 담으면 이 로그가 실행 폴더에서 가장 큰 파일이 된다. "무슨 말을
했고 왜 그렇게 채점됐나"를 보기에는 충분하고 대화 기록이 되기에는 모자란 길이다.

**스텝이 끝날 때마다 이어 쓴다.** 실행이 중간에 죽어도 거기까지의 증거는 남는다.

크기는 실행당 각각 1MB 미만이다 (50스텝 × 16클립 기준 약 700KB, probe 5회 × 200클립 약
550KB). `buffer.json`이 1.2MB인 것과 비슷한 수준이고, `runs/`는 `.gitignore` 대상이다.

**이 두 파일이 없어서 실제로 막힌 적이 있다.** "5지선다에 문구로만 답한 경우가 얼마나
되나"를 물었을 때, 채점 결과만 남고 원본 응답이 없어 **완료된 실행을 되짚어 셀 수 없었다.**
계측을 새로 넣고 다음 실행을 기다리는 수밖에 없었다.
