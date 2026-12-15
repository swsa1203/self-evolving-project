# 2026-09-26 advantage 정규화 모드 확장 — 무엇을 왜 어디서 바꿨나

브랜치 `videoazr-advantage`(`origin/videoazr-mainline` 1d53ac5 에서 분기). 학습은 아직 돌리지 않았다.
사용법·설정 표·볼 지표는 `azr/experiments/2026-09-26_advantage_modes/README.md`, 속도 설정의 근거는 `doc/2026-09-26_efficiency_audit.md`.

## 1. 하려던 것

ARM 2 는 solver `class_whiten`, proposer `class_zscore` 로 **클래스별·응답 단위** 정규화를 쓴다. 두 축 —
통계 범위(클래스별 / 역할 전체 배치)와 통계 단위(응답당 scalar 하나 / 유효 토큰마다 반복) — 의 효과를 역할별로 분리해
비교하고 싶었다. 조건은 "없는 모드만 추가, 기존 모드·기본값·런처는 바이트 동일, gamma·eps·reward·loss 규칙은 새로 정하지 않음".

확인한 기존 규칙(그대로 확장): `(r − mu)/(std + eps)`, population std, eps=1e-6, 분산 0 → 전부 0, gamma 없음, scalar 를
`response_mask`(프롬프트·패딩 0, EOS 1)에 broadcast, verl 은 `returns` 를 읽지 않고 token-mean policy loss 만 본다.
토큰 단위는 "scalar 를 L 번 반복한 모집단"의 mean/std = 길이 L 가중 mean/population std 라 반복 배열 없이 계산했다.

## 2. 바꾼 파일과 이유

### 계산 (학습 결과에 닿는 곳)

| 파일 | 무엇을 | 왜 |
|---|---|---|
| `azr/video_azr/advantage.py` | solver `class_token_whiten`, `batch_token_whiten`; proposer `batch_zscore`, `class_token_zscore`, `batch_token_zscore` 추가. 두 함수에 `lengths=None` kwarg. 헬퍼 `_check_lengths`(행 수·유한·비음수 정수 검사), `_weighted_whiten`(가중 mean/std, w=0 행은 0), `_fill_stats`, `_class_weighted`. 기존 모드는 코드 그대로 두고 stats 만 추가(batch 범위는 `all` 키, 모든 모드에 `n_tok`) | 새 규칙을 한 곳에 두고 기존 모드의 반환값을 건드리지 않기 위해. proposer 새 모드는 거절 행까지 통계에 넣는데, 옛 `batch`(scored 만, penalty 원값)와 의미가 달라 별칭으로 만들지 않았다 |
| `azr/video_azr/trainer.py` | `sol_lengths = generation.response_lengths(sol_batch)` 를 `grade_with_cap` 과 solver advantage 양쪽에, `prop_lengths` 를 proposer advantage 에 전달. 지표 루프에 `motion/adv_n/{role}/{cls}`, `motion/adv_n_tok/{role}/{cls}` 두 줄 | 토큰 모드의 가중치가 채점 상한 판정과 broadcast 가 보는 **같은** 마스크 합이어야 해서. `n`/`n_tok` 는 응답 단위와 토큰 단위 읽기가 갈리는 지점을 wandb 에서 보려고 |
| `azr/video_azr/experiments/solver_replay.py` | solver advantage 호출에 `lengths=` 전달 | 토큰 모드로 replay 할 때 assert 로 죽지 않게 |
| `azr/video_azr/configs/video_azr_trainer.yaml` | `solver_adv_mode`/`proposer_adv_mode` 주석에 새 모드 설명 | 기본값은 그대로(`batch_whiten`/`batch`) |

### 실험 런처 (`azr/experiments/2026-09-26_advantage_modes/`, 새 폴더)

| 파일 | 무엇을 | 왜 |
|---|---|---|
| `run_arm2_adv.sh` | arm_2b.sh ARM 2 both_penalty 인자를 복사한 sbatch 런처. `SOLVER_ADV_MODE`/`PROPOSER_ADV_MODE` 환경변수, 폴더 `arm2-adv-s_<solver>-p_<proposer>`, `motion.solver_cot=false` 명시, 8 GPU 기하(arm2_cot_main.sh 숫자), `PRINT_ARGS=1` 로 명령줄만 출력. 처리량 설정 `num_workers=16`, object store 32 GB, `--mem=300G` | arm_2b.sh 는 다른 사용자의 체크아웃·env 를 하드코딩해 여기서 못 쓴다. 모드마다 새 폴더라 옛 폴더 resume 사고가 없다 |
| `compare_resolved_configs.py` | 7개 설정을 hydra 로 resolve 해 기준선과 diff. 허용 차이는 모드 2키 + 이름·경로(+verl 이 이름을 보간한 `rollout.trace.experiment_name`). non-CoT·cap 32·8 GPU·bs 160·num_workers 16 등 불변 조건 단언 | 모드 외에 의도치 않은 차이가 없음을 제출 전에 기계적으로 확인 |
| `README.md` | 설정 7개 표, 실행 명령, 볼 지표, 노드·메모리 주의, 비교 결과 | |
| `azr/experiments/README.md` | 캠페인 표에 한 줄 | 캠페인 색인 |

### 검증

| 파일 | 무엇을 |
|---|---|
| `azr/tests/test_rewards_advantage.py` | 11개 추가: 기존 모드는 `lengths` 를 줘도 bit 동일; L=2/+1, L=8/−0.5 → 응답 mean 0.25·토큰 mean −0.2; 토큰 모드 = `np.repeat` 의 mean/std(무작위 5 seed); 패딩 폭 불변; 클래스 모드는 다른 클래스에 무영향(batch 모드는 대조); proposer 새 모드는 거절 행 포함·옛 `batch` 는 불변; singleton·동일 reward·L=0 에서 유한하고 0; lengths 검사; verl `compute_policy_loss_vanilla` 에서 마스크 밖 gradient 0 |
| `azr/tests/test_annotate_token_adv.py` (신규) | 실제 `updates.annotate_for_update` 를 통과(log-prob 만 stub): 길이 → 정규화 → broadcast → `advantages`/`returns`/`response_mask`/`token_level_rewards` 가 actor 에 닿는 형태, 빈 행 gradient 0, `pad_align` 이후 값 보존 |
| `azr/scripts/debug/step_dryrun.py` | `--solver-adv-mode`/`--proposer-adv-mode` 플래그, 길이가 서로 다른 합성 `response_mask`, 하드코딩된 batch_whiten 검사를 설정된 모드별 검사로(응답/토큰 가중, 클래스별), `motion/adv_n*` 지표 확인 |
| `azr/scripts/debug/advantage_check.py` | 토큰 단위 케이스 1개 |

## 3. 검증 결과 (2026-09-26)

- `pytest` 전체: 894 통과, 5 실패. 실패는 루트 `tests/` 의 shapebias·pilot 계약 테스트(다른 사용자 체크아웃 파일 부재, `build_messages` 시그니처, 스크립트 문자열 검사)로 이 변경과 무관하고 바꾼 모듈을 import 하지 않는다. `azr/tests` 는 전부 통과.
- `step_dryrun.py`: 기본 + (class_token, batch_token, class, batch) 4조합 모두 ALL WIRING OK.
- `compare_resolved_configs.py`: ALL SEVEN SETTINGS CONSISTENT.
- `advantage_check.py`: ALL OK.

## 4. 바꾸고 싶을 때 어디를

1. **런 단위**: `SOLVER_ADV_MODE=... PROPOSER_ADV_MODE=... sbatch run_arm2_adv.sh`. 런처는 비교 대상 8개 모드만 받는다.
2. **다른 기존 모드**(`group_*`, `class_mean`, `class_center`, `class_zscore_valid_only`, 옛 `batch`): 런처의 두 `case` 블록에 값 추가. hydra 키는 `motion.solver_adv_mode`, `motion.proposer_adv_mode`.
3. **새 규칙**: `advantage.py` 의 `SOLVER_ADV_MODES`/`PROPOSER_ADV_MODES` 에 이름 추가 → 해당 함수에 분기 → `_weighted_whiten`/`_class_weighted`/`_fill_stats` 재사용 → `test_rewards_advantage.py` 케이스 → `step_dryrun.py --solver-adv-mode` 로 배선 확인.

돌던 폴더에 모드를 바꿔 이어 돌릴 수는 없다(train.sh 서명 가드).

## 5. 아직 안 한 것

- 커밋·push (사용자 지시 대기), 7개 잡 제출.
- 효율성 문서 §4 의 남은 후보(검증 렌더 병렬화 등).
