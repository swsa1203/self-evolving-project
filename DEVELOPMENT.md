# DEVELOPMENT.md — 개발 가이드

이 저장소에서 일을 시작하기 전에 읽어야 할 것. 코드를 읽으면 알 수 있는 것은 적지
않고, 코드로는 알 수 없는 결정·함정·죽은 경로만 적는다. 세부는 각 절 끝의 문서로.

---

## 1. 무엇을 묻는 저장소인가

VideoLLM은 물체가 **어느 쪽으로 움직이는가**를 읽는가? 그걸 **사람 라벨 없이** 배울 수
있는가? 앞 질문에 결정적 합성 비디오 생성기(`motionworld/`)를, 뒤 질문에 그 위의
self-play 루프(`azr/video_azr/`, Absolute Zero arXiv 2505.03335의 propose/solve 구조)를
만들었다. 한 모델이 proposer(JSON spec 생성)와 solver(렌더된 8프레임으로 5지선다)를
겸하고, 정답은 spec에서 계산되므로 라벨이 필요 없다.

이 저장소는 보고서 「자기주도적 문제 생성과 강화학습을 통한 비디오 언어 모델의 운동 이해 향상」
(ZEST: Zero-Data Self-Play for Temporal Understanding in VideoLLMs)의 코드다. 본 실험 런처는
`azr/scripts/jobs/zest.sh` 하나다.

**proposer 보상은 종 모양이 아니다.** 정확한 식은 `azr/video_azr/rewards.py` 머리말에
있다. 학습 가능 구간(0<r̄<1)에서는 r̄이 0에 가까울수록 보상이 크다(1−r̄). 양 끝 r̄∈{0,1}은
보고서 식 (2)대로 0이다(`zest.sh`의 `RBAR_MODE=legacy_arm2`). 런처 없이 기본값으로 돌리면 양 끝이
−0.5라는 점에 주의한다. "0.5에서 최대"로 착각하기 쉬우니 주의.

---

## 2. 계층과 벤더 verl

```
motionworld/        생성기. spec(JSON) -> 비디오 + 정답 + 질문. torch 없이 돈다.
azr/video_azr/      self-play 트레이너. verl PPO 위의 커스텀 스텝. 보고서에서 쓰지 않은 실험 플래그 모듈은 experiments/ 아래.
azr/verl/           verl main 체크아웃(벤더, 커밋: azr/verl_commit.txt). 수정하지 않는다.
```

- **생성기의 단 하나의 규칙**: 같은 spec은 언제나 같은 픽셀. 정답은 렌더 결과가 아니라
  spec에서 계산된다. 이게 깨지면 self-play 보상 전체가 무의미해진다.
- verl 이전 세대 독립 루프 `motionworld/r0/`(loop_r0, model_client, R0 rewards, cli)는 2026-09-20에
  삭제했다(git 이력에 있다). spec 수준 D4 증강 `canonicalize`만 `motionworld/canonicalize.py`로 남겼다.
  옛 문서가 `motionworld.r0.*`를 부르면 그 세대 이야기다.
- verl은 pip로 깔지 않는다. conda env에 다른 체크아웃의 editable verl이 있어서
  **PYTHONPATH에서 벤더 쪽이 앞에 와야** 하고, 그 조립은 `azr/scripts/env.sh` 한 곳만 한다.

> 더 읽기: `doc/generator/CODE_MAP.md`(생성기 API), `azr/README.md`(import 그래프, 한 스텝의 7단계;
> "실행 경로" 절만 낡음), `doc/generator/code_explain/`.

---

## 3. 한 학습 스텝

`trainer.py`의 `_motion_step()`이 서사 전체다. solve 배치는 **스텝 시작 시 버퍼
스냅샷**에서 뽑으므로 이번 스텝의 proposal은 다음 스텝부터 풀린다. 채점용 rollout은
gradient 없이 버린다(AZR의 n_samples 추정에 대응). 마지막에 proposer/solver 서브배치를
이어 붙여 `update_actor` 한 번.

- `python -m video_azr.main_video_azr`는 **`azr/scripts/train.sh` 한 곳에서만** 호출한다.
- 하이퍼파라미터 원장은 `azr/video_azr/configs/video_azr_trainer.yaml`, 런마다 바뀌는
  것만 hydra override.
- 학습 루프는 드라이버가 아니라 Ray actor 안에서 돌아 그냥 실행하면 브레이크포인트가
  안 걸린다. `azr/scripts/debug/arm_debug.sh` + `doc/debugging_arm_pipeline.md`.
  GPU 없이 배선만 보려면 `python azr/scripts/debug/step_dryrun.py`.

---

## 4. 살아 있는 진입점과 죽은 진입점

**학습**: `sbatch azr/scripts/jobs/zest.sh` → `jobs/arm_2b.sh 2` → `train.sh` → `main_video_azr`.
`zest.sh`가 보고서 본 실험이다: ARM 2 구조(클래스 조건화·클래스별 버퍼·클래스별 advantage) 위에
보상 양 끝 0, lr 1e-5·warm-up 10·weight decay 0, GPU 8장, held-out 10 질의, 500 step.
`arm_2b.sh {0|1|2}`는 클래스 조건화를 도입한 설계 비교(ARM 0 기준선, ARM 1 보상만 수정, ARM 2 구조)다.
체크포인트는 `azr/checkpoints/<런 이름>/`, 본 실험은 `arm2-structure-zest/`.

**평가**(전부 `azr/scripts/eval/`): 어댑터 → `eval_modirect.sh`(GPU 4장, 약 45분) 또는
`eval_multi_adapter.sh`(벤치마크 하나에 어댑터 여러 개) → `collect_r2r.py`(표 취합). 어댑터는 두 경로로
생긴다: 런 중 `motion.adapter_every=N`이면 `<ckpt>/adapters/checkpoint-step-NNNNNN/`에 바로 저장되고
(`video_azr/worker.py`, 2026-09-20 uroboros 접목), 옛 런의 FSDP 샤드는 `checkpoints_to_adapters.sh`로
사후 변환한다. 둘은 같은 형식이다. `merge_lora_to_hf.sh`(병합 HF 디렉토리)는 병합 모델이 꼭 필요할 때만.
세부 함정은 `doc/ops/eval_harness_notes.md`에 있다.

**스크립트 지도**: `azr/scripts/README.md`(재현 명령 표, 경로 환경변수, 폴더 안내, 바꾸면 안 되는 것).

**보고서에서 쓰지 않은 옵션**: 트레이너에는 이전 탐색 실험의 스위치가 남아 있다. solver CoT(`motion.solver_cot`),
shape-bias 계열 어휘와 프롬프트 형식(`motion.action_vocab=shapebias`, `solver_prompt_format=shapebias_sft`),
9방향 어휘(`direction_vocab=direction9`), 피드백·sham·gradient 진단(`video_azr/experiments/`)이다. 모두 기본 off이고,
off면 동작이 바이트 단위로 같다. 그 실험들의 런처와 데이터 패키지는 2026-12-15 이 저장소에서 뺐다.

**죽은 것 — 따라가지 말 것**

- `azr/eval/modirect/*.yaml`(하네스 이전 세대, `save_path`가 쓸 수 없는 디렉토리라 40분 뒤 권한 오류로
  죽던 것)은 2026-12-15에 삭제했다. 평가 설정은 `azr/eval/vlm_harness/configs/benchmarks/`만 쓴다.
- `submit_main.sh`, `sbatch_train.sh`는 2026-09-20에 삭제했다(`CONFIG_PATH`를 읽지 않는
  `eval_modirect.sh`로 체인을 걸어 조용히 기본값이 돌던 것). 옛 문서가 그 이름을 부르면
  `jobs/arm_2b.sh` → `train.sh`로 읽는다.

---

## 5. 어기면 몇 시간을 잃는 것들

- **배치 기하.** `trainer.py`의 `check_batch_geometry`가 시작 2초 안에 검사한다. verl의
  `validate_config`는 우리 경로에서 안 불려서, 이게 없으면 몇 시간 뒤 워커 안 맨
  AssertionError로 죽는다(실제 사례 있음). 묶이는 조건은 가장 작은 propose 서브배치이고,
  클래스 조건화를 켜면 `train_batch_size`(클래스당이 아니라 **총 클립 수**)가 5로도
  나눠떨어져야 한다.
- **GPU 수는 이어 돌릴 때만 고정.** 체크포인트가 `model_world_size_<N>_rank_<r>.pt`로
  저장되어 다른 N으로 resume하면 파일을 못 찾는다. 새로 시작하면 바꿔도 되지만
  `--gres`, `trainer.n_gpus_per_node`, micro batch를 함께 맞춘다.
- **Resume은 자동.** `resume_mode=auto`가 `latest_checkpointed_iteration.txt`를 읽고
  `TOTAL_STEPS`만 올려 같은 스크립트를 던지면 남은 구간만 돈다. 이때 `NAME_SUFFIX`를
  주면 폴더가 갈려 이어받지 못한다. **2026-09-20부터 `train.sh`가 접목분(solver 응답 상한 32,
  어댑터 저장 10스텝, 토큰 감시선)을 기본으로 넣어 서명이 달라졌다.** 그 이전에 시작한 폴더에
  이어 돌릴 때는 `PORTED=0`. CoT 런은 상한이 자동으로 256.
- **폴더 재사용 가드.** `train.sh`가 `experiment_signature.txt`와 인자 서명이 다르면
  시작을 거부한다(`total_training_steps`, `save_freq`는 서명에서 제외). 의도적 재사용은
  `ALLOW_DIFFERENT_ARGS=1`.
- **`save_freq` < 평균 크래시 간격.** 아니면 같은 스텝을 무한 반복하며 GPU만 태운다
  (2시간 44분 실제 손실).
- **vll7에서는 평가가 돌지 않는다.** sm_120인데 평가 환경 torch에 커널이 없다.
  `eval_modirect.sh`가 `--exclude=vll7`. 한가해 보여도 넣지 말 것.
- **`/data/mreraser`, `/data/taesoo270`은 읽기 전용.** 베이스 모델 스냅샷과 하네스 원본이
  거기 있고, 우리 산출물은 절대 그쪽에 쓰지 않는다.
- **홈은 노드마다 따로다.** 학습은 SLURM `batch_vll` 파티션에서 돌고, 로그인 노드의
  `~/.netrc`는 계산 노드에 없다. wandb 자격증명은 `/data/lwi2765/.netrc`를 `NETRC`로
  가리킨다(없으면 offline 자동 폴백). 로컬 기록은 online에서도 남으니 `wandb_dump.py`는
  그대로 쓰고, offline 잡을 웹에 붙이려면 `azr/scripts/ops/wandb_live_sync.sh`.

---

## 6. 환경

학습·병합은 `videoazr`, 평가는 `qwen3vl` 환경이고 **합칠 수 없다**. 학습 환경엔
`flash_attn`이 없어 평가가 즉사하고, 평가 환경의 낡은 transformers는 학습이 저장하는
config 스키마(`rope_parameters`)를 못 읽는다(후자는 `merge_lora_to_hf.sh`가 우회).
새 서버 세팅은 `bash azr/scripts/ops/setup_conda_envs.sh [--with-eval]`. 환경 정의는
`azr/env/`에 잠겨 있고, 그 파일을 고치기 전에 `doc/ops/env_setup_notes.md`를 읽는다.

---

## 7. 규약

- **AZR은 코드보다 논문이 기준.** 원본 구현과 논문 수식이 갈리면 논문을 따르고 근거를
  주석이나 문서에 남긴다. 원본 레포(`../Absolute-Zero-Reasoner/`)는 설계 참조로만.
- **주석은 "왜"를 적는다.** 어떤 값이 왜 그 값인지, 어떤 잡이 어떻게 죽어서 이렇게 됐는지.
  운영 지식의 상당량이 스크립트 주석에 있으니 고치기 전에 그 파일 주석부터 읽는다.
- **측정 시점을 늘리지 않고 측정 방법만 늘리지 않는다.** 같은 체크포인트를 세 방법으로
  재고 "구조적 한계"라 결론 냈다가 스텝을 더 돌리자 뒤집힌 적이 있다
  (`doc/result_analysis/2026-08-09_meeting_summary.md`).
- 작업을 넘기거나 기록을 요약할 때는 실행 중인 SLURM 잡 ID, 체크포인트 경로, 이번 세션에서 바꾼 파일
  목록, 아직 안 돌린 검증 명령을 반드시 보존한다.

---

## 8. 어디부터 읽나

| 알고 싶은 것 | 문서 |
|---|---|
| 한 스텝을 디버거로 따라가기 | `doc/debugging_arm_pipeline.md` |
| 트레이너 아키텍처, 지표 | `azr/README.md` |
| 학습 스펙 v1(클래스 조건화 이전, rewards.py가 §6.1을 인용) | `azr/plan.md` |
| 클래스 조건화 설계 근거 | `doc/result_analysis/refactor_2026-08-08.md` |
| 배치 크기 결정 근거 | `doc/result_analysis/2026-08-08_batch_sweep.md` |
| uroboros에서 가져온 것(트림·상한·어댑터 저장·held-out 거부)과 켜는 법 | `doc/uroboros_port_2026-09-20.md` |
| 어느 스크립트를 어떤 명령으로 돌리나 | `azr/scripts/README.md` |
| advantage 정규화 모드(범위×단위) 확장: 무엇을 왜 어디서 바꿨나, 바꾸는 법 | `doc/2026-09-26_advantage_modes_changes.md` |
| 학습 루프 효율성 점검(병목은 CPU 전처리 워커 2개), 적용한/남은 속도 설정 | `doc/2026-09-26_efficiency_audit.md` |
| 실험 결과와 해석 | `doc/result_analysis/` |

```bash
pytest                                   # 저장소 루트에서: 두 스위트 전체
python azr/scripts/debug/step_dryrun.py  # GPU 없이 _motion_step wiring 검증
```
