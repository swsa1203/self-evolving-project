# Video-AZR

Absolute-Zero-Reasoner의 propose/solve self-play를 **모션 이해 VideoLLM** 학습으로
확장한 구현. 스펙: `azr/plan.md` (v1). 원본 AZR 레포는 설계 참조로만 쓰이며
**수정도 import도 하지 않는다** (보상/데이터 흐름의 근거 인용은
`azr_ray_trainer.py:...` 형태로 코드 주석에 남아 있음).

## 실행 경로 (여기서부터 읽으면 된다)

```
sbatch azr/scripts/jobs/zest.sh               # 보고서 본 실험 (GPU 8, 500 step)
  └─ jobs/arm_2b.sh 2                         # ARM 2 구조. arm_2b.sh {0|1|2} 는 설계 비교 런처
  └─ train.sh                                 # THE base launcher: 모든 hydra override의 원장, 서명 가드
       └─ python -m video_azr.main_video_azr  # 유일한 학습 엔트리
            └─ MotionRayPPOTrainer.fit() → _motion_step()
평가: <ckpt>/adapters/checkpoint-step-NNNNNN (런 중 motion.adapter_every, 또는 eval/checkpoints_to_adapters.sh)
      → eval/eval_modirect.sh / eval/eval_multi_adapter.sh → eval/collect_r2r.py
스모크: smoke/uroboros_port_smoke.sh (2스텝, 접목분 GPU 검증) · debug/step_dryrun.py (GPU 없음)
```

명령 하나하나는 `scripts/README.md`(재현 명령과 경로 환경변수).

(2026-09-20: 옛 체인 `submit_main.sh → sbatch_train.sh → merge → eval×4` 는 삭제했다. 병합 HF
디렉토리가 꼭 필요할 때만 `merge_lora_to_hf.sh` 를 직접 부른다.)

- `python -m video_azr.main_video_azr`는 저장소 전체에서 **train.sh 한 곳**에서만
  호출된다.
- PYTHONPATH는 `scripts/env.sh` 한 곳에서만 조립된다: `azr/`(video_azr),
  `azr/verl/`(벤더 verl — env의 editable verl보다 앞), 레포 루트(motionworld).
- sbatch는 스크립트의 spool 복사본을 실행하므로 sbatch 대상 스크립트는
  `VIDEOAZR_ROOT`를 환경으로 요구한다(jobs/* 가 직접 지정한다).
  대화형 스크립트는 `BASH_SOURCE`로 자동 유도 → **어느 체크아웃에서든 실행 가능**.
- 테스트/디버그의 경로: 루트 `pytest.ini`(pytest), `scripts/{debug,smoke}/_bootstrap.py`
  (단독 실행). 셋 다 같은 3-루트를 주입한다.

## Import 그래프 (엄격 단방향, 순환 없음)

```
main_video_azr.py ──(lazy)──▶ trainer.py
                                 │  from video_azr import generation, seeding, updates, validation
      ┌──────────┬───────────┬───┴───────┬────────────┬───────────┐
      ▼          ▼           ▼           ▼            ▼           ▼
 generation  updates     seeding    validation   advantage    rewards
 (rollout    (log-prob   (버퍼      (held-out    (그룹        (r_bar,
  I/O)        주석+joint  부트스트랩) eval)        baseline)    절벽 보상)
              update)
      │                                              환경 계층:
      └── trainer가 함께 쓰는 상태 계층 ──▶  environment.py  buffer.py  shortcut.py
                                                │             │           │
                                                ▼             ▼           ▼
                                     motionworld.{spec,config,knobs,qa,prompts,
                                                  render,validate,buffer,eval_stub,assets}
```

- 헬퍼 4모듈(generation/updates/seeding/validation)은 **trainer를 첫 인자로 받는
  자유 함수** — 호출처마다 의존 모듈이 이름으로 드러나고, `step_dryrun.py`는
  이 모듈 속성을 패치해 GPU 경계를 스텁한다.
- 코어 옆의 작은 모듈: `worker.py`(어댑터 저장/주입 워커), `agent_loop.py`(역할별 응답 상한),
  `cached_vision.py`(비전 전처리 캐시), `samples.py`(solver 응답 표본), `shortcut.py`(위치 지름길 감시),
  `verl_patches.py`(균일 배치 position_ids 워크어라운드 — 벤더 verl 을 고치지 않고 드라이버에서 감싼다), `cli.py`.
- **`video_azr/experiments/`** 는 실험 플래그가 켜져야만 import 되는 모듈 모음이다(2026-09-20 분리):
  `feedback`(ARM2 프롬프트 비교 피드백 arm), `sham`(bias-compass 치환), `solver_replay`(solver-only PPO replay),
  `gradient_diagnostics*`(역할별 gradient 진단), `chat_template`(prefill 시도, 트레이너 미사용). 기본 경로는 이 패키지를 몰라도 돈다.
- verl 이전 세대 `motionworld/r0/`(standalone 루프, model_client, R0 보상)는 2026-09-20에 삭제했다 —
  verl+vLLM이 model_client를, `video_azr/rewards.py`가 R0 rewards를 대체했기 때문이다.

## 한 스텝의 흐름 (AZR 데이터 흐름, azr_ray_trainer.py:1622-1749 대응)

1. **Solve 배치 샘플링**: 스텝 시작 시 버퍼 스냅샷에서 `max_new` 전략으로 추출
   (직전 스텝 추가분 우선 + 전체 이력 uniform) → 이번 스텝 proposal은 t+1부터만
   풀 수 있음
2. **Propose (자유 클래스, AZR식)**: 목표 클래스 배정 없음 — proposer가 버퍼
   예시 n개를 보고 스스로 클래스를 고름. 클래스 분포는 `motion/prop_class/*`로
   감시(붕괴 알람)
3. **게이트**: A(파싱/스키마, −1) / B(화면이탈·속도·대비, −0.5)
4. **채점 전용 rollout (throwaway)**: 유효 proposal 렌더 → 인스턴스당
   circular MCQ×10 → 채점 → r̄. **gradient 없이 폐기** (AZR n_samples 추정
   rollout 대응). 서술형은 `n_open_rollouts=0`으로 보류(MCQ 검증 후 재개)
5. **Proposer 보상 + 버퍼 등록**: 보상 = 1−r̄ (절벽: r̄∈{0,1} → −0.5);
   proposal은 (spec, r̄, step)으로 버퍼에 등록
6. **Solve**: 버퍼 배치 렌더(spec-sha 프레임 캐시로 대부분 재사용) → 채점 →
   solver 보상(+1/−0.5/−1, AZR prediction cliff) → advantage = **배치
   whitening (r−mean)/std** (AZR reinforce++ 대응; `solver_adv_mode`로 그룹
   방식 전환 가능). shortcut 가중은 제거됨(모니터링만 유지)
7. **Joint update**: proposer/solver 서브배치 연결 → 한 번의 update_actor
   (+KL 닻 β=0.04, clip ε=0.2); solve 결과는 버퍼 r̄만 갱신(step 태그 보존,
   보상 소급 없음)

## 트리

```
azr/
├─ plan.md                 # v1 스펙 (코드의 plan.md §N 인용이 가리키는 문서)
├─ data/motionworld/       # config.json·assets → 루트 심링크, eval_specs.json(고정 40클립)
├─ verl/                   # verl main 벤더 체크아웃 (커밋: verl_commit.txt)
├─ video_azr/
│  ├─ main_video_azr.py    # Hydra 엔트리 + Ray TaskRunner (+opt-in debugpy, 127.0.0.1)
│  ├─ trainer.py           # fit + _motion_step 서사 (7 phase)
│  ├─ generation.py        # rollout I/O: 프롬프트 조립, 생성, 디코드
│  ├─ updates.py           # log-prob 주석, sparse 보상 텐서, joint update
│  ├─ seeding.py           # step 1 이전 버퍼 부트스트랩
│  ├─ validation.py        # held-out eval 패스
│  ├─ environment.py       # 게이트 A/B, 렌더(+프레임 캐시), QA rows, 채점
│  ├─ buffer.py            # MotionBufferActor: refs/solve 샘플링/r̄ 갱신
│  ├─ rewards.py           # r_bar, 절벽 보상, sparse 텐서, 메트릭
│  ├─ advantage.py         # 그룹 baseline(σ 없음), proposer z-score
│  ├─ shortcut.py          # position-shortcut 가중/감시
│  └─ configs/video_azr_trainer.yaml
├─ scripts/                # 아래 표 + scripts/README.md
├─ tests/                  # 트레이너 CPU 테스트 (루트에서 `pytest`로 실행)
└─ eval/vlm_harness/       # MoDirect-SynBench 하네스 벤치마크 설정 (taesoo270 하네스 재사용)
```

## 스크립트 (2026-09-20 재배치, 상세는 `scripts/README.md`)

| 폴더 | 무엇 |
|---|---|
| `scripts/train.sh`, `scripts/env.sh` | 원장 런처(서명 가드)와 PYTHONPATH 조립 |
| `scripts/jobs/` | `zest.sh`(보고서 본 실험), `arm_2b.sh {0\|1\|2}`(설계 비교) |
| `scripts/eval/` | 어댑터 추출 → 병합 → 벤치마크 → 취합 |
| `scripts/smoke/`, `scripts/debug/` | GPU 스모크 / GPU 없는 배선 검증·디버거 부착 |
| `scripts/ops/` | conda env 셋업, watchdog, wandb, 모델 다운로드 |
| `scripts/lib/` | curriculum 로그 분석 |

## 스택 (호환성 근거)

- 보고서 본 실험: **Qwen3-VL-2B-Instruct** (초기 8B 런은 모델만 다름).
  0.8B 개발 기본값: Qwen3.5-0.8B-Base (`Qwen3_5ForConditionalGeneration`).
- vLLM의 qwen3_5 지원은 **0.17.0+**; verl 릴리스 핀(≤0.12)과 충돌 → **verl main
  checkout** 사용. 공식 예제 `examples/grpo_trainer/run_qwen3_5_2b_video_fsdp.sh`
  스택 준수: **vllm==0.18.0, transformers@cc7ab9be, torch 2.10, fsdp2,
  `use_remove_padding=False`, `use_torch_compile=False`**
- vLLM SPMD sync rollout은 verl에서 폐기(PR #4411) → rollout은 **AgentLoop**
  (`async_rollout_manager.generate_sequences`)로 수행. AZR의 SPMD 기반 트레이너를
  서브클래싱하지 않는 이유.
- conda env: `videoazr`

## 실행

```bash
conda activate videoazr
bash azr/scripts/train.sh                # 로컬 학습 (0.8B, 1 GPU)
sbatch azr/scripts/jobs/arm_2b.sh 2      # 본 실험 (ARM 2)
pytest                                   # 레포 루트에서: 두 테스트 스위트 전체
python azr/scripts/debug/step_dryrun.py  # GPU 없이 스텝 wiring 검증
```

## 주요 로그 지표

- **Proposer**: `motion/gate_a_rate`·`gate_b_rate`(+`motion/reject/<사유>`),
  `motion/prop_class/<class>`(자유 제안 클래스 분포 — 붕괴 알람),
  `motion/prop_reward_{mean,std,min,max,p50}`, `motion/prop_adv_*`,
  `motion/r_bar_{mean,std,min,max,p50}`, `motion/proposer_zero_cliff_rate`,
  `motion/learnability/<class>`, `motion/knob_entropy_*`, `motion/nearest_dist_*`
- **Solver**: `motion/solve_{mcq,open}_acc`·`_parse_fail`(qtype별),
  `motion/solve_acc/<class>`·`solve_parse_fail/<class>`·`solve_n/<class>`(클래스별),
  `motion/sol_reward_*`·`motion/sol_adv_*`(분포 통계),
  `motion/solve_recent_fraction`(solve 배치 중 직전 스텝 추가분 비율)
- **Shortcut 감시(가중치는 미적용)**: `motion/shortcut_baseline`(위치만으로
  맞히는 정확도 — 떨어져야 하는 곡선), `motion/shortcut_conf_mean`, `motion/mcq_channel_*`
- **Val**: `val/motion_{mcq,open}_acc`(+`val/motion_acc/<class>`),
  `val/motion_lift`(shortcut 대비 초과분)


### Solver MCQ CoT toggle

```bash
# Python arguments (run in the configured training environment):
python -m video_azr.main_video_azr --solver-cot=True actor_rollout_ref.model.path=/path/to/model
python -m video_azr.main_video_azr --solver-cot=False actor_rollout_ref.model.path=/path/to/model

# Separate run names/checkpoint directories for the comparison.
NAME_SUFFIX=-cot bash azr/scripts/jobs/arm_2b.sh 2 --solver-cot=True
NAME_SUFFIX=-direct bash azr/scripts/jobs/arm_2b.sh 2 --solver-cot=False
# The same override can be passed to scripts/train.sh or sbatch job arguments.
```

Only `--solver-cot=True` / `--solver-cot=False` are accepted as Python CoT
flags (case-insensitive values). Bare flags, space-separated values, aliases,
non-boolean values and duplicate flags are rejected. The Python entry point
translates the flag to `motion.solver_cot`; mixing the flag with a Hydra override
of that key is rejected. Existing Hydra configuration remains supported.

`motion.solver_cot` defaults to false. When true, scoring rollouts, solver training,
and trainer validation request 1–3 sentences containing at least one spatial cue
and one temporal cue in `<think>`, followed by one uppercase A–E letter in
`<answer>`. The proposer prompt and open-ended questions are unchanged.
This requests ordinary tagged text; keep `motion.enable_thinking=False` to avoid
changing the shared native-thinking template. Actual output compliance must be
checked on the target model.

CoT mode validates the complete tag envelope and grades only the answer letter.
Missing/duplicate tags, empty thoughts, truncation, or invalid answer contents
produce `parse_fail`. Sentence count and cue quality are instructions, not extra
reward terms. Both modes use the same configured solver reward table (default
correct +1, wrong -0.5, parse_fail -1), proposer reward formula, and advantage
normalization. The direct mode keeps its legacy permissive MCQ parser; format
failure rates may therefore differ even though reward values do not.

The existing outcome advantage applies to all generated response tokens,
including the thought. The response budget remains 512 tokens in both modes;
check truncation before increasing `data.max_response_length`,
`actor_rollout_ref.rollout.response_length`, and the rollout context limit together.
Standalone evaluation entry points are not automatically switched by this trainer
configuration.
