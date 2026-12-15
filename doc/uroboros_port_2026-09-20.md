# uroboros 접목 기록 (2026-09-20)

taesoo270 의 `uroboros`(`/data/taesoo270/project/MPU/uroboros`, 커밋 e229fa7)에서 유용한 부분을
**외과적으로** 가져왔다. 학습 파이프라인의 틀(`_motion_step` 7단계, config 원장, train.sh 단일
진입점)은 그대로고, 각 항목은 config 기본값에서 접목 이전 동작과 같다. 가져온 코드는 원문에
가깝게 두고 파일 머리말·docstring 에 `출처: uroboros ...` 를 남겼다.

uroboros 가 무엇인지: 우리 레포(2026-08-16, d5d5ec5)의 motion 세계·ARM-2 와 mreraser 의
videomaze-azr 를 한 트레이너 위에 다시 세운 코드베이스다. 스택은 pip verl 0.8.0 / vllm 0.12 /
torch 2.9 인데, 우리 벤더 verl main(0.9.0.dev) 에 그쪽 엔진 코드가 기대는 API 가 전부 있어
(wake/sleep replicas, `left_right_2_no_padding`, `SingleTurnAgentLoop`, `agent_loop_config_path`,
`get_fsdp_full_state_dict`, `fsdp2_load_full_state_dict`, 서버측 요청별 `max_tokens`) 엔진 계층도
거의 그대로 옮길 수 있었다.

## 가져온 것

| 항목 | 우리 쪽 위치 | 켜는 법 | 기본값 = 이전 동작인가 |
|---|---|---|---|
| 배치 트림 + 결합 전 패딩 정렬 | `generation.trim/trim_and_report`, `updates.pad_align` | `motion.trim_batches` (기본 true) | 수치상 동일(패딩 위치는 attention_mask 0). 폭만 줄어 log-prob·backward 가 싸진다. `false` 는 A/B 대조용 |
| 역할별 응답 상한 + `length_exceeded` 채점 | `agent_loop.py`, `configs/agent_loop.yaml`, `generation.role_cap/response_lengths`, `environment.grade_with_cap` | `motion.solver_max_answer_tokens=32`, `motion.propose_max_tokens=N` | 0 = 끔 (그대로). 켜면 main 이 `rollout.agent.agent_loop_config_path` 를 채운다 |
| 런 중 어댑터 저장/주입 | `worker.py` (`export_adapter`/`import_adapter`), `trainer._export_adapter` | `motion.adapter_every=N` | 0 = 끔. 산출물 경로·형식은 `checkpoints_to_adapters.sh` 와 같다 |
| 버퍼의 held-out 키 거부 | `buffer.MotionBufferActor(excluded_shas=)`, `validation.heldout_shas` | `motion.exclude_heldout_from_buffer` (기본 true) | 충돌이 관측된 적이 없어 켜도 같다. 충돌 수는 `motion/heldout_hits` |
| 토큰 예산 감시선 | `generation.trim_and_report` | `motion.token_budget={propose:{prompt,response},solve:{...}}` | null = 감시 안 함 |

지표 추가: `motion/tokens/{role}/{prompt,response,kept_fraction}`, `motion/tokens_over_budget/{role}`,
`motion/solve_length_exceeded`, `motion/heldout_hits`. 보상표에 `solver_reward.length_exceeded: -0.5`.

## 의도적으로 가져오지 않은 것

- **버퍼 `answer_stats`·`ref_stratify`.** uroboros 에서는 답 축(BOOLEAN True 99% 같은 쏠림)을
  재고 서로 다른 답 하나씩 참조를 뽑는 장치다. motion 세계는 버킷이 곧 답(5 클래스)이라
  칸 안의 답 다양성은 항상 1 이다 — 우리 쪽의 대응물은 이미 있는 `reference_sampling.semantic_uniform`.
- **PIL 프레임 직접 입력(`FramesDataset`).** PNG 를 거치지 않고 실제 타임라인(10 fps, 40프레임 중
  8장)의 `<t seconds>` 를 프롬프트에 넣는 것. 모델 입력(타임스탬프 토큰)이 바뀌어 지금까지의
  모든 런과 비교가 끊기고, 우리 `cached_vision.py` 가 경로 키로 캐시해 함께 다시 설계해야 한다.
  opt-in 으로 넣으려면 `motion.frame_input=pil` 축을 새로 여는 별도 작업.
- **훅 1·2·4.** 훅 4(균일 배치 position_ids)는 우리가 이미 `uniform_batch_workaround` 로 갖고 있고,
  훅 2(flash_attn 대체)는 우리 verl 이 `_bert_padding_fallback` 을 내장한다. 훅 1(import 순서
  SIGSEGV)은 우리 스택에서 관측된 적이 없다.
- **훅 3(patch_embed conv3d → linear).** sm_86 에서 half-precision conv3d 가 클립당 35초를 먹는다는
  실측이 uroboros 스택(torch 2.9)의 것이다. 우리 transformers 5.5.3 도 conv3d 를 쓰므로 적용은
  가능하지만 torch 2.10 에서 재측정한 뒤 넣는다.
- **Environment Protocol / config 번역 계층 / 기하 계산기 / 산출물 재설계.** 틀을 바꾸는 것이라
  외과적 접목 범위 밖(사용자 결정 2026-09-20).

## 검증

- CPU: `pytest azr/tests/test_uroboros_port.py` (트림·정렬 불변식, 상한 루프, 채점, 버퍼 거부,
  어댑터 키 규약이 `extract_verl_lora_adapter.py` 와 같은지). 전체 스위트와 `debug/step_dryrun.py` 통과.
- GPU: `sbatch azr/scripts/smoke/uroboros_port_smoke.sh` — ARM 2 2스텝. 볼 것은 스크립트 머리말.
  **트림이 실제 old_log_prob·update 를 통과하는지는 여기서만 확인된다** (스텝 1 `joint/actor/ppo_kl ≈ 0`).

## 기본값 (2026-09-20 저녁 이후)

`azr/scripts/train.sh`가 모든 런에 `motion.solver_max_answer_tokens=32`(solver CoT 런은 256), `motion.adapter_every=10`,
`motion.token_budget={propose:{prompt:2048,response:512},solve:{prompt:2304,response:<상한>}}`을 호출자 override 앞에
끼워 넣는다(`PORTED=1` 기본). 트림과 held-out 거부는 yaml 기본값으로 이미 켜져 있다. 서명에 들어가므로 접목 이전
폴더에 이어 돌릴 때와 접목 이전 대조 런은 `PORTED=0`. `SOLVER_MAX_ANSWER_TOKENS`, `ADAPTER_EVERY`로 값을 바꾼다.

## 되돌리기

전부 config 한 줄이다: `motion.trim_batches=false`, `motion.solver_max_answer_tokens=0`,
`motion.adapter_every=0`, `motion.exclude_heldout_from_buffer=false`. 코드 삭제 없이 접목 이전과 같아진다.
