# 2026-09-26 학습 루프 효율성 점검과 적용한 변경

브랜치 `videoazr-advantage`. 질문은 "forward·디코딩·샘플링·검증·체크포인트 중 직렬로 짜였거나 VRAM 을 올렸다 내렸다 하는
곳이 있는가, GPU 유틸과 VRAM 을 결과에 영향 없이 더 뽑을 수 있는가"였다. `azr/video_azr/` 의 생성·렌더·검증·log-prob·update·
저장 경로와 그것이 벤더 verl 안에서 무엇을 부르는지를 읽고, 이 체크아웃의 CoT 런 213766 로그(vll6, 8 GPU, 24스텝)와 동료
체크아웃의 속도 실험 기록(`/data/lwi2765/.../doc/2026-09-25_pipeline_speedups.md`, `2026-09-26_affinity_routing.md`,
`logs/ab_2026-09-26_routing/summary.txt`)에서 구간별 시간을 모았다.

## 1. 결론

GPU 유틸이 낮은 이유는 VRAM 도 학습 쪽도 아니다. **GPU 가 CPU 전처리를 기다린다.** 한 스텝 약 394 s 중 채점 생성(gen/score)이
221 s(56%)인데, 그 단계에서 vLLM 복제본 8개가 행별 비디오 전처리를 하는 AgentLoopWorker **2개**에 묶여 있다. 학습 쪽(old/ref
log-prob, update, weight sync)은 합쳐 74 s(19%)다.

| 구간 (213766, 8 GPU, num_workers=2) | 초 |
|---|---|
| gen/score (1224행) | 221 |
| update_actor/joint | 31 |
| gen/solve | 30 |
| render_score | 28 |
| old_log_prob + ref (propose+solve) | 40 |
| gen/propose | 9 |
| 제안 파싱·검증 (드라이버, 직렬) | 9 |
| no-op 인 wake/sleep 타이머 안에서 새는 시간 | 18 |
| update_weights | 3 |
| **스텝** | **394** |
| 검증 + 저장 (10스텝마다) | ~197 |

VRAM: vLLM 이 `gpu_memory_utilization=0.45` 로 10.6 GB 를 상주 점유하고, FSDP 는 스텝 중 약 70 s 동안만 7~8.5 GB 를 쓴다.
생성 중에는 `param_offload` 로 파라미터가 CPU 에 있어 카드에 11~12 GB 만 보인다. KV 풀은 500~2300 토큰 프롬프트에 32~256 토큰
출력이라 거의 비어 있다. **VRAM 은 병목이 아니라 올려도 빨라지지 않는다.**

## 2. 질문한 항목의 답

| 의심 | 실제 |
|---|---|
| forward 를 for 문으로 하나씩 | 없다. 역할별 generate 한 번(`trainer.py`: propose/score/solve 각 1회, 검증 1회). log-prob 도 배치, update 는 mini 80·micro 10/16 이라 rank 당 micro 1개 — gradient accumulation 이 남아 있지 않다 |
| 디코딩을 하나씩 | `tokenizer.decode` 를 행별로 돌리지만 최대 1280개 짧은 시퀀스라 1 s 미만. `batch_decode` 는 장식 |
| VRAM 을 올렸다 내렸다 | 아니다. `FREE_CACHE_ENGINE=False` 라 vLLM 상주, `sleep_replicas`/`ensure_awake` 는 즉시 반환(실측 0.0001 s). 가중치는 스텝당 1회 3 s. 단 actor `param_offload: true` 로 FSDP 파라미터가 스텝당 6~7회 CPU↔GPU 를 오간다 |
| heldout 검증 | 생성은 1회지만 **200개 클립을 매 검증마다 직렬로 다시 렌더**한다(`validation.py`; 렌더 캐시 폴더가 4스텝 뒤 삭제됨). 검증 1회 ~170 s 중 렌더 166 s |
| 체크포인트 | 샤드 저장이라 gather 없음, 13~15 s. 어댑터 저장은 전체 파라미터를 rank 0 로 1회 모으지만 10스텝마다라 스텝당 1~2 s |
| 채점 8회를 하나씩 | 아니다. 제안당 8행을 만들어 **한 번의** generate 로 보낸다(verl 의 `rollout.n` 도 같은 방식) |
| Ray 왕복·덤프 | `_motion_step` 안 `ray.get` 약 8회, 합쳐 0.5 s 미만. 샘플 덤프는 `sample_responses=0` 이라 꺼져 있음 |

## 3. 적용한 변경 (2026-09-26, 사용자 결정)

`azr/experiments/2026-09-26_advantage_modes/run_arm2_adv.sh` 에만 넣었다. 7개 런 전부 동일하므로 비교 조건은 그대로다.
`arm_2b.sh` 는 손대지 않았다.

| 설정 | 전 → 후 | 근거 | 결과 영향 |
|---|---|---|---|
| `actor_rollout_ref.rollout.agent.num_workers` | 2 → 16 | AgentLoopWorker 안에서 행마다 PNG 8장 디코드 + HF 프로세서 2회가 동기로 돈다(`agent_loop.py:406, 809`, `rl_dataset.py:508`). 동료의 같은 8 GPU 런: 워커 2개 잡 201832/201834/201839/201864 gen/score 193~234 s, 워커 16개 잡 201883/201884/202574/213136 gen/score 45~47 s, 스텝 ~350 → ~150 s | 프롬프트·샘플링 파라미터 동일. vLLM 배치 구성이 달라져 비트 동일은 아님(같은 분포). `full_determinism=false` 라 원래 런 간 비트 재현은 안 됨 |
| `ray_kwargs.ray_init.object_store_memory` | 8 GB → 32 GB | 213766 이 24스텝에 524 GB spill(스텝당 ~22 GB, 1 GB/s 쓰기). 배치마다 비디오 `multi_modal_inputs` 가 통째로 전송되고 solve 서브배치는 스텝당 3회 나간다 | 전송만 바뀜. 동일 |
| `#SBATCH --mem` | 280G → 300G | 스토어가 24 GB 커짐. 32 GB 스토어를 쓰는 8장 런처(arm2_prompt.sh, arm2_3.sh)가 300G. 5 GPU cgroup 피크 실측 236 GiB | — |

기대: 스텝 ~394 s → ~150 s (동료 8 GPU 실측 기준; 이 런처로는 아직 재지 않았다). 100스텝이면 약 11시간 → 4~5시간.
`compare_resolved_configs.py` 가 두 값을 7개 설정 공통 불변 조건으로 단언한다.

## 3b. 코드 변경 두 가지 (2026-09-26, 스모크 검증 후 적용)

| 변경 | 파일 | 스위치 | 확인 |
|---|---|---|---|
| held-out 검증 프레임을 한 번만, 병렬로 그려 보관 | `environment.py` `render(persistent=)`, `trainer.py` `_render_many(persistent=)`, `validation.py` | `motion.val_render_cache` (yaml 기본 false, 런처 SPEEDUPS=1 이 켬) | 단위 테스트(픽셀 바이트 동일, cleanup 생존) + 스모크 4개 |
| 제안 검사(gate A+B)를 16스레드로 | `trainer.py` `_motion_step` | `motion.parse_workers` (기본 0) | 단위 테스트(직렬=병렬, 40행) + 스모크 |

스모크(각 3스텝, 4 GPU, 시작 전 + 스텝 2 검증):

| 잡 | 설정 | 노드 | 시작 전 val acc | 비고 |
|---|---|---|---|---|
| 216725 | 켬 | vll2 | 0.271 | held-out PNG 1600장이 216726 과 바이트 동일 |
| 216726 | 끔 | vll1 | 0.268 | |
| 216727 | 끔 | vll2 | — | 검증 전 드라이버 actor 사망(worker exit, 244 GB 노드; 기존 코드 경로). 노드 문제로 판단 |
| 216728 | 켬 | vll1 | 0.269 | 같은 노드에서 끔(216726)과 1000행 중 1행 차이 |

같은 설정끼리도 노드가 다르면 2행(0.271 vs 0.269) 차이가 나므로 켬/끔 1행 차이는 런 간 노이즈 안이다. 프레임 바이트 동일이 결정적 근거.
시간(vll1, 같은 노드): 잡 시작→스텝 1 시작 6분 48초 → 4분 20초(시작 전 검증 렌더 병렬화), 파싱 7~8초 → 1초.
스텝 2 검증은 양쪽 모두 캐시 적중(청소 규칙이 4스텝 뒤라)이라 45초 안팎으로 같다 -- 본 런에서는 스텝 10 이후 검증에서 차이가 난다.

## 4. 남은 후보 (적용하지 않음)

값이 확실한 것부터. 전부 결과 무영향이거나 수치 동등이다.

1. ~~검증 렌더 병렬화 + 영구 캐시~~ → §3b 에서 적용. `validation.py:50-51` 의 직렬 `env.render` 를
   `_render_many` 스레드풀로 바꾸고, `cleanup_renders` 가 지우지 않는 폴더에 둔다. 동료가 같은 수정(`render_persistent`/`val_cache`)
   으로 PNG 200/200 바이트 동일을 확인. 참고로 heldout 세트는 `eval_specs_indist_heldout_assets.json` 200 spec 이라 5회전이면 1000행이다
   (arm_2b.sh 주석의 "40×5=200" 은 옛 `eval_specs.json` 기준).
2. **비전 전처리 캐시** `data.custom_cls.path=.../video_azr/cached_vision.py name=CachedVisionRLHFDataset` (스텝 5~6 s). 같은 클립 8행이
   PNG 를 8번 디코드하는 것을 막고 디코드를 executor 로 뺀다. `test_cached_vision.py` 가 텐서 동일을 고정. 동료 A/B 216543 vs 216602.
3. ~~제안 파싱 병렬화~~ → §3b 에서 적용. `trainer.py:677-683` 의 `parse_and_validate` 160회가 드라이버 직렬, 97% 가 `_check_contrast` 의
   배경 텍스처 렌더. 시드를 명시적으로 넘기므로 `ThreadPoolExecutor.map` 으로 순서 유지하면 동일.
4. **wake/sleep 타이머 안의 18 s**. 함수는 no-op 인데 wake/score·solve 6 s, propose 3.6 s, sleep 2.3 s 가 잡힌다. GC gen-2 정지 또는
   GIL 경합 의심(가설). `gc.callbacks` 나 `py-spy dump` 로 먼저 측정.
5. **`actor.fsdp_config.param_offload=false`** (2~5 s, 비트 동일). rank 당 1.1~1.7 GB 상주 추가, 24 GB 카드에 들어감(vLLM 10.6 + FSDP 피크 8.5 + 1.7).
6. **`motion.render_workers=32`** (render_score 28 → ~20 s). 스레드 스케일 실측 16개 10.6×, 32개 14.6× (`2026-08-08_batch_sweep.md:242-247`).
7. **joint update 의 rank 불균형** (update 의 10~15%, 3~5 s). 연결 배치 `[propose 160; solve 160]` 를 rank 별로 연속 분할해 어떤 rank 는
   텍스트만, 어떤 rank 는 비디오만 받고 FSDP 집합통신이 느린 rank 에 맞춘다. mini batch 행 집합은 그대로 두고 rank 배치만 섞으면
   수치 동등(감산 순서만 변함). `updates.update_joint` 코드 수정.
8. **`checkpoint.save_lora_only=True`** (스텝당 ~1 s). 지금은 동결된 fp32 베이스 8.6 GB 까지 샤드로 저장. 로더가 LoRA-only 를 자동 감지.
   `merge_lora_to_hf.sh` 등 후처리가 베이스 키를 기대하지 않는지 확인 필요.

## 5. 손대지 말 것

- **micro batch / `use_dynamic_bsz`**: update 는 이미 rank 당 micro 1개. log-prob 은 5 GPU 에서 micro 32 로 올리면 forward 4회가 줄지만
  micro 마다 자기 최대 길이로 재패딩되어 log-prob 이 미세하게 변한다(`2026-09-07_uniform_batch_position_ids_ab.md` 조건 C: 평균 0.006 nat).
  dynamic 배치는 기본 토큰 예산 16384 가 16×2300 보다 작아 오히려 micro 가 늘어난다.
- **propose/solve log-prob 패스 병합**: 드라이버가 패딩을 전부 제거하고 micro 마다 재패딩하므로 패딩 이득이 없고, rank 불균형만 생긴다.
  old 와 ref 는 어댑터 on/off 라 합칠 수 없고, old 는 4 optimizer step 이라 생략도 불가.
- **채점을 vLLM `n=8` 로**: 난수 흐름이 바뀐다. affinity routing(8행을 한 복제본으로)도 실측 무이득(45.6 vs 47.5 s).
- **`gpu_memory_utilization`, `enforce_eager=False`, `max_num_batched_tokens`**: KV 풀이 남아돌아 지금은 효과가 없고, vLLM 스케줄링이 바뀐다.
  num_workers 를 고친 뒤에 재야 의미가 있다.
- **`balance_batch`**: mini batch 구성이 바뀐다. **`use_remove_padding`**: flash-attn 이 없어 불가. **`use_liger`**: 미설치.
  **entropy chunking**: fused kernel 이라 무의미. **gradient checkpointing**: 꺼면 활성화 ~70 GB.

## 6. 주의

- `train.sh` 의 서명 가드는 hydra 인자 전체를 보므로, 기존 폴더에 이 override 를 더하면 resume 이 거부된다(`ALLOW_DIFFERENT_ARGS=1`).
  이번 캠페인은 새 폴더라 해당 없음.
- 5 GPU 와 8 GPU 는 rank 분할이 달라 같은 결과를 내지 않는다(`shuffle=false`, 연속 분할). 캠페인 안에서 GPU 수를 섞지 말 것.
- 노드 차이: FSDP update 가 vll3(3090)에서 vll5 보다 4배 느렸던 기록이 있다(`arm2_3.sh:72-76`). **2026-09-26 의 7개 런에서는 반대**였다:
  vll3 스텝당 96~99 s, vll6(4090) 154~175 s, update_actor 는 두 노드 같고 프레임을 만지는 단계만 2배. 원인은 vll6 의 메모리 쪽
  (memcpy 1.7 대 5.8 GB/s, 16스레드 PNG 디코드 무스케일, NUMA 4노드 여유 5~18 GB). 측정과 벤치는
  `azr/experiments/2026-09-26_advantage_modes/README.md` "노드 속도" 절과 `/data/sooa/tmp_probe/`.
