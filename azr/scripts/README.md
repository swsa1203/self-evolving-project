# azr/scripts — 무엇을 어디서 돌리나

한 줄 규칙: **학습은 `jobs/`, 평가는 `eval/`, 확인은 `smoke/`·`debug/`, 살림은 `ops/`, 분석 헬퍼는 `lib/`.**
`train.sh`는 모든 학습 런처가 감싸는 원장이고 `env.sh`는 PYTHONPATH를 조립하는 유일한 곳이다.

런처가 `train.sh`에 넘기는 hydra override 문자열이 그대로 체크포인트 폴더의 `experiment_signature.txt`가 된다.
그 문자열을 한 글자라도 바꾸면 기존 폴더에 resume이 막힌다(`ALLOW_DIFFERENT_ARGS=1`은 의도적일 때만).

## 보고서 재현

| 단계 | 명령 | 한 문장 |
|---|---|---|
| 환경 | `bash azr/scripts/ops/setup_conda_envs.sh --with-eval` | 학습 env `videoazr`와 평가 env `qwen3vl`을 만든다. 둘은 합칠 수 없다. |
| 학습 | `mkdir -p logs && sbatch azr/scripts/jobs/zest.sh` | 보고서 IV.1의 본 실험. GPU 8장 단일 노드, 500 step. 저장소 루트에서 던진다. |
| 이어 돌리기 | `TOTAL_STEPS=600 sbatch azr/scripts/jobs/zest.sh` | `resume_mode=auto`가 마지막 체크포인트를 읽는다. GPU 수와 `NAME_SUFFIX`는 바꾸지 않는다. |
| 어댑터 | 학습 중 `<ckpt>/adapters/checkpoint-step-NNNNNN/`에 10 step마다 저장된다 | 옛 FSDP 샤드는 `sbatch azr/scripts/eval/ckpt_to_adapters.sh`로 같은 형식으로 바꾼다. |
| 벤치마크 | `ADAPTERS="zest=<adapter_dir>" BENCHMARK=<B> CKPT=<base> sbatch azr/scripts/eval/eval_multi_adapter.sh` | MoDirect-SynBench 등 하네스 벤치마크 하나에 어댑터 여러 개를 순서대로 평가한다. |
| 취합 | `python3 azr/scripts/eval/collect_r2r.py --benchmark <B> --tags <TAG>` | 하네스 summary들을 표 하나로 모은다. |

경로는 환경변수로 덮는다. 기본값은 원래 클러스터의 경로다.

| 변수 | 뜻 |
|---|---|
| `VIDEOAZR_ROOT` | 저장소 루트. 기본은 `sbatch`를 던진 디렉토리 |
| `VIDEOAZR_ENV` | 학습 conda env 디렉토리 |
| `MODEL_PATH` | Qwen3-VL-2B-Instruct 스냅샷 |
| `EVAL_CONDA_ENV`, `CONDA_BIN_DIR`, `HARNESS` | 평가 env, conda 실행 파일 위치, 평가 하네스 사본 |
| `NETRC` | wandb 자격증명. 없으면 offline으로 기록한다 |

## 그 밖의 명령

| 하려는 것 | 명령 | 한 문장 |
|---|---|---|
| ARM 0/1/2 설계 비교 | `sbatch azr/scripts/jobs/arm_2b.sh {0\|1\|2}` | 클래스 조건화를 도입한 근거 실험(`doc/result_analysis/2026-08-09_arm_results.md`). `zest.sh`도 이 런처를 감싼다. |
| 접목분 끄기 | `PORTED=0 sbatch …` | `train.sh`가 넣는 solver 응답 상한·어댑터 저장·토큰 감시선을 끈다. 서명에 들어가므로 옛 폴더 resume 용이다. |
| GPU 스모크 | `sbatch azr/scripts/smoke/uroboros_port_smoke.sh` | ARM 2 설정 2 step. 스텝 1 `ppo_kl≈0`, 어댑터 저장, 트림 지표를 본다. |
| GPU 없는 드라이런 | `python azr/scripts/debug/step_dryrun.py` | `_motion_step` 배선만 실제 코드로 돈다. 트레이너를 고쳤으면 커밋 전에 반드시. |
| 디버거 붙이기 | `STEPS=5 CUDA_VISIBLE_DEVICES=0 bash azr/scripts/debug/arm_debug.sh 2` | VS Code F5가 이걸 부른다. `doc/debugging_arm_pipeline.md`. |
| 체크포인트 하나 평가 | `CKPTS_DIR=… STEP=… TAG=… BENCHMARK=… sbatch azr/scripts/eval/eval_at_step.sh` | 병합(CPU) → 평가(GPU 4). |
| 감시자 | `WATCH_JID=<jid> WATCH_SUBMIT='<재제출 명령>' MAX_RESTARTS=8 sbatch azr/scripts/ops/watchdog.sh` | 죽으면 같은 명령으로 재제출한다. |
| wandb | `python azr/scripts/ops/wandb_dump.py --list` | 로그인 없이 로컬 기록을 표로 읽는다. |

## 폴더

| 폴더 | 안에 있는 것 |
|---|---|
| `train.sh`, `env.sh` | 원장 런처(서명 가드·run_info)와 PYTHONPATH 조립. 다른 어디서도 `python -m video_azr.main_video_azr`를 직접 부르지 않는다. |
| `jobs/` | `zest.sh`(보고서 본 실험), `arm_2b.sh`(ARM 0/1/2). |
| `eval/` | 체크포인트 → 어댑터(`extract_verl_lora_adapter.py`, `checkpoints_to_adapters.sh`, `ckpt_to_adapters.sh`) → 병합(`merge_lora_to_hf.sh`) → 벤치마크(`eval_modirect.sh`, `eval_at_step.sh`, `eval_multi_adapter.sh`, `val_lowleak_zeroshot.sh`) → 취합(`collect_r2r.py`, `confusion_matrix.py`). 하네스 미러 `setup_eval_harness.sh`, held-out 세트 생성 `build_eval_specs.py`. |
| `smoke/` | GPU 1~2 step 확인: `uroboros_port_smoke.sh`, `s3_one_step.sh`, `s1_vllm_multimodal.py`, 그리고 배치 크기 결정에 쓴 `class_batch_sweep.sh`, `fused_kernel_ab.sh`. |
| `debug/` | GPU 없는 배선 검증(`step_dryrun.py`), 디버거 부착(`arm_debug.sh`, `full_step_debug.sh`), 모듈 단독 확인(`{buffer,gate,advantage}_check.py`, `render_spec.py`), `cgroup_watch.sh`, 균일 배치 log-prob A/B. |
| `ops/` | `setup_conda_envs.sh`, `watchdog.sh`, `wandb_live_sync.sh`, `wandb_dump.py`, `download_hf_model.sh`, 런 산출물 압축·회수(`pack_run_artifacts.sh`, `pull_run_artifacts.sh`). |
| `lib/` | curriculum 로그 분석(`curriculum_report.py`, `curriculum_heatmap.py`). |

## 바꾸면 안 되는 것

- `jobs/*.sh`가 `train.sh`에 넘기는 override 문자열, `MODEL_PATH`·`LORA_RANK`·`LORA_ALPHA` 기본값. 서명이 바뀐다.
- `eval_modirect.sh`, `eval_at_step.sh` 파일명. 로컬 편집 가드 훅이 이 파일명으로 vll7 제출을 막는다.
- `debug/_bootstrap.py`, `smoke/_bootstrap.py`의 위치(깊이). `parents[2]`가 `azr/`여야 한다.
