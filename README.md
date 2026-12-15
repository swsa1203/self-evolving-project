# ZEST: Zero-Data Self-Play for Temporal Understanding in VideoLLMs

**자기주도적 문제 생성과 강화학습을 통한 비디오 언어 모델의 운동 이해 향상**
김수아, 최진우 · 경희대학교 컴퓨터공학부

하나의 VideoLLM이 proposer와 solver를 겸하는 zero-data self-play 프레임워크다. Proposer는 미리 정의된
generation space 안에서 비디오 configuration(motion class, 속도, 물체 크기, 시작 위치, foreground,
background)을 고르고, 결정론적 환경이 이를 비디오와 오지선다 질문으로 바꾼다. 정답은 렌더링 결과가 아니라
configuration에서 계산되므로 사람의 annotation이 필요 없다. Solver는 답의 정답 여부로, proposer는 현재
solver에게 어렵지만 풀 수 있는 task를 만들 때 보상을 받는다.

## 결과

Qwen3-VL-2B-Instruct에서 supervised fine-tuning 없이 500 self-play step 학습한 결과다.

| MoDirect-SynBench | Avg. | P-Syn | C-Syn | P-Real | C-Real |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | 36.20 | 47.22 | 36.80 | 31.37 | 29.43 |
| + MoDirect-INST | 91.17 | 99.97 | 99.17 | 83.95 | 81.58 |
| + ZEST | **94.97** | 98.10 | 93.35 | **96.72** | **91.73** |

| Benchmark | Task | Qwen3-VL-2B | + MoDirect-INST | + ZEST |
|---|---|---:|---:|---:|
| TOMATO | Overall | 28.91 | 26.82 | **33.69** |
| MVBench | Overall | **61.00** | 58.37 | 59.40 |
| MVBench | Moving Direction | 32.50 | 32.00 | **59.00** |

## 구성

| 위치 | 무엇 |
|---|---|
| `motionworld/` | 생성기. configuration(JSON) → 결정적 합성 비디오 + 질문 + 정답. torch 없이 돈다. 설명은 `doc/generator/` |
| `azr/video_azr/` | self-play 트레이너. verl PPO 위의 propose/solve 스텝, 클래스별 buffer와 advantage 정규화 |
| `azr/verl/` | 벤더 verl 체크아웃(고정 커밋 `azr/verl_commit.txt`) |
| `azr/scripts/` | 학습·평가·점검 스크립트. 재현 명령은 `azr/scripts/README.md` |
| `assets/` | 실제 물체 cutout과 실제 이미지 background, train/eval 분리 |
| `doc/` | 설계 근거와 운영 문서. 클래스 조건화 도입 근거는 `doc/result_analysis/2026-08-09_arm_results.md` |

## 재현

```bash
bash azr/scripts/ops/setup_conda_envs.sh --with-eval   # 학습 env videoazr, 평가 env qwen3vl
mkdir -p logs && sbatch azr/scripts/jobs/zest.sh        # 본 실험: GPU 8장, 500 step
```

학습 설정은 `azr/scripts/jobs/zest.sh` 머리말에 정리돼 있다. 클래스 조건화, 클래스별 buffer, 역할-클래스별
reward 정규화, 채점 rollout K=8, reference 6개, batch 160, PPO mini-batch 80, lr 1e-5, LoRA rank 16 / α 32
(LLM과 projector)다. 10 step마다 checkpoint와 LoRA 어댑터를 저장하고, held-out 40 클립을 10번씩 질의해
평가한다. 어댑터로 벤치마크를 평가하는 명령과 경로 환경변수는 `azr/scripts/README.md`에 있다.

## 테스트

```bash
pytest                                        # 저장소 루트에서. torch 없는 환경에서는 트레이너 테스트를 건너뛴다
python azr/scripts/debug/step_dryrun.py       # GPU 없이 학습 스텝 배선 검증 (학습 env 필요)
```

작업 전에 읽을 결정·함정·죽은 경로는 `DEVELOPMENT.md`에 있다.

## Acknowledgment

This research was supported by the MSIT (Ministry of Science and ICT), Korea, under the National Program for
Excellence in SW (2023-0-00042) supervised by the IITP (Institute of Information & Communications Technology
Planning & Evaluation) in 2026.
