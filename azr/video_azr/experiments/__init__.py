"""실험 플래그가 켜져야만 도는 모듈 — 코어(`video_azr/*.py`)와 갈라 둔다 (2026-09-20).

한 스텝의 기본 경로(trainer → generation/updates/seeding/validation → environment/buffer/rewards/advantage)는
이 패키지를 몰라도 돈다. 여기 것들은 특정 실험(ARM2 프롬프트 비교, bias-compass, solver-only PPO replay,
역할별 gradient 진단, solver CoT 의 prefill 시도)이 켜질 때만 import 된다.

    feedback.py               ARM2 프롬프트 비교의 피드백 arm (motion.prompt_arm != original)
    sham.py                   bias-compass 의 coherent-sham 피드백 치환 (motion.sham_feedback_permutation)
    solver_replay.py          Chronological Solver-Only PPO Replay (motion.solver_replay_records)
    gradient_diagnostics*.py  역할별 gradient 진단 워커·실행·플롯 (motion.gradient_diagnostics)
    chat_template.py          assistant prefill 용 chat template 패치 — 잡 213257 뒤 트레이너가 쓰지 않는다(테스트만)

균일 배치 position_ids 워크어라운드는 원래 solver_replay 에 있었지만 joint 경로가 기본으로 쓰므로
코어 `video_azr/verl_patches.py` 로 옮겼고, 체크포인트 스케줄 `should_save` 도 같은 이유로 `trainer.should_save_checkpoint` 가 본체다.

예외 둘: trainer 는 `feedback`(prompt_arm 검증)과 `sham`(permutation 해석)을 시작 시 import 한다 -- config 검증이
실험 플래그 값과 무관하게 돌아야 하기 때문이다. 나머지는 플래그가 켜질 때만 import 된다.
"""
