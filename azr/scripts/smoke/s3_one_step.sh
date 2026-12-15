#!/usr/bin/env bash
# S3: one full Video-AZR training step, tiny sizes.
# propose(2) -> gates -> render -> solve(2x(2+1)=6 rows) -> grade -> r_bar
# -> advantages -> 2x update_actor. Passes if the step completes without NaN.
set -xeuo pipefail

SMOKE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "${SMOKE_DIR}/../train.sh" \
    data.train_batch_size=2 \
    motion.n_mcq_rollouts=2 \
    motion.seed_buffer_factor=2 \
    motion.val_specs=4 \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    trainer.total_training_steps=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    trainer.logger='["console"]' \
    trainer.experiment_name=s3-smoke \
    "$@"
