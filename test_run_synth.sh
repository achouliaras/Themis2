#!/bin/bash
# A run of the synthetic teacher's loop (train.py with --reward_learning_frequency > 0): AEGIS pretraining, then the
# training phase on a reward model trained on B-Pref's simulated teacher's labels (SimTeacher, the --teacher_* options),
# retrained every reward_learning_frequency steps on episodes of the current policy, with the pairs of all rounds
# (B-Pref's PrefPPO loop). In its own group (AEGIS_synth/SYNTH_TEST), so that it writes into no other run's folder.
# Run from the repo root: bash test_run_synth.sh (LOG_DIR and SEEDS to change them, e.g. SEEDS="0 1 2").
set -e
LOG_DIR=${LOG_DIR:-./logs}
SEEDS=${SEEDS:-0}

env="BlockedUnlockPickup" # BlockedUnlockPickup DoorKey-8x8
int_rew_source="AEGIS_synth" # the group folder (an AEGIS agent)
group_name="SYNTH_TEST"

# pretraining (as run_RM_test.sh)
pretrain_percentage=0.46
num_processes=8
# reward learning: B-Pref's PrefPPO frequency of feedback (32,000 steps), as whole rollouts (8 envs x 512 steps)
reward_learning_frequency=32768
episode_num=64    # episodes per round, which the teacher's queries pair
pair_num=64       # queries per round (B-Pref's queries per session)
max_feedback=640  # the run's budget of queries (B-Pref's maximum budget)
sampling_strategy="Entropy" # Uniform Entropy KCenter KCenterEntropy (Disagreement needs --rm_member_loss=1)
# the teacher: B-Pref's Oracle but for the fixed equal threshold (0.01, as with equal clips); its other teachers:
# Stoc teacher_beta=1, Mistake teacher_eps_mistake=0.1, Skip teacher_eps_skip=0.1, Equal teacher_eps_equal=0.1,
# Myopic teacher_gamma=0.9
# queries: whole episodes (0); teacher_episode_length: their first steps; teacher_segment_length: B-Pref's random
# segments (50 or 25). An exact B-Pref Oracle: teacher_thres_equal=0, teacher_tie=first (its code), teacher_segment_length=50
teacher_episode_length=0
teacher_segment_length=0
teacher_tie="equal"
kcenter_features="mean" # states: B-Pref's concatenated states (needs one of the two lengths)
teacher_beta=-1
teacher_gamma=1
teacher_eps_mistake=0
teacher_eps_skip=0
teacher_eps_equal=0
teacher_thres_equal=0.01
# training: the reward model's raw reward x rm_rew_coef in place of the environment reward (as the locked RM config)
total_steps=1_000_000
rm_rew_coef=0.1
int_rew_momentum=0.9
rnd_err_norm=1
int_rew_coef=1e-2

for seed in $SEEDS; do
    PYTHONPATH=./ python3 src/train.py \
            --log_dir=$LOG_DIR \
            --group_name=$group_name \
            --run_id=$seed \
            --num_processes=$num_processes \
            --total_steps=$total_steps \
            --pretrain_percentage=$pretrain_percentage \
            --int_rew_source=$int_rew_source \
            --env_source=minigrid \
            --game_name=$env \
            --features_dim=64 \
            --model_features_dim=64 \
            --latents_dim=128 \
            --model_latents_dim=128 \
            --int_rew_coef=$int_rew_coef \
            --int_rew_momentum=$int_rew_momentum \
            --rnd_err_norm=$rnd_err_norm \
            --reward_learning_frequency=$reward_learning_frequency \
            --episode_num=$episode_num \
            --pair_num=$pair_num \
            --max_feedback=$max_feedback \
            --sampling_strategy=$sampling_strategy \
            --kcenter_features=$kcenter_features \
            --teacher_episode_length=$teacher_episode_length \
            --teacher_segment_length=$teacher_segment_length \
            --teacher_tie=$teacher_tie \
            --teacher_beta=$teacher_beta \
            --teacher_gamma=$teacher_gamma \
            --teacher_eps_mistake=$teacher_eps_mistake \
            --teacher_eps_skip=$teacher_eps_skip \
            --teacher_eps_equal=$teacher_eps_equal \
            --teacher_thres_equal=$teacher_thres_equal \
            --rm_rew_coef=$rm_rew_coef \
            --rm_rew_norm=0
done
