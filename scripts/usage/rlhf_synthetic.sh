#!/bin/bash
# Example: RLHF with a synthetic teacher in one process (src/train.py with --reward_learning_frequency > 0). The agent
# pretrains with AEGIS, then trains on a reward model's reward. Every REWARD_LEARNING_FREQUENCY steps the agent plays
# EPISODE_NUM episodes, B-Pref's simulated teacher labels PAIR_NUM pairs of them from the true reward, and the reward
# model trains on the pairs of all rounds, until MAX_FEEDBACK queries are spent (B-Pref's PrefPPO loop).
#
#   scripts/usage/rlhf_synthetic.sh                      BlockedUnlockPickup, seed 0
#   GAME_NAME=DoorKey-8x8 TOTAL_STEPS=500_000 SEEDS="0 1 2" scripts/usage/rlhf_synthetic.sh
#   SAMPLING_STRATEGY=Uniform TEACHER_EPS_MISTAKE=0.1 GROUP_NAME=noisy_teacher scripts/usage/rlhf_synthetic.sh
#
# Finished runs and runs another terminal is on are skipped (scripts/run_utils.sh).
# Logs: ${LOG_DIR}/MiniGrid-<game>-v0/PPO/${INT_REW_SOURCE}/${GROUP_NAME}/<seed>: rollout.csv (the agent; the true
# reward is rollout/ep_info_true_rew_mean), rm_train.csv and rm_rollout.csv (the reward model and its rounds).
# For pixel games see scripts/replication/atari.sh, which runs the same loop with fixed-length clips.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../.."   # the repo root
source "$script_dir/../run_utils.sh"

GAME_NAME=${GAME_NAME:-BlockedUnlockPickup}        # a MiniGrid task
INT_REW_SOURCE=${INT_REW_SOURCE:-AEGIS_synth}      # the group folder; a name with a method's name in it is that method
GROUP_NAME=${GROUP_NAME:-SYNTH_TEST}
SEEDS=${SEEDS:-0}
LOG_DIR=${LOG_DIR:-./logs}
TOTAL_STEPS=${TOTAL_STEPS:-1_000_000}
PRETRAIN_PERCENTAGE=${PRETRAIN_PERCENTAGE:-0.46}
num_processes=8

# Reward learning: B-Pref's PrefPPO frequency of feedback (32,000 steps), as whole rollouts (8 envs x 512 steps)
REWARD_LEARNING_FREQUENCY=${REWARD_LEARNING_FREQUENCY:-32768}
EPISODE_NUM=${EPISODE_NUM:-64}      # episodes per round, which the teacher's queries pair
PAIR_NUM=${PAIR_NUM:-64}            # queries per round
MAX_FEEDBACK=${MAX_FEEDBACK:-640}   # the run's budget of queries
# Uniform, Entropy, KCenter, KCenterEntropy (Disagreement and KCenterDisagreement need --rm_member_loss=1)
SAMPLING_STRATEGY=${SAMPLING_STRATEGY:-Entropy}
KCENTER_FEATURES=${KCENTER_FEATURES:-mean}   # states: B-Pref's concatenated states (needs one of the two lengths)
# The queries: whole episodes (both 0), their first steps (TEACHER_EPISODE_LENGTH) or B-Pref's random segments
# (TEACHER_SEGMENT_LENGTH, 50 or 25)
TEACHER_EPISODE_LENGTH=${TEACHER_EPISODE_LENGTH:-0}
TEACHER_SEGMENT_LENGTH=${TEACHER_SEGMENT_LENGTH:-0}
# The teacher: B-Pref's Oracle but for the fixed equal threshold (0.01, which suits sparse rewards). Its other
# teachers: Stoc TEACHER_BETA=1, Mistake TEACHER_EPS_MISTAKE=0.1, Skip TEACHER_EPS_SKIP=0.1, Equal
# TEACHER_EPS_EQUAL=0.1, Myopic TEACHER_GAMMA=0.9. An exact B-Pref Oracle: TEACHER_THRES_EQUAL=0 TEACHER_TIE=first
# TEACHER_SEGMENT_LENGTH=50
TEACHER_BETA=${TEACHER_BETA:--1}
TEACHER_GAMMA=${TEACHER_GAMMA:-1}
TEACHER_EPS_MISTAKE=${TEACHER_EPS_MISTAKE:-0}
TEACHER_EPS_SKIP=${TEACHER_EPS_SKIP:-0}
TEACHER_EPS_EQUAL=${TEACHER_EPS_EQUAL:-0}
TEACHER_THRES_EQUAL=${TEACHER_THRES_EQUAL:-0.01}
TEACHER_TIE=${TEACHER_TIE:-equal}
# Training: the reward model's raw reward times RM_REW_COEF in place of the environment reward (0, the default of
# src/train.py, would give plain RL)
RM_REW_COEF=${RM_REW_COEF:-0.1}
int_rew_coef=1e-2
int_rew_momentum=0.9
rnd_err_norm=1

for seed in $SEEDS; do
  name="$GAME_NAME synthetic-teacher run $seed"
  run_dir="$LOG_DIR/MiniGrid-$GAME_NAME-v0/PPO/$INT_REW_SOURCE/$GROUP_NAME/$seed"
  # (the synthetic teacher's loop saves its final model as train_model_step_<steps>.zip)
  if ! start_run "$name" "$run_dir" "${TOTAL_STEPS//_/}" train_model_step_; then continue; fi
  PYTHONPATH=./ python3 src/train.py \
    --log_dir=$LOG_DIR \
    --group_name=$GROUP_NAME \
    --run_id=$seed \
    --num_processes=$num_processes \
    --total_steps=$TOTAL_STEPS \
    --pretrain_percentage=$PRETRAIN_PERCENTAGE \
    --int_rew_source=$INT_REW_SOURCE \
    --env_source=minigrid \
    --game_name=$GAME_NAME \
    --features_dim=64 \
    --model_features_dim=64 \
    --latents_dim=128 \
    --model_latents_dim=128 \
    --int_rew_coef=$int_rew_coef \
    --int_rew_momentum=$int_rew_momentum \
    --rnd_err_norm=$rnd_err_norm \
    --reward_learning_frequency=$REWARD_LEARNING_FREQUENCY \
    --episode_num=$EPISODE_NUM \
    --pair_num=$PAIR_NUM \
    --max_feedback=$MAX_FEEDBACK \
    --sampling_strategy=$SAMPLING_STRATEGY \
    --kcenter_features=$KCENTER_FEATURES \
    --teacher_episode_length=$TEACHER_EPISODE_LENGTH \
    --teacher_segment_length=$TEACHER_SEGMENT_LENGTH \
    --teacher_tie=$TEACHER_TIE \
    --teacher_beta=$TEACHER_BETA \
    --teacher_gamma=$TEACHER_GAMMA \
    --teacher_eps_mistake=$TEACHER_EPS_MISTAKE \
    --teacher_eps_skip=$TEACHER_EPS_SKIP \
    --teacher_eps_equal=$TEACHER_EPS_EQUAL \
    --teacher_thres_equal=$TEACHER_THRES_EQUAL \
    --rm_rew_coef=$RM_REW_COEF \
    --rm_rew_norm=0
  end_run "$name" "$run_dir"
done
echo "All experiments done!"
