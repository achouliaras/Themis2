#!/bin/bash
# Pretraining -> training comparison on BlockedUnlockPickup, as in figures/reward_test.png:
#   RL Oracle  (AEGIS_Pure_RL):  pretraining and training in one continuous run.
#   Ext-Only   (AEGIS_Ext_only): the same training, but started in a new process from the RL Oracle's saved
#                                pretraining checkpoint. It should match the RL Oracle (up to random number streams).
#   RM Control (AEGIS_C_group):  started from the same checkpoint and trained with the reward model of group C
#                                (control group of the human study) instead of the environment reward.
# Runs are logged under ${LOG_DIR}/MiniGrid-${env}-v0/PPO/<group>/${mode}/<seed>, and the figure is saved to
# figures/reward_rm_test.png. Group C's reward models are read from ${RM_SOURCE_DIR} (the existing logs).
set -e

LOG_DIR=${LOG_DIR:-./logs}
RM_SOURCE_DIR=${RM_SOURCE_DIR:-./logs}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
total_steps=${TOTAL_STEPS:-1_000_000}

env="BlockedUnlockPickup"
mode="RM_TEST" # --group_name: log folder and wandb group
pretrain_percentage=0.46
num_processes=8

# Intrinsic rewards (same as the existing runs)
int_rew_coef=1e-2
int_rew_momentum=0.9
rnd_err_norm=1

# RM Control: rewards from the reward model only (not merged with the true reward), weighted as in the
# human-feedback runs (rm_rew_coef=0.01)
rm_rew_coef=0.01
rm_source_group="AEGIS_C_group"
rm_source_mode="XAI_EVAL"

# Experimental groups (the --int_rew_source names are the group folders, all AEGIS)
oracle="AEGIS_Pure_RL"
ext_only="AEGIS_Ext_only"
rm_control="AEGIS_C_group"

env_dir="MiniGrid-${env}-v0"
train_for=$(echo "(${total_steps//_/} * (1.0 - $pretrain_percentage)) / 1" | bc)
run_dir() { echo "$LOG_DIR/$env_dir/PPO/$1/$mode/$2"; }
is_complete() { ls "$1"/train_models/train_model_*.zip > /dev/null 2>&1; }

train() {
  PYTHONPATH=./ python3 src/train.py \
    --log_dir=$LOG_DIR \
    --group_name=$mode \
    --num_processes=$num_processes \
    --total_steps=$total_steps \
    --pretrain_percentage=$pretrain_percentage \
    --env_source=minigrid \
    --game_name=$env \
    --features_dim=64 \
    --model_features_dim=64 \
    --latents_dim=128 \
    --model_latents_dim=128 \
    --int_rew_coef=$int_rew_coef \
    --int_rew_momentum=$int_rew_momentum \
    --rnd_err_norm=$rnd_err_norm \
    "$@"
}

# Starts a run from the RL Oracle's pretraining checkpoint and logs (truncated at the checkpoint by train.py)
init_from_oracle() {
  local oracle_dir=$1 target_dir=$2
  mkdir -p "$target_dir"
  cp "$oracle_dir"/pretrain_model_*.zip "$oracle_dir"/rollout.csv "$oracle_dir"/train.csv "$target_dir"/
}

for seed in $SEEDS; do
  oracle_dir=$(run_dir $oracle $seed)
  ext_only_dir=$(run_dir $ext_only $seed)
  rm_control_dir=$(run_dir $rm_control $seed)

  # 1. RL Oracle: continuous pretraining -> training
  if is_complete "$oracle_dir"; then
    echo "RL Oracle seed $seed already done, skipping"
  elif ls "$oracle_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
    echo "ERROR: $oracle_dir has a pretraining checkpoint but no trained model. Rerunning would load the checkpoint" \
         "instead of continuing in one run: delete the folder to rerun the RL Oracle."
    exit 1
  else
    train --run_id=$seed --int_rew_source=$oracle --reward_learning_frequency=0
  fi

  # 2. Ext-Only: same training, from the saved pretraining checkpoint
  if is_complete "$ext_only_dir"; then
    echo "Ext-Only seed $seed already done, skipping"
  else
    init_from_oracle "$oracle_dir" "$ext_only_dir"
    train --run_id=$seed --int_rew_source=$ext_only --reward_learning_frequency=0
  fi

  # 3. RM Control: from the same checkpoint, with group C's reward model (human-feedback path)
  if is_complete "$rm_control_dir"; then
    echo "RM Control seed $seed already done, skipping"
  else
    init_from_oracle "$oracle_dir" "$rm_control_dir"
    mkdir -p "$rm_control_dir"/reward_models
    cp "$RM_SOURCE_DIR/$env_dir/PPO/$rm_source_group/$rm_source_mode/$seed"/reward_models/reward_model_*.zip "$rm_control_dir"/reward_models/
    train --run_id=$seed --int_rew_source=$rm_control --reward_learning_frequency=-1 --curr_iter=0 \
      --train_for=$train_for --rm_rew_coef=$rm_rew_coef --merge_rm_true_rew=False --int_rew_decay=False
  fi
done

# To follow the progress while the experiments run, from the repo root (with the default LOG_DIR and SEEDS). It
# includes runs in progress, each step aggregated over the seeds that reached it, and prints how far each seed got:
# python3 plot_reward.py --base_path ./logs --modes RM_TEST --groups AEGIS_Ext_only AEGIS_C_group AEGIS_Pure_RL --out reward_rm_test_progress.png --seeds 0 1 2 3 4 5 6 7 8 9 --partial
python3 plot_reward.py --base_path $LOG_DIR --modes $mode --groups $ext_only $rm_control $oracle \
  --out reward_rm_test.png --seeds $SEEDS
echo "All experiments done!"
