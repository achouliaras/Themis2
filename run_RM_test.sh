#!/bin/bash
# Pretraining -> training comparison on BlockedUnlockPickup. Every training run starts from the same pretraining
# checkpoint, saved by the single continuous run (AEGIS_Pure_RL_single_run: pretraining and training in one process):
#   RL Oracle      (AEGIS_Pure_RL):  the environment reward (and the intrinsic reward).
#   Intrinsic only (AEGIS_Int_only): the intrinsic (novelty) reward alone, no environment reward: does an RM line add
#                                    anything over novelty?
# RM lines: the agent is trained with a reward model of group C's preferences instead of the environment reward.
# The RM reward enters RL as the RM's raw (unsquashed) per-step output, without standardisation (--rm_rew_norm=0),
# times rm_rew_coef, as the environment reward does (raw x coefficient). The lines whose reward model is not copied from
# the RL agent train it on group C's preferences in their run folder (as test_rm.sh does), with its encoder trained
# too. The policy-init lines share the reward models trained earlier with the policy init (their copied encoder is
# frozen, so they are unchanged).
#   RM Control              (AEGIS_C_rm_control):    the RM's encoder (CNN + GRU) is trained with the RM.
#   RM own memories         (AEGIS_C_rm_own_mem):    as RM Control, and the RM runs its own GRU over each trajectory
#                                                    from the episode start, instead of taking the agent's memories.
#   RM policy init          (AEGIS_C_rm_policy):     the RM starts from the RL agent's encoder (frozen) and policy layers.
#   RM policy init + KL     (AEGIS_C_rm_policy_kl):  and the agent has a KL penalty to its pretrained policy (kl_coef).
#   RM policy init + KL x2  (AEGIS_C_rm_policy_kl2): with twice the KL coefficient.
# Finished runs are skipped. The runs of the previous round (AEGIS_C_group, AEGIS_C_group_own_mem,
# AEGIS_C_group_policy_kl) stay in their folders.
# Runs are logged under ${LOG_DIR}/MiniGrid-${env}-v0/PPO/<group>/${mode}/<seed>; the figure is saved to
# figures/reward_rm_test.png (and figures/reward_rm_test_progress.png after every seed). Group C's preference data
# are read from ${RM_SOURCE_DIR}.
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

# RM lines: rewards from the reward model only (not merged with the true reward), raw x rm_rew_coef
rm_rew_coef=0.01
rm_rew_norm=0
rm_source_group="AEGIS_C_group"

# Reward model training (as in test_rm.sh): group C's labels and trajectories of all seeds
exp_group_name="cgroup"
reward_learning_rate=3e-2
traj_data_dir="$RM_SOURCE_DIR/MiniGrid-${env}-v0/PPO/${rm_source_group}/test/0"
# Reward models trained with the policy init in the previous round (shared by the policy-init lines)
policy_init_rm_group="AEGIS_C_group_policy_kl"
# KL penalty to the pretrained policy
kl_coef=0.1
kl_coef2=0.2

# Experimental groups (the --int_rew_source names are the group folders, all AEGIS)
single_run="AEGIS_Pure_RL_single_run"
oracle="AEGIS_Pure_RL"
int_only="AEGIS_Int_only"
rm_control="AEGIS_C_rm_control"
rm_own_mem="AEGIS_C_rm_own_mem"
rm_policy="AEGIS_C_rm_policy"
rm_policy_kl="AEGIS_C_rm_policy_kl"
rm_policy_kl2="AEGIS_C_rm_policy_kl2"

env_dir="MiniGrid-${env}-v0"
train_for=$(echo "(${total_steps//_/} * (1.0 - $pretrain_percentage)) / 1" | bc)
run_dir() { echo "$LOG_DIR/$env_dir/PPO/$1/$mode/$2"; }
is_complete() { ls "$1"/train_models/train_model_*.zip > /dev/null 2>&1; }
has_reward_model() { ls "$1"/reward_models/reward_model_*.zip > /dev/null 2>&1; }

common_args() {
  echo --log_dir=$LOG_DIR \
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
    --rnd_err_norm=$rnd_err_norm
}

train() {
  PYTHONPATH=./ python3 src/train.py $(common_args) "$@"
}

# Trains a reward model on group C's preferences, in the run's folder (from its pretraining checkpoint)
train_reward_model() {
  PYTHONPATH=./ python3 src/train_rm.py $(common_args) \
    --exp_group_name=$exp_group_name \
    --reward_learning_frequency=-1 \
    --reward_learning_rate=$reward_learning_rate \
    --traj_data_dir=$traj_data_dir \
    --curr_iter=0 \
    --train_for=$train_for \
    "$@"
}

# RL with the reward model in the run's reward_models/ folder (human-feedback path)
train_with_reward_model() {
  train --reward_learning_frequency=-1 --curr_iter=0 --train_for=$train_for --rm_rew_coef=$rm_rew_coef \
    --rm_rew_norm=$rm_rew_norm --merge_rm_true_rew=False --int_rew_decay=False "$@"
}

# Starts a run from the single run's pretraining checkpoint and logs (truncated at the checkpoint by train.py)
init_from_pretraining() {
  local target_dir=$1
  mkdir -p "$target_dir"
  cp "$single_run_dir"/pretrain_model_*.zip "$single_run_dir"/rollout.csv "$single_run_dir"/train.csv "$target_dir"/
}

# An RM line whose reward model is trained in its run folder (extra arguments: for both steps)
run_rm_line() {
  local name=$1 group=$2; shift 2
  local dir=$(run_dir $group $seed)
  if is_complete "$dir"; then
    echo "$name seed $seed already done, skipping"
    return
  fi
  if ! has_reward_model "$dir"; then
    init_from_pretraining "$dir"
    train_reward_model --run_id=$seed --int_rew_source=$group "$@"
  fi
  train_with_reward_model --run_id=$seed --int_rew_source=$group "$@"
}

# A policy-init line, with the reward model trained earlier with the policy init (extra arguments: for RL)
run_policy_init_line() {
  local name=$1 group=$2; shift 2
  local dir=$(run_dir $group $seed)
  if is_complete "$dir"; then
    echo "$name seed $seed already done, skipping"
    return
  fi
  init_from_pretraining "$dir"
  mkdir -p "$dir"/reward_models
  cp "$(run_dir $policy_init_rm_group $seed)"/reward_models/reward_model_*.zip "$dir"/reward_models/
  # (--rm_init_from_rl only records the setting in r_model_kwargs.pkl here: the trained reward model is loaded)
  train_with_reward_model --run_id=$seed --int_rew_source=$group --rm_init_from_rl=policy "$@"
}

# Progress figure (figures/reward_rm_test_progress.png), updated after every seed: includes runs in progress, each
# step aggregated over the seeds that reached it, and prints how far each seed got. A failed plot does not stop the runs.
plot_groups="$oracle $int_only $rm_control $rm_own_mem $rm_policy $rm_policy_kl $rm_policy_kl2"
plot_progress() {
  python3 plot_reward.py --base_path $LOG_DIR --modes $mode --groups $plot_groups \
    --out reward_rm_test_progress.png --seeds $SEEDS --partial 2>&1 | grep -v "^Warning: Missing" \
    || echo "WARNING: the progress plot failed"
}

for seed in $SEEDS; do
  single_run_dir=$(run_dir $single_run $seed)
  oracle_dir=$(run_dir $oracle $seed)
  int_only_dir=$(run_dir $int_only $seed)

  # # Single run: continuous pretraining -> training (it saves the pretraining checkpoint every run starts from)
  # if is_complete "$single_run_dir"; then
  #   echo "Single run seed $seed already done, skipping"
  # elif ls "$single_run_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
  #   echo "ERROR: $single_run_dir has a pretraining checkpoint but no trained model. Rerunning would load the" \
  #        "checkpoint instead of continuing in one run: delete the folder to rerun it."
  #   exit 1
  # else
  #   train --run_id=$seed --int_rew_source=$single_run --reward_learning_frequency=0
  # fi

  # # RL Oracle: from the saved pretraining checkpoint, with the environment reward
  # if is_complete "$oracle_dir"; then
  #   echo "RL Oracle seed $seed already done, skipping"
  # else
  #   init_from_pretraining "$oracle_dir"
  #   train --run_id=$seed --int_rew_source=$oracle --reward_learning_frequency=0
  # fi

  if ! ls "$single_run_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
    echo "ERROR: no pretraining checkpoint in $single_run_dir: uncomment the single run's section above to run it first."
    exit 1
  fi

  # Intrinsic only: the environment reward is not used in the training phase (--ext_rew_coef=0). (Not
  # --rm_rew_coef=0, which skips the reward model and gives the agent the environment reward.)
  if is_complete "$int_only_dir"; then
    echo "Intrinsic only seed $seed already done, skipping"
  else
    init_from_pretraining "$int_only_dir"
    train --run_id=$seed --int_rew_source=$int_only --reward_learning_frequency=0 --ext_rew_coef=0
  fi

  run_rm_line "RM Control" $rm_control
  run_rm_line "RM own memories" $rm_own_mem --rm_own_memories=1
  run_policy_init_line "RM policy init" $rm_policy
  run_policy_init_line "RM policy init + KL" $rm_policy_kl --kl_coef=$kl_coef
  run_policy_init_line "RM policy init + KL x2" $rm_policy_kl2 --kl_coef=$kl_coef2

  plot_progress
done

# The progress figure is also updated after every seed (see plot_progress). To update it in between, from the repo
# root (with the default LOG_DIR and SEEDS):
# python3 plot_reward.py --base_path ./logs --modes RM_TEST --groups AEGIS_Pure_RL AEGIS_Int_only AEGIS_C_rm_control AEGIS_C_rm_own_mem AEGIS_C_rm_policy AEGIS_C_rm_policy_kl AEGIS_C_rm_policy_kl2 --out reward_rm_test_progress.png --seeds 0 1 2 3 4 5 6 7 8 9 --partial
python3 plot_reward.py --base_path $LOG_DIR --modes $mode --groups $plot_groups \
  --out reward_rm_test.png --seeds $SEEDS
echo "All experiments done!"
