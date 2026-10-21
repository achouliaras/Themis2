#!/bin/bash
# Reruns the XAI_EVAL training phases that were restarted from the pretraining checkpoint with the restart code from
# before 3faecf3 (2026-10-09). Their pretraining zips hold only policy.pth, so those training phases started with fresh
# Adam states, reset int-reward and advantage normalisers and an empty AEGIS observation queue, which slowed their
# early training phase (Ext only: AUC 0.871 vs 0.908 for the continuous Pure RL on the 9 seeds other than 7). With the
# current code a restarted training phase matches a continuous run.
#   Ext+Int decay (AEGIS_Ext_Int_decay): the environment reward and the intrinsic reward, which decays to 0 at the end
#                                        of the run (--int_rew_decay=True).
#   Ext only      (AEGIS_Ext_only):      the environment reward alone (--int_rew_coef=0). The old XAI_EVAL Ext only
#                                        also had the intrinsic reward (int_rew_coef 0.01), i.e. XAI_EVAL Pure RL's
#                                        configuration. Not trained here: RM_TEST's Extrinsic only line
#                                        (run_RM_test.sh) is the same run (same checkpoint, seeds and code; the runs are
#                                        deterministic), so its finished runs are copied (with a copied_from.txt).
#                                        Seeds whose RM_TEST run isn't finished are skipped; run this script again later.
# (AEGIS_test, RM_0.01 in the XAI_EVAL figure, is not rerun: its reward model predates the RM fixes, and xplain_rm uses
# that folder.)
# Each trained run starts from the RL Oracle's pretraining checkpoint in RM_TEST (AEGIS_Pure_RL/RM_TEST/<seed> under
# PRETRAIN_SOURCE_DIR). It has the same policy as the XAI_EVAL pretraining checkpoints (pretraining is deterministic)
# and also the state the old zips lack. Before the first run of a line, its old results are moved to
# <group>/XAI_EVAL_old_restart (with their reward models, trajectories and videos). Finished runs are skipped.
# Ext+Int decay is shown in figures/reward_rm_test_ext_vs_int.png, which run_RM_test.sh draws.
# E.g. in two terminals:
#   RUN_LINES="ext_only" bash run_RM_test.sh && RUN_LINES="ext_only" bash rerun_xai_eval.sh
#   RUN_LINES="ext_int_decay" bash rerun_xai_eval.sh
# (two copies can also share the seeds of a line: SEEDS="0 1 2 3 4" and SEEDS="5 6 7 8 9")
set -e

LOG_DIR=${LOG_DIR:-./logs}
PRETRAIN_SOURCE_DIR=${PRETRAIN_SOURCE_DIR:-$LOG_DIR}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
total_steps=${TOTAL_STEPS:-1_000_000}
ALL_LINES="ext_int_decay ext_only"
RUN_LINES=${RUN_LINES:-$ALL_LINES}
for line in $RUN_LINES; do
  if [[ " $ALL_LINES " != *" $line "* ]]; then
    echo "ERROR: unknown line '$line' in RUN_LINES (lines: $ALL_LINES)"
    exit 1
  fi
done
selected() { [[ " $RUN_LINES " == *" $1 "* ]]; }

env="BlockedUnlockPickup"
mode="XAI_EVAL"
pretrain_percentage=0.46
num_processes=8
int_rew_coef=1e-2
int_rew_momentum=0.9
rnd_err_norm=1

oracle="AEGIS_Pure_RL"
ext_int_decay="AEGIS_Ext_Int_decay"
ext_only="AEGIS_Ext_only"

env_dir="MiniGrid-${env}-v0"
group_dir() { echo "$LOG_DIR/$env_dir/PPO/$1"; }
run_dir() { echo "$(group_dir $1)/$mode/$2"; }
oracle_dir() { echo "$PRETRAIN_SOURCE_DIR/$env_dir/PPO/$oracle/RM_TEST/$1"; }
is_complete() { ls "$1"/train_models/train_model_*.zip > /dev/null 2>&1; }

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

# Moves a line's old results aside, once (under a lock, so that two copies don't both move)
archive_old_results() {
  local group=$1
  local old="$(group_dir $group)/$mode" archived="$(group_dir $group)/${mode}_old_restart"
  mkdir -p "$(group_dir $group)"
  (
    flock 9
    if [ -d "$old" ] && [ ! -e "$archived" ]; then
      mv "$old" "$archived"
      echo "Moved the old $group results to $archived"
    fi
  ) 9> "$(group_dir $group)/.rerun_xai_eval.lock"
}

# A line: the training phase from the RL Oracle's pretraining checkpoint (extra arguments: for RL)
run_line() {
  local name=$1 group=$2; shift 2
  local dir=$(run_dir $group $seed) source_dir=$(oracle_dir $seed)
  if is_complete "$dir"; then
    echo "$name seed $seed already done, skipping"
    return
  fi
  if ! ls "$source_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
    echo "ERROR: no pretraining checkpoint in $source_dir"
    exit 1
  fi
  mkdir -p "$dir"
  cp "$source_dir"/pretrain_model_*.zip "$source_dir"/rollout.csv "$source_dir"/train.csv "$dir"/
  PYTHONPATH=./ python3 src/train.py $(common_args) --run_id=$seed --int_rew_source=$group \
    --reward_learning_frequency=0 "$@"
}

# A line copied from the same group's finished RM_TEST runs
copy_line() {
  local name=$1 group=$2
  local dir=$(run_dir $group $seed) source_dir="$(group_dir $group)/RM_TEST/$seed"
  if is_complete "$dir"; then
    echo "$name seed $seed already done, skipping"
    return
  fi
  if ! is_complete "$source_dir"; then
    echo "$name seed $seed: the RM_TEST run ($source_dir) isn't finished yet, skipping (run this script again later)"
    return
  fi
  mkdir -p "$dir"
  cp -a "$source_dir"/. "$dir"/
  echo "Copied from $source_dir: the same run (same pretraining checkpoint, seeds and code)." > "$dir"/copied_from.txt
  echo "$name seed $seed copied from $source_dir"
}

selected ext_int_decay && archive_old_results $ext_int_decay
selected ext_only && archive_old_results $ext_only

for seed in $SEEDS; do
  selected ext_int_decay && run_line "Ext+Int decay" $ext_int_decay --int_rew_decay=True
  selected ext_only && copy_line "Ext only" $ext_only
done

echo "All reruns of this copy done ($RUN_LINES, seeds $SEEDS)!"
