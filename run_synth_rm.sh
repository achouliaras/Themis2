#!/bin/bash
# Reward models on the synthetic semantic preference dataset (semantic_prefs, gen_synth_data.sh): one reward model per
# pairing rule and seed, trained on the rule's train pairs, to measure which rule works better and by how much.
#   single:            one semantic difference per pair, built pair-first (a shared prefix, then a 'with' clip ending on
#                      its event and a 'without' clip of the same length; the single pair clips) (200 pairs);
#   arbitrary:         any number of differences, at least one (200 pairs, family clips);
#   arbitrary_matched: arbitrary pairs with single's SS/SF/FF mix (200 pairs): single vs arbitrary_matched compares the
#                      pair-first design with arbitrary family-clip pairs;
#   all:               every within-layout pair of the train pool (8,326 pairs; not in the default RUN_RULES).
# With the fast clips (a shortest noise-free solve of each layout, clip index 21; generate_clips --add_fast, then
# make_pairs --add_missing), each rule's plus_bfs file is its base file (the same rows) followed by added pairs with
# the fast clip, so the RM with them differs from its base rule's only by those pairs (and the trainer's random
# validation split, which changes with the pair count: compare over several seeds):
#   single_plus_bfs:            single + 20 "len" pairs (fast vs full, decided by length; 220 pairs);
#   arbitrary_plus_bfs:         arbitrary + 20 pairs of the fast clip, also against the successes it differs from in
#                               length only (220 pairs);
#   arbitrary_matched_plus_bfs: arbitrary_matched + 20 SS pairs of the fast clip, the len pairs' mix (220 pairs);
#   all_plus_bfs:               all + every within-layout pair with the fast clip (not in the default RUN_RULES).
#   e.g. RUN_RULES="single_plus_bfs arbitrary_plus_bfs arbitrary_matched_plus_bfs" bash run_synth_rm.sh
# Their groups are AEGIS_C_synth_<rule> like the others: train_rm.py's --int_rew_source parses every such name as
# ModelType.AEGIS (enum_types.get_enum_model_type: "plus_bfs" holds none of alt, global_only or local_only).
# Each run starts from the seed's RL Oracle pretraining checkpoint (copied with its rollout.csv and train.csv, as
# run_RM_test.sh's init_from_pretraining does) and trains the reward model as run_RM_test.sh's RM lines do (its
# common_args, --reward_learning_rate=3e-4, --train_for), on the aggregated train pool (synth_traj_data) and the rule's
# label file (synth_labels/<rule>). The seed sets the RM's initialisation and its validation split.
# OPEN ISSUE (to settle before the full set of runs): the trainer keeps the epoch with the lowest validation loss. On
# 100 pairs it validated on 10, and in the smoke test (single, seed 0) that was epoch 1: the 90 train pairs were
# memorised within a few epochs (train loss 0.009 by epoch 11) while the validation loss only rose after epoch 1, so
# the saved RM was nearly untrained (held-out single 0.52, "shorter wins" 0.52). The default is now 200 train pairs
# (40 validation pairs). RM_ARGS cannot change the selection.
# score_rms reports each run's kept epoch (Training table, metric training/kept_epoch) and warns about epochs 1-2.
# Settings:
#   RM_INIT=none|policy|value (--rm_init_from_rl, default none: the RM Control setting, CNN + GRU trained with the RM);
#   RM_OWN_MEMORIES=0|1 (--rm_own_memories, default 0: the RM takes the stored pretraining-agent memories);
#   combine RM_INIT=policy|value with RM_OWN_MEMORIES=1. The stored memories of layout i are those of memory seed
#   i mod 10's agent, so with stored memories 9 in 10 of the train and held-out clips feed the GRU copied from this
#   seed's agent another network's hidden state, while in RL it gets this seed's own. With own memories the copied
#   GRU unrolls itself from zero over each clip, which is what this seed's agent computes in RL. (score_rms splits
#   the held-out accuracy into memory matched/foreign; RM_INIT=none with stored memories mixes the agents too.)
#   RM_ARGS: further train_rm.py arguments (default none), e.g. RM_ARGS="--reward_epochs=50". They don't change the
#            group name: use another LOG_DIR for them.
# Groups: AEGIS_C_synth_<rule>, with _rm_<init> and/or _own_mem appended for a non-default setting (e.g.
# AEGIS_C_synth_single_rm_policy_own_mem), so the settings never share run folders. Each run is logged under
#   ${LOG_DIR}/MiniGrid-BlockedUnlockPickup-v0/PPO/<group>/RM_TEST/<seed>
# and saves reward_models/reward_model_step_462848.zip there (plus r_model_kwargs.pkl, trainer_kwargs.pkl and the
# RM's training log). Runs whose reward model exists are skipped.
# Time and memory (measured on CPU, OMP_NUM_THREADS=4; a GPU is faster): a 100-pair run takes about 40 s wall (33 s
# of RM training, 100 epochs), so the default 3 rules x 10 seeds take about 20 minutes. Its main process peaks at
# 4.3 GB RSS (8.7 GB summed over the process tree with train_rm.py's 8 env workers, shared pages counted repeatedly).
# An `all` run trains on 83x the pairs: about 24 s per epoch, so about 40 minutes per run (7 hours for 10 seeds), with
# 5.6 GB in the main process (10 GB summed).
# Rules can be split over terminals, a different set per copy (two copies of one rule would train the same runs; a
# copy skips the runs that already have a reward model), e.g.
#   RUN_RULES="single" bash run_synth_rm.sh
#   RUN_RULES="arbitrary arbitrary_matched" bash run_synth_rm.sh
#   RUN_RULES="all" SEEDS="0 1 2" bash run_synth_rm.sh
# Afterwards, score every reward model on the held-out pairs (the command is printed at the end):
#   PYTHONPATH=./ python3 -m semantic_prefs.score_rms --log_dir ./logs
# which writes scores.csv, baselines.csv and summary.json to ${SYNTH_DIR}/rm_scores_synth and prints the tables.
# Each call rewrites them with only the runs it scored, so score everything at once (after all copies are done).
# RL with these reward models comes later: their reward_models/ folders can be reused by run_RM_test.sh-style lines
# (run_reused_rm_line with rm_group=AEGIS_C_synth_<rule>, which copies reward_models/reward_model_*.zip).
set -e

LOG_DIR=${LOG_DIR:-./logs}
# The pools and label files (read only)
SYNTH_DIR=${SYNTH_DIR:-./logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0}
# Where the RL Oracle's pretraining checkpoints are (AEGIS_Pure_RL/RM_TEST/<seed>; read only)
ORACLE_LOG_DIR=${ORACLE_LOG_DIR:-./logs}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
ALL_RULES="single arbitrary arbitrary_matched all single_plus_bfs arbitrary_plus_bfs arbitrary_matched_plus_bfs all_plus_bfs"
RUN_RULES=${RUN_RULES:-"single arbitrary arbitrary_matched"}
RM_INIT=${RM_INIT:-none}
RM_OWN_MEMORIES=${RM_OWN_MEMORIES:-0}
RM_ARGS=${RM_ARGS:-""}
total_steps=${TOTAL_STEPS:-1_000_000}

for rule in $RUN_RULES; do
  if [[ " $ALL_RULES " != *" $rule "* ]]; then
    echo "ERROR: unknown rule '$rule' in RUN_RULES (rules: $ALL_RULES)"
    exit 1
  fi
done
if [[ " none policy value " != *" $RM_INIT "* ]]; then
  echo "ERROR: RM_INIT must be none, policy or value, not '$RM_INIT'"
  exit 1
fi
if [[ "$RM_OWN_MEMORIES" != 0 && "$RM_OWN_MEMORIES" != 1 ]]; then
  echo "ERROR: RM_OWN_MEMORIES must be 0 or 1, not '$RM_OWN_MEMORIES'"
  exit 1
fi
if [[ "$RM_INIT" != none && "$RM_OWN_MEMORIES" == 0 ]]; then
  echo "WARNING: RM_INIT=$RM_INIT with stored memories: 9 in 10 clips carry another seed's agent memories (see the"
  echo "         header); RM_OWN_MEMORIES=1 matches RL"
fi
for folder in synth_traj_data synth_labels; do
  if [ ! -d "$SYNTH_DIR/$folder" ]; then
    echo "ERROR: no $folder/ in SYNTH_DIR=$SYNTH_DIR (generate the dataset with gen_synth_data.sh)"
    exit 1
  fi
done

env="BlockedUnlockPickup"
mode="RM_TEST" # --group_name: log folder and wandb group
pretrain_percentage=0.46
num_processes=8

# Intrinsic rewards (as run_RM_test.sh; train_rm.py does not use them, but they are part of the saved kwargs)
int_rew_coef=1e-2
int_rew_momentum=0.9
rnd_err_norm=1

reward_learning_rate=3e-4 # the rate every reward model so far has trained at
# The preference buffer holds capacity x 576 (the env's max steps) step rows of about 1.5 KB each (float32
# observations and memories), and train_rm.py keeps a copy of it as the validation buffer. The train pool has 836
# family clips of 73,866 steps and 1,120 single pair clips of about 35,000 (40 more family clips with the fast clips;
# every run loads them all: the loader reads every npz of synth_traj_data), so 300 (172,800 rows, 1.6x the pool)
# holds it with room to spare, at about 0.25 GB per copy;
# the default (1e4) would allocate about 8 GB per copy. Loading a reward model allocates its buffer again (empty).
preference_buffer_capacity=300

oracle="AEGIS_Pure_RL"
suffix=""
if [ "$RM_INIT" != none ]; then suffix="${suffix}_rm_${RM_INIT}"; fi
if [ "$RM_OWN_MEMORIES" == 1 ]; then suffix="${suffix}_own_mem"; fi
group_of() { echo "AEGIS_C_synth_$1$suffix"; }

env_dir="MiniGrid-${env}-v0"
train_for=$(echo "(${total_steps//_/} * (1.0 - $pretrain_percentage)) / 1" | bc)
run_dir() { echo "$LOG_DIR/$env_dir/PPO/$1/$mode/$2"; }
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

# Starts a run from the RL Oracle's pretraining checkpoint and logs
init_from_pretraining() {
  local target_dir=$1
  mkdir -p "$target_dir"
  cp "$oracle_dir"/pretrain_model_*.zip "$oracle_dir"/rollout.csv "$oracle_dir"/train.csv "$target_dir"/
}

# Trains a reward model on a rule's synthetic train pairs, in the run's folder (from its pretraining checkpoint)
train_reward_model() {
  local rule=$1; shift
  PYTHONPATH=./ python3 src/train_rm.py $(common_args) \
    --reward_learning_frequency=-1 \
    --curr_iter=0 \
    --reward_learning_rate=$reward_learning_rate \
    --train_for=$train_for \
    --traj_data_dir=$SYNTH_DIR \
    --traj_data_subdir=synth_traj_data \
    --preference_dir=$SYNTH_DIR/synth_labels \
    --exp_group_name=$rule \
    --preference_buffer_capacity=$preference_buffer_capacity \
    --rm_init_from_rl=$RM_INIT \
    --rm_own_memories=$RM_OWN_MEMORIES \
    $RM_ARGS \
    "$@"
}

for seed in $SEEDS; do
  oracle_dir="$ORACLE_LOG_DIR/$env_dir/PPO/$oracle/$mode/$seed"
  if ! ls "$oracle_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
    echo "ERROR: no pretraining checkpoint in $oracle_dir (run_RM_test.sh's RL Oracle section makes it)"
    exit 1
  fi
  for rule in $RUN_RULES; do
    group=$(group_of $rule)
    dir=$(run_dir $group $seed)
    if [ ! -f "$SYNTH_DIR/synth_labels/$rule/labels/preferences_raw.csv" ]; then
      echo "ERROR: no label file for rule '$rule' in $SYNTH_DIR/synth_labels"
      if [[ "$rule" == *_plus_bfs ]]; then
        echo "       (add the fast clips and their rules: python3 -m semantic_prefs.generate_clips --add_fast, then"
        echo "       python3 -m semantic_prefs.make_pairs --add_missing)"
      fi
      exit 1
    fi
    if has_reward_model "$dir"; then
      echo "$group seed $seed already has a reward model, skipping"
      continue
    fi
    echo "=== $group seed $seed: reward model on the '$rule' train pairs ==="
    init_from_pretraining "$dir"
    train_reward_model $rule --run_id=$seed --int_rew_source=$group
  done
done

echo "Reward models of this copy done ($RUN_RULES; seeds $SEEDS). Once every copy is done, score all runs on the"
echo "held-out pairs with (each call rewrites the scores with only the runs it scores):"
echo "  PYTHONPATH=./ python3 -m semantic_prefs.score_rms --log_dir $LOG_DIR --synth_dir $SYNTH_DIR"
