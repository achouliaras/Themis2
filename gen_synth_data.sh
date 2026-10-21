#!/bin/bash
# Generates the synthetic semantic preference dataset of BlockedUnlockPickup (semantic_prefs/SPEC.md) in group C's
# folder, in two steps:
#   1. generate_clips: scripted clips with controlled semantic differences, 21 per layout (the family), scored by
#      milestones, and the single rule's 14 pairs per layout (28 clips, built pair-first: a shared prefix, a 'with'
#      clip ending on its event and a 'without' clip of the same length). Train pool: 40 layouts (840 family clips,
#      1,120 pair clips); held-out test pool: 100 layouts (2,100 and 2,800). Layout i belongs to memory
#      seed s = i mod 10, and its clips carry the GRU memories of seed s's pretraining network. Each seed's clips go to
#      XAI_EVAL/<s>/synth_traj_data (test pool: synth_test_traj_data), with one video per clip in synth_traj_videos
#      (synth_test_traj_videos), named traj{10+s}_{EE}_{TT} (test pool: traj{20+s}_...). All seeds are then aggregated
#      into test/0 (copies, as for the real clips), with the clips CSVs (synth_clips.csv, synth_test_clips.csv) and
#      synth_dataset.json, and the clips are checked.
#   2. make_pairs: the labelled pairs of each pairing rule (single, arbitrary, arbitrary_matched, all), always within
#      one layout, in test/0/synth_labels/<rule>/labels/preferences_raw.csv (train pool) and
#      test/0/synth_test_labels/<rule>/labels/preferences_raw.csv (held-out pool). The pairs are checked, and the
#      report goes to test/0/synth_report.json (printed as a summary).
# No paired videos are made. A step whose checks fail exits with 1 (its outputs are still written, for inspection), which
# stops this script. Existing synth_* outputs are refused; OVERWRITE=1 replaces them (only synth_* entries are deleted,
# the real clips are never touched). The default preset takes about 13 minutes and 0.6 GB of disk (the family clips of
# 2026-10-12 plus the pair clips, as measured on a copy). A smoke test of about 45 seconds, in an existing folder
# outside the repo:
#   mkdir -p /tmp/synth_quick/AEGIS_C_group && GROUP_ROOT=/tmp/synth_quick/AEGIS_C_group PRESET=quick bash gen_synth_data.sh
# The checks alone, on existing outputs: python3 -m semantic_prefs.generate_clips --check_only (and make_pairs).
# A dataset made before the pair clips existed gets them without regenerating anything else (every other clip file
# stays byte-identical; the make_pairs outputs, built on the old single, are deleted), then its labels and the
# real + synthetic mix again (the addition records 200 train pairs per rule, the default of new datasets):
#   python3 -m semantic_prefs.generate_clips --add_single --overwrite
#   python3 -m semantic_prefs.make_pairs
#   PYTHONPATH=./ python3 -m semantic_prefs.compose mix --rule single --overwrite
set -e

GROUP_ROOT=${GROUP_ROOT:-logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group} # must exist
PRESET=${PRESET:-default} # default | quick (semantic_prefs/config.py)
OVERWRITE=${OVERWRITE:-0}

overwrite=""
if [ "$OVERWRITE" == 1 ]; then overwrite="--overwrite"; fi

# 1. The clip pools, their videos and the clips CSVs
PYTHONPATH=./ python3 -m semantic_prefs.generate_clips --preset=$PRESET --group_root=$GROUP_ROOT $overwrite
# 2. The label files of every pairing rule and the report (with the config generate_clips recorded)
PYTHONPATH=./ python3 -m semantic_prefs.make_pairs --group_root=$GROUP_ROOT $overwrite

echo "Synthetic dataset in $GROUP_ROOT/test/0 (per seed: $GROUP_ROOT/XAI_EVAL/<s>/synth_*)"

# Training a reward model on one rule's train pairs, e.g. seed 0 on single, as run_RM_test.sh's RM lines do: the run
# folder first gets the RL Oracle's pretraining checkpoint and logs, then train_rm.py (with run_RM_test.sh's
# common_args) trains the reward model on the aggregated pool and saves it to reward_models/ in the run folder
# (--int_rew_source names the group folder):
#   run_dir=logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_synth_single/RM_TEST/0
#   g=logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0 # the aggregated pools
#   mkdir -p $run_dir
#   cp logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_Pure_RL/RM_TEST/0/{pretrain_model_462848.zip,rollout.csv,train.csv} $run_dir/
#   PYTHONPATH=./ python3 src/train_rm.py --log_dir=./logs --group_name=RM_TEST --num_processes=8 \
#     --total_steps=1_000_000 --pretrain_percentage=0.46 --env_source=minigrid --game_name=BlockedUnlockPickup \
#     --features_dim=64 --model_features_dim=64 --latents_dim=128 --model_latents_dim=128 --int_rew_coef=1e-2 \
#     --int_rew_momentum=0.9 --rnd_err_norm=1 \
#     --run_id=0 --int_rew_source=AEGIS_C_synth_single --reward_learning_frequency=-1 --curr_iter=0 \
#     --reward_learning_rate=3e-4 --train_for=540000 \
#     --traj_data_dir=$g --traj_data_subdir=synth_traj_data --preference_dir=$g/synth_labels --exp_group_name=single
# The held-out pool (--traj_data_subdir=synth_test_traj_data, --preference_dir=$g/synth_test_labels) is for evaluating
# reward models, not for training them.
