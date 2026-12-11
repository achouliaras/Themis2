#!/bin/bash
# Thesis chapter 6, the reward-model experiments on MiniGrid BlockedUnlockPickup (PPO, 1 million steps, 10 seeds per
# line): an agent pretrained with AEGIS, then trained on a reward model of the control group's preferences instead of
# the environment reward. Every training run starts from the same pretraining checkpoint, the RL Oracle's.
#
# The lines (RUN_LINES; the group folder of each is in the list of groups below):
#   oracle             RL Oracle: AEGIS pretraining, then the environment reward with the intrinsic reward
#   pure_rl            Pure RL: the environment reward alone in the training phase (--int_rew_coef=0)
#   ppo_pretrain       the pretraining only, by PPO without an exploration objective: the share of its pretraining
#                      episodes that reach the goal against AEGIS's (pretrain_goal_share.py)
#   locked             the locked reward-model configuration, on all pretrain + demo clips with the scored pairs in both
#                      orders: a transition-aware reward model (--rm_transition=1) that starts from the RL agent's
#                      encoder (frozen) and policy layers (--rm_init_from_rl=policy), an exponentially decaying KL
#                      penalty to the pretrained policy (kl_coef 0.1), the critic calibration at the reward switch, and
#                      the reward model's raw output times 0.1 as the only reward
#   data_pretrain      the locked configuration on other preference data: the labelled pairs of the pretrain clips,
#   data_pretrain_all  ... with the unlabelled pretrain pairs added, labelled by the point-based scorer, in both orders,
#   data_real          ... and all the labelled pairs (pretrain + demo clips)
#   The drift-prevention ablation, the locked configuration with measures removed:
#   abl_random_init         the reward model starts at random, its encoder trained with it (reward models of its own)
#   abl_random_init_no_kl   ... and no KL penalty
#   abl_none                ... and no critic calibration either: no measures
#   abl_no_kl               no KL penalty (the locked line's reward models, as the next two)
#   abl_fixed_kl            the KL coefficient fixed for the whole run
#   abl_no_calib            no critic calibration
#   Runs that drift on purpose, a test of the drift detectors: the locked configuration on the locked line's reward
#   models, with a disturbance of the reward over 70-80% of the run (drift.csv keeps the reward model's own reward):
#   dist_off                no reward in the window
#   dist_constant           a constant reward every step, so it pays to make episodes last
#   dist_spin               the k-th right turn in a row is rewarded: an exploitable flaw of the reward model
#   dist_ball               carrying the ball is rewarded, after a grace period of 10 steps
#
# The outputs (FIGURES; default all, none for none). The first two are also drawn as *_progress.png after every seed:
#   data          figures/reward_rm_test_data.png: RL Oracle, Pure RL, locked and the three data_ lines
#   disturbance   figures/reward_rm_train_disturbance.png: locked and the four disturbances, the window shaded
#   ablation      figures/reward_rm_train_ablation_seeds.png and its table (csv): locked and the six ablation lines
#   drift         figures/reward_rm_test_drift.png: the drift measures and detectors on the 100 runs of the four
#                 reward-model lines of the data figure and the six ablation lines
#   gaps          figures/reward_rm_test_gaps.png: the gap arms of the combined detectors
#   detectors     figures/reward_rm_test_disturbance_detectors.csv (and .png): the detectors on the disturbance runs
#   goal_share    the pretraining's goal share, printed: PPO's line against AEGIS's. The AEGIS side reads the RL
#                 Oracle's earlier run in one process (group AEGIS_Pure_RL_single_run), which this script does not make
#
#   scripts/replication/minigrid_reward_model.sh          every line and seed, one after the other, then the outputs
#   Finished runs are skipped, so the work can be split over terminals by lines and seeds. The oracle line goes first:
#   RUN_LINES=oracle FIGURES=none scripts/replication/minigrid_reward_model.sh
#   RUN_LINES="locked data_real" FIGURES=data scripts/replication/minigrid_reward_model.sh
#   RUN_LINES="pure_rl data_pretrain data_pretrain_all" FIGURES=data scripts/replication/minigrid_reward_model.sh
#   RUN_LINES="abl_random_init abl_random_init_no_kl abl_none" FIGURES=ablation scripts/replication/minigrid_reward_model.sh
#   RUN_LINES="abl_no_kl abl_fixed_kl abl_no_calib" FIGURES=ablation scripts/replication/minigrid_reward_model.sh
#   SEEDS="0 1 2 3 4 5" RUN_LINES="dist_off dist_constant dist_spin dist_ball" FIGURES=disturbance scripts/replication/minigrid_reward_model.sh
#   SEEDS="6 7 8 9" RUN_LINES="dist_off dist_constant dist_spin dist_ball" FIGURES=disturbance scripts/replication/minigrid_reward_model.sh
#   RUN_LINES=ppo_pretrain FIGURES=goal_share scripts/replication/minigrid_reward_model.sh
#
# The preference data come from the human study and are not made here: the control group's clips and the clips'
# trajectories (${RM_SOURCE_DIR}/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0) and its labels
# (${RM_PREF_DIR}/cgroup/labels/preferences_raw.csv). The composed datasets are built from them once, in test/0:
#   PYTHONPATH=./ python3 -m tools.semantic_prefs.compose pretrain_only                         (data_pretrain)
#   PYTHONPATH=./ python3 -m tools.semantic_prefs.compose all_pairs --exclude_tries 3 --mirror --name real_pretrain_all_mirror
#                                                                                         (data_pretrain_all)
#   PYTHONPATH=./ python3 -m tools.semantic_prefs.compose all_pairs --mirror --name real_all_mirror
#                                                                    (locked, the ablation and the disturbances)
# Seed 7 takes another random draw of its network initialisation and exploration in every line (REDRAW_SEEDS=7,
# --redraw=1; its layouts stay seed 7's).
# Runs are logged under ${LOG_DIR}/MiniGrid-BlockedUnlockPickup-v0/PPO/<group>/RM_TEST/<seed>.
set -e
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../.."   # the repo root

LOG_DIR=${LOG_DIR:-./logs}
RM_SOURCE_DIR=${RM_SOURCE_DIR:-./logs}
# The control group's labels (the label-studio folder of each experimental group)
RM_PREF_DIR=${RM_PREF_DIR:-/home/achouliaras/crowdsourcing-platform/label-studio/data}
# SEEDS selects the seeds this copy runs; the figures always draw every seed of ALL_SEEDS that has logs
ALL_SEEDS="0 1 2 3 4 5 6 7 8 9"
SEEDS=${SEEDS:-$ALL_SEEDS}
REDRAW_SEEDS=${REDRAW_SEEDS-7}
total_steps=${TOTAL_STEPS:-1_000_000}
# (Not LINES: bash sets LINES to the terminal height.)
ALL_LINES="oracle ppo_pretrain pure_rl locked data_pretrain data_pretrain_all data_real abl_random_init \
abl_random_init_no_kl abl_none abl_no_kl abl_fixed_kl abl_no_calib dist_off dist_constant dist_spin dist_ball"
RUN_LINES=${RUN_LINES:-$ALL_LINES}
for line in $RUN_LINES; do
  if [[ " $ALL_LINES " != *" $line "* ]]; then
    echo "ERROR: unknown line '$line' in RUN_LINES (lines: $ALL_LINES)"
    exit 1
  fi
done
selected() { [[ " $RUN_LINES " == *" $1 "* ]]; }
ALL_FIGURES="data disturbance ablation drift gaps detectors goal_share"
figures=${FIGURES:-$ALL_FIGURES}
if [[ $figures == none ]]; then figures=""; fi
for figure in $figures; do
  if [[ " $ALL_FIGURES " != *" $figure "* ]]; then
    echo "ERROR: unknown figure '$figure' in FIGURES (figures: $ALL_FIGURES)"
    exit 1
  fi
done
draws() { [[ " $figures " == *" $1 "* ]]; }

env="BlockedUnlockPickup"
mode="RM_TEST" # --group_name: log folder and wandb group
pretrain_percentage=0.46
num_processes=8
# Intrinsic reward (AEGIS), in the pretraining and in the RL Oracle's training phase
int_rew_coef=1e-2
int_rew_momentum=0.9
rnd_err_norm=1

# The locked reward-model configuration (2026-10-25)
rm_rew_coef=0.1   # the reward model's raw output (--rm_rew_norm=0) times this, in place of the environment reward
kl_coef=0.1       # the KL penalty to the pretrained policy, decaying to 1% of it over the training phase
reward_learning_rate=3e-4
# The reward model's buffer: 300 x 576 step rows cover the control group's 400 clips at ~0.25 GB instead of ~8 GB
data_rm_buffer=300
# The preference data: the clips' trajectories, and per line the folder that holds <dataset>/labels/preferences_raw.csv
traj_data_dir="$RM_SOURCE_DIR/MiniGrid-${env}-v0/PPO/AEGIS_C_group/test/0"
control_group_data="cgroup"                        # in RM_PREF_DIR: the control group's own labels
pretrain_only_data="real_pretrain_only"            # in traj_data_dir, composed by tools.semantic_prefs.compose (see above)
pretrain_all_mirror_data="real_pretrain_all_mirror"
real_all_mirror_data="real_all_mirror"
# The disturbances' window (fractions of the whole run, pretraining + training phase) and sizes (in sds of the reward
# model's rewards on its first rollout)
dist_start=0.7
dist_end=0.8
dist_constant_size=2.0
dist_spin_size=1.0
dist_spin_cap=8
dist_ball_size=1.0
dist_ball_grace=10   # the first 10 steps in a row carrying the ball earn nothing: moving it off the door is normal play

# The group folder of each line (the --int_rew_source name; all are AEGIS agents but ppo_pretrain, whose name has no
# known model in it and is therefore NoModel, see enum_types.py). The folders keep the names they were first run under.
oracle="AEGIS_Pure_RL"
ppo_pretrain="NoModel_pretrain"
pure_rl="AEGIS_Ext_only"
locked="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01"
data_pretrain="AEGIS_C_rmt_final_pretrain"
data_pretrain_all="AEGIS_C_rmt_final_pretrain_all"
data_real="AEGIS_C_rmt_final_real"
abl_random_init="AEGIS_C_rmt_abl_random_init"
abl_random_init_no_kl="AEGIS_C_rmt_abl_random_init_no_kl"
abl_none="AEGIS_C_rmt_abl_none"
abl_no_kl="AEGIS_C_rmt_abl_no_kl"
abl_fixed_kl="AEGIS_C_rmt_abl_fixed_kl"
abl_no_calib="AEGIS_C_rmt_abl_no_calib"
dist_off="AEGIS_C_rmt_dist_off"
dist_constant="AEGIS_C_rmt_dist_constant"
dist_spin="AEGIS_C_rmt_dist_spin"
dist_ball="AEGIS_C_rmt_dist_ball"

env_dir="MiniGrid-${env}-v0"
train_for=$(echo "(${total_steps//_/} * (1.0 - $pretrain_percentage)) / 1" | bc)
run_dir() { echo "$LOG_DIR/$env_dir/PPO/$1/$mode/$2"; }
is_complete() { ls "$1"/train_models/train_model_*.zip > /dev/null 2>&1; }
has_reward_model() { ls "$1"/reward_models/reward_model_*.zip > /dev/null 2>&1; }
# A run folder with a reward model must also hold its pretraining checkpoint: without one, train.py would pretrain from
# scratch under the line's settings and stop there (e.g. a folder rebuilt from only its reward_models/)
needs_pretraining() {
  if ! ls "$2"/pretrain_model_*.zip > /dev/null 2>&1; then
    echo "ERROR: $1 seed $seed: $2 has a reward model but no pretrain_model_*.zip: copy the RL Oracle's (and its"
    echo "  rollout.csv, train.csv) there, or move the folder aside to start the line again"
    exit 1
  fi
}
redraw_args() { if [[ " $REDRAW_SEEDS " == *" $seed "* ]]; then echo --redraw=1; fi; }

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
    --rnd_err_norm=$rnd_err_norm $(redraw_args)
}

train() {
  PYTHONPATH=./ python3 src/train.py $(common_args) "$@"
}

# Trains a reward model on labelled pairs of clips, in the run's folder (from its pretraining checkpoint)
train_reward_model() {
  PYTHONPATH=./ python3 src/train_rm.py $(common_args) \
    --reward_learning_frequency=-1 \
    --reward_learning_rate=$reward_learning_rate \
    --curr_iter=0 \
    --train_for=$train_for \
    "$@"
}

# The training phase with the reward model in the run's reward_models/ folder (the human-feedback path): its reward
# alone, no environment reward and no intrinsic reward
train_with_reward_model() {
  train --reward_learning_frequency=-1 --curr_iter=0 --train_for=$train_for --rm_rew_coef=$rm_rew_coef \
    --rm_rew_norm=0 --merge_rm_true_rew=False --int_rew_decay=False --int_rew_coef=0 "$@"
}

# Starts a run from the RL Oracle's pretraining checkpoint and logs (truncated at the checkpoint by train.py)
init_from_pretraining() {
  local target_dir=$1
  mkdir -p "$target_dir"
  cp "$oracle_dir"/pretrain_model_*.zip "$oracle_dir"/rollout.csv "$oracle_dir"/train.csv "$target_dir"/
}

# A line whose reward model is trained in its run folder:
# <name> <group> <preference dir> <dataset> <rm_init_from_rl> [extra arguments: for the training phase]
# (rm_init_from_rl policy: the RL agent's frozen encoder and policy layers; none: random, the encoder trained. It and
# --rm_transition are saved with the reward model, and passed again to load it)
run_own_rm_line() {
  local name=$1 group=$2 prefs=$3 dataset=$4 init=$5; shift 5
  local dir=$(run_dir $group $seed)
  local labels="$prefs/$dataset/labels/preferences_raw.csv"
  if [ ! -f "$labels" ] || [ ! -d "$traj_data_dir/traj_data" ]; then
    echo "ERROR: $name needs $labels and $traj_data_dir/traj_data (the preference data: see the top of this script)"
    exit 1
  fi
  # A reward model (or a finished run) must not predate a dataset composed by tools.semantic_prefs.compose (in test/0)
  if [ "$prefs" = "$traj_data_dir" ]; then
    if has_reward_model "$dir" && [ -n "$(find "$dir"/reward_models -name 'reward_model_*.zip' ! -newer "$labels")" ]
    then
      echo "ERROR: $name seed $seed: its reward model predates $labels (composed since): move $dir aside to rerun"
      exit 1
    fi
  fi
  if is_complete "$dir"; then
    echo "$name seed $seed already done, skipping"
    return
  fi
  if ! has_reward_model "$dir"; then
    init_from_pretraining "$dir"
    train_reward_model --run_id=$seed --int_rew_source=$group --traj_data_dir=$traj_data_dir --preference_dir=$prefs \
      --exp_group_name=$dataset --preference_buffer_capacity=$data_rm_buffer --rm_init_from_rl=$init --rm_transition=1
  fi
  needs_pretraining "$name" "$dir"
  train_with_reward_model --run_id=$seed --int_rew_source=$group --rm_init_from_rl=$init --rm_transition=1 "$@"
}

# A line with the reward models of another line: <name> <group> <the other line's group> <rm_init_from_rl>
# [extra arguments: for the training phase]
run_reused_rm_line() {
  local name=$1 group=$2 rm_group=$3 init=$4; shift 4
  local dir=$(run_dir $group $seed)
  if is_complete "$dir"; then
    echo "$name seed $seed already done, skipping"
    return
  fi
  # Checked before the run folder is set up: a folder holding only the RL Oracle's checkpoint and logs would plot as
  # a finished run (plot_reward.py --partial)
  if ! has_reward_model "$(run_dir $rm_group $seed)"; then
    echo "ERROR: $name seed $seed needs the reward model of $rm_group seed $seed: run that line first"
    exit 1
  fi
  init_from_pretraining "$dir"
  mkdir -p "$dir"/reward_models
  cp "$(run_dir $rm_group $seed)"/reward_models/reward_model_*.zip "$dir"/reward_models/
  train_with_reward_model --run_id=$seed --int_rew_source=$group --rm_init_from_rl=$init --rm_transition=1 "$@"
}

# The two figures of training curves (plot_reward.py), with the runs in progress (--partial: also those of another
# copy), each step aggregated over the seeds that reached it. They plot the true reward of the episodes that ended in
# each rollout (SB3's 100-episode mean lags by up to 14 rollouts when episodes get long) and draw the lines' shared
# pretraining once, in grey. A failed plot does not stop the runs.
plot_curves() {
  local out=$1; shift
  { python3 scripts/replication/plot_reward.py --base_path $LOG_DIR --modes $mode "$@" \
      --column rollout/ep_true_rew_mean --shared_pretrain --partial --out $out --seeds $ALL_SEEDS 2>&1 \
      || echo "WARNING: the plot of $out failed"; } | grep -v "^Warning: Missing" || true
}
# The disturbance window shaded: the rollouts that start inside it (the pretraining ends at step 462,848 with the first
# rollout with the reward model; 4,096 steps per rollout)
disturbance_shade=$(python3 -c "import math; pre, it, phase = 462848, 4096, $train_for; run = pre + phase
print(pre + math.ceil(($dist_start * run - pre) / it) * it, pre + math.ceil(($dist_end * run - pre) / it) * it)")
plot_curve_figures() {
  local suffix=$1
  # Per data source, with the scored pairs solid and without them dashed; the legend below the plot in two columns,
  # and a zoomed inset of the steps right after the switch
  if draws data; then
    plot_curves reward_rm_test_data$suffix.png \
      --groups $oracle $pure_rl $locked $data_real $data_pretrain_all $data_pretrain --legend_ncol 2 \
      --linestyles $data_pretrain=-- $data_pretrain_all=- $data_real=-- $locked=- \
      --inset 460000 700000 0.5 1.0 --labels "$locked=RM (all pretrain+demo clips), locked"
  fi
  # No RL Oracle (the baseline is the locked line), spin and ball first, then off and constant, the detectors' blind
  # spot; the legend inside, top left; smoothed over 10 rollouts (centred)
  if draws disturbance; then
    plot_curves reward_rm_train_disturbance$suffix.png \
      --groups $locked $dist_spin $dist_ball $dist_off $dist_constant --legend_ncol 1 --legend_loc "upper left" \
      --shade $disturbance_shade --smoothing 10 --labels "$locked=Locked RM config"
  fi
}

for seed in $SEEDS; do
  oracle_dir=$(run_dir $oracle $seed)

  # RL Oracle: pretraining (--reward_learning_frequency=-1 stops after saving the pretraining checkpoint), then
  # training from that checkpoint with the environment reward. Every other line starts from its pretraining checkpoint
  if selected oracle; then
    if is_complete "$oracle_dir"; then
      echo "RL Oracle seed $seed already done, skipping"
    else
      if ! ls "$oracle_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
        train --run_id=$seed --int_rew_source=$oracle --reward_learning_frequency=-1
      fi
      train --run_id=$seed --int_rew_source=$oracle --reward_learning_frequency=0
    fi
  fi

  # PPO pretraining: the pretraining step of the RL Oracle's line, without AEGIS. It stops after saving the pretraining
  # checkpoint, so its monitor files keep the pretraining's episodes (a training phase would rewrite them)
  if selected ppo_pretrain; then
    ppo_pretrain_dir=$(run_dir $ppo_pretrain $seed)
    if ls "$ppo_pretrain_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
      echo "PPO pretraining seed $seed already done, skipping"
    else
      train --run_id=$seed --int_rew_source=$ppo_pretrain --reward_learning_frequency=-1
    fi
  fi

  if ! ls "$oracle_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
    echo "ERROR: no pretraining checkpoint in $oracle_dir: run the RL Oracle's line first (RUN_LINES=oracle)."
    exit 1
  fi

  # Pure RL: the environment reward without the intrinsic reward in the training phase
  if selected pure_rl; then
    pure_rl_dir=$(run_dir $pure_rl $seed)
    if is_complete "$pure_rl_dir"; then
      echo "Pure RL seed $seed already done, skipping"
    else
      init_from_pretraining "$pure_rl_dir"
      train --run_id=$seed --int_rew_source=$pure_rl --reward_learning_frequency=0 --int_rew_coef=0
    fi
  fi

  # The locked configuration, and the same on the other data sources (reward models of their own)
  locked_kl="--kl_coef=$kl_coef --kl_schedule=exponential"
  selected locked && run_own_rm_line "Locked" $locked $traj_data_dir $real_all_mirror_data policy \
    $locked_kl --rm_critic_calibration=1
  selected data_pretrain && run_own_rm_line "Locked, pretrain clips" $data_pretrain \
    $traj_data_dir $pretrain_only_data policy $locked_kl --rm_critic_calibration=1
  selected data_pretrain_all && run_own_rm_line "Locked, all pretrain clips" $data_pretrain_all \
    $traj_data_dir $pretrain_all_mirror_data policy $locked_kl --rm_critic_calibration=1
  selected data_real && run_own_rm_line "Locked, pretrain + demo clips" $data_real \
    "$RM_PREF_DIR" $control_group_data policy $locked_kl --rm_critic_calibration=1

  # The drift-prevention ablation. The random-init line trains its reward models in its run folder; the two
  # combinations reuse them, and the other lines reuse the locked line's, so that only the training phase differs
  selected abl_random_init && run_own_rm_line "Ablation, random RM init" $abl_random_init \
    $traj_data_dir $real_all_mirror_data none $locked_kl --rm_critic_calibration=1
  selected abl_random_init_no_kl && run_reused_rm_line "Ablation, random RM init, no KL" \
    $abl_random_init_no_kl $abl_random_init none --kl_coef=0 --rm_critic_calibration=1
  selected abl_none && run_reused_rm_line "Ablation, no measures" $abl_none $abl_random_init none \
    --kl_coef=0 --rm_critic_calibration=0
  selected abl_no_kl && run_reused_rm_line "Ablation, no KL" $abl_no_kl $locked policy \
    --kl_coef=0 --rm_critic_calibration=1
  selected abl_fixed_kl && run_reused_rm_line "Ablation, fixed KL" $abl_fixed_kl $locked policy \
    --kl_coef=$kl_coef --kl_schedule=none --rm_critic_calibration=1
  selected abl_no_calib && run_reused_rm_line "Ablation, no critic calibration" $abl_no_calib $locked policy \
    $locked_kl --rm_critic_calibration=0

  # Runs that drift on purpose: the locked configuration, on its reward models, with a disturbance over the window
  disturbed="$locked_kl --rm_critic_calibration=1 --rm_disturbance_start=$dist_start --rm_disturbance_end=$dist_end"
  selected dist_off && run_reused_rm_line "Disturbance, reward off" $dist_off $locked policy \
    $disturbed --rm_disturbance=off
  selected dist_constant && run_reused_rm_line "Disturbance, constant reward" $dist_constant $locked policy \
    $disturbed --rm_disturbance=constant --rm_disturbance_size=$dist_constant_size
  selected dist_spin && run_reused_rm_line "Disturbance, spinning rewarded" $dist_spin $locked policy \
    $disturbed --rm_disturbance=spin --rm_disturbance_size=$dist_spin_size --rm_spin_cap=$dist_spin_cap
  selected dist_ball && run_reused_rm_line "Disturbance, carrying the ball rewarded" $dist_ball $locked policy \
    $disturbed --rm_disturbance=ball --rm_disturbance_size=$dist_ball_size --rm_spin_cap=$dist_spin_cap \
    --rm_ball_grace=$dist_ball_grace

  plot_curve_figures _progress
done

# The final outputs. The curves also show the runs another copy may still be running (the copy that finishes last
# writes the complete figures); the progress figures are removed
plot_curve_figures ""
draws data && rm -f figures/reward_rm_test_data_progress.png
draws disturbance && rm -f figures/reward_rm_train_disturbance_progress.png
# The other outputs read finished runs: every seed of their lines
other_output() {
  { "$@" 2>&1 || echo "WARNING: $* failed (are all the runs of its lines finished?)"; }
}
draws ablation && other_output python3 scripts/replication/plot_ablation_seeds.py
draws drift && OMP_NUM_THREADS=2 other_output python3 tools/drift_analysis/figure.py
draws gaps && OMP_NUM_THREADS=2 other_output python3 tools/drift_analysis/gaps.py
draws detectors && OMP_NUM_THREADS=2 other_output python3 tools/drift_analysis/disturbance.py
draws goal_share && other_output python3 scripts/replication/pretrain_goal_share.py
echo "All experiments of this copy done ($RUN_LINES)!"
