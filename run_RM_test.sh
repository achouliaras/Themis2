#!/bin/bash
# Pretraining -> training comparison on BlockedUnlockPickup. Every training run starts from the same pretraining
# checkpoint, the RL Oracle's:
#   RL Oracle      (AEGIS_Pure_RL):  the environment reward (and the intrinsic reward).
#   Intrinsic only (AEGIS_Int_only): the intrinsic (novelty) reward alone, no environment reward: does an RM line add
#                                    anything over novelty?
#   Extrinsic only (AEGIS_Ext_only): the environment reward alone, no intrinsic reward (--int_rew_coef=0): how much of
#                                    the RL Oracle's training phase is due to AEGIS?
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
#   RM policy init + KL     (AEGIS_C_rm_policy_kl):  and the agent has a fixed KL penalty to its pretrained policy
#                                                    (kl_coef, --kl_schedule=none).
#   RM policy init + KL x2  (AEGIS_C_rm_policy_kl2): with twice the fixed KL coefficient.
#   RM policy init + adaptive KL (AEGIS_C_rm_policy_akl): the KL coefficient starts at kl_coef and adapts to keep the
#                                KL near kl_target (as in RLHF); with a target above the early KL it relaxes gradually.
#   RM only                 (AEGIS_C_rm_only_control): as RM Control, without the intrinsic reward in the training
#                                phase (--int_rew_coef=0), with RM Control's reward models.
#   RM only, policy init    (AEGIS_C_rm_only_policy): as RM policy init, without the intrinsic reward in the
#                                training phase, with the policy-init reward models.
#   RM Control, RM coef x5  (AEGIS_C_rm_control_x5): as RM Control with rm_rew_coef x5, with RM Control's reward models.
#   Extrinsic + intrinsic + RM (AEGIS_C_rm_control_ext): as RM Control (rm_rew_coef, with its reward models) plus the
#                                environment reward (--merge_rm_true_rew=True): all three rewards together.
#   Extrinsic + RM          (AEGIS_C_ext_rm_control): as RM only (RM Control's reward models, no intrinsic reward) plus
#                                the environment reward: does the RM help the environment reward without AEGIS?
#   Extrinsic + RM, policy init (AEGIS_C_ext_rm_policy): as RM only, policy init, plus the environment reward.
# RM only lines whose RM Control reward model is trained on other preference data (no intrinsic reward in RL):
#   RM only, pretrain clips (AEGIS_C_rm_only_pretrain): group C without the try-03 clips (made by the trained
#                                checkpoint): 220 of 812 rows (110 pairs), from test/0/real_pretrain_only.
#   RM only, all real clips (AEGIS_C_rm_only_real): all of group C, retrained with the current code (optional; RM only
#                                = AEGIS_C_rm_only_control reuses RM Control's earlier reward models).
#   Prepare the data first: PYTHONPATH=./ python3 -m semantic_prefs.compose pretrain_only
# The same two data sources with the best RM setup (policy init + exponential KL, as RM policy init + exponential
# KL, without the intrinsic reward); each trains its policy-init reward models in its run folder (also on all real
# clips: the earlier policy-init reward models had the validation split that leaked mirrored pairs):
#   RM only, pretrain clips, policy init + KL (AEGIS_C_rm_only_pretrain_policy_kl)
#   RM only, all real clips, policy init + KL (AEGIS_C_rm_only_real_policy_kl)
# Both with a transition-aware reward model (RMt, --rm_transition=1 in both steps), which also reads how each step
# changed the observation: r = f(W z + V a + U (cnn(s') - cnn(s))), its U starting at zero (run_rmt_test.sh):
#   RMt pretrain clips, policy init + KL (AEGIS_C_rmt_only_pretrain_policy_kl)
#   RMt pretrain + demo clips, policy init + KL (AEGIS_C_rmt_only_real_policy_kl)
#   RM policy init + linear / exponential KL (AEGIS_C_rm_policy_kl_lin / _kl_exp): the KL coefficient anneals from
#                                kl_coef to 0 (linear) or to 1% of it (exponential) over the training phase.
#                                Every annealed schedule beat the fixed KL (final success, 9/9 seeds); exponential was
#                                best (and is the --kl_schedule default).
# The RMt (policy init + KL) with the pairs group C left unlabelled added, labelled by the point-based scorer of
# semantic_prefs (an idealised estimate of what annotating them would gain; run_rmt_test.sh):
#   RMt pretrain all clips, policy init + KL (AEGIS_C_rmt_only_pretrain_all_policy_kl): the 110 labelled pretrain pairs
#                                plus the 190 unlabelled ones, from test/0/real_pretrain_all.
#   RMt pretrain + demo all clips, policy init + KL (AEGIS_C_rmt_only_real_all_policy_kl): all of group C plus its 194
#                                unlabelled within-layout pairs, from test/0/real_all.
#   Prepare the data first: PYTHONPATH=./ python3 -m semantic_prefs.compose all_pairs --exclude_tries 3
#                           PYTHONPATH=./ python3 -m semantic_prefs.compose all_pairs
# The RMt pretrain + demo clips line with the critic calibration (--rm_critic_calibration=1 in RL: at the first RM
# rollout the critic's output is shifted to the level of the RM rewards, and the advantage statistics restart from that
# rollout; run_rmt_test.sh):
#   RMt pretrain + demo clips, policy init + KL, critic calibration (AEGIS_C_rmt_only_real_policy_kl_calib): the RL
#                                phase of AEGIS_C_rmt_only_real_policy_kl on its reward models, so that only the
#                                calibration differs: does the early dip after the switch go? (if so, the other RM lines
#                                may need it too, and a rerun)
# The RMt pretrain + demo all clips line with the critic calibration (on its reward models) and with the scored pairs in
# both orders (--mirror: the weight of group C's own pairs, which it stores twice; reward models of its own):
#   RMt pretrain + demo all clips, policy init + KL, critic calibration (AEGIS_C_rmt_only_real_all_policy_kl_calib)
#   RMt pretrain + demo all clips (scored pairs in both orders), policy init + KL (AEGIS_C_rmt_only_real_all_mirror_policy_kl):
#                                from test/0/real_all_mirror.
#   Prepare the data first: PYTHONPATH=./ python3 -m semantic_prefs.compose all_pairs --mirror --name real_all_mirror
# The candidate default RM line: the RMt on pretrain + demo all clips with the scored pairs in both orders, plus the
# critic calibration (in RL only); its reward models are trained in its run folder, after the fix of the validation
# loss (a mean over the validation pairs, in a fixed order), so they differ from the mirror line's:
#   RMt pretrain + demo all clips (scored pairs in both orders), policy init + KL, critic calibration
#                                (AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib): from test/0/real_all_mirror.
# A one-at-a-time sweep around the candidate default (not a grid; run_rmt_test.sh): how sensitive is it to its
# hyperparameters? Each line is the default line with one change (its values: kl_coef 0.1, rm_rew_coef 0.01, an RM
# ensemble of 3), with reward models of its own trained in its run folder (so it can run next to the default line):
#   kl_coef 0.05 / 0.2       (AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl005 / _kl02): in RL;
#   rm_rew_coef 0.005 / 0.02 (AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef0005 / _rmcoef002): in RL;
#   RM ensemble of 5         (AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_ens5): --reward_ensemble_size=5 in both
#                            steps (RL builds the reward model with it to load the saved one: SB3 compares the policy
#                            kwargs).
# The drift-prevention ablation around the locked configuration (rmt_sweep_rmcoef01: RMt, policy init, exponential KL,
# critic calibration, rm_rew_coef 0.1, on real_all_mirror; run_rmt_test.sh with REDRAW_SEEDS=7, as the locked line):
#   one measure removed at a time
#     random RM init  (AEGIS_C_rmt_abl_random_init): --rm_init_from_rl=none (random initialisation, its encoder trained
#                     with the RM), reward models of its own; KL and calibration kept
#     no KL           (AEGIS_C_rmt_abl_no_kl): --kl_coef=0, on the locked line's reward models
#     fixed KL        (AEGIS_C_rmt_abl_fixed_kl): kl_coef for the whole run (--kl_schedule=none), on its reward models
#     no calibration  (AEGIS_C_rmt_abl_no_calib): --rm_critic_calibration=0, on its reward models
#   and two combinations, on the random-init line's reward models
#     random RM init, no KL      (AEGIS_C_rmt_abl_random_init_no_kl): does the KL make up for the random init?
#     no measures                (AEGIS_C_rmt_abl_none): random init, no KL, no calibration
# Thirteen figures, each with the RL Oracle:
#   figures/reward_rm_test.png: the main lines, with the best KL schedule, and Extrinsic + intrinsic + RM;
#   figures/reward_rm_test_kl.png: the KL schedules;
#   figures/reward_rm_test_rm_strength.png: RM weight vs the intrinsic reward, and Extrinsic + intrinsic + RM;
#   figures/reward_rm_test_ext_vs_int.png: the reward sources (extrinsic, intrinsic, both, and all three), with the
#     Ext+Int decay line of XAI_EVAL (rerun by rerun_xai_eval.sh from the same checkpoint);
#   figures/reward_rm_test_no_int.png: no intrinsic reward in the training phase (extrinsic, RM, and both);
#   figures/reward_rm_test_data.png: RM only, the RMt with policy init + KL, trained on pretrain clips and all real
#     clips, each without and with (dashed, same hue) the scorer-labelled unlabelled pairs;
#   figures/reward_rm_test_calib.png: the RMt pretrain + demo clips line without and with (dash-dotted) the critic
#     calibration, and Pure RL with the RM lines' KL penalty to the pretrained policy (AEGIS_Ext_only_kl, dashed);
#   figures/reward_rm_test_real_all.png: the RMt pretrain + demo all clips line (dashed), with the critic calibration
#     (dash-dotted), with the scored pairs in both orders (dotted), and with both (solid: the candidate default);
#   figures/reward_rm_test_sweep_kl.png: the candidate default and its kl_coef sweep lines, with Pure RL;
#   figures/reward_rm_test_sweep_rm.png: the candidate default and its rm_rew_coef and RM ensemble sweep lines, with
#     Pure RL.
#   figures/reward_rm_test_sweep_rmcoef.png and _sweep_combo.png: the sweep's second round, rm_rew_coef 0.02 / 0.05 /
#     0.1 / 0.2 / 0.5, and rm_rew_coef 0.02 / 0.05 with kl_coef 0.05, against the candidate default and rm_rew_coef 0.02.
#   figures/reward_rm_train_ablation.png: the locked configuration and its drift-prevention ablation lines.
# FIGURES selects the figures this copy draws (default: all), e.g. FIGURES="data calib".
# Finished runs are skipped. The runs of the previous round (AEGIS_C_group, AEGIS_C_group_own_mem,
# AEGIS_C_group_policy_kl) and the earlier continuous pretraining -> training run (AEGIS_Pure_RL_single_run) stay in
# their folders.
# Runs are logged under ${LOG_DIR}/MiniGrid-${env}-v0/PPO/<group>/${mode}/<seed>; the figures are saved to figures/
# (and as *_progress.png after every seed, deleted once the final figures are drawn). Group C's preference data are read
# from ${RM_SOURCE_DIR}.
set -e

LOG_DIR=${LOG_DIR:-./logs}
RM_SOURCE_DIR=${RM_SOURCE_DIR:-./logs}
# Group C's labels (the label-studio folder of each experimental group)
RM_PREF_DIR=${RM_PREF_DIR:-/home/achouliaras/crowdsourcing-platform/label-studio/data}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
total_steps=${TOTAL_STEPS:-1_000_000}
# The lines this copy runs (default: all), so that two copies can share them, e.g. in two terminals:
#   RUN_LINES="int_only rm_control rm_own_mem" bash run_RM_test.sh
#   RUN_LINES="rm_policy rm_policy_kl rm_policy_kl2" bash run_RM_test.sh
# (Not LINES: bash sets LINES to the terminal height.)
ALL_LINES="oracle int_only ext_only rm_control rm_own_mem rm_policy rm_policy_kl rm_policy_kl2 rm_policy_akl rm_only_control rm_only_policy rm_control_x5 rm_policy_kl_lin rm_policy_kl_exp rm_control_ext ext_rm_control ext_rm_policy rm_only_pretrain rm_only_real rm_only_pretrain_policy_kl rm_only_real_policy_kl rmt_only_pretrain_policy_kl rmt_only_real_policy_kl rmt_only_pretrain_all_policy_kl rmt_only_real_all_policy_kl rmt_only_real_calib_policy_kl ext_only_kl rmt_only_real_all_calib_policy_kl rmt_only_real_all_mirror_policy_kl rmt_only_real_all_mirror_calib_policy_kl rmt_sweep_kl005 rmt_sweep_kl02 rmt_sweep_rmcoef0005 rmt_sweep_rmcoef002 rmt_sweep_ens5 rmt_sweep_rmcoef005 rmt_sweep_rmcoef01 rmt_sweep_rmcoef002_kl005 rmt_sweep_rmcoef005_kl005 rmt_sweep_rmcoef02 rmt_sweep_rmcoef05 rmt_final_pretrain rmt_final_pretrain_all rmt_final_real rmt_abl_random_init rmt_abl_random_init_no_kl rmt_abl_none rmt_abl_no_kl rmt_abl_fixed_kl rmt_abl_no_calib"
RUN_LINES=${RUN_LINES:-$ALL_LINES}
for line in $RUN_LINES; do
  if [[ " $ALL_LINES " != *" $line "* ]]; then
    echo "ERROR: unknown line '$line' in RUN_LINES (lines: $ALL_LINES)"
    exit 1
  fi
done
selected() { [[ " $RUN_LINES " == *" $1 "* ]]; }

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
rm_rew_coef_x5=0.05
rm_rew_norm=0
rm_source_group="AEGIS_C_group"

# Reward model training (as in test_rm.sh): group C's labels and trajectories of all seeds
exp_group_name="cgroup"
reward_learning_rate=3e-4 # the rate every reward model so far has trained at (3e-2 was never applied)
traj_data_dir="$RM_SOURCE_DIR/MiniGrid-${env}-v0/PPO/${rm_source_group}/test/0"
# Composed preference data (python3 -m semantic_prefs.compose pretrain_only), in test/0
pretrain_only_data="real_pretrain_only"
# Group C's pretrain rows + the scorer's labels for its unlabelled pretrain pairs (compose all_pairs --exclude_tries 3)
pretrain_all_data="real_pretrain_all"
# All of group C + the scorer's labels for its unlabelled within-layout pairs (compose all_pairs)
real_all_data="real_all"
# The same with the scored pairs in both orders, as group C stores its labelled pairs (compose all_pairs --mirror
# --name real_all_mirror)
real_all_mirror_data="real_all_mirror"
# The final lines' data: the pretrain rows + the scored pretrain pairs in both orders (compose all_pairs --exclude_tries 3
# --mirror --name real_pretrain_all_mirror)
pretrain_all_mirror_data="real_pretrain_all_mirror"
# The locked RM configuration (2026-10-25): RMt, policy init, exponential KL kl_coef, critic calibration, rm_rew_coef 0.1
final_rm_rew_coef=0.1
# Reward-model buffer: 300 x 576 step rows (172,800 steps) cover group C's 400 clips (~30k steps) at ~0.25 GB instead
# of ~8 GB
data_rm_buffer=300
# Reward models trained with the policy init in the previous round (shared by the policy-init lines)
policy_init_rm_group="AEGIS_C_group_policy_kl"
# KL penalty to the pretrained policy
kl_coef=0.1
kl_coef2=0.2
# Adaptive KL (RM policy init + adaptive KL): starts at kl_coef; the fixed 0.1 runs reached KL 0.13 early and 0.37 at
# the end, so a 0.5 target relaxes the coefficient gradually; the horizon caps the change at 2% per iteration
kl_target=0.5
kl_horizon=40960
# The sweep around the candidate default (kl_coef, rm_rew_coef and the RM ensemble size of 3, one at a time)
sweep_kl_coef_low=0.05
sweep_kl_coef_high=0.2
sweep_rm_rew_coef_low=0.005
sweep_rm_rew_coef_high=0.02
sweep_ensemble_size=5
# Its second round: rm_rew_coef further up (higher was better on every seed), and with kl_coef 0.05
sweep_rm_rew_coef_05=0.05
sweep_rm_rew_coef_10=0.1
# Third round: further still (each step up was better on every seed so far)
sweep_rm_rew_coef_20=0.2
sweep_rm_rew_coef_50=0.5

# Experimental groups (the --int_rew_source names are the group folders, all AEGIS)
oracle="AEGIS_Pure_RL"
int_only="AEGIS_Int_only"
ext_only="AEGIS_Ext_only"
# Extrinsic only with the RM lines' KL penalty to the pretrained policy: is their early lag the KL's or the RM's?
ext_only_kl="AEGIS_Ext_only_kl"
rm_control="AEGIS_C_rm_control"
rm_own_mem="AEGIS_C_rm_own_mem"
rm_policy="AEGIS_C_rm_policy"
rm_policy_kl="AEGIS_C_rm_policy_kl"
rm_policy_kl2="AEGIS_C_rm_policy_kl2"
rm_policy_akl="AEGIS_C_rm_policy_akl"
rm_only_control="AEGIS_C_rm_only_control"
rm_only_policy="AEGIS_C_rm_only_policy"
rm_control_x5="AEGIS_C_rm_control_x5"
rm_control_ext="AEGIS_C_rm_control_ext"
ext_rm_control="AEGIS_C_ext_rm_control"
ext_rm_policy="AEGIS_C_ext_rm_policy"
# RM only (no intrinsic reward) with RM Control reward models trained on other preference data
rm_only_pretrain="AEGIS_C_rm_only_pretrain" # group C without the try-03 (trained-model) clips
rm_only_real="AEGIS_C_rm_only_real"         # all of group C, retrained with the current code (optional)
# The same with policy-init reward models and exponential KL
rm_only_pretrain_policy_kl="AEGIS_C_rm_only_pretrain_policy_kl"
rm_only_real_policy_kl="AEGIS_C_rm_only_real_policy_kl"
# And with the transition-aware reward model (RMt)
rmt_only_pretrain_policy_kl="AEGIS_C_rmt_only_pretrain_policy_kl"
rmt_only_real_policy_kl="AEGIS_C_rmt_only_real_policy_kl"
# The RMt with group C's unlabelled pairs added (scorer-labelled)
rmt_only_pretrain_all_policy_kl="AEGIS_C_rmt_only_pretrain_all_policy_kl"
rmt_only_real_all_policy_kl="AEGIS_C_rmt_only_real_all_policy_kl"
# The RMt pretrain + demo clips line with the critic calibration, on that line's reward models
rmt_only_real_calib_policy_kl="AEGIS_C_rmt_only_real_policy_kl_calib"
# The RMt pretrain + demo all clips line with the critic calibration (on its reward models), and with the scored pairs
# in both orders (reward models of its own)
rmt_only_real_all_calib_policy_kl="AEGIS_C_rmt_only_real_all_policy_kl_calib"
rmt_only_real_all_mirror_policy_kl="AEGIS_C_rmt_only_real_all_mirror_policy_kl"
# ... and with both (the candidate default; reward models of its own, trained after the validation-loss fix)
rmt_only_real_all_mirror_calib_policy_kl="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib"
# The sweep: the candidate default with one change each (reward models of their own)
rmt_sweep_kl005="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl005"
rmt_sweep_kl02="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl02"
rmt_sweep_rmcoef0005="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef0005"
rmt_sweep_rmcoef002="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef002"
rmt_sweep_ens5="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_ens5"
rmt_sweep_rmcoef005="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef005"
rmt_sweep_rmcoef01="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01"
# The final data-source lines, all with the locked configuration (the pretrain + demo all clips one is rmt_sweep_rmcoef01)
rmt_final_pretrain="AEGIS_C_rmt_final_pretrain"
rmt_final_pretrain_all="AEGIS_C_rmt_final_pretrain_all"
rmt_final_real="AEGIS_C_rmt_final_real"
# The drift-prevention ablation around the locked configuration (rmt_sweep_rmcoef01)
rmt_abl_random_init="AEGIS_C_rmt_abl_random_init"
rmt_abl_random_init_no_kl="AEGIS_C_rmt_abl_random_init_no_kl"
rmt_abl_none="AEGIS_C_rmt_abl_none"
rmt_abl_no_kl="AEGIS_C_rmt_abl_no_kl"
rmt_abl_fixed_kl="AEGIS_C_rmt_abl_fixed_kl"
rmt_abl_no_calib="AEGIS_C_rmt_abl_no_calib"
rmt_sweep_rmcoef002_kl005="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef002_kl005"
rmt_sweep_rmcoef005_kl005="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef005_kl005"
rmt_sweep_rmcoef02="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef02"
rmt_sweep_rmcoef05="AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef05"
ext_int_decay="AEGIS_Ext_Int_decay@XAI_EVAL"
rm_policy_kl_lin="AEGIS_C_rm_policy_kl_lin"
rm_policy_kl_exp="AEGIS_C_rm_policy_kl_exp"

env_dir="MiniGrid-${env}-v0"
train_for=$(echo "(${total_steps//_/} * (1.0 - $pretrain_percentage)) / 1" | bc)
run_dir() { echo "$LOG_DIR/$env_dir/PPO/$1/$mode/$2"; }
is_complete() { ls "$1"/train_models/train_model_*.zip > /dev/null 2>&1; }
has_reward_model() { ls "$1"/reward_models/reward_model_*.zip > /dev/null 2>&1; }
# A run folder with a reward model must also hold its pretraining checkpoint: without one, train.py would pretrain from
# scratch under the RM line's settings and stop there (e.g. a folder rebuilt from only its reward_models/)
needs_pretraining() {
  if ! ls "$2"/pretrain_model_*.zip > /dev/null 2>&1; then
    echo "ERROR: $1 seed $seed: $2 has a reward model but no pretrain_model_*.zip: copy the RL Oracle's (and its"
    echo "  rollout.csv, train.csv) there, or move the folder aside to start the line again"
    exit 1
  fi
}

# Seeds whose runs take another random draw of the network initialisation and exploration (--redraw=1; the layouts stay
# the run_id's), e.g. REDRAW_SEEDS=7: set it for every step of those seeds, the RL Oracle's pretraining included
REDRAW_SEEDS=${REDRAW_SEEDS:-}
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

# Starts a run from the RL Oracle's pretraining checkpoint and logs (truncated at the checkpoint by train.py)
init_from_pretraining() {
  local target_dir=$1
  mkdir -p "$target_dir"
  cp "$oracle_dir"/pretrain_model_*.zip "$oracle_dir"/rollout.csv "$oracle_dir"/train.csv "$target_dir"/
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
  needs_pretraining "$name" "$dir"
  train_with_reward_model --run_id=$seed --int_rew_source=$group "$@"
}

# An RM-only line (no intrinsic reward) whose reward model is trained in its run folder on other preference data:
# <name> <group> <traj_data_dir> <preference_dir> <exp_group_name> <rm_init_from_rl> <rm_args> [extra arguments: for RL]
# (rm_init_from_rl none: RM Control's trainable encoder; policy: the RL agent's frozen encoder and policy layers;
# rm_args: reward model settings for both steps, "" for none, e.g. --rm_transition=1: saved with the reward model, and
# passed again to load it)
run_rm_only_data_line() {
  local name=$1 group=$2 data=$3 prefs=$4 exp=$5 init=$6 rm_args=$7; shift 7
  local dir=$(run_dir $group $seed)
  local labels="$prefs/$exp/labels/preferences_raw.csv"
  if [ ! -f "$labels" ] || [ ! -d "$data/traj_data" ]; then
    echo "ERROR: $name needs $labels and $data/traj_data: run"
    echo "  PYTHONPATH=./ python3 -m semantic_prefs.compose pretrain_only   (real_pretrain_only; and:"
    echo "  all_pairs: real_all; all_pairs --exclude_tries 3: real_pretrain_all;"
    echo "  all_pairs --mirror --name real_all_mirror: real_all_mirror)"
    exit 1
  fi
  # A reward model (or a finished run) must not predate a folder composed by semantic_prefs.compose (in test/0): e.g.
  # after real_all is composed again, its runs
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
    train_reward_model --run_id=$seed --int_rew_source=$group --traj_data_dir=$data --preference_dir=$prefs \
      --exp_group_name=$exp --preference_buffer_capacity=$data_rm_buffer --rm_init_from_rl=$init $rm_args
  fi
  needs_pretraining "$name" "$dir"
  train_with_reward_model --run_id=$seed --int_rew_source=$group --int_rew_coef=0 --rm_init_from_rl=$init $rm_args "$@"
}

# A policy-init line, with the reward model trained earlier with the policy init (extra arguments: for RL)
# A line with the reward models of another group (extra arguments: for RL)
run_reused_rm_line() {
  local name=$1 group=$2 rm_group=$3; shift 3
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
  train_with_reward_model --run_id=$seed --int_rew_source=$group "$@"
}

# A policy-init line, with the reward models trained earlier with the policy init (extra arguments: for RL)
# (--rm_init_from_rl only records the setting in r_model_kwargs.pkl here: the trained reward model is loaded)
run_policy_init_line() {
  local name=$1 group=$2; shift 2
  run_reused_rm_line "$name" $group $policy_init_rm_group --rm_init_from_rl=policy "$@"
}

# Progress figures (figures/reward_rm_test[_<figure>]_progress.png), updated after every seed: they include runs in
# progress (also those of another copy running other RUN_LINES), each step aggregated over the seeds that reached it,
# and print how far each seed got. A failed plot does not stop the runs.
# (legend orders chosen for colour separation of neighbouring entries; the main figure has the best KL schedule)
main_groups="$oracle $int_only $rm_control $rm_own_mem $rm_policy_kl_exp $rm_control_ext"
kl_groups="$oracle $int_only $rm_policy $rm_policy_kl $rm_policy_akl $rm_policy_kl_lin $rm_policy_kl_exp"
rm_strength_groups="$oracle $rm_control $rm_control_x5 $rm_only_control $rm_only_policy $rm_control_ext"
ext_vs_int_groups="$oracle $ext_only $ext_int_decay $int_only $rm_control_ext"
no_int_groups="$oracle $ext_only $rm_only_control $ext_rm_control $rm_only_policy $ext_rm_policy"
# Data-source figure: RL Oracle and Extrinsic only vs the RMt with policy init + KL trained on group C without / with
# the trained-model clips, each without and with group C's unlabelled pairs, scorer-labelled (same hue: with them
# dashed)
data_groups="$oracle $ext_only $rmt_sweep_rmcoef01 $rmt_final_real $rmt_final_pretrain_all $rmt_final_pretrain"
# Critic calibration: the RMt pretrain + demo clips line without and with it (dash-dotted, same hue)
calib_groups="$oracle $ext_only $ext_only_kl $rmt_only_real_policy_kl $rmt_only_real_calib_policy_kl"
# The RMt pretrain + demo all clips line, with the critic calibration, with the scored pairs in both orders, and with
# both (the candidate default)
real_all_groups="$oracle $ext_only $rmt_only_real_all_policy_kl $rmt_only_real_all_calib_policy_kl \
$rmt_only_real_all_mirror_policy_kl $rmt_only_real_all_mirror_calib_policy_kl"
# The sweep around the candidate default: kl_coef, and the RM's weight and ensemble size
sweep_kl_groups="$oracle $ext_only $rmt_only_real_all_mirror_calib_policy_kl $rmt_sweep_kl005 $rmt_sweep_kl02"
sweep_rm_groups="$oracle $ext_only $rmt_only_real_all_mirror_calib_policy_kl $rmt_sweep_rmcoef0005 \
$rmt_sweep_rmcoef002 $rmt_sweep_ens5"
# Its second round: the rm_rew_coef trend, and rm_rew_coef with kl_coef 0.05
sweep_rmcoef_groups="$oracle $ext_only $rmt_only_real_all_mirror_calib_policy_kl $rmt_sweep_rmcoef002 \
$rmt_sweep_rmcoef005 $rmt_sweep_rmcoef01 $rmt_sweep_rmcoef02 $rmt_sweep_rmcoef05"
sweep_combo_groups="$oracle $ext_only $rmt_only_real_all_mirror_calib_policy_kl $rmt_sweep_rmcoef002 \
$rmt_sweep_rmcoef002_kl005 $rmt_sweep_rmcoef005_kl005"
# The drift-prevention ablation: the locked configuration and each line with measures removed
ablation_groups="$oracle $rmt_sweep_rmcoef01 $rmt_abl_random_init $rmt_abl_no_kl $rmt_abl_fixed_kl $rmt_abl_no_calib \
$rmt_abl_random_init_no_kl $rmt_abl_none"
ALL_FIGURES="main kl rm_strength ext_vs_int no_int data calib real_all sweep_kl sweep_rm sweep_rmcoef sweep_combo ablation"
figures=${FIGURES:-$ALL_FIGURES}
for figure in $figures; do
  if [[ " $ALL_FIGURES " != *" $figure "* ]]; then
    echo "ERROR: unknown figure '$figure' in FIGURES (figures: $ALL_FIGURES)"
    exit 1
  fi
done
# Legend columns (default 2; the data and calib figures' labels are too long for two)
data_ncol=1
# The data figure: per data source, with the scored pairs solid and without them dashed (the locked-configuration line
# of pretrain + demo all clips, rmt_sweep_rmcoef01, in the pretrain + demo hue)
data_styles="$rmt_final_pretrain=-- $rmt_final_pretrain_all=- $rmt_final_real=-- $rmt_sweep_rmcoef01=-"
data_colors="$rmt_sweep_rmcoef01=#4a3aa7"
# ... and its legend inside the plot, bottom right (plot_reward.py --legend_loc)
data_legend="lower right"
# ... ending at step 940000, left of the (pretrain clips) band's late dip (plot_reward.py --legend_right)
data_legend_right=940000
# ... and a zoomed inset of the steps right after the switch (plot_reward.py --inset X0 X1 Y0 Y1)
data_inset="460000 700000 0.5 1.0"
calib_ncol=1
real_all_ncol=1
sweep_kl_ncol=1
sweep_rm_ncol=1
sweep_rmcoef_ncol=1
sweep_combo_ncol=1
ablation_ncol=1
# (the ablation figure: for watching the ablation runs; the thesis figures are drawn separately)
figure_file() {
  case $1 in
    main) echo reward_rm_test$2.png ;;
    ablation) echo reward_rm_train_ablation$2.png ;;
    *) echo reward_rm_test_$1$2.png ;;
  esac
}
plot_figures() {
  local suffix=$1
  for figure in $figures; do
    local groups_var=${figure}_groups ncol_var=${figure}_ncol styles_var=${figure}_styles colors_var=${figure}_colors
    local legend_var=${figure}_legend legend_right_var=${figure}_legend_right inset_var=${figure}_inset
    { python3 plot_reward.py --base_path $LOG_DIR --modes $mode --groups ${!groups_var} \
        --out $(figure_file $figure $suffix) --seeds $SEEDS --legend_ncol ${!ncol_var:-2} \
        ${!styles_var:+--linestyles ${!styles_var}} ${!colors_var:+--colors ${!colors_var}} \
        ${!legend_var:+--legend_loc "${!legend_var}"} \
        ${!legend_right_var:+--legend_right ${!legend_right_var}} ${!inset_var:+--inset ${!inset_var}} --partial 2>&1 \
        || echo "WARNING: the $figure plot failed"; } | grep -v "^Warning: Missing" || true
  done
}
plot_progress() { plot_figures _progress; }
# (a copy still running other RUN_LINES draws them again after its next seed)
remove_progress_figures() { for figure in $figures; do rm -f figures/$(figure_file $figure _progress); done; }

for seed in $SEEDS; do
  oracle_dir=$(run_dir $oracle $seed)
  int_only_dir=$(run_dir $int_only $seed)
  ext_only_dir=$(run_dir $ext_only $seed)

  # RL Oracle (line oracle): pretraining (--reward_learning_frequency=-1 stops after saving the pretraining checkpoint),
  # then training from that checkpoint with the environment reward. Every other line starts from its pretraining
  # checkpoint, so it runs first (e.g. seed 7's redrawn pretraining: REDRAW_SEEDS=7 SEEDS=7 RUN_LINES=oracle)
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

  if ! ls "$oracle_dir"/pretrain_model_*.zip > /dev/null 2>&1; then
    echo "ERROR: no pretraining checkpoint in $oracle_dir: run the RL Oracle's line first (RUN_LINES=oracle)."
    exit 1
  fi

  # Intrinsic only: the environment reward is not used in the training phase (--ext_rew_coef=0). (Not
  # --rm_rew_coef=0, which skips the reward model and gives the agent the environment reward.)
  if selected int_only; then
    if is_complete "$int_only_dir"; then
      echo "Intrinsic only seed $seed already done, skipping"
    else
      init_from_pretraining "$int_only_dir"
      train --run_id=$seed --int_rew_source=$int_only --reward_learning_frequency=0 --ext_rew_coef=0
    fi
  fi

  # Extrinsic only: the environment reward without the intrinsic reward in the training phase (--int_rew_coef=0)
  if selected ext_only; then
    if is_complete "$ext_only_dir"; then
      echo "Extrinsic only seed $seed already done, skipping"
    else
      init_from_pretraining "$ext_only_dir"
      train --run_id=$seed --int_rew_source=$ext_only --reward_learning_frequency=0 --int_rew_coef=0
    fi
  fi
  # Extrinsic only + KL: the same with the RM lines' KL penalty (kl_coef, exponential schedule)
  if selected ext_only_kl; then
    ext_only_kl_dir=$(run_dir $ext_only_kl $seed)
    if is_complete "$ext_only_kl_dir"; then
      echo "Extrinsic only + KL seed $seed already done, skipping"
    else
      init_from_pretraining "$ext_only_kl_dir"
      train --run_id=$seed --int_rew_source=$ext_only_kl --reward_learning_frequency=0 --int_rew_coef=0 \
        --kl_coef=$kl_coef --kl_schedule=exponential
    fi
  fi

  selected rm_control && run_rm_line "RM Control" $rm_control
  selected rm_own_mem && run_rm_line "RM own memories" $rm_own_mem --rm_own_memories=1
  selected rm_policy && run_policy_init_line "RM policy init" $rm_policy
  selected rm_policy_kl && run_policy_init_line "RM policy init + KL" $rm_policy_kl --kl_coef=$kl_coef \
    --kl_schedule=none
  selected rm_policy_kl2 && run_policy_init_line "RM policy init + KL x2" $rm_policy_kl2 --kl_coef=$kl_coef2 \
    --kl_schedule=none
  selected rm_policy_akl && run_policy_init_line "RM policy init + adaptive KL" $rm_policy_akl --kl_coef=$kl_coef \
    --kl_schedule=adaptive --kl_target=$kl_target --kl_horizon=$kl_horizon
  selected rm_policy_kl_lin && run_policy_init_line "RM policy init + linear KL" $rm_policy_kl_lin --kl_coef=$kl_coef \
    --kl_schedule=linear
  selected rm_policy_kl_exp && run_policy_init_line "RM policy init + exponential KL" $rm_policy_kl_exp \
    --kl_coef=$kl_coef --kl_schedule=exponential
  # RM only: no intrinsic reward in the training phase (each run loads the pretraining checkpoint in a new process)
  selected rm_only_control && run_reused_rm_line "RM only" $rm_only_control $rm_control --int_rew_coef=0
  selected rm_only_policy && run_policy_init_line "RM only, policy init" $rm_only_policy --int_rew_coef=0
  selected rm_control_x5 && run_reused_rm_line "RM Control, RM coef x5" $rm_control_x5 $rm_control \
    --rm_rew_coef=$rm_rew_coef_x5
  # All three rewards: the environment reward added to the RM's (overrides train_with_reward_model's False)
  selected rm_control_ext && run_reused_rm_line "Extrinsic + intrinsic + RM" $rm_control_ext $rm_control \
    --merge_rm_true_rew=True
  # No intrinsic reward: the environment reward added to the RM's
  selected ext_rm_control && run_reused_rm_line "Extrinsic + RM" $ext_rm_control $rm_control \
    --merge_rm_true_rew=True --int_rew_coef=0
  selected ext_rm_policy && run_policy_init_line "Extrinsic + RM, policy init" $ext_rm_policy \
    --merge_rm_true_rew=True --int_rew_coef=0
  # RM only with reward models trained on other preference data
  selected rm_only_pretrain && run_rm_only_data_line "RM only, pretrain clips" $rm_only_pretrain $traj_data_dir \
    $traj_data_dir $pretrain_only_data none ""
  selected rm_only_real && run_rm_only_data_line "RM only, all real clips" $rm_only_real $traj_data_dir \
    "$RM_PREF_DIR" $exp_group_name none ""
  # The same with the best RM setup: policy-init reward models and exponential KL
  selected rm_only_pretrain_policy_kl && run_rm_only_data_line "RM only, pretrain clips, policy init + KL" \
    $rm_only_pretrain_policy_kl $traj_data_dir $traj_data_dir $pretrain_only_data policy "" \
    --kl_coef=$kl_coef --kl_schedule=exponential
  selected rm_only_real_policy_kl && run_rm_only_data_line "RM only, all real clips, policy init + KL" \
    $rm_only_real_policy_kl $traj_data_dir "$RM_PREF_DIR" $exp_group_name policy "" \
    --kl_coef=$kl_coef --kl_schedule=exponential
  # Both data sources with the RMt
  selected rmt_only_pretrain_policy_kl && run_rm_only_data_line "RMt, pretrain clips, policy init + KL" \
    $rmt_only_pretrain_policy_kl $traj_data_dir $traj_data_dir $pretrain_only_data policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential
  selected rmt_only_real_policy_kl && run_rm_only_data_line "RMt, all real clips, policy init + KL" \
    $rmt_only_real_policy_kl $traj_data_dir "$RM_PREF_DIR" $exp_group_name policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential
  # Both with group C's unlabelled pairs added (scorer-labelled)
  selected rmt_only_pretrain_all_policy_kl && run_rm_only_data_line "RMt, pretrain all clips, policy init + KL" \
    $rmt_only_pretrain_all_policy_kl $traj_data_dir $traj_data_dir $pretrain_all_data policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential
  selected rmt_only_real_all_policy_kl && run_rm_only_data_line "RMt, pretrain + demo all clips, policy init + KL" \
    $rmt_only_real_all_policy_kl $traj_data_dir $traj_data_dir $real_all_data policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential
  # The RMt pretrain + demo clips line with the critic calibration, on that line's reward models: its RL step's
  # arguments plus --rm_critic_calibration=1 (--rm_transition=1 to load the RMt), so that only the calibration differs
  selected rmt_only_real_calib_policy_kl && run_reused_rm_line \
    "RMt, pretrain + demo clips, policy init + KL, critic calibration" $rmt_only_real_calib_policy_kl \
    $rmt_only_real_policy_kl --int_rew_coef=0 --rm_init_from_rl=policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1
  # The RMt pretrain + demo all clips line with the critic calibration, on that line's reward models
  selected rmt_only_real_all_calib_policy_kl && run_reused_rm_line \
    "RMt, pretrain + demo all clips, policy init + KL, critic calibration" $rmt_only_real_all_calib_policy_kl \
    $rmt_only_real_all_policy_kl --int_rew_coef=0 --rm_init_from_rl=policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1
  # ... and with the scored pairs in both orders (their reward models trained in the run folder)
  selected rmt_only_real_all_mirror_policy_kl && run_rm_only_data_line \
    "RMt, pretrain + demo all clips (scored pairs in both orders), policy init + KL" $rmt_only_real_all_mirror_policy_kl \
    $traj_data_dir $traj_data_dir $real_all_mirror_data policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential
  # ... and with both: the mirror line plus the critic calibration in RL (reward models of its own, trained in the run
  # folder)
  selected rmt_only_real_all_mirror_calib_policy_kl && run_rm_only_data_line \
    "RMt, pretrain + demo all clips (scored pairs in both orders), policy init + KL, critic calibration" \
    $rmt_only_real_all_mirror_calib_policy_kl $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1
  # The sweep around it: the default line's arguments with one change each (reward models of their own). kl_coef in
  # place of the default's; rm_rew_coef appended after train_with_reward_model's (click keeps the last value)
  selected rmt_sweep_kl005 && run_rm_only_data_line "RMt default sweep, kl_coef $sweep_kl_coef_low" \
    $rmt_sweep_kl005 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$sweep_kl_coef_low --kl_schedule=exponential --rm_critic_calibration=1
  selected rmt_sweep_kl02 && run_rm_only_data_line "RMt default sweep, kl_coef $sweep_kl_coef_high" \
    $rmt_sweep_kl02 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$sweep_kl_coef_high --kl_schedule=exponential --rm_critic_calibration=1
  selected rmt_sweep_rmcoef0005 && run_rm_only_data_line "RMt default sweep, rm_rew_coef $sweep_rm_rew_coef_low" \
    $rmt_sweep_rmcoef0005 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 \
    --rm_rew_coef=$sweep_rm_rew_coef_low
  selected rmt_sweep_rmcoef002 && run_rm_only_data_line "RMt default sweep, rm_rew_coef $sweep_rm_rew_coef_high" \
    $rmt_sweep_rmcoef002 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 \
    --rm_rew_coef=$sweep_rm_rew_coef_high
  # Second round: rm_rew_coef 0.05 and 0.1, and rm_rew_coef 0.02 / 0.05 with kl_coef 0.05
  selected rmt_sweep_rmcoef005 && run_rm_only_data_line "RMt default sweep, rm_rew_coef $sweep_rm_rew_coef_05" \
    $rmt_sweep_rmcoef005 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 \
    --rm_rew_coef=$sweep_rm_rew_coef_05
  selected rmt_sweep_rmcoef01 && run_rm_only_data_line "RMt default sweep, rm_rew_coef $sweep_rm_rew_coef_10" \
    $rmt_sweep_rmcoef01 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 \
    --rm_rew_coef=$sweep_rm_rew_coef_10
  selected rmt_sweep_rmcoef002_kl005 && run_rm_only_data_line \
    "RMt default sweep, rm_rew_coef $sweep_rm_rew_coef_high + kl_coef $sweep_kl_coef_low" \
    $rmt_sweep_rmcoef002_kl005 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$sweep_kl_coef_low --kl_schedule=exponential --rm_critic_calibration=1 \
    --rm_rew_coef=$sweep_rm_rew_coef_high
  selected rmt_sweep_rmcoef005_kl005 && run_rm_only_data_line \
    "RMt default sweep, rm_rew_coef $sweep_rm_rew_coef_05 + kl_coef $sweep_kl_coef_low" \
    $rmt_sweep_rmcoef005_kl005 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$sweep_kl_coef_low --kl_schedule=exponential --rm_critic_calibration=1 \
    --rm_rew_coef=$sweep_rm_rew_coef_05
  # Third round: rm_rew_coef 0.2 and 0.5
  selected rmt_sweep_rmcoef02 && run_rm_only_data_line "RMt default sweep, rm_rew_coef $sweep_rm_rew_coef_20" \
    $rmt_sweep_rmcoef02 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 \
    --rm_rew_coef=$sweep_rm_rew_coef_20
  selected rmt_sweep_rmcoef05 && run_rm_only_data_line "RMt default sweep, rm_rew_coef $sweep_rm_rew_coef_50" \
    $rmt_sweep_rmcoef05 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    --rm_transition=1 --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 \
    --rm_rew_coef=$sweep_rm_rew_coef_50
  # (the ensemble size in rm_args, for both steps: RL must build the reward model as it was saved)
  selected rmt_sweep_ens5 && run_rm_only_data_line "RMt default sweep, RM ensemble of $sweep_ensemble_size" \
    $rmt_sweep_ens5 $traj_data_dir $traj_data_dir $real_all_mirror_data policy \
    "--rm_transition=1 --reward_ensemble_size=$sweep_ensemble_size" \
    --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1

  # The final data-source lines: the locked configuration on each data source (reward models of their own)
  selected rmt_final_pretrain && run_rm_only_data_line "RMt final, pretrain clips" $rmt_final_pretrain \
    $traj_data_dir $traj_data_dir $pretrain_only_data policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 --rm_rew_coef=$final_rm_rew_coef
  selected rmt_final_pretrain_all && run_rm_only_data_line "RMt final, pretrain all clips" $rmt_final_pretrain_all \
    $traj_data_dir $traj_data_dir $pretrain_all_mirror_data policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 --rm_rew_coef=$final_rm_rew_coef
  selected rmt_final_real && run_rm_only_data_line "RMt final, pretrain + demo clips" $rmt_final_real \
    $traj_data_dir "$RM_PREF_DIR" $exp_group_name policy --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 --rm_rew_coef=$final_rm_rew_coef

  # The drift-prevention ablation: the locked configuration (rmt_sweep_rmcoef01) with measures removed. The random-init
  # line trains its reward models in its run folder (random initialisation, encoder trained); the combinations reuse
  # them, and the other lines reuse the locked line's, so that only the RL side differs
  selected rmt_abl_random_init && run_rm_only_data_line "RMt ablation, random RM init" $rmt_abl_random_init \
    $traj_data_dir $traj_data_dir $real_all_mirror_data none --rm_transition=1 \
    --kl_coef=$kl_coef --kl_schedule=exponential --rm_critic_calibration=1 --rm_rew_coef=$final_rm_rew_coef
  selected rmt_abl_random_init_no_kl && run_reused_rm_line "RMt ablation, random RM init, no KL" \
    $rmt_abl_random_init_no_kl $rmt_abl_random_init --int_rew_coef=0 --rm_init_from_rl=none --rm_transition=1 \
    --kl_coef=0 --rm_critic_calibration=1 --rm_rew_coef=$final_rm_rew_coef
  selected rmt_abl_none && run_reused_rm_line "RMt ablation, no measures" $rmt_abl_none $rmt_abl_random_init \
    --int_rew_coef=0 --rm_init_from_rl=none --rm_transition=1 --kl_coef=0 --rm_critic_calibration=0 \
    --rm_rew_coef=$final_rm_rew_coef
  selected rmt_abl_no_kl && run_reused_rm_line "RMt ablation, no KL" $rmt_abl_no_kl $rmt_sweep_rmcoef01 \
    --int_rew_coef=0 --rm_init_from_rl=policy --rm_transition=1 --kl_coef=0 --rm_critic_calibration=1 \
    --rm_rew_coef=$final_rm_rew_coef
  selected rmt_abl_fixed_kl && run_reused_rm_line "RMt ablation, fixed KL" $rmt_abl_fixed_kl $rmt_sweep_rmcoef01 \
    --int_rew_coef=0 --rm_init_from_rl=policy --rm_transition=1 --kl_coef=$kl_coef --kl_schedule=none \
    --rm_critic_calibration=1 --rm_rew_coef=$final_rm_rew_coef
  selected rmt_abl_no_calib && run_reused_rm_line "RMt ablation, no critic calibration" $rmt_abl_no_calib \
    $rmt_sweep_rmcoef01 --int_rew_coef=0 --rm_init_from_rl=policy --rm_transition=1 --kl_coef=$kl_coef \
    --kl_schedule=exponential --rm_critic_calibration=0 --rm_rew_coef=$final_rm_rew_coef

  plot_progress
done

# The progress figures are also updated after every seed (see plot_progress). To update one in between, from the repo
# root (with the default LOG_DIR and SEEDS), e.g. the main figure:
# python3 plot_reward.py --base_path ./logs --modes RM_TEST --groups AEGIS_Pure_RL AEGIS_Int_only AEGIS_C_rm_control AEGIS_C_rm_own_mem AEGIS_C_rm_policy_kl_exp AEGIS_C_rm_control_ext --out reward_rm_test_progress.png --seeds 0 1 2 3 4 5 6 7 8 9 --partial
# the KL figure:
# python3 plot_reward.py --base_path ./logs --modes RM_TEST --groups AEGIS_Pure_RL AEGIS_Int_only AEGIS_C_rm_policy AEGIS_C_rm_policy_kl AEGIS_C_rm_policy_akl AEGIS_C_rm_policy_kl_lin AEGIS_C_rm_policy_kl_exp --out reward_rm_test_kl_progress.png --seeds 0 1 2 3 4 5 6 7 8 9 --partial
# and the RM strength figure:
# python3 plot_reward.py --base_path ./logs --modes RM_TEST --groups AEGIS_Pure_RL AEGIS_C_rm_control AEGIS_C_rm_control_x5 AEGIS_C_rm_only_control AEGIS_C_rm_only_policy AEGIS_C_rm_control_ext --out reward_rm_test_rm_strength_progress.png --seeds 0 1 2 3 4 5 6 7 8 9 --partial
# and the reward sources figure:
# python3 plot_reward.py --base_path ./logs --modes RM_TEST --groups AEGIS_Pure_RL AEGIS_Ext_only AEGIS_Ext_Int_decay@XAI_EVAL AEGIS_Int_only AEGIS_C_rm_control_ext --out reward_rm_test_ext_vs_int_progress.png --seeds 0 1 2 3 4 5 6 7 8 9 --partial
# and the no-intrinsic figure:
# python3 plot_reward.py --base_path ./logs --modes RM_TEST --groups AEGIS_Pure_RL AEGIS_Ext_only AEGIS_C_rm_only_control AEGIS_C_ext_rm_control AEGIS_C_rm_only_policy AEGIS_C_ext_rm_policy --out reward_rm_test_no_int_progress.png --seeds 0 1 2 3 4 5 6 7 8 9 --partial
# The final figures, with every line. With --partial they also show the runs another copy may still be running (the
# copy that finishes last writes the complete figures); once all runs are complete they are the same as without.
plot_figures ""
remove_progress_figures
echo "All experiments of this copy done ($RUN_LINES)!"
