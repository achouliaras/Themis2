#!/bin/bash
# Thesis chapter 3, the Atari experiment (figures/atari_ppo_sac_long.png): PPO and SAC on Pong, MsPacman and Breakout,
# trained on the game's reward (pure RL) and on a reward model that learns from a synthetic teacher's preferences
# (RLHF). 5 million agent steps per run (20 million game frames), 3 seeds per case: 18 pure-RL and 18 RLHF runs.
#
#   scripts/replication/atari.sh                                       every run, one after the other, then the figure
#   RUNS=rlhf ALGOS=sac ENV_NAMES="Pong Breakout" RUN_IDS="0 1" scripts/replication/atari.sh       a part of them
#   A test of another reward-learning setting goes in a group of its own:
#   RUNS=rlhf ALGOS=ppo ENV_NAMES=Breakout RUN_IDS=1 GROUP_NAME=my_test SEGMENT_LENGTH=25 scripts/replication/atari.sh
#
# Overlapping commands can be started in several terminals: finished runs and runs another terminal is on are skipped,
# an interrupted run starts again from step 0 after its directory is moved to <group>/_old/, and RERUN=1 does the same
# with finished runs (scripts/run_utils.sh).
#
# Logs and checkpoints: ${LOG_DIR}/ALE-<game>-v5/<PPO|SAC>/NoModel/<group>/<run id>. The score is
# rollout/ep_info_true_rew_mean in rollout.csv, the true game score of the agent's training games (the other reward
# columns count clipped rewards per life). The reward model's logs are rm_train.csv and rm_rollout.csv.
# Time and memory per run on one RTX 4090: pure RL about 1.3 hours (PPO) and 3 hours (SAC), 7 GB for SAC's replay
# buffer; RLHF 7 to 8 hours (PPO, about 10 GB) and 11 to 15 hours (SAC, 15 to 19 GB).
#
# The agents. The same hyperparameters for every game, as in the works they come from:
#   PPO  RL Baselines3 Zoo and CleanRL's ppo_atari.py (Schulman et al., 2017), with a constant learning rate and clip
#        range (they anneal both to 0) and their orthogonal start of the networks (--policy_init=orthogonal).
#   SAC  CleanRL's sac_atari.py (the SAC-discrete of Christodoulou, 2019, with the target entropy lowered from 0.98 to
#        0.89), except the replay buffer: 100,000 transitions instead of 1,000,000.
# Both use AtariWrapper's 84x84 grayscale frames, 4 stacked, a feed-forward policy (no GRU) and no normalisation
# layers. The games are ALE's v5, which repeat the last action with probability 0.25 (sticky actions).
#
# An RLHF run, in the order it happens:
#   1. 3,000 steps of pretraining without the game's reward (random play: SAC makes no update in its first 20,000
#      steps, PPO three rollouts on no reward).
#   2. 21 rounds of reward learning, 5,500 queries in all, ever further apart (the label rate of Christiano et al.,
#      2017: 500000 / (step + 500000)). In a round the agent plays 50 episodes in the reward model's own envs, the
#      teacher compares pairs of 50-step clips of them by their true game score (unclipped; the agent's envs keep the
#      clipping), and the reward model trains on all the pairs labelled so far: 500 pairs and 200 epochs in the first
#      round, then 256 pairs and 50 epochs. The reward model is an ensemble of 3 that does not see the score and the
#      lives on the screen. Its episodes are cut at RM_MAX_EPISODE_STEPS game frames (4 per agent step).
#   3. Between the rounds the agent trains on the reward model's reward only, normalised and times RM_REW_COEF; SAC's
#      replay buffer is relabelled after each round.
# What differs between the six cases is in thesis_case below.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../.."   # the repo root
source "$script_dir/../run_utils.sh"

RUNS=${RUNS:-"pure rlhf"}
ALGOS=${ALGOS:-"ppo sac"}
ENV_NAMES=${ENV_NAMES:-"Pong MsPacman Breakout"}
RUN_IDS=${RUN_IDS:-"0 1 2"}
LOG_DIR=${LOG_DIR:-./logs}
TOTAL_STEPS=${TOTAL_STEPS:-5000000}
FIGURE=${FIGURE:-1}   # 0: do not draw the figure at the end

for run in $RUNS; do
  if [ "$run" != "pure" ] && [ "$run" != "rlhf" ]; then echo "RUNS takes pure and rlhf, not '$run'"; exit 1; fi
done
for algo in $ALGOS; do
  if [ "$algo" != "ppo" ] && [ "$algo" != "sac" ]; then echo "ALGOS takes ppo and sac, not '$algo'"; exit 1; fi
done

# The reward-learning settings of a case: its group in the logs and what it changes in the shared settings
#   RM_REW_NORM            1: the learned reward standardised; 3: divided by its standard deviation only, its mean kept
#                          (a reward model that is positive on most steps then also pays for staying alive)
#   RM_REW_COEF            the scale of the normalised reward
#   RM_MAX_EPISODE_STEPS   2000: the reward model's episodes cut at 500 agent steps; 8000: at 2,000, whole games of
#                          MsPacman and Breakout
#   RM_DROPOUT, RM_L2, RM_L2_ADAPT   the reward model regularised as in Christiano et al. (2017): a dropout rate on the
#                          features each member reads, and an L2 coefficient adapted after every epoch to keep the
#                          validation loss between 1.1 and 1.5 times the training loss
thesis_case() {
  case_group=AtariRLHF_long_v2 case_rm_rew_norm=1 case_rm_rew_coef=0.1 case_rm_max_episode_steps=2000
  case_rm_dropout=0 case_rm_l2=0 case_rm_l2_adapt=0
  case "$1 $2" in
    "ppo MsPacman") case_group=AtariRLHF_long_v2_reg case_rm_dropout=0.3 case_rm_l2=1e-4 case_rm_l2_adapt=1 ;;
    "ppo Breakout") case_group=AtariRLHF_long_v2_norm3_coef05_cap8000
                    case_rm_rew_norm=3 case_rm_rew_coef=0.05 case_rm_max_episode_steps=8000 ;;
    "sac MsPacman" | "sac Breakout") case_group=AtariRLHF_long_v2_cap8000 case_rm_max_episode_steps=8000 ;;
  esac
}

# A reward-learning setting changed from the command line is a test: it must not write into a thesis group
rlhf_settings="PRETRAIN_STEPS REWARD_LEARNING_FREQUENCY REWARD_LEARNING_DECAY MAX_FEEDBACK PAIR_NUM INIT_PAIR_NUM \
INIT_REWARD_EPOCHS REWARD_EPOCHS EPISODE_NUM SEGMENT_LENGTH SAMPLING_STRATEGY RM_BLANK_SCORE RM_REW_NORM RM_REW_COEF \
RM_MAX_EPISODE_STEPS RM_DROPOUT RM_L2 RM_L2_ADAPT"
changed=""
for setting in $rlhf_settings; do
  if [ -n "${!setting+set}" ]; then changed="$changed $setting"; fi
done
if [ -n "$changed" ] && [ -z "${GROUP_NAME:-}" ]; then
  echo "ERROR:$changed changed: give these runs their own GROUP_NAME (the default groups hold the thesis runs)"
  exit 1
fi

# The reward-learning settings shared by the six cases
PRETRAIN_STEPS=${PRETRAIN_STEPS:-3000}
REWARD_LEARNING_FREQUENCY=${REWARD_LEARNING_FREQUENCY:-250000}  # (the rounds' spacing without the decay)
REWARD_LEARNING_DECAY=${REWARD_LEARNING_DECAY:-500000}
MAX_FEEDBACK=${MAX_FEEDBACK:-5500}
PAIR_NUM=${PAIR_NUM:-256}
INIT_PAIR_NUM=${INIT_PAIR_NUM:-500}
INIT_REWARD_EPOCHS=${INIT_REWARD_EPOCHS:-200}
REWARD_EPOCHS=${REWARD_EPOCHS:-50}
EPISODE_NUM=${EPISODE_NUM:-50}
SEGMENT_LENGTH=${SEGMENT_LENGTH:-50}
SAMPLING_STRATEGY=${SAMPLING_STRATEGY:-Uniform}
RM_BLANK_SCORE=${RM_BLANK_SCORE:-1}
# src/train.py takes the pretraining as a share of the run and rounds its steps down: half a step more keeps the
# rounding from losing one
pretrain_percentage=$(awk "BEGIN { printf \"%.12f\", ($PRETRAIN_STEPS + 0.5) / $TOTAL_STEPS }")

# The agent's network, for both algorithms: the 3-layer CNN for 84x84 frames, 512 features, one hidden layer of 512
network="--policy_cnn_type=1 --features_dim=512 --latents_dim=512 --policy_mlp_layers=1 \
  --use_policy_rnn=0 --policy_cnn_norm=NoNorm --policy_mlp_norm=NoNorm \
  --activation_fn=relu --cnn_activation_fn=relu"
# SAC: 8 envs, one update per 4 transitions (8 updates every 4 steps of the 8 envs); the target networks are copied
# (tau=1) every 2,000 updates. n_steps only sets how often it logs.
sac_hyperparameters="--num_processes=8 --n_steps=128 \
  --batch_size=64 --buffer_size=100000 --learning_starts=20000 \
  --train_freq=4 --gradient_steps=8 --tau=1.0 --target_update_interval=2000 \
  --learning_rate=3e-4 --optimizer=adam --optim_eps=1e-4 --gamma=0.99 \
  --sac_ent_coef=auto --target_entropy_scale=0.89 --backup_entropy=True \
  --save_replay_buffer=0"
ppo_hyperparameters="--num_processes=8 --n_steps=128 \
  --batch_size=256 --n_epochs=4 \
  --learning_rate=2.5e-4 --optimizer=adam --optim_eps=1e-5 --gamma=0.99 --gae_lambda=0.95 \
  --clip_range=0.1 --clip_range_vf=-1 --ent_coef=0.01 --vf_coef=0.5 --max_grad_norm=0.5 --adv_norm=1 \
  --policy_init=orthogonal"
# The pure-RL group of each algorithm
pure_group_ppo=AtariPureRL_long_orth
pure_group_sac=AtariPureRL_long

for run in $RUNS; do
  for algo in $ALGOS; do
    hyperparameters_var=${algo}_hyperparameters
    for env_name in $ENV_NAMES; do
      if [ "$run" == "pure" ]; then
        pure_group_var=pure_group_$algo
        group=${GROUP_NAME:-${!pure_group_var}}
        model_prefix=train_model_
        run_args="--pretrain_percentage=0.0 --eval_freq=0 --eval_episodes=10 $network ${!hyperparameters_var}"
      else
        thesis_case $algo $env_name
        group=${GROUP_NAME:-$case_group}
        # (the synthetic teacher's loop saves its final model as train_model_step_<steps>.zip)
        model_prefix=train_model_step_
        # The reward model: three members on the 84x84 CNN, feed-forward as the agent, each trained on its own loss.
        # The preference buffer holds one round's episodes.
        reward_model="--reward_ensemble_size=3 --rm_member_loss=1 --model_cnn_type=1 --use_model_rnn=0 \
          --reward_epochs=$REWARD_EPOCHS --rm_rew_coef=${RM_REW_COEF:-$case_rm_rew_coef} \
          --rm_rew_norm=${RM_REW_NORM:-$case_rm_rew_norm} \
          --rm_blank_score=$RM_BLANK_SCORE --rm_dropout=${RM_DROPOUT:-$case_rm_dropout} \
          --rm_l2=${RM_L2:-$case_rm_l2} --rm_l2_adapt=${RM_L2_ADAPT:-$case_rm_l2_adapt} \
          --preference_buffer_capacity=$EPISODE_NUM \
          --rm_max_episode_steps=${RM_MAX_EPISODE_STEPS:-$case_rm_max_episode_steps}"
        # B-Pref's rational teacher: (beta, gamma, mistakes, skip, equal) = (-1, 1, 0, 0, 0)
        teacher="--reward_learning_frequency=$REWARD_LEARNING_FREQUENCY \
          --reward_learning_decay=$REWARD_LEARNING_DECAY \
          --max_feedback=$MAX_FEEDBACK --pair_num=$PAIR_NUM \
          --init_pair_num=$INIT_PAIR_NUM --init_reward_epochs=$INIT_REWARD_EPOCHS \
          --episode_num=$EPISODE_NUM --teacher_segment_length=$SEGMENT_LENGTH \
          --sampling_strategy=$SAMPLING_STRATEGY \
          --teacher_beta=-1 --teacher_gamma=1 --teacher_eps_mistake=0 --teacher_eps_skip=0 --teacher_eps_equal=0"
        run_args="--pretrain_percentage=$pretrain_percentage --eval_freq=0 --eval_episodes=10 $network \
          ${!hyperparameters_var} $reward_model $teacher"
      fi
      for run_id in $RUN_IDS; do
        # The directory that src/train.py logs the run to
        run_dir="$LOG_DIR/ALE-$env_name-v5/${algo^^}/NoModel/$group/$run_id"
        name="$env_name $algo $run run $run_id"
        if ! start_run "$name" "$run_dir" "$TOTAL_STEPS" $model_prefix; then continue; fi
        PYTHONPATH=./ python3 src/train.py \
          --algo=$algo \
          --log_dir=$LOG_DIR \
          --group_name=$group \
          --run_id=$run_id \
          --env_source=atari \
          --game_name=$env_name \
          --total_steps=$TOTAL_STEPS \
          --int_rew_source=NoModel \
          $run_args
        end_run "$name" "$run_dir"
      done
    done
  done
done

if [ "$FIGURE" != "0" ]; then python3 scripts/replication/plot_atari.py --base_path $LOG_DIR; fi
echo "All experiments done!"
