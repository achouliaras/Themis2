#!/bin/bash
# Reward learning on the three Atari games of the Themis chapter (Pong, MsPacman, Breakout): an agent trained on a
# reward model that learns from a synthetic teacher's preferences, to compare with the agents of run_atari_rl.sh, which
# train on the game's reward. Same agents, games, seeds and length as those runs (GROUP_NAME=AtariPureRL_long there).
#
#   ./run_atari_rlhf.sh                              SAC, the chapter's algorithm: all nine runs, one after the other
#   ALGO=ppo ./run_atari_rlhf.sh                     PPO
#   RUN_IDS="0" ./run_atari_rlhf.sh                  a part of them, e.g. one seed per terminal
#   ENV_NAMES="Pong" RUN_IDS="0" ./run_atari_rlhf.sh
#   The settings under test (5,500 queries as Christiano et al., 2017, with their start of the reward model, their
#   decaying rate of labels over the whole run and the score hidden from the reward model; uniform queries):
#     ENV_NAMES="Pong" RUN_IDS="0" GROUP_NAME=AtariRLHF_long_v2 MAX_FEEDBACK=5500 PAIR_NUM=256 REWARD_EPOCHS=50 \
#       SAMPLING_STRATEGY=Uniform REWARD_LEARNING_DECAY=500000 INIT_PAIR_NUM=500 INIT_REWARD_EPOCHS=200 \
#       RM_BLANK_SCORE=1 ./run_atari_rlhf.sh       (for PPO: ALGO=ppo POLICY_INIT=orthogonal in front)
#
# Logs and checkpoints: ${LOG_DIR}/ALE-<game>-v5/<SAC|PPO>/${INT_REW_SOURCE}/${GROUP_NAME}/<run id>
# Scores: ep_info_true_rew_mean in rollout.csv (and wandb), the true game score of the agent's training games, the
# same column as in the pure-RL runs. The reward model's logs are rm_train.csv and rm_rollout.csv.
# Finished runs and runs another terminal is on are skipped, RERUN=1 runs finished ones again (run_utils.sh).
#
# The run, in the order it happens:
#   1. PRETRAIN_STEPS of pretraining without the game's reward. At the chapter's 3,000 steps this is random play: SAC
#      acts at random and makes no update for its first LEARNING_STARTS steps (PPO makes its first updates, on no
#      reward: its pretraining is three rollouts, 3,072 steps). No intrinsic reward is set: Themis2
#      keeps an intrinsic reward on after the pretraining, so INT_REW_SOURCE=StateEntropy would also add its bonus to
#      the whole training phase, which the pure-RL runs do not have.
#   2. Every REWARD_LEARNING_FREQUENCY steps, until MAX_FEEDBACK queries are spent (11 rounds by default, over the
#      first half of the run): the agent plays EPISODE_NUM episodes in the reward model's own envs, the teacher
#      compares PAIR_NUM pairs of SEGMENT_LENGTH-step clips of them by their true game score (unclipped; the agent's
#      own envs keep the clipping), and the reward model trains on all the pairs labelled so far.
#      With REWARD_LEARNING_DECAY=X the rounds that spend the budget are spread over the whole run instead, ever
#      further apart (the rate of Christiano et al.: X / (step + X)): at 500000, 5,500 queries and 5 million steps,
#      21 rounds, 60k steps apart at first and 500k at the end, 15 of them in the first 2 million steps.
#      INIT_PAIR_NUM and INIT_REWARD_EPOCHS give the first round its own number of pairs and of epochs (Christiano
#      et al.: 500 pairs and 200 epochs before the agent trains). RM_BLANK_SCORE=1 hides the rows of the frame with
#      the score (and the lives) from the reward model; the agent still sees them.
#   3. Between the rounds the agent trains on the reward model's reward only (standardised, times RM_REW_COEF);
#      SAC's replay buffer is relabelled after each round. RM_REW_NORM=1 (the default) subtracts the reward's mean,
#      so a life sums to about zero and losing it costs the agent nothing (the games end a life as an episode);
#      RM_REW_NORM=3 keeps the mean (divides by the standard deviation only), so a reward model that is positive on
#      most steps also pays for staying alive, as the game's points do. SAC has its entropy bonus for that.
#   The reward model can be regularised as Christiano et al. (2017) did, against learning its labelled pairs by heart
#   (on MsPacman its validation loss stayed above chance's 0.69 while its training loss fell to 0.2): RM_DROPOUT (a
#   rate on the features each member reads), RM_L2 (an L2 coefficient) and RM_L2_ADAPT=1 (the coefficient adapted
#   after every epoch to keep the validation loss between 1.1 and 1.5 times the training loss, from RM_L2).
#
# The reward-learning settings follow the chapter's table (ensemble of 3, 1,400 queries, 128 per round, disagreement
# sampling, B-Pref's rational teacher), with B-Pref's 50-step clips. The episodes that the reward model collects are
# cut at RM_MAX_EPISODE_STEPS game frames (2,000 frames are 500 agent steps), since its buffer needs a length and a
# game has none; the agent itself plays whole games, as in the pure-RL runs.
#
# Memory of the training process, by the last rounds: SAC about 11 GB at the default 1,400 queries (an estimate), of
# which its replay buffer 7 GB, the labelled clips 1.3 GB (1,750 pairs with the validation ones, 0.75 MB each: they
# are stored without their repeated frames) and a round's episodes up to 2 GB; PPO has no replay buffer, about 4 GB.
# With MAX_FEEDBACK=5500 the clips take 5 GB: 14.6 GB were measured for SAC and 10.4 GB for PPO (Pong). The env
# workers and wandb add about 4 GB per run.
# Time: the agent's 5 million steps as in run_atari_rl.sh (SAC about 3 hours, PPO 77 minutes) plus the reward
# model's training, which grows with the pairs labelled so far: about 50 minutes over the 11 default rounds
# (0.34 to 0.4 s per labelled pair per round of 100 epochs, from short runs and the first long ones). With more
# queries lower REWARD_EPOCHS: each round continues from the weights of the round before. Measured on Pong with
# MAX_FEEDBACK=5500 PAIR_NUM=256 REWARD_EPOCHS=50 (22 rounds): SAC 8.4 hours and PPO 6 hours a run, of which the
# reward model's rounds 4.2 to 4.6 hours.
ALGO=${ALGO:-sac}
LOG_DIR=${LOG_DIR:-./logs}
ENV_NAMES=${ENV_NAMES:-"Pong MsPacman Breakout"}
RUN_IDS=${RUN_IDS:-"0 1 2"}
TOTAL_STEPS=${TOTAL_STEPS:-5000000}
GROUP_NAME=${GROUP_NAME:-AtariRLHF_long}
EVAL_FREQ=${EVAL_FREQ:-0}
EVAL_EPISODES=${EVAL_EPISODES:-10}
BUFFER_SIZE=${BUFFER_SIZE:-100000}
LEARNING_STARTS=${LEARNING_STARTS:-20000}
# Pretraining
PRETRAIN_STEPS=${PRETRAIN_STEPS:-3000}
INT_REW_SOURCE=${INT_REW_SOURCE:-NoModel}
# Reward learning
REWARD_LEARNING_FREQUENCY=${REWARD_LEARNING_FREQUENCY:-250000}
REWARD_LEARNING_DECAY=${REWARD_LEARNING_DECAY:-0}
MAX_FEEDBACK=${MAX_FEEDBACK:-1400}
PAIR_NUM=${PAIR_NUM:-128}
INIT_PAIR_NUM=${INIT_PAIR_NUM:-0}
INIT_REWARD_EPOCHS=${INIT_REWARD_EPOCHS:-0}
RM_BLANK_SCORE=${RM_BLANK_SCORE:-0}
EPISODE_NUM=${EPISODE_NUM:-50}
SEGMENT_LENGTH=${SEGMENT_LENGTH:-50}
RM_MAX_EPISODE_STEPS=${RM_MAX_EPISODE_STEPS:-2000}
SAMPLING_STRATEGY=${SAMPLING_STRATEGY:-Disagreement}
REWARD_EPOCHS=${REWARD_EPOCHS:-100}
RM_REW_COEF=${RM_REW_COEF:-0.1}
RM_REW_NORM=${RM_REW_NORM:-1}
RM_DROPOUT=${RM_DROPOUT:-0}
RM_L2=${RM_L2:-0}
RM_L2_ADAPT=${RM_L2_ADAPT:-0}
POLICY_INIT=${POLICY_INIT:-default}  # PPO only, as in run_atari_rl.sh
# PPO's entropy coefficient, as in run_atari_rl.sh by default (0.01). Under a learned reward PPO's policy collapsed
# early on Breakout and MsPacman (entropy 0.1 and 0.6 while pure RL kept 1.0 and 2.0): a higher one is tested there
ENT_COEF=${ENT_COEF:-0.01}

# src/train.py takes the pretraining as a share of the run and rounds its steps down: half a step more keeps the
# rounding from losing one
pretrain_percentage=$(awk "BEGIN { printf \"%.12f\", ($PRETRAIN_STEPS + 0.5) / $TOTAL_STEPS }")

if [ "$ALGO" != "sac" ] && [ "$ALGO" != "ppo" ]; then
  echo "ALGO must be sac or ppo, not '$ALGO'"
  exit 1
fi

# The agent, as in run_atari_rl.sh for the same ALGO (keep the two in step)
network="--policy_cnn_type=1 --features_dim=512 --latents_dim=512 --policy_mlp_layers=1 \
  --use_policy_rnn=0 --policy_cnn_norm=NoNorm --policy_mlp_norm=NoNorm \
  --activation_fn=relu --cnn_activation_fn=relu"
if [ "$ALGO" == "sac" ]; then
  hyperparameters="--num_processes=8 --n_steps=128 \
    --batch_size=64 --buffer_size=$BUFFER_SIZE --learning_starts=$LEARNING_STARTS \
    --train_freq=4 --gradient_steps=8 --tau=1.0 --target_update_interval=2000 \
    --learning_rate=3e-4 --optimizer=adam --optim_eps=1e-4 --gamma=0.99 \
    --sac_ent_coef=auto --target_entropy_scale=0.89 --backup_entropy=True \
    --save_replay_buffer=0"
else
  hyperparameters="--num_processes=8 --n_steps=128 \
    --batch_size=256 --n_epochs=4 \
    --learning_rate=2.5e-4 --optimizer=adam --optim_eps=1e-5 --gamma=0.99 --gae_lambda=0.95 \
    --clip_range=0.1 --clip_range_vf=-1 --ent_coef=$ENT_COEF --vf_coef=0.5 --max_grad_norm=0.5 --adv_norm=1 \
    --policy_init=$POLICY_INIT"
fi

# The reward model: three members on the 84x84 CNN, feed-forward as the agent, each trained on its own loss (which
# disagreement sampling needs). The preference buffer holds one round's episodes.
reward_model="--reward_ensemble_size=3 --rm_member_loss=1 --model_cnn_type=1 --use_model_rnn=0 \
  --reward_epochs=$REWARD_EPOCHS --rm_rew_coef=$RM_REW_COEF --rm_rew_norm=$RM_REW_NORM \
  --rm_blank_score=$RM_BLANK_SCORE --rm_dropout=$RM_DROPOUT --rm_l2=$RM_L2 --rm_l2_adapt=$RM_L2_ADAPT \
  --preference_buffer_capacity=$EPISODE_NUM --rm_max_episode_steps=$RM_MAX_EPISODE_STEPS"
# B-Pref's rational teacher: (beta, gamma, mistakes, skip, equal) = (-1, 1, 0, 0, 0)
teacher="--reward_learning_frequency=$REWARD_LEARNING_FREQUENCY --reward_learning_decay=$REWARD_LEARNING_DECAY \
  --max_feedback=$MAX_FEEDBACK --pair_num=$PAIR_NUM \
  --init_pair_num=$INIT_PAIR_NUM --init_reward_epochs=$INIT_REWARD_EPOCHS \
  --episode_num=$EPISODE_NUM --teacher_segment_length=$SEGMENT_LENGTH --sampling_strategy=$SAMPLING_STRATEGY \
  --teacher_beta=-1 --teacher_gamma=1 --teacher_eps_mistake=0 --teacher_eps_skip=0 --teacher_eps_equal=0"

source "$(dirname "$0")/run_utils.sh"

for env_name in $ENV_NAMES; do
  for run_id in $RUN_IDS; do
    # The directory that src/train.py logs the run to
    run_dir="$LOG_DIR/ALE-$env_name-v5/${ALGO^^}/$INT_REW_SOURCE/$GROUP_NAME/$run_id"
    name="$env_name $ALGO reward learning run $run_id"
    # (the synthetic teacher's loop saves its final model as train_model_step_<steps>.zip)
    if ! start_run "$name" "$run_dir" "$TOTAL_STEPS" train_model_step_; then continue; fi
    PYTHONPATH=./ python3 src/train.py \
      --algo=$ALGO \
      --log_dir=$LOG_DIR \
      --group_name=$GROUP_NAME \
      --run_id=$run_id \
      --env_source=atari \
      --game_name=$env_name \
      --total_steps=$TOTAL_STEPS \
      --int_rew_source=$INT_REW_SOURCE \
      --pretrain_percentage=$pretrain_percentage \
      --eval_freq=$EVAL_FREQ \
      --eval_episodes=$EVAL_EPISODES \
      $network \
      $hyperparameters \
      $reward_model \
      $teacher
    end_run "$name" "$run_dir"
  done
done
echo "All experiments done!"
