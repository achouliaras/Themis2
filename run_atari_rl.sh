#!/bin/bash
# Pure RL on the three Atari games of the Themis chapter (Pong, MsPacman, Breakout): the agent trains on the game's
# reward, the baseline that the reward-model runs are compared with. 500,000 agent steps each, as in the chapter's
# figure (2 million game frames: one agent step is 4 frames).
#
#   ./run_atari_rl.sh                 SAC, the chapter's algorithm
#   ALGO=ppo ./run_atari_rl.sh        PPO
#   ALGO=ppo RUN_IDS="0 1" ./run_atari_rl.sh     a part of the runs, e.g. to split them over two terminals
#   ENV_NAMES="Pong" RUN_IDS="0" TOTAL_STEPS=5000000 GROUP_NAME=AtariPureRL_long ./run_atari_rl.sh
#                                     one long Pong run, to check that it is solved (in a group of its own: a run's
#                                     directory is set by game, algorithm, group and run id, not by its length)
#
# Overlapping commands can be started in several terminals: a run is skipped when it is finished (its final model is
# saved) and when another terminal is on it. A run that was interrupted starts again from step 0, after its directory
# is moved to ${GROUP_NAME}/_old/<run id>_<date>_<time> (its csv files would otherwise be appended to). RERUN=1 does
# the same with finished runs (run_utils.sh).
#
# Logs and checkpoints: ${LOG_DIR}/ALE-<game>-v5/<SAC|PPO>/NoModel/${GROUP_NAME}/<run id>
# Scores: ep_info_true_rew_mean in rollout.csv (and wandb), the true game score of the training games. The other
# reward columns count clipped rewards per life. Separate evaluation games are off (EVAL_FREQ=25000 plays
# EVAL_EPISODES of them every 25,000 steps and writes their scores to eval.csv).
#
# The hyperparameters are the same for every game, as in the works they come from:
#   SAC  CleanRL's sac_atari.py (the SAC-discrete of Christodoulou, 2019, with the target entropy lowered from 0.98 to
#        0.89 for runs longer than 100k steps), except the replay buffer: 100,000 transitions instead of 1,000,000,
#        which takes about 7 GB of RAM here (BUFFER_SIZE=500000 holds a whole run and takes about 33 GB).
#   PPO  RL Baselines3 Zoo and CleanRL's ppo_atari.py (Schulman et al., 2017), with a constant learning rate and clip
#        range (they anneal both to 0). POLICY_INIT=orthogonal starts the networks as they do (orthogonal weights);
#        the default is this code's own start, with which the value and the policy do not respond to the screen for
#        the first 100k steps of Pong (-14 to -7 at 2 million steps, against -3 and +9 with the orthogonal start).
# Both use the 84x84 grayscale frames, 4 stacked, of AtariWrapper, a feed-forward policy (no GRU) and no
# normalisation layers. The games are ALE's v5, which repeat the last action with probability 0.25 (sticky actions):
# scores are somewhat lower than those reported on the NoFrameskip-v4 games.
ALGO=${ALGO:-sac}
LOG_DIR=${LOG_DIR:-./logs}
ENV_NAMES=${ENV_NAMES:-"Pong MsPacman Breakout"}
RUN_IDS=${RUN_IDS:-"0 1 2"}
TOTAL_STEPS=${TOTAL_STEPS:-500000}
GROUP_NAME=${GROUP_NAME:-AtariPureRL}
EVAL_FREQ=${EVAL_FREQ:-0}
EVAL_EPISODES=${EVAL_EPISODES:-10}
BUFFER_SIZE=${BUFFER_SIZE:-100000}
LEARNING_STARTS=${LEARNING_STARTS:-20000}
POLICY_INIT=${POLICY_INIT:-default}  # PPO only

if [ "$ALGO" != "sac" ] && [ "$ALGO" != "ppo" ]; then
  echo "ALGO must be sac or ppo, not '$ALGO'"
  exit 1
fi

# The agent's network, for both algorithms: the 3-layer CNN for 84x84 frames, 512 features, one hidden layer of 512
network="--policy_cnn_type=1 --features_dim=512 --latents_dim=512 --policy_mlp_layers=1 \
  --use_policy_rnn=0 --policy_cnn_norm=NoNorm --policy_mlp_norm=NoNorm \
  --activation_fn=relu --cnn_activation_fn=relu"

if [ "$ALGO" == "sac" ]; then
  # 8 envs. One update per 4 transitions, as CleanRL: 8 updates every 4 steps of the 8 envs. The target networks
  # are copied (tau=1) every 2,000 updates, which is every 8,000 transitions. n_steps only sets how often it logs.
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
    --clip_range=0.1 --clip_range_vf=-1 --ent_coef=0.01 --vf_coef=0.5 --max_grad_norm=0.5 --adv_norm=1 \
    --policy_init=$POLICY_INIT"
fi

source "$(dirname "$0")/run_utils.sh"

for env_name in $ENV_NAMES; do
  for run_id in $RUN_IDS; do
    # The directory that src/train.py logs the run to
    group_dir="$LOG_DIR/ALE-$env_name-v5/${ALGO^^}/NoModel/$GROUP_NAME"
    run_dir="$group_dir/$run_id"
    name="$env_name $ALGO run $run_id"
    if ! start_run "$name" "$run_dir" "$TOTAL_STEPS"; then continue; fi
    PYTHONPATH=./ python3 src/train.py \
      --algo=$ALGO \
      --log_dir=$LOG_DIR \
      --group_name=$GROUP_NAME \
      --run_id=$run_id \
      --env_source=atari \
      --game_name=$env_name \
      --total_steps=$TOTAL_STEPS \
      --int_rew_source=NoModel \
      --pretrain_percentage=0.0 \
      --eval_freq=$EVAL_FREQ \
      --eval_episodes=$EVAL_EPISODES \
      $network \
      $hyperparameters
    end_run "$name" "$run_dir"
  done
done
echo "All experiments done!"
