#!/bin/bash
# Example: plain RL with PPO or SAC, optionally with an intrinsic reward and a pretraining phase without the
# environment's reward. A starting point for new experiments: copy it and change the settings.
#
#   scripts/usage/pure_rl.sh                                   PPO with AEGIS on MiniGrid DoorKey-8x8, half of the run
#                                                              pretraining, seeds 0 to 2
#   ALGO=sac INT_REW_SOURCE=NoModel PRETRAIN_PERCENTAGE=0 scripts/usage/pure_rl.sh        SAC, no intrinsic reward
#   GAME_NAME=KeyCorridorS4R3 TOTAL_STEPS=2_500_000 SEEDS="0 1" scripts/usage/pure_rl.sh
#   ENV_SOURCE=mujoco GAME_NAME=HalfCheetah INT_REW_SOURCE=StateEntropy scripts/usage/pure_rl.sh
#
# Steps that solve the MiniGrid tasks with AEGIS: DoorKey-8x8 500k; BlockedUnlockPickup and MultiRoom-N4-S5 1M;
# DoorKey-16x16, FourRooms and MultiRoom-N6 2M; KeyCorridorS4R3 2.5M; KeyCorridorS6R3 5M.
# Overlapping commands can be started in several terminals: finished runs and runs another terminal is on are skipped;
# an interrupted run starts again from step 0 after its directory is moved to <group>/_old/ (scripts/run_utils.sh).
# Logs and checkpoints: ${LOG_DIR}/<env id>/<PPO|SAC>/${INT_REW_SOURCE}/${GROUP_NAME}/<seed>; the curves are in
# rollout.csv (and wandb).
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../.."   # the repo root
source "$script_dir/../run_utils.sh"

ALGO=${ALGO:-ppo}                           # ppo or sac
ENV_SOURCE=${ENV_SOURCE:-minigrid}          # minigrid, atari, procgen, box2d, mujoco or classic_control
GAME_NAME=${GAME_NAME:-DoorKey-8x8}
INT_REW_SOURCE=${INT_REW_SOURCE:-AEGIS}     # NoModel, AEGIS, DEIR, NovelD, NGU, RND, ICM or StateEntropy
PRETRAIN_PERCENTAGE=${PRETRAIN_PERCENTAGE:-0.5}   # the share of the run without the environment's reward
TOTAL_STEPS=${TOTAL_STEPS:-500_000}
SEEDS=${SEEDS:-"0 1 2"}
GROUP_NAME=${GROUP_NAME:-PureRL}
LOG_DIR=${LOG_DIR:-./logs}

# The intrinsic reward's scale and normalisation, per method (the values of the DEIR and AEGIS experiments)
int_rew_coef=1e-2
int_rew_momentum=0.9
rnd_err_norm=1
case "$INT_REW_SOURCE" in
  NGU) int_rew_coef=1e-3; int_rew_momentum=0.0 ;;
  NovelD) int_rew_coef=3e-2; rnd_err_norm=0 ;;
  RND) int_rew_coef=3e-3; rnd_err_norm=0 ;;
esac

algo_args=""
# MiniGrid: also log the number of states the agent has visited
if [ "$ENV_SOURCE" == "minigrid" ]; then algo_args="--log_explored_states=1"; fi
if [ "$ALGO" == "sac" ]; then
  # n_steps (per env) only sets the length of a logging iteration; updates happen every train_freq steps.
  # MiniGrid rewards are sparse and given on termination: without backup_entropy the entropy bonus stays in the actor
  # loss only, so that it cannot outweigh the goal reward.
  algo_args="$algo_args --batch_size=256 --buffer_size=100_000 --learning_starts=1_000 --train_freq=1 --gradient_steps=4 \
    --tau=0.005 --sac_ent_coef=auto_0.01 --target_entropy_scale=0.3 --backup_entropy=False"
elif [ "$ALGO" != "ppo" ]; then
  echo "ALGO must be ppo or sac, not '$ALGO'"
  exit 1
fi

for seed in $SEEDS; do
  name="$GAME_NAME $ALGO $INT_REW_SOURCE seed $seed"
  # The directory that src/train.py logs the run to (MiniGrid's env ids; for other suites the skip of finished runs
  # warns that it looks in the wrong directory, and the runs still work)
  run_dir="$LOG_DIR/MiniGrid-$GAME_NAME-v0/${ALGO^^}/$INT_REW_SOURCE/$GROUP_NAME/$seed"
  if ! start_run "$name" "$run_dir" "${TOTAL_STEPS//_/}"; then continue; fi
  PYTHONPATH=./ python3 src/train.py \
    --algo=$ALGO \
    --log_dir=$LOG_DIR \
    --group_name=$GROUP_NAME \
    --run_id=$seed \
    --total_steps=$TOTAL_STEPS \
    --pretrain_percentage=$PRETRAIN_PERCENTAGE \
    --int_rew_source=$INT_REW_SOURCE \
    --env_source=$ENV_SOURCE \
    --game_name=$GAME_NAME \
    --features_dim=64 \
    --model_features_dim=64 \
    --latents_dim=128 \
    --model_latents_dim=128 \
    --int_rew_coef=$int_rew_coef \
    --int_rew_momentum=$int_rew_momentum \
    --rnd_err_norm=$rnd_err_norm \
    $algo_args
  end_run "$name" "$run_dir"
done
echo "All experiments done!"
