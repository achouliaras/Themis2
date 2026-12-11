#!/bin/bash
# Example: one iteration of RLHF on clips labelled outside the training process, by people or, to try the pipeline
# without annotators, by a synthetic teacher. Each step is a separate command, so that the labelling can happen
# between them:
#   pretrain       the agent pretrains without the environment's reward (src/train.py, which stops there)
#   clips          clips of the pretrained agent: EPISODE_NUM layouts, TRIES_PER_EPISODE tries each
#                  (src/generate_trajectories.py; XAI_VIDEOS=True also renders them with attribution maps)
#   label          LABELS=synthetic: a synthetic teacher labels pairs of the clips (src/synthetic_preferences.py)
#                  LABELS=human: the clips are paired, rendered side by side and sent to Label Studio through its
#                  bridge (src/video_pipeline.py). The script stops here: once the annotators are done and the labels
#                  are in <PREFERENCE_DIR>/<EXP_GROUP_NAME>/labels, run the last two steps
#   reward_model   a reward model is trained on the labelled pairs (src/train_rm.py)
#   train          the agent trains on the reward model's reward (src/train.py)
#
#   scripts/usage/rlhf_human.sh                                the five steps with the synthetic teacher, DoorKey-8x8
#   LABELS=human PREFERENCE_DIR=<Label Studio's data dir> BRIDGE_URL=<bridge url> EXP_GROUP_NAME=agroup \
#     STEPS="pretrain clips label" scripts/usage/rlhf_human.sh
#   LABELS=human PREFERENCE_DIR=<Label Studio's data dir> EXP_GROUP_NAME=agroup \
#     STEPS="reward_model train" scripts/usage/rlhf_human.sh
#
# The Label Studio instance and its bridge service are not part of this repository.
# Logs, clips and models: ${LOG_DIR}/MiniGrid-<game>-v0/PPO/${INT_REW_SOURCE}/${GROUP_NAME}/<seed>
set -e
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../.."   # the repo root

STEPS=${STEPS:-"pretrain clips label reward_model train"}
LABELS=${LABELS:-synthetic}                 # synthetic or human
GAME_NAME=${GAME_NAME:-DoorKey-8x8}         # a MiniGrid task
INT_REW_SOURCE=${INT_REW_SOURCE:-AEGIS}     # the pretraining's intrinsic reward
GROUP_NAME=${GROUP_NAME:-RLHF_human}
SEED=${SEED:-0}
LOG_DIR=${LOG_DIR:-./logs}
TOTAL_STEPS=${TOTAL_STEPS:-500_000}
PRETRAIN_PERCENTAGE=${PRETRAIN_PERCENTAGE:-0.5}
# Clips
EPISODE_NUM=${EPISODE_NUM:-10}
TRIES_PER_EPISODE=${TRIES_PER_EPISODE:-4}
FPS=${FPS:-2}
XAI_VIDEOS=${XAI_VIDEOS:-False}
XAI_METHOD=${XAI_METHOD:-integrated_gradients}   # saliency, grad_cam, integrated_gradients, input_x_gradient, ...
# Labels: they are read from <PREFERENCE_DIR>/<EXP_GROUP_NAME>/labels/preferences_raw.csv
EXP_GROUP_NAME=${EXP_GROUP_NAME:-example_group}
PREFERENCE_DIR=${PREFERENCE_DIR:-$LOG_DIR/preferences}
BRIDGE_URL=${BRIDGE_URL:-}                  # LABELS=human: the Label Studio bridge
NOTIFICATIONS=${NOTIFICATIONS:-False}       # LABELS=human: email the annotators about the new pairs
# Reward model and training: the reward model's reward times RM_REW_COEF in place of the environment's (0, the
# default of src/train.py, would give plain RL)
RM_REW_COEF=${RM_REW_COEF:-0.1}
# Episodes the reward model's buffer holds (the default of src/train_rm.py, 10,000, takes several GB)
PREFERENCE_BUFFER_CAPACITY=${PREFERENCE_BUFFER_CAPACITY:-300}

for step in $STEPS; do
  if [[ " pretrain clips label reward_model train " != *" $step "* ]]; then
    echo "STEPS takes pretrain, clips, label, reward_model and train, not '$step'"
    exit 1
  fi
done
if [ "$LABELS" != "synthetic" ] && [ "$LABELS" != "human" ]; then
  echo "LABELS must be synthetic or human, not '$LABELS'"
  exit 1
fi
does() { [[ " $STEPS " == *" $1 "* ]]; }

total_steps=${TOTAL_STEPS//_/}
train_for=$(echo "($total_steps * (1.0 - $PRETRAIN_PERCENTAGE)) / 1" | bc)
# The run, for every step (--reward_learning_frequency=-1: the reward model comes from labelled clips)
run="--log_dir=$LOG_DIR --group_name=$GROUP_NAME --run_id=$SEED --env_source=minigrid --game_name=$GAME_NAME \
  --int_rew_source=$INT_REW_SOURCE --reward_learning_frequency=-1 --curr_iter=0"
# (the same number of envs in every step: a checkpoint loads only with the number it was trained with)
agent="--num_processes=8 --total_steps=$total_steps --features_dim=64 --model_features_dim=64 --latents_dim=128 --model_latents_dim=128"
phases="--pretrain_percentage=$PRETRAIN_PERCENTAGE"
labels="--exp_group_name=$EXP_GROUP_NAME --preference_dir=$PREFERENCE_DIR"

if does pretrain; then
  PYTHONPATH=./ python3 src/train.py $run $agent $phases
fi

if does clips; then
  PYTHONPATH=./ python3 src/generate_trajectories.py $run $agent \
    --episode_num=$EPISODE_NUM --tries_per_episode=$TRIES_PER_EPISODE --fps=$FPS \
    --gen_xai_videos=$XAI_VIDEOS --xai_method=$XAI_METHOD
fi

if does label; then
  if [ "$LABELS" == "synthetic" ]; then
    # Within a layout the shorter clip wins; clips of equal length go to B-Pref's simulated teacher
    PYTHONPATH=./ python3 src/synthetic_preferences.py \
      --log_dir=$LOG_DIR --group_name=$GROUP_NAME --run_id=$SEED --env_source=minigrid --game_name=$GAME_NAME \
      --int_rew_source=$INT_REW_SOURCE --curr_iter=0 $labels
  else
    if [ -z "$BRIDGE_URL" ]; then echo "LABELS=human needs BRIDGE_URL (and PREFERENCE_DIR)"; exit 1; fi
    PYTHONPATH=./ python3 src/video_pipeline.py \
      --log_dir=$LOG_DIR --group_name=$GROUP_NAME --run_id=$SEED --env_source=minigrid --game_name=$GAME_NAME \
      --int_rew_source=$INT_REW_SOURCE --curr_iter=0 $labels --bridge_url=$BRIDGE_URL \
      --notifications=$NOTIFICATIONS --sampling_strategy=custom --video_processing_mode=SideBySideExtended \
      --add_xai_videos=$XAI_VIDEOS
    if does reward_model || does train; then
      echo "The pairs are with the annotators. When their labels are in $PREFERENCE_DIR/$EXP_GROUP_NAME/labels, run"
      echo "  STEPS=\"reward_model train\" with the same settings."
      exit 0
    fi
  fi
fi

if does reward_model; then
  PYTHONPATH=./ python3 src/train_rm.py $run $agent $phases $labels --train_for=$train_for \
    --preference_buffer_capacity=$PREFERENCE_BUFFER_CAPACITY
fi

if does train; then
  PYTHONPATH=./ python3 src/train.py $run $agent $phases --train_for=$train_for --rm_rew_coef=$RM_REW_COEF \
    --preference_buffer_capacity=$PREFERENCE_BUFFER_CAPACITY
fi
echo "Done: $STEPS"
