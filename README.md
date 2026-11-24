# Themis2

# About
Themis2 is a framework for experiments in interactive reinforcement learning, reinforcement learning from human feedback (RLHF) and explainable reinforcement learning. It trains agents with __PPO__ or __SAC__ (including SAC for discrete actions), optionally with one of several intrinsic motivation methods (AEGIS, DEIR, ICM, RND, NGU, NovelD and PEBBLE's state entropy), and learns reward models from the preferences of synthetic teachers (following [B-Pref](https://github.com/rll-research/BPref)) or of human annotators through [Label Studio](https://labelstud.io). The agent's decisions can be explained with attribution methods from [Captum](https://captum.ai), rendered as videos.

Supported environments: MiniGrid, Procgen, Atari, Box2D and classic control. MuJoCo environments also need the `mujoco` package, which `requirements.txt` does not install. Tabular environments, whose observation is a single state number (Gymnasium's Toy Text, e.g. FrozenLake and Taxi), are not supported.

The agents are based on [Stable Baselines 3](https://github.com/DLR-RM/stable-baselines3), through [DEIR's repository](https://github.com/swan-utokyo/deir). The main parts are:
- `src/train.py`: agent training, with or without a reward model
- `src/generate_trajectories.py`: clips of the agent for preference labelling, optionally with explanations (`src/generate_trajectories_pixel.py` for pixel environments)
- `src/video_pipeline.py`: pairs the clips and sends them to Label Studio
- `src/synthetic_preferences.py`: labels the clips with a synthetic teacher instead
- `src/train_rm.py`: reward model training on the labelled pairs
- `src/algo/intrinsic_rewards/`, `src/algo/reward_models/`: the intrinsic motivation methods and the reward models

# Usage
### Installation
```commandline
conda create -n themis2 python=3.12
conda activate themis2
# Install the PyTorch build for your CUDA version first: https://pytorch.org/get-started/locally/
python3 -m pip install -r requirements.txt
```
Procgen is optional. Its official package has no build for Python 3.12, so install the same release as rebuilt for [DreamerV3](https://github.com/danijar/dreamerv3), without dependencies:
```commandline
python3 -m pip install --no-deps procgen-mirror==0.10.7 gym3==0.3.3 gym==0.26.2 cffi pycparser
```

All commands below are run from the root directory of this repository. Training logs go to `--log_dir` (default `./logs`). Add `--group_name=<name>` to also log the run to [wandb](https://wandb.ai), under your team or user name with `--wandb_entity=<name>`.

### Train an agent
PPO in the _DoorKey-8x8_ (MiniGrid) environment:
```commandline
PYTHONPATH=./ python3 src/train.py \
  --env_source=minigrid \
  --game_name=DoorKey-8x8
```
Add `--algo=sac` for SAC. To add an intrinsic reward, choose its method and the share of the training used for reward-free pretraining:
```commandline
PYTHONPATH=./ python3 src/train.py \
  --env_source=minigrid \
  --game_name=DoorKey-8x8 \
  --int_rew_source=AEGIS \
  --pretrain_percentage=0.5
```

### Train on Procgen
```commandline
PYTHONPATH=./ python3 src/train.py \
  --int_rew_source=AEGIS \
  --env_source=procgen --game_name=ninja --total_steps=100_000_000 \
  --num_processes=64 --n_steps=256 --batch_size=2048 \
  --n_epochs=3 --model_n_epochs=3 \
  --learning_rate=1e-4 --model_learning_rate=1e-4 \
  --policy_cnn_type=2 --features_dim=256 --latents_dim=256 \
  --model_cnn_type=1 --model_features_dim=64 --model_latents_dim=256 \
  --policy_cnn_norm=LayerNorm --policy_mlp_norm=NoNorm \
  --model_cnn_norm=LayerNorm --model_mlp_norm=NoNorm \
  --adv_norm=0 --adv_eps=1e-5 --adv_momentum=0.9
```
With AEGIS or DEIR, the observation queue (`--dsc_obs_queue_len`, default 100,000) takes about 10 GB of memory on Procgen; lower it on smaller machines.

### RLHF with a synthetic teacher
The agent pretrains, then a reward model is trained every `--reward_learning_frequency` steps on pairs of episodes that a synthetic teacher labels from the true reward. The agent trains on the reward model's reward times `--rm_rew_coef`. That coefficient is 0 by default, which gives plain RL, so set it to use the reward model:
```commandline
PYTHONPATH=./ python3 src/train.py \
  --env_source=minigrid \
  --game_name=DoorKey-8x8 \
  --int_rew_source=AEGIS \
  --pretrain_percentage=0.5 \
  --reward_learning_frequency=32768 \
  --episode_num=64 --pair_num=64 --max_feedback=640 \
  --sampling_strategy=Entropy \
  --rm_rew_coef=0.1
```
The `--teacher_*` options set the teacher's behaviour (rationality, mistakes, skipped and equal answers), as in B-Pref.

### RLHF with human feedback
Each step is a separate command, so that the annotators can label between them. The steps share these options:
```commandline
RUN="--env_source=minigrid --game_name=DoorKey-8x8 --int_rew_source=AEGIS --reward_learning_frequency=-1 --curr_iter=0"
```
1. Pretrain the agent:
   ```commandline
   PYTHONPATH=./ python3 src/train.py $RUN --pretrain_percentage=0.5
   ```
2. Record clips of the agent (`--episode_num` layouts, `--tries_per_episode` tries each):
   ```commandline
   PYTHONPATH=./ python3 src/generate_trajectories.py $RUN --episode_num=10 --tries_per_episode=4
   ```
3. Label pairs of clips, either by people or by a synthetic teacher:
   - People, through Label Studio: this needs a Label Studio instance and its bridge service, which are not part of this repository. The pipeline pairs the clips, writes them to `<preference_dir>/<exp_group_name>/videos` and sends them to Label Studio through the bridge (`--bridge_url`); the labels are collected in `<preference_dir>/<exp_group_name>/labels`.
     ```commandline
     PYTHONPATH=./ python3 src/video_pipeline.py \
       --env_source=minigrid --game_name=DoorKey-8x8 --int_rew_source=AEGIS --curr_iter=0 \
       --exp_group_name=agroup --preference_dir=<label studio data dir> --bridge_url=<bridge url> \
       --sampling_strategy=custom --video_processing_mode=SideBySideExtended
     ```
   - A synthetic teacher (to test the pipeline without annotators). It prints the options that step 4 needs to find its labels:
     ```commandline
     PYTHONPATH=./ python3 src/synthetic_preferences.py \
       --env_source=minigrid --game_name=DoorKey-8x8 --int_rew_source=AEGIS --curr_iter=0
     ```
4. Train the reward model on the labels:
   ```commandline
   PYTHONPATH=./ python3 src/train_rm.py $RUN --pretrain_percentage=0.5 \
     --exp_group_name=agroup --preference_dir=<label studio data dir>
   ```
5. Train the agent with the reward model, for `--train_for` steps:
   ```commandline
   PYTHONPATH=./ python3 src/train.py $RUN --pretrain_percentage=0.5 --train_for=500_000 --rm_rew_coef=0.1
   ```

### Explain the agent
Step 2 can also render the agent's clips with attribution maps of its policy or value network:
```commandline
PYTHONPATH=./ python3 src/generate_trajectories.py $RUN --episode_num=10 --tries_per_episode=4 \
  --gen_xai_videos=True --xai_method=integrated_gradients --xai_network=policy
```
`--xai_method` is one of `saliency`, `smooth_saliency`, `input_x_gradient`, `guided_backprop`, `deconvolution`, `integrated_gradients`, `smooth_integrated_gradients`, `gradient_shap`, `deep_lift`, `deeplift_shap` and `grad_cam`.

### Tests
```commandline
python3 -m pytest tests
```

# License
Apache License 2.0 (see `LICENSE` and `NOTICE`). Themis2 builds on [DEIR](https://github.com/swan-utokyo/deir), also under Apache License 2.0.
