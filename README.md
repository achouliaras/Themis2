# Themis2

# About
Themis2 is a framework for experiments in interactive reinforcement learning, reinforcement learning from human feedback (RLHF) and explainable reinforcement learning. It trains agents with __PPO__ or __SAC__ (including SAC for discrete actions), optionally with one of several intrinsic motivation methods (AEGIS, DEIR, ICM, RND, NGU, NovelD and PEBBLE's state entropy), and learns reward models from the preferences of synthetic teachers (following [B-Pref](https://github.com/rll-research/BPref)) or of human annotators through [Label Studio](https://labelstud.io). The agent's decisions can be explained with attribution methods from [Captum](https://captum.ai), rendered as videos.

Supported environments: MiniGrid, Procgen, Atari, MuJoCo, Box2D and classic control. Tabular environments, whose observation is a single state number (Gymnasium's Toy Text, e.g. FrozenLake and Taxi), are not supported.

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

Both agents take discrete and continuous actions (e.g. `--env_source=mujoco --game_name=HalfCheetah`), and so do the reward models. With continuous actions, the intrinsic reward is one of `StateEntropy`, `RND` and `NovelD` (or `NoModel` for none), since the other methods read discrete actions:
```commandline
PYTHONPATH=./ python3 src/train.py \
  --env_source=classic_control \
  --game_name=Pendulum \
  --int_rew_source=StateEntropy \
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

The rounds stop when the budget of queries (`--max_feedback`) is spent. With `--reward_learning_decay=X` they are spread over the whole training phase instead, ever further apart (the label rate of Christiano et al., 2017, which is halved at step X), so that most rounds come early and a few late. `--init_pair_num` and `--init_reward_epochs` give the first round its own number of pairs and of epochs.

On Atari the teacher compares by the true game score: the envs that the reward model collects its episodes in give the game's own rewards, while the agent's envs clip them to -1, 0 and 1 as usual. A game has no length limit of its own and the preference buffer needs one, so set `--rm_max_episode_steps` (in game frames, 4 per agent step), which caps only the reward model's episodes and leaves the agent's games whole; `--max_episode_steps` caps both. Compare fixed-length clips (`--teacher_segment_length`) and use `--model_cnn_type=1`. The labelled clips are stored without the frames that each stacked observation repeats from the step before, about a quarter of the memory, and rebuilt exactly when the reward model trains. `--rm_blank_score=1` hides the score (and the lives) from the reward model, which could otherwise read the reward off the screen; the agent still sees them. For PPO, `--policy_init=orthogonal` starts the networks as PPO is usually started on Atari, which it needs to learn from a reward model there. `scripts/replication/atari.sh` holds the settings for Pong, MsPacman and Breakout with PPO and SAC, for plain RL and with a reward model, and draws the game scores of both.

### RLHF with human feedback
Each step is a separate command, so that the annotators can label between them. The steps share these options:
```commandline
RUN="--env_source=minigrid --game_name=DoorKey-8x8 --int_rew_source=AEGIS --reward_learning_frequency=-1 --curr_iter=0 --num_processes=8"
```
(`--num_processes` is given because a checkpoint loads only with the number of envs it was trained with, and the scripts' defaults differ.)

1. Pretrain the agent:
   ```commandline
   PYTHONPATH=./ python3 src/train.py $RUN --pretrain_percentage=0.5
   ```
2. Record clips of the agent (`--episode_num` layouts, `--tries_per_episode` tries each):
   ```commandline
   PYTHONPATH=./ python3 src/generate_trajectories.py $RUN --episode_num=10 --tries_per_episode=4
   ```
   On a machine without a display, MuJoCo tasks render off-screen: put `MUJOCO_GL=egl` before the command.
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

### Scripts
The commands above are also available as scripts with their settings at the top, set from the command line (e.g. `SEEDS="0 1" GAME_NAME=DoorKey-16x16 scripts/usage/pure_rl.sh`). They can be started from any directory, and several terminals can share the runs of one script: finished runs and runs another terminal is on are skipped.

Examples to start from, in `scripts/usage/`:
- `pure_rl.sh`: PPO or SAC, with an intrinsic reward and a pretraining phase if wanted
- `rlhf_synthetic.sh`: RLHF with a synthetic teacher in one process
- `rlhf_human.sh`: the five steps of RLHF with human feedback, with people (`LABELS=human`) or with a synthetic teacher labelling the clips (the default, which needs no Label Studio)

The experiments of the thesis, in `scripts/replication/`. Each script runs its experiment's lines and seeds and draws its figures in `figures/`; its header lists the lines, the settings and how to split the runs over terminals:
- `atari.sh`: PPO and SAC on Pong, MsPacman and Breakout, trained on the game's reward and on a reward model from a synthetic teacher (`plot_atari.py`)
- `minigrid_reward_model.sh`: the reward-model experiments on MiniGrid BlockedUnlockPickup: data sources, the drift-prevention ablation and the runs that drift on purpose (`plot_reward.py`, `plot_ablation_seeds.py`, `pretrain_goal_share.py`, and the drift detectors in `tools/drift_analysis/`). Its preference data come from the human study and are not in this repository.

### Tools
Packages around the framework, in `tools/`. Their commands run from the repository root:
- `drift_analysis/`: the analysis of reward-model drift from the logs of finished runs. `figure.py`, `gaps.py` and `disturbance.py` draw the drift figures and the detectors table of the thesis; the other scripts are measures that were compared with them
- `semantic_prefs/`: a point-based evaluator of BlockedUnlockPickup clips. It labels pairs of clips from the task progress in them and composes preference datasets (`PYTHONPATH=./ python3 -m tools.semantic_prefs.compose --help`); the synthetic annotator's `--tie_rule=scorer` uses it. See `tools/semantic_prefs/README.md`
- `xplain_rm/`: tools that explain a reward model: semantic ablation, trajectory probing and saliency (experimental). The semantic ablation is described in `tools/xplain_rm/semantic_ablation/README.md`

### Tests
```commandline
python3 -m pytest tests
python3 -m pytest tools    # the tools' own tests; those that need a trained run or the recorded clips in logs/ are skipped without them
```

# License
Apache License 2.0 (see `LICENSE` and `NOTICE`). Themis2 builds on [DEIR](https://github.com/swan-utokyo/deir), also under Apache License 2.0.
