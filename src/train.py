import pickle
import os, re
import glob
import math
import click
import warnings

# Suppress warnings before importing libraries that trigger them
# warnings.filterwarnings("ignore", category=DeprecationWarning)
# Suppress Pydantic v2 field attribute warnings from dependencies
warnings.filterwarnings("ignore", message=".*attribute with value.*was provided to the.*Field.*function.*")
warnings.filterwarnings("ignore", message=".*Overriding environment.*already in registry.*")

import torch as th

# noinspection PyUnresolvedReferences
from src.env.minigrid_envs import *
from src.algo.algo_utils import algo_option, ppo_options, sac_options, rm_design_options, set_config_options, \
    check_policy_rnn, check_rm_build, get_algo_classes, get_policy_kwargs, get_trainer_kwargs, rm_design_of, \
    save_checkpoint, load_replay_buffer_if_available
from src.utils.common_func import run_seed
from src.utils.configs import TrainingConfig, WANDB_ENTITY
from src.utils.run_config import write_run_config

from src.algo.reward_models.rm_trainer import RM_RETRAIN, RewardModelTrainer, TEACHER_DEFAULTS, check_round_options, \
    check_synthetic_options, synthetic_teacher
from src.algo.reward_models.mlp_ensemble import MLPEnsemble

from stable_baselines3.common.utils import set_random_seed

# Seed offset of the envs used by the reward model trainer to collect episodes (synthetic teacher)
RM_ENV_SEED_OFFSET = 10_000

def feedback_rounds(max_feedback: int, pair_num: int, init_pair_num: int = 0) -> int:
    """The rounds that spend the budget of `max_feedback` queries: `init_pair_num` in the first one (0: `pair_num`),
    then `pair_num` each (the last one what is left)."""
    first = init_pair_num or pair_num
    return 1 + max(0, math.ceil((max_feedback - first) / pair_num))


def reward_learning_rounds(train_steps: int, step: int, frequency: int, decay: int = 0, n_rounds: int = 0) -> list:
    """
    The steps of the training phase (multiples of `step`, one RL rollout) at which the synthetic teacher's loop trains
    the reward model (B-Pref's frequency of feedback, in steps): the first rollout, then the first rollout at or after
    each multiple of `frequency`.
    With `decay` (--reward_learning_decay), `n_rounds` rounds over the whole training phase instead, at a rate that
    falls as decay / (t + decay), the label rate of Christiano et al. (2017, App. A.2: 5e6 / (T + 5e6)): half the
    starting rate at step `decay`. Round k is at the first rollout at or after
    decay * ((1 + train_steps / decay) ** (k / n_rounds) - 1), so that the agent still trains after the last one; each
    round has a rollout of its own.
    """
    if decay > 0:
        rounds = []
        for k in range(n_rounds):
            at = decay * ((1 + train_steps / decay) ** (k / n_rounds) - 1)
            i = math.ceil(at / step - 1e-9) * step
            if rounds and i <= rounds[-1]:
                i = rounds[-1] + step
            if i >= train_steps:
                break
            rounds.append(i)
        return rounds
    rounds, next_round = [], 0
    for i in range(0, train_steps, step):
        if i >= next_round:
            rounds.append(i)
            next_round = (i // frequency + 1) * frequency
    return rounds

def synthetic_teacher_loop(config) -> bool:
    # Whether the reward model is learnt from the synthetic teacher, in rounds during the training phase (the last
    # branch of `train`)
    return config.reward_learning_frequency not in (0, -1) and config.reward_learning_frequency < config.total_steps

def teacher_config_of(config) -> dict:
    # The --teacher_* options
    return {key: getattr(config, key) for key in TEACHER_DEFAULTS}

def train(config):
    th.autograd.set_detect_anomaly(False)
    th.set_default_dtype(th.float32)
    th.backends.cudnn.benchmark = False

    wrapper_class = config.get_wrapper_class()
    venv = config.get_venv(wrapper_class)
    callbacks = config.get_callbacks()
    optimizer_class, optimizer_kwargs = config.get_optimizer()
    activation_fn, cnn_activation_fn, reward_activation_fn = config.get_activation_fn()
    config.cast_enum_values()
    policy_features_extractor_class, \
        features_extractor_common_kwargs, \
        model_cnn_features_extractor_class, \
        model_features_extractor_common_kwargs = \
        config.get_cnn_kwargs(cnn_activation_fn)

    policy_kwargs = get_policy_kwargs(
        config, activation_fn, optimizer_class, optimizer_kwargs,
        policy_features_extractor_class, features_extractor_common_kwargs,
        model_cnn_features_extractor_class, model_features_extractor_common_kwargs,
    )
    _, trainer_class = get_algo_classes(config.algo)
    if synthetic_teacher_loop(config):
        # Before the pretraining, which the reward learning follows
        if config.reward_learning_frequency < 0:
            raise ValueError(f"--reward_learning_frequency must be 0, -1 or positive, not {config.reward_learning_frequency}")
        synthetic_teacher(teacher_config_of(config))
        check_round_options(config.episode_num, config.pair_num, config.preference_buffer_capacity,
                            config.query_candidates, config.max_feedback, config.init_pair_num,
                            config.init_reward_epochs, config.reward_learning_decay)
        check_synthetic_options(config.sampling_strategy, config.rm_loss != 'mean_return', config.kcenter_features,
                                config.teacher_episode_length, config.teacher_segment_length,
                                bool(config.rm_own_memories), config.reward_ensemble_size)
        check_rm_build(config, venv.observation_space, venv.action_space)
    trainer_kwargs = get_trainer_kwargs(config, policy_kwargs, venv)
    # Save trainer kwargs for later loading of model checkpoints, while removing the env key which cannot be pickled.
    kwargs_to_save = trainer_kwargs.copy()
    if "env" in kwargs_to_save:
        del kwargs_to_save["env"]
    with open(f"{config.log_dir}/trainer_kwargs.pkl", "wb") as file:
            pickle.dump(kwargs_to_save, file)
            print("trainer_kwargs saved to trainer_kwargs.pkl")

    pretrain_steps = int(config.total_steps * config.pretrain_percentage)
    train_steps = config.total_steps - pretrain_steps

    num_timesteps_completed = 0
    if config.pretrain_percentage > 0.0:
        search_pattern = os.path.join(config.log_dir, 'pretrain_model_*')
        matching_files = glob.glob(search_pattern)
        if not matching_files:
            print('Model not found. Pretraining ...') 
            if config.local_logger is not None:  # (--write_local_logs=0)
                config.local_logger.flush_all()
            model = trainer_class(
                **trainer_kwargs
            )
            # if config.run_id == 0:
            #     print('model.policy:', model.policy)
            model.pretrain_mode()
            model.learn(total_timesteps=pretrain_steps, callback=callbacks)
            num_timesteps_completed = model.num_timesteps
            save_checkpoint(model, config.log_dir+f'/pretrain_model_{num_timesteps_completed}', config)
            if config.reward_learning_frequency >= config.total_steps or config.reward_learning_frequency == -1:
                # It's Human Teacher setting. Stop script after pretraining, to allow manual annotation of preference pairs.
                print("Pretraining completed. Run generate trajectories and video pipeline before resuming RL training.")
                return
        else:
            if (config.reward_learning_frequency >= config.total_steps or config.reward_learning_frequency == -1) and config.curr_iter > 0:
                # It's Human Teacher setting and there is at least one pretrained model.
                # Load latest trained model chechpoint instead of pretrained model, to resume interrupted training.
                search_pattern = os.path.join(config.log_dir, 'train_models', 'train_model_*')
                train_matching_files = glob.glob(search_pattern)
                if not train_matching_files:
                    raise ValueError(f"Training model checkpoint not found for resuming training at iteration {config.curr_iter}. Expected at least one file matching: {search_pattern}")
                latest_model_path = max(train_matching_files, key=os.path.getmtime)
                model = trainer_class.load(load_path=latest_model_path, **trainer_kwargs)
                match = re.search(r'train_model_(?:step_)?(\d+)', os.path.basename(latest_model_path))
                if match:
                    num_timesteps_completed = int(match.group(1))
                else:
                    raise ValueError(f"Could not extract training steps from filename: {latest_model_path}")
                print(f"Resuming training from checkpoint at iteration {config.curr_iter} with {num_timesteps_completed} pretrain steps completed.")  
            else:
                # Load latest pretrained model checkpoint.
                latest_model_path = max(matching_files, key=os.path.getmtime)
                model = trainer_class.load(load_path=latest_model_path, **trainer_kwargs)
                match = re.search(r'pretrain_model_(\d+)', os.path.basename(latest_model_path))
                if match:
                    num_timesteps_completed = int(match.group(1))
                else:
                    raise ValueError(f"Could not extract pretrain steps from filename: {latest_model_path}")
                print(f'Pretrained model loaded from: {latest_model_path} with {num_timesteps_completed} pretrain steps completed.')
            load_replay_buffer_if_available(model, config, latest_model_path)
            if config.local_logger is not None:  # (--write_local_logs=0)
                config.local_logger.truncate(target_value=num_timesteps_completed)
    else:
        model = trainer_class(
            **trainer_kwargs
        )
            
    model.train_mode()
    if config.reward_learning_frequency != 0:
        
        rew_policy_kwargs = dict(
            activation_fn=reward_activation_fn,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            max_grad_norm=config.max_grad_norm,
            model_learning_rate=config.model_learning_rate,
            model_cnn_features_extractor_class=model_cnn_features_extractor_class,
            model_cnn_features_extractor_kwargs=model_features_extractor_common_kwargs,
            model_features_dim=config.model_features_dim,
            model_latents_dim=config.model_latents_dim,
            model_mlp_norm=config.model_mlp_norm,
            model_cnn_norm=config.model_cnn_norm,
            model_gru_norm=config.model_gru_norm,
            use_model_rnn=config.use_model_rnn,
            model_mlp_layers=config.model_mlp_layers,
            gru_layers=config.gru_layers,
            ensemble_size=config.reward_ensemble_size
        )
        if config.rm_own_memories:
            # Only set when used, so that reward models saved without it still load (SB3 compares the policy kwargs)
            rew_policy_kwargs['own_memories'] = True
        if config.rm_transition:
            # Only set when used (as own_memories)
            rew_policy_kwargs['transition'] = True
        rew_policy_kwargs.update(config.rm_design)
        r_model_kwargs = dict(
            policy = MLPEnsemble,
            env=venv,
            run_id=config.run_id,
            reward_epochs = config.reward_epochs,
            reward_batch_size = config.reward_batch_size,
            learning_rate = config.reward_learning_rate,
            preference_buffer_capacity = config.preference_buffer_capacity,
            rl_policy = model.policy,
            int_rew_source=config.int_rew_source,
            int_rew_coef=config.int_rew_coef,
            int_rew_norm=config.int_rew_norm,
            int_rew_momentum=config.int_rew_momentum,
            int_rew_eps=config.int_rew_eps,
            int_rew_clip=config.int_rew_clip,
            can_see_walls=config.can_see_walls,
            image_noise_scale=config.image_noise_scale,
            policy_kwargs = rew_policy_kwargs,
            local_logger=config.local_logger,
            sampling_strategy = config.sampling_strategy,
            rm_init_from_rl=config.rm_init_from_rl,
            env_source=config.env_source,
            max_feedback=config.max_feedback,
            query_candidates=config.query_candidates,
            kcenter_features=config.kcenter_features,
        )
        if config.get_rm_max_episode_steps() > 0:
            # Only set when used (as own_memories)
            r_model_kwargs['max_episode_steps'] = config.get_max_agent_steps()
        if config.rm_retrain != 'continue':
            # Only set when used (as own_memories)
            r_model_kwargs['rm_retrain'] = config.rm_retrain
        # The env cannot be pickled, and the RL policy is saved in its own checkpoints
        kwargs_to_save = r_model_kwargs.copy()
        for key in ["env", "rl_policy"]:
            kwargs_to_save.pop(key, None)
        with open(f"{config.log_dir}/r_model_kwargs.pkl", "wb") as file:
            pickle.dump(kwargs_to_save, file)
            print("r_model_kwargs saved to r_model_kwargs.pkl")

    if config.reward_learning_frequency == 0:
        # do not train reward model
        print("Training with extrinsic + intrinsic rewards.")
        model.learn(total_timesteps=train_steps, num_timesteps_completed=num_timesteps_completed, callback=callbacks)
        num_timesteps_completed = model.num_timesteps
        save_checkpoint(model, config.log_dir+f'/train_models/train_model_{num_timesteps_completed}', config)
    elif config.reward_learning_frequency >= config.total_steps or config.reward_learning_frequency == -1:        
        rm_search_pattern = os.path.join(config.log_dir, 'reward_models', 'reward_model_*')
        matching_files = glob.glob(rm_search_pattern)
        latest_rm_path = max(matching_files, key=os.path.getmtime)
        r_model = RewardModelTrainer.load(load_path=latest_rm_path, **r_model_kwargs)

        train_for = config.train_for
        print(f"Iter: {config.curr_iter}, Training for {train_for} steps total")
        model.learn(total_timesteps=train_for, num_timesteps_completed=num_timesteps_completed, callback=callbacks, reward_model=r_model)
        num_timesteps_completed = model.num_timesteps
        save_checkpoint(model, config.log_dir+f'/train_models/train_model_{num_timesteps_completed}', config)
    else:
        # The reward model trainer collects its episodes in its own envs (own seeds and monitor files), so that it
        # neither resets nor steps the envs of the agent, which continues from where it left off
        # They give the teacher the true game rewards on Atari, and can cap their episodes on their own
        rm_venv = config.get_venv(config.get_wrapper_class(teacher=True), seed=config.run_id + RM_ENV_SEED_OFFSET,
                                  monitor_subdir='rm_monitor', record_video=False,
                                  max_episode_steps=config.get_rm_max_episode_steps())
        r_model = RewardModelTrainer(**dict(r_model_kwargs, env=rm_venv))
        if pretrain_steps == 0:
            raise ValueError("Training a reward model requires pretrained agent.")
        # Train reward model every <reward_learning_frequency> steps (FOR SYNTHETIC TEACHERS), with the --teacher_* options
        step = config.num_processes * config.n_steps
        rounds = reward_learning_rounds(
            train_steps, step, config.reward_learning_frequency, config.reward_learning_decay,
            feedback_rounds(config.max_feedback, config.pair_num, config.init_pair_num))
        if config.reward_learning_decay:
            print(f"Reward model rounds at the steps {', '.join(f'{i:_}' for i in rounds)} of the training phase")
        rounds = set(rounds)
        teacher_config = teacher_config_of(config)
        print(f"Training for {train_steps:_} steps total, the reward model trained {len(rounds)} times")
        for i in range(0, train_steps, step):
            if i in rounds:
                r_model.add_rl_policy_models(
                    rl_policy=model.policy,
                )
                # The first round can have its own number of pairs and of epochs (--init_pair_num,
                # --init_reward_epochs)
                first = i == 0
                r_model.learn_from_synthetic(episode_num=config.episode_num,
                                             pair_num=config.init_pair_num if first and config.init_pair_num
                                             else config.pair_num,
                                             timestep_log=model.num_timesteps, teacher_config=teacher_config,
                                             init=first,
                                             reward_epochs=config.init_reward_epochs if first else 0)
            # The training phase continues the pretraining's step count (as the other flows), which the KL schedule
            # and SAC's warm-up (`learning_starts`) read
            model.learn(total_timesteps=step, num_timesteps_completed=num_timesteps_completed if i == 0 else 0,
                        init = (i==0), reset_num_timesteps=(i==0), callback=callbacks, reward_model=r_model)

        num_timesteps_completed = model.num_timesteps
        r_model.save(path=config.log_dir+f'/reward_models/reward_model_step_{num_timesteps_completed}')
        save_checkpoint(model, config.log_dir+f'/train_models/train_model_step_{num_timesteps_completed}', config)

@click.command()
# Training params
@algo_option
@click.option('--run_id', default=0, type=int, help='Index (and seed) of the current run')
@click.option('--redraw', default=0, type=int, help='Another random draw of the run (network initialisation and exploration; its environments keep the run_id\'s seeds): 0 keeps the run\'s own draw')
@click.option('--group_name', type=str, help='Group name (wandb option), leave blank if not logging with wandb')
@click.option('--wandb_entity', default=WANDB_ENTITY, type=str, help='wandb team (or user name) that logs the run, with --group_name')
@click.option('--exp_group_name', default='cgroup', type=str, help='Experimenal group name for organizing output videos')
@click.option('--log_dir', default='./logs', type=str, help='Directory for saving training logs')
@click.option('--total_steps', default=int(1e6), type=int, help='Total number of frames to run for training')
@click.option('--pretrain_percentage', default=0.0, type=float, help='Percentage of frames used for pre-training')
@click.option('--features_dim', default=64, type=int, help='Number of neurons of a learned embedding (PPO)')
@click.option('--model_features_dim', default=64, type=int,
              help='Number of neurons of a learned embedding (dynamics model). Must equal --features_dim for RND, '
                   'NovelD and NGU reading the agent\'s embeddings (--rnd_use_policy_emb=1), and for a reward model '
                   'reading the agent\'s memories')
@click.option('--learning_rate', default=3e-4, type=float, help='Learning rate of PPO')
@click.option('--model_learning_rate', default=3e-4, type=float, help='Learning rate of the dynamics model')
@click.option('--num_processes', default=16, type=int, help='Number of training processes (workers)')
@click.option('--batch_size', default=512, type=int, help='Batch size')
@click.option('--n_steps', default=512, type=int, help='Number of steps to run for each process per update')
# Env params
@click.option('--env_source', default='minigrid', type=str, help='minigrid, atari, procgen, box2d, mujoco or classic_control')
@click.option('--game_name', default="DoorKey-8x8", type=str, help='e.g. DoorKey-8x8, BabyAI-GoToRedBall-v0 (minigrid), Pong (atari), coinrun (procgen)')
@click.option('--project_name', required=False, type=str, help='Where to store training logs (wandb option)')
@click.option('--can_see_walls', default=1, type=int, help='Whether walls are visible to the agent')
@click.option('--fully_obs', default=0, type=int, help='Whether the agent can receive full observations')
@click.option('--image_noise_scale', default=0.0, type=float, help='Standard deviation of the Gaussian noise')
@click.option('--procgen_mode', default='hard', type=str, help='Distribution mode of Procgen games: easy, hard, extreme, memory or exploration')
@click.option('--procgen_num_threads', default=4, type=int, help='Unused: each env worker runs one Procgen game (kept so that existing scripts still parse)')
@click.option('--log_explored_states', default=0, type=int, help='Whether to log the number of explored states')
@click.option('--fixed_seed', default=-1, type=int, help='Whether to use a fixed env seed (MiniGrid)')
@click.option('--max_episode_steps', default=0, type=int, help='Cap on the length of an episode, set through gym.make\'s time limit (0: the env\'s own limit). It also sizes the preference buffer, with --preference_buffer_capacity. Atari has no limit of its own, so reward learning needs this there, and a small --preference_buffer_capacity; it counts ALE frames, 4 per agent step (reward models count agent steps: --max_episode_steps=4000 sizes them for 1000). BabyAI levels whose limit changes per episode need it too (GoToSeq, GoToSeqS5R2, Synth, SynthS5R2, SynthLoc, SynthSeq, MiniBossLevel, BossLevel, BossLevelNoUnlock; BossLevel\'s reaches 2880)')
@click.option('--rm_max_episode_steps', default=0, type=int, help='Synthetic teacher: cap on the length of the episodes that the reward model collects in its own envs (0: --max_episode_steps). It sizes the preference buffer in its place and leaves the agent\'s episodes whole: on Atari, where a game has no limit of its own, the agent then plays whole games, as in a run without a reward model')
# Algo params
@click.option('--gamma', default=0.99, type=float, help='Discount factor')
@click.option('--max_grad_norm', default=0.5, type=float, help='Maximum norm of gradient')
@ppo_options
@sac_options
# Reward Model params
@click.option('--rm_rew_norm', default=1, type=int,
              help='Normalized RM Rs by: [0] No normalization [1] Standardization [2] Min-max normalization [3] Standardization w.o. subtracting the mean')
@click.option('--rm_rew_momentum', default=0.9, type=float,
              help='EMA smoothing factor for RM R normalization (-1: total average)')
@click.option('--reward_learning_frequency', default=int(0), type=int, help='Frequency of Reward Model updates per agent updates (0: no updates, -1 or >= total_steps: only once at the beginning, from human preferences, >=1: the synthetic teacher retrains it every X steps of the training phase, at the first rollout at or after each multiple of X; B-Pref\'s frequency of feedback)')
@click.option('--merge_rm_true_rew', default=False, type=bool, help='Whether to add the true environment rewards to the reward model rewards when training the agent with a reward model (the environment reward, the intrinsic reward and the reward model together)')
@click.option('--episode_num', default=64, type=int, help='Number of episodes to be generated for Reward Model training (per round of the synthetic teacher, from which it queries the pairs)')
@click.option('--preference_buffer_capacity', default=int(1e4), type=int, help='Number of episodes that can be stored in the preference buffer (keep it small on Atari: it holds capacity x --max_episode_steps / 4 agent steps, each of 4 stacked frames taking 226 KB)')
@click.option('--sampling_strategy', default='Uniform', type=str, help='Query selection of the synthetic teacher (B-Pref, App. C): [Uniform|Entropy|Disagreement|KCenter|KCenterEntropy|KCenterDisagreement] (Disagreement needs --rm_loss=member_mean or member_sum; every strategy draws its first round uniformly, while the RM is untrained). The human pipeline\'s samplers are video_pipeline.py\'s')
@click.option('--rm_init_from_rl', default='none', type=click.Choice(['none', 'policy', 'value']), help='Start the reward model from the RL agent: its encoder plus the hidden layers of its policy network, or of its value network and value head (none: random initialisation)')
@click.option('--rm_own_memories', default=0, type=int, help='[PPO] Whether the reward model has its own memories: its GRU runs over each trajectory from the episode start, instead of taking the RL agent\'s memories (the setting is saved with the reward model; pass it again when training RL with it)')
@click.option('--rm_transition', default=0, type=int, help='Whether the reward model is transition-aware: it also reads the change of its CNN features over each step, cnn(next obs) - cnn(obs), through first-layer weights that start at zero (the setting is saved with the reward model; pass it again when training RL with it)')
@click.option('--rm_retrain', default='continue', type=click.Choice(RM_RETRAIN), help='How the synthetic teacher\'s rounds train the reward model, on all the pairs labelled so far: continue, from its weights and optimizer of the previous round (every synthetic run so far), or fresh, a new reward model and optimizer each round, from a seed of the run and the round (with --rm_init_from_rl, copied from the agent\'s current networks again). The human pipeline\'s iterations are train_rm.py\'s')
@click.option('--reward_learning_decay', default=0, type=int, help='Synthetic teacher: spread the rounds that spend the budget (--max_feedback, which it needs) over the whole training phase at a rate that falls as X / (step + X), the label rate of Christiano et al. (2017): half the starting rate at step X, so most rounds come early and a few late. --reward_learning_frequency then only turns the rounds on (0: a round every --reward_learning_frequency steps until the budget is spent)')
@click.option('--init_pair_num', default=0, type=int, help='Synthetic teacher: number of pairs of the first round, from the pretrained policy (0: --pair_num; Christiano et al. 2017 start with 500 from a random policy)')
@click.option('--init_reward_epochs', default=0, type=int, help='Synthetic teacher: number of epochs of the first round (0: --reward_epochs; Christiano et al. 2017 pretrain the reward model for 200)')
@click.option('--pair_num', default=128, type=int, help='Number of preference pairs the synthetic teacher is queried per round (B-Pref\'s queries per session; at most the episodes\' distinct pairs)')
@click.option('--max_feedback', default=0, type=int, help='Synthetic teacher: the budget of queries over the run (B-Pref\'s maximum budget, the skipped ones included, the validation pairs not); once spent, the reward model is not trained again (0: no budget)')
@click.option('--query_candidates', default=10, type=int, help='Synthetic teacher: the strategies other than Uniform select pair_num pairs among this many times pair_num pairs drawn uniformly (B-Pref\'s large_batch)')
@click.option('--kcenter_features', default='mean', type=click.Choice(['mean', 'states']), help='Synthetic teacher: the features of the KCenter strategies: the mean observation of each side, at any length, or B-Pref\'s concatenated states, which need --teacher_episode_length or --teacher_segment_length')
@click.option('--teacher_episode_length', default=TEACHER_DEFAULTS['teacher_episode_length'], type=int, help='Synthetic teacher: compare only the first X steps of each episode, a common start (shorter episodes stay whole; 0: whole episodes). Not with --teacher_segment_length')
@click.option('--teacher_segment_length', default=TEACHER_DEFAULTS['teacher_segment_length'], type=int, help='Synthetic teacher: compare B-Pref\'s segments: a random window of X steps of each side\'s episode, the episodes drawn with replacement (shorter episodes stay whole; 0: no segments). B-Pref has 50 or 25. Not with --teacher_episode_length, nor --rm_own_memories')
@click.option('--teacher_tie', default=TEACHER_DEFAULTS['teacher_tie'], type=click.Choice(['equal', 'first', 'second']), help='Synthetic teacher: the rational answer to an exact tie: equally preferable (0.5, the limit of B-Pref Eq. 1), or the first or the second episode (B-Pref\'s code and text)')
@click.option('--teacher_beta', default=TEACHER_DEFAULTS['teacher_beta'], type=float, help='Synthetic teacher (B-Pref\'s SimTeacher): rationality of its Bradley-Terry preferences (<= 0: rational, i.e. beta -> infinity; B-Pref\'s Stoc teacher has 1)')
@click.option('--teacher_gamma', default=TEACHER_DEFAULTS['teacher_gamma'], type=float, help='Synthetic teacher: myopic discount of the returns it prefers by, sum_t gamma^(H - t) r_t, so that the last steps weigh most (1: not myopic; B-Pref\'s Myopic teacher has 0.9)')
@click.option('--teacher_eps_mistake', default=TEACHER_DEFAULTS['teacher_eps_mistake'], type=float, help='Synthetic teacher: probability that it flips a preference (B-Pref\'s Mistake teacher has 0.1)')
@click.option('--teacher_eps_skip', default=TEACHER_DEFAULTS['teacher_eps_skip'], type=float, help='Synthetic teacher: adaptive skip threshold (B-Pref Eq. 9): it skips a pair when both returns are below eps x the mean return of the round\'s episodes (0: it skips none; B-Pref\'s Skip teacher has 0.1)')
@click.option('--teacher_eps_equal', default=TEACHER_DEFAULTS['teacher_eps_equal'], type=float, help='Synthetic teacher: adaptive equal threshold (B-Pref Eq. 9): it answers 0.5 when the returns differ by less than eps x the mean return of the round\'s episodes (0: the fixed --teacher_thres_equal; B-Pref\'s Equal teacher has 0.1)')
@click.option('--teacher_thres_equal', default=TEACHER_DEFAULTS['teacher_thres_equal'], type=float, help='Synthetic teacher: fixed equal threshold, used when --teacher_eps_equal is 0: it answers 0.5 when the returns differ by less than this (0: B-Pref\'s Oracle, with only exact ties left, see --teacher_tie)')
@click.option('--curr_iter', default=-1, type=int, help='Current iteration of reward model training (used for sampling strategy state management). Set to -1 when using synthetic teachers, and to the current iteration number when using human teachers (for resuming interrupted training).')
@click.option('--train_for', default=0, type=int, help='Total number of steps to train the agent for after the reward model is trained (human-teacher flow: reward_learning_frequency -1 or >= total_steps; the synthetic teacher\'s loop trains for the whole training phase)')
@click.option('--reward_epochs', default=100, type=int, help='Number of epochs to train Reward Model')
@click.option('--reward_batch_size', default=32, type=int, help='Batch size for Reward Model training (Preferred, cause of variable-length sequences)')
@click.option('--reward_learning_rate', default=3e-4, type=float, help='Learning rate of Reward Model (the rate every reward model so far has trained at)')
@click.option('--reward_ensemble_size', default=3, type=int, help='Number of models in the Reward Model ensemble')
@click.option('--rm_member_loss', default=0, type=int, help='Whether each RM ensemble member is trained on its own preference loss (the mean of the members\'), instead of one loss on the members\' mean return (0, every reward model so far): an alias of --rm_loss=member_mean, an error with any other explicit --rm_loss; needed by the Disagreement sampling, as is --rm_loss=member_sum (the setting is saved with the reward model; pass it again when training RL with it)')
@rm_design_options
@click.option('--reward_activation_fn', default=None, type=str, help='Activation function for Reward Model (default: as --activation_fn)')
# Intrinsic Reward params
@click.option('--ext_rew_coef', default=1.0, type=float, help='Coefficient of extrinsic rewards')
@click.option('--ext_rew_pretrain_coef', default=0.0, type=float, help='Coefficient of extrinsic rewards during pretraining')
@click.option('--rm_rew_coef', default=0.0, type=float, help='Coefficient of reward model rewards')
@click.option('--int_rew_coef', default=1e-2, type=float, help='Coefficient of intrinsic rewards (IRs)')
@click.option('--int_rew_source', default='NoModel', type=str,
              help='Source of IRs: [NoModel|AEGIS|DEIR|ICM|RND|NGU|NovelD|PlainDiscriminator|PlainInverse|PlainForward|StateEntropy]')
@click.option('--int_rew_norm', default=1, type=int,
              help='Normalized IRs by: [0] No normalization [1] Standardization [2] Min-max normalization [3] Standardization w.o. subtracting the mean')
@click.option('--int_rew_momentum', default=0.9, type=float,
              help='EMA smoothing factor for IR normalization (-1: total average)')
@click.option('--int_rew_decay', default=False, type=bool, help='Whether to decay the contribution of intrinsic rewards over time (when using reward models)')
@click.option('--int_rew_eps', default=1e-5, type=float, help='Epsilon for IR normalization')
@click.option('--int_rew_clip', default=-1, type=float, help='Clip IRs into [-X, X] when X>0')
@click.option('--aegis_nov_exp_mem_capacity', default=10000, type=int, help='Novel experience memory capacity (AEGIS)')
@click.option('--aegis_knn_k', default=5, type=int, help='Search for K nearest neighbors (AEGIS)')
@click.option('--aegis_dst_momentum', default=0.997, type=float, help='EMA smoothing factor for averaging embedding distances (AEGIS; has no effect: AEGIS never uses the average)')
@click.option('--dsc_obs_queue_len', default=100000, type=int, help='Maximum length of observation queue (DEIR)')
@click.option('--icm_forward_loss_coef', default=0.2, type=float, help='Coefficient of forward model losses (ICM)')
@click.option('--ngu_knn_k', default=10, type=int, help='Search for K nearest neighbors (NGU)')
@click.option('--ngu_use_rnd', default=1, type=int, help='Whether to enable lifelong IRs generated by RND (NGU)')
@click.option('--ngu_dst_momentum', default=0.997, type=float, help='EMA smoothing factor for averaging embedding distances (NGU)')
@click.option('--rnd_use_policy_emb', default=1, type=int, help='Whether to use the embeddings learned by policy/value nets as inputs (RND)')
@click.option('--rnd_err_norm', default=1, type=int, help='Normalized RND errors by: [0] No normalization [1] Standardization [2] Min-max normalization [3] Standardization w.o. subtracting the mean')
@click.option('--rnd_err_momentum', default=-1, type=float, help='EMA smoothing factor for RND error normalization (-1: total average)')
@click.option('--state_entropy_k', default=5, type=int, help='The k-th nearest neighbour whose distance gives the IR (StateEntropy)')
@click.option('--state_entropy_capacity', default=10000, type=int, help='Most recent states the IR compares against (StateEntropy): a store of capacity x observation size floats, not saved with checkpoints')
# Network params
@click.option('--use_model_rnn', default=1, type=int, help='Whether to enable RNNs for the dynamics model')
@click.option('--use_policy_rnn', default=1, type=int, help='Whether the policy has a GRU (0: feed-forward, for PPO and SAC: the CNN features go straight to the policy and value heads, and the memories stay at zero in the buffers and trajectory files). Saved with the checkpoints: pass it again at every step of a run. A reward model cannot read the agent\'s memories then: it needs --rm_own_memories=1 (PPO), --rm_encoder=none or --use_model_rnn=0; --rm_init_from_rl needs --use_model_rnn=0. RND, NGU and NovelD with --rnd_use_policy_emb=1 read the CNN features')
@click.option('--latents_dim', default=256, type=int, help='Dimensions of latent features in policy/value nets\' MLPs')
@click.option('--model_latents_dim', default=256, type=int, help='Dimensions of latent features in the dynamics model\'s MLP')
@click.option('--policy_cnn_type', default=0, type=int, help='CNN Structure ([0-2] from small to large, [-1] for tabular observations; on 84x84 Atari frames use 1: type 0 keeps their full resolution and can need tens of GB with a reward model)')
@click.option('--policy_mlp_layers', default=1, type=int, help='Number of latent layers used in the policy\'s MLP')
@click.option('--policy_cnn_norm', default='BatchNorm', type=str, help='Normalization type for policy/value nets\' CNN')
@click.option('--policy_mlp_norm', default='BatchNorm', type=str, help='Normalization type for policy/value nets\' MLP')
@click.option('--policy_gru_norm', default='NoNorm', type=str, help='Normalization type for policy/value nets\' GRU')
@click.option('--model_cnn_type', default=0, type=int, help='CNN Structure ([0-2] from small to large; on 84x84 Atari frames use 1: type 0 keeps their full resolution and can need tens of GB with a reward model)')
@click.option('--model_mlp_layers', default=1, type=int, help='Number of latent layers used in the model\'s MLP')
@click.option('--model_cnn_norm', default='BatchNorm', type=str, help='Normalization type for the dynamics model\'s CNN')
@click.option('--model_mlp_norm', default='BatchNorm', type=str, help='Normalization type for the dynamics model\'s MLP')
@click.option('--model_gru_norm', default='NoNorm', type=str, help='Normalization type for the dynamics model\'s GRU')
@click.option('--activation_fn', default='relu', type=str, help='Activation function for non-CNN layers')
@click.option('--cnn_activation_fn', default='relu', type=str, help='Activation function for CNN layers')
@click.option('--gru_layers', default=1, type=int, help='Number of GRU layers in both the policy and the model')
# Optimizer params
@click.option('--optimizer', default='adam', type=str, help='Optimizer, adam or rmsprop')
@click.option('--optim_eps', default=1e-5, type=float, help='Epsilon for optimizers')
@click.option('--adam_beta1', default=0.9, type=float, help='Adam optimizer option')
@click.option('--adam_beta2', default=0.999, type=float, help='Adam optimizer option')
@click.option('--rmsprop_alpha', default=0.99, type=float, help='RMSProp optimizer option')
@click.option('--rmsprop_momentum', default=0.0, type=float, help='RMSProp optimizer option')
# Logging & Analysis options
@click.option('--write_local_logs', default=1, type=int, help='Whether to output training logs locally')
@click.option('--enable_plotting', default=0, type=int, help='Whether to generate plots for analysis')
@click.option('--plot_interval', default=10, type=int, help='Interval of generating plots (iterations)')
@click.option('--plot_colormap', default='Blues', type=str, help='Colormap of plots to generate')
@click.option('--record_video', default=0, type=int, help='Whether to record video')
@click.option('--rec_interval', default=10, type=int, help='Interval of two videos (iterations)')
@click.option('--video_length', default=512, type=int, help='Length of the video (frames)')
@click.option('--log_dsc_verbose', default=0, type=int, help='Whether to record the discriminator loss for each action')
@click.option('--env_render', default=0, type=int, help='Whether to render games in human mode')
@click.option('--use_status_predictor', default=0, type=int, help='Whether to train status predictors for analysis (MiniGrid only)')
@click.option('--eval_freq', default=0, type=int, help='Evaluate the agent every X env steps, at the end of the first rollout past each multiple of X, in envs of its own (eval.csv in the log dir, true returns; 0: off)')
@click.option('--eval_episodes', default=10, type=int, help='Episodes of each evaluation (--eval_freq), split evenly over --num_processes envs')
@click.option('--checkpoint_freq', default=0, type=int, help='Save the agent every X env steps, at the end of the first rollout past each multiple of X, in periodic_models/ of the log dir (0: off). With SAC, each one also saves the replay buffer unless --save_replay_buffer=0')
def main(
    algo, run_id, redraw, group_name, wandb_entity, exp_group_name, log_dir, total_steps, pretrain_percentage, features_dim, model_features_dim, learning_rate, model_learning_rate,
    num_processes, batch_size, n_steps, env_source, game_name, project_name, can_see_walls, fully_obs,
    image_noise_scale, procgen_mode, procgen_num_threads, log_explored_states, fixed_seed, max_episode_steps,
    rm_max_episode_steps,
    gamma, max_grad_norm, rm_rew_norm, rm_rew_momentum,
    reward_learning_frequency, merge_rm_true_rew, episode_num, preference_buffer_capacity, sampling_strategy, rm_init_from_rl, rm_own_memories, rm_transition, rm_retrain, pair_num,
    reward_learning_decay, init_pair_num, init_reward_epochs,
    max_feedback, query_candidates, kcenter_features, teacher_episode_length, teacher_segment_length, teacher_tie,
    teacher_beta, teacher_gamma, teacher_eps_mistake, teacher_eps_skip, teacher_eps_equal,
    teacher_thres_equal, curr_iter, train_for,
    reward_epochs, reward_batch_size, reward_learning_rate, reward_ensemble_size, rm_member_loss, reward_activation_fn,
    ext_rew_coef, ext_rew_pretrain_coef, rm_rew_coef, int_rew_coef, int_rew_source, int_rew_norm, int_rew_momentum, int_rew_decay,
    int_rew_eps, int_rew_clip, aegis_nov_exp_mem_capacity, aegis_knn_k, aegis_dst_momentum,
    dsc_obs_queue_len, icm_forward_loss_coef, ngu_knn_k, ngu_use_rnd, ngu_dst_momentum, rnd_use_policy_emb,
    rnd_err_norm, rnd_err_momentum, state_entropy_k, state_entropy_capacity, use_model_rnn, use_policy_rnn, latents_dim, model_latents_dim, policy_cnn_type, policy_mlp_layers,
    policy_cnn_norm, policy_mlp_norm, policy_gru_norm, model_cnn_type, model_mlp_layers, model_cnn_norm, model_mlp_norm,
    model_gru_norm, activation_fn, cnn_activation_fn, gru_layers, optimizer, optim_eps, adam_beta1, adam_beta2,
    rmsprop_alpha, rmsprop_momentum, write_local_logs, enable_plotting, plot_interval, plot_colormap, record_video,
    rec_interval, video_length, log_dsc_verbose, env_render, use_status_predictor, eval_freq, eval_episodes,
    checkpoint_freq, **algo_options
):
    set_random_seed(run_seed(run_id, redraw), using_cuda=True)
    args = locals().items()
    config = TrainingConfig()
    for k, v in args: setattr(config, k, v)
    set_config_options(config, algo_options)
    options = dict(args)
    check_policy_rnn(config)

    config.init_env_name(game_name, project_name)
    # Before the log dir: a refused run leaves nothing there, and the run's YAML has the loss that runs
    config.rm_design = rm_design_of(config)
    options['algo_options']['rm_loss'] = config.rm_loss
    config.init_meta_info()
    config.init_logger()
    config.init_values()

    write_run_config(config, options, 'train')

    train(config)

    config.close()


if __name__ == '__main__':
    main()
