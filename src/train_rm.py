import pickle
import os, re
import glob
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
    save_checkpoint
from src.utils.common_func import run_seed
from src.utils.configs import LABEL_STUDIO_DATA_DIR, TrainingConfig, WANDB_ENTITY
from src.utils.run_config import write_run_config

from src.algo.reward_models.rm_trainer import RM_RETRAIN, RewardModelTrainer
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.sampling_strategies.bpref_human import reward_model_checkpoint

from stable_baselines3.common.utils import set_random_seed

def reward_model_path(config, step: int) -> str:
    # Where this step's reward model is saved (SB3 adds .zip)
    return config.log_dir + f'/reward_models/reward_model_step_{step}'

def start_checkpoint(config, step: int):
    """
    The reward model that this step's training starts from: none with --rm_retrain=fresh; with continue, the latest of
    the log dir's, but this step's own (an earlier training of the step, which this one replaces), and none before the
    first.
    """
    if config.rm_retrain == 'fresh':
        return None
    path = reward_model_checkpoint(config.log_dir, exclude=[reward_model_path(config, step) + '.zip'])
    if path is None:
        print(f"--rm_retrain=continue: no reward model of an earlier iteration in "
              f"{os.path.join(config.log_dir, 'reward_models')}, so a fresh one is trained")
    return path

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
            if config.run_id == 0:
                print('model.policy:', model.policy)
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
            if config.local_logger is not None:  # (--write_local_logs=0)
                config.local_logger.truncate(target_value=num_timesteps_completed)
            
    model.train_mode()
    if config.reward_learning_frequency != 0:
        check_rm_build(config, venv.observation_space, venv.action_space)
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
        )
        if config.max_episode_steps > 0:
            # Only set when used (as own_memories)
            r_model_kwargs['max_episode_steps'] = config.get_max_agent_steps()
        # The env cannot be pickled, and the RL policy is saved in its own checkpoints
        rm_kwargs_to_save = r_model_kwargs.copy()
        for key in ["env", "rl_policy"]:
            rm_kwargs_to_save.pop(key, None)
        with open(f"{config.log_dir}/r_model_kwargs.pkl", "wb") as file:
            pickle.dump(rm_kwargs_to_save, file)
            print("r_model_kwargs saved to r_model_kwargs.pkl")

        r_model = RewardModelTrainer(**r_model_kwargs)

    if config.reward_learning_frequency >= config.total_steps or config.reward_learning_frequency == -1:
        # Trains reward model only once at the beginning (FOR HUMAN PARTICIPANTS)
        # The reward model is trained anew for this step: logs of an earlier training at this step are replaced
        if config.local_logger is not None:  # (--write_local_logs=0)
            config.local_logger.truncate(target_value=num_timesteps_completed, prefix='rm', keep_target=False)
        preference_path = os.path.join(config.preference_dir, config.exp_group_name)
        data_path = config.traj_data_dir or config.log_dir
        if not os.path.isdir(os.path.join(data_path, config.traj_data_subdir)):
            raise FileNotFoundError(f"No {config.traj_data_subdir}/ directory in {data_path} (set --traj_data_dir and --traj_data_subdir)")
        print(f"Loading labelled trajectories from {os.path.join(data_path, config.traj_data_subdir)}")
        # With --rm_init_from_rl, the reward model starts from the RL agent (in `RewardModelTrainer._setup_model`); with
        # --rm_retrain=continue, from the latest reward model when there is one, with a validation split that keeps each
        # pair on its side at every iteration (from the first, which trains a fresh one)
        start_from = start_checkpoint(config, num_timesteps_completed)
        r_model.learn_from_human(data_path=data_path, preference_path=preference_path, traj_data_subdir=config.traj_data_subdir, curr_iter=config.curr_iter, timestep_log=num_timesteps_completed, start_from=start_from, stable_split=config.rm_retrain == 'continue')
        r_model.save(path=reward_model_path(config, num_timesteps_completed))
    else:
        raise ValueError("Reward learning frequency settings not compatible for experiments with human feedback.")
    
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
# Algo params
@click.option('--gamma', default=0.99, type=float, help='Discount factor')
@click.option('--max_grad_norm', default=0.5, type=float, help='Maximum norm of gradient')
@ppo_options
@sac_options
# Reward Model params
@click.option('--preference_dir', default=LABEL_STUDIO_DATA_DIR, type=str, help='Directory with the human preference labels of each experimental group')
@click.option('--traj_data_dir', default=None, type=str, help='Directory whose traj_data/ (--traj_data_subdir) holds the labelled trajectories (default: this run\'s log dir). Point every seed at the aggregated one (e.g. <int_rew_source>/test/0) so each seed trains on the whole preference dataset')
@click.option('--traj_data_subdir', default='traj_data', type=str, help='Subdirectory of --traj_data_dir with the labelled trajectories (default traj_data)')
@click.option('--reward_learning_frequency', default=int(0), type=int, help='Frequency of Reward Model updates per agent updates (0: no updates, -1: only once at the beginning, >=1: every X steps)')
@click.option('--preference_buffer_capacity', default=int(1e4), type=int, help='Number of episodes that can be stored in the preference buffer (keep it small on Atari: it holds capacity x --max_episode_steps / 4 agent steps, each of 4 stacked frames taking 226 KB)')
@click.option('--sampling_strategy', default='Uniform', type=str, help='Not used here: the reward model trains on the labelled pairs (the human pipeline\'s samplers are video_pipeline.py\'s: Uniform, BordaCopeland, TrueSkill, SwissInfoGain, Custom, and B-Pref\'s six strategies, which score the clips with the latest reward model this script saves; the synthetic teacher\'s are train.py\'s)')
@click.option('--rm_init_from_rl', default='none', type=click.Choice(['none', 'policy', 'value']), help='Start the reward model from the RL agent: its encoder plus the hidden layers of its policy network, or of its value network and value head (none: random initialisation)')
@click.option('--rm_own_memories', default=0, type=int, help='[PPO] Whether the reward model has its own memories: its GRU runs over each trajectory from the episode start, instead of taking the RL agent\'s memories (the setting is saved with the reward model; pass it again when training RL with it)')
@click.option('--rm_transition', default=0, type=int, help='Whether the reward model is transition-aware: it also reads the change of its CNN features over each step, cnn(next obs) - cnn(obs), through first-layer weights that start at zero (the setting is saved with the reward model; pass it again when training RL with it)')
@click.option('--rm_retrain', default='fresh', type=click.Choice(RM_RETRAIN), help='How each iteration trains the reward model, on all the labels so far: fresh, a new reward model (every human reward model so far), or continue, from the weights of the latest one in the log dir\'s reward_models/ (not this step\'s own, which a rerun of the step replaces; with a new optimizer), which is kept if no epoch has a lower validation loss. Continue splits the validation pairs by a hash of their clips\' names instead of at random, so that each pair stays on its side at every iteration (at the same ratio: 10%, 20% past 100 pairs); it trains a fresh one at the first iteration, and refuses a saved reward model of other options (pass those it was trained with). The synthetic teacher\'s is train.py\'s')
@click.option('--curr_iter', default=-1, type=int, help='Current iteration of reward model training (used for sampling strategy state management). Set to -1 when using synthetic teachers, and to the current iteration number when using human teachers (for resuming interrupted training).')
@click.option('--train_for', default=0, type=int, help='Total number of steps to train the agent for after the reward model is trained (used when reward_learning_frequency is set to a positive value)')
@click.option('--reward_epochs', default=100, type=int, help='Number of epochs to train Reward Model')
@click.option('--reward_batch_size', default=32, type=int, help='Batch size for Reward Model training (Preferred, cause of variable-length sequences)')
@click.option('--reward_learning_rate', default=3e-4, type=float, help='Learning rate of Reward Model (the rate every reward model so far has trained at)')
@click.option('--reward_ensemble_size', default=3, type=int, help='Number of models in the Reward Model ensemble')
@click.option('--rm_member_loss', default=0, type=int, help='Whether each RM ensemble member is trained on its own preference loss (the mean of the members\'), instead of one loss on the members\' mean return (0, every reward model so far): an alias of --rm_loss=member_mean, an error with any other explicit --rm_loss (the setting is saved with the reward model; pass it again when training RL with it)')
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
def main(
    algo, run_id, redraw, group_name, wandb_entity, exp_group_name, log_dir, total_steps, pretrain_percentage, features_dim, model_features_dim, learning_rate, model_learning_rate,
    num_processes, batch_size, n_steps, env_source, game_name, project_name, can_see_walls, fully_obs,
    image_noise_scale, procgen_mode, procgen_num_threads, log_explored_states, fixed_seed, max_episode_steps,
    gamma, max_grad_norm, preference_dir, traj_data_dir, traj_data_subdir, reward_learning_frequency, preference_buffer_capacity, sampling_strategy, rm_init_from_rl, rm_own_memories, rm_transition, rm_retrain, curr_iter, train_for,
    reward_epochs, reward_batch_size, reward_learning_rate, reward_ensemble_size, rm_member_loss, reward_activation_fn,
    ext_rew_coef, ext_rew_pretrain_coef, rm_rew_coef, int_rew_coef, int_rew_source, int_rew_norm, int_rew_momentum, int_rew_eps, int_rew_clip,
    aegis_nov_exp_mem_capacity, aegis_knn_k, aegis_dst_momentum,
    dsc_obs_queue_len, icm_forward_loss_coef, ngu_knn_k, ngu_use_rnd, ngu_dst_momentum, rnd_use_policy_emb,
    rnd_err_norm, rnd_err_momentum, state_entropy_k, state_entropy_capacity, use_model_rnn, use_policy_rnn, latents_dim, model_latents_dim, policy_cnn_type, policy_mlp_layers,
    policy_cnn_norm, policy_mlp_norm, policy_gru_norm, model_cnn_type, model_mlp_layers, model_cnn_norm, model_mlp_norm,
    model_gru_norm, activation_fn, cnn_activation_fn, gru_layers, optimizer, optim_eps, adam_beta1, adam_beta2,
    rmsprop_alpha, rmsprop_momentum, write_local_logs, enable_plotting, plot_interval, plot_colormap, record_video,
    rec_interval, video_length, log_dsc_verbose, env_render, use_status_predictor, **algo_options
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

    write_run_config(config, options, 'train_rm')

    train(config)

    config.close()


if __name__ == '__main__':
    main()
