import functools
import os
import time
import numpy as np
import torch as th
import wandb
from torch import nn
import gymnasium as gym
from minigrid.wrappers import ImgObsWrapper, FullyObsWrapper, ReseedWrapper
# from procgen import ProcgenEnv
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.preprocessing import is_image_space, is_image_space_channels_first
from stable_baselines3.common.vec_env import VecMonitor, DummyVecEnv, VecTransposeImage, VecFrameStack
from stable_baselines3.common.vec_env.vec_video_recorder import VecVideoRecorder
from datetime import datetime

from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor, LayerNormCnnFeaturesExtractor, \
    CnnFeaturesExtractor
from src.env.atari_envs import ATARI_FRAME_STACK, make_ale_env, wrap_atari_env
from src.env.box2d_envs import make_box2d_env
from src.env.subproc_vec_env import CustomSubprocVecEnv
from src.utils.enum_types import EnvSrc, NormType, ModelType
from wandb.integration.sb3 import WandbCallback

from src.utils.loggers import LocalLogger


class TrainingConfig():
    def __init__(self):
        self.dtype = th.float32
        self.device = th.device('cuda' if th.cuda.is_available() else 'cpu')

    def init_meta_info(self):
        self.file_path = __file__
        self.model_name = os.path.basename(__file__)
        self.start_time = time.time()
        self.start_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    def init_env_name(self, game_name, project_name):
        env_name = game_name
        self.env_source = EnvSrc.get_enum_env_src(self.env_source)
        if self.env_source == EnvSrc.MiniGrid and not game_name.startswith('MiniGrid-'):
            env_name = f'MiniGrid-{game_name}'
            env_name += '-v0'
        if self.env_source == EnvSrc.Atari and not game_name.startswith('ALE/'):
            env_name = f'ALE/{game_name}'
            env_name += '-v5'
        if self.env_source == EnvSrc.MuJoCo and not game_name.endswith('-v5'):
            env_name = f'{game_name}-v5'
        if self.env_source == EnvSrc.ClassicControl and not (game_name.endswith('-v1') or game_name.endswith('-v0')):
            if game_name in ['CartPole', 'Acrobot', 'Pendulum']:
                env_name = f'{game_name}-v1'
            elif game_name in ['MountainCar', 'MountainCarContinuous']:
                env_name = f'{game_name}-v0'
            else:
                raise NotImplementedError(f'Unknown ClassicControl game {game_name}')
        if self.env_source == EnvSrc.Box2D and not game_name.endswith('-v3'):
            env_name = f'{game_name}-v3'
        self.env_name = env_name
        # Env ids may contain '/' (e.g. 'ALE/Pong-v5'), which is not allowed in wandb project names
        # and would nest the log directories
        self.env_log_name = env_name.replace('/', '-')
        self.project_name = self.env_log_name if project_name is None else project_name

    def get_algo_name(self):
        # RL algorithm of the run (PPO when not specified)
        return getattr(self, 'algo', 'ppo').strip().lower()

    def init_logger(self):
        algo_name = self.get_algo_name()
        if self.group_name is not None:
            run_name = f'{self.int_rew_source}-run-id-{self.run_id}'
            self.wandb_run = wandb.init(
                name=run_name if algo_name == 'ppo' else f'{algo_name.upper()}-{run_name}',
                entity='dais-lab-university-college-dublin',  # your project name on wandb
                project=self.project_name,
                group=f'{self.group_name}',
                config={'algo': algo_name},
                settings=wandb.Settings(start_method="fork"),
                sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
                monitor_gym=True,  # auto-upload the videos of agents playing the game
                save_code=True,  # optional
            )
            self.use_wandb = True
        else:
            self.wandb_run = None
            self.use_wandb = False

        if self.group_name is None:
            group_name='test'
        else:
            group_name=self.group_name

        self.log_dir = os.path.join(self.log_dir, self.env_log_name, algo_name.upper(), self.int_rew_source, group_name, str(self.run_id))
        os.makedirs(self.log_dir, exist_ok=True)
        if self.write_local_logs:
            self.local_logger = LocalLogger(self.log_dir)
            print(f'Writing local logs at {self.log_dir}')
        else:
            self.local_logger = None

        print(f'Starting run {self.run_id}')

    def init_values(self):
        if self.clip_range_vf <= 0:
            self.clip_range_vf = None

    def close(self):
        if self.wandb_run is not None:
            self.wandb_run.finish()

    def get_wrapper_class(self):
        if self.env_source == EnvSrc.MiniGrid:
            if self.fully_obs:
                wrapper_class = lambda x: ImgObsWrapper(FullyObsWrapper(x))
            else:
                wrapper_class = lambda x: ImgObsWrapper(x)

            if self.fixed_seed >= 0 and self.env_source == EnvSrc.MiniGrid:
                assert not self.fully_obs
                _seeds = [self.fixed_seed]
                wrapper_class = lambda x: ImgObsWrapper(ReseedWrapper(x, seeds=_seeds))
            return wrapper_class
        if self.env_source == EnvSrc.Atari:
            return wrap_atari_env
        return None

    def get_env(self, wrapper_class=None, num_processes=1, seed=None, chunk=None, lock_runs=False, lock_tries=False):
        if chunk is not None:
            num_processes = len(chunk)

        if self.env_source in [EnvSrc.MiniGrid,EnvSrc.MuJoCo, EnvSrc.Atari, EnvSrc.ClassicControl, EnvSrc.Box2D]:
            def make_single_env(rank):
                def _init():
                    kwargs = {"render_mode": "rgb_array"}
                    if self.env_source == EnvSrc.Atari:
                        env = make_ale_env(self.env_name, **kwargs)
                    else:
                        env = gym.make(self.env_name, **kwargs)
                    
                    # Extract specific metadata for this execution thread
                    env_id, trial = chunk[rank] if chunk is not None else (None, None)
                    
                    # Compute a completely collision-free unique seed
                    base_seed = seed if seed is not None else 0 # You can set a default seed
                    tries_seed = trial if lock_tries is not True else 0 # You can set if trial number alters the seed or not
                    runs_seed = self.run_id if lock_runs is not True else 0 # You can set if run_id alters the seed or not

                    if chunk is None: # If not using chunking, just use run_id and trial for seeding to ensure different seeds across runs and trials
                        this_seed = runs_seed*1000 + base_seed + rank
                    else: # If using chunking, incorporate env_id and trial into the seed to ensure uniqueness across all parallel environments, runs, and trials
                        this_seed = runs_seed*1000 + env_id*100 + tries_seed + base_seed
                    
                    env.reset(seed=this_seed)
                    
                    # Pass tracking IDs straight into your custom wrapper for file-naming
                    if wrapper_class is not None:
                        try:
                            env = wrapper_class(env, env_id=env_id, trial=trial, run_id=self.run_id)
                        except TypeError:
                            # Fallback if wrapper doesn't accept tracking variables
                            env = wrapper_class(env)
                    return env
                return _init

            # Replacing make_vec_env with direct DummyVecEnv instantiation
            env = DummyVecEnv([make_single_env(i) for i in range(num_processes)])
        
            if self.env_source == EnvSrc.Atari:
                env = VecFrameStack(env, n_stack=ATARI_FRAME_STACK)
            # Image observations are fed to the models channel-first (as in the trainers)
            if is_image_space(env.observation_space) and not is_image_space_channels_first(env.observation_space):
                env = VecTransposeImage(env)
        else:
            raise NotImplementedError                
        return env

    def get_venv(self, wrapper_class=None, seed=None, monitor_subdir=None, record_video=True):
        # Defaults: seeded with the run id, monitor files in the log dir (or one of its subdirs), video if enabled
        seed = self.run_id if seed is None else seed
        monitor_dir = self.log_dir if monitor_subdir is None else os.path.join(self.log_dir, monitor_subdir)
        if self.env_source == EnvSrc.MiniGrid:
            venv = make_vec_env(
                self.env_name,
                wrapper_class=wrapper_class,
                vec_env_cls=CustomSubprocVecEnv,
                n_envs=self.num_processes,
                monitor_dir=monitor_dir,
                seed=seed,
            )
        elif self.env_source == EnvSrc.Atari:
            venv = make_vec_env(
                functools.partial(make_ale_env, self.env_name),
                wrapper_class=wrapper_class,
                vec_env_cls=CustomSubprocVecEnv,
                n_envs=self.num_processes,
                monitor_dir=monitor_dir,
                seed=seed,
                env_kwargs=dict(render_mode="rgb_array"),
            )
            venv = VecFrameStack(venv, n_stack=ATARI_FRAME_STACK)
        elif self.env_source == EnvSrc.Box2D:
            venv = make_vec_env(
                functools.partial(make_box2d_env, self.env_name),
                wrapper_class=wrapper_class,
                vec_env_cls=CustomSubprocVecEnv,
                n_envs=self.num_processes,
                monitor_dir=monitor_dir,
                seed=seed,
            )
        elif self.env_source in [EnvSrc.MuJoCo, EnvSrc.ClassicControl]:
            venv = make_vec_env(
                self.env_name,
                wrapper_class=wrapper_class,
                vec_env_cls=CustomSubprocVecEnv,
                n_envs=self.num_processes,
                monitor_dir=monitor_dir,
                seed=seed,
            )
        elif self.env_source == EnvSrc.ProcGen:
            venv = ProcgenEnv(
                num_envs=self.num_processes,
                env_name=self.env_name,
                rand_seed=seed,
                num_threads=self.procgen_num_threads,
                distribution_mode=self.procgen_mode,
                seed=seed,
            )
            venv = VecMonitor(venv=venv)
        else:
            raise NotImplementedError

        if record_video and ((self.record_video == 2) or
                             (self.record_video == 1 and self.run_id == 0)):
            _trigger = lambda x: x > 0 and x % (self.n_steps * self.rec_interval) == 0
            venv = VecVideoRecorder(
                venv,
                os.path.join(self.log_dir, 'videos'),
                record_video_trigger=_trigger,
                video_length=self.video_length,
            )
        return venv

    def get_callbacks(self):
        if self.group_name is not None:
            callbacks = CallbackList([
                WandbCallback(
                    gradient_save_freq=50,
                    verbose=1,
                )])
        else:
            callbacks = CallbackList([])
        return callbacks

    def get_optimizer(self):
        if self.optimizer.lower() == 'adam':
            optimizer_class = th.optim.Adam
            optimizer_kwargs = dict(
                eps=self.optim_eps,
                betas=(self.adam_beta1, self.adam_beta2),
            )
        elif self.optimizer.lower() == 'rmsprop':
            optimizer_class = th.optim.RMSprop
            optimizer_kwargs = dict(
                eps=self.optim_eps,
                alpha=self.rmsprop_alpha,
                momentum=self.rmsprop_momentum,
            )
        else:
            raise NotImplementedError
        return optimizer_class, optimizer_kwargs

    def get_activation_fn(self):
        if self.activation_fn.lower() == 'relu':
            activation_fn = nn.ReLU
        elif self.activation_fn.lower() == 'gelu':
            activation_fn = nn.GELU
        elif self.activation_fn.lower() == 'elu':
            activation_fn = nn.ELU
        else:
            raise NotImplementedError

        if self.cnn_activation_fn.lower() == 'relu':
            cnn_activation_fn = nn.ReLU
        elif self.cnn_activation_fn.lower() == 'gelu':
            cnn_activation_fn = nn.GELU
        elif self.cnn_activation_fn.lower() == 'elu':
            cnn_activation_fn = nn.ELU
        else:
            raise NotImplementedError

        if self.reward_activation_fn.lower() == 'relu':
            reward_activation_fn = nn.ReLU
        elif self.reward_activation_fn.lower() == 'gelu':
            reward_activation_fn = nn.GELU
        elif self.reward_activation_fn.lower() == 'elu':
            reward_activation_fn = nn.ELU
        else:
            raise NotImplementedError

        return activation_fn, cnn_activation_fn, reward_activation_fn

    def cast_enum_values(self):
        self.policy_cnn_norm = NormType.get_enum_norm_type(self.policy_cnn_norm)
        self.policy_mlp_norm = NormType.get_enum_norm_type(self.policy_mlp_norm)
        self.policy_gru_norm = NormType.get_enum_norm_type(self.policy_gru_norm)

        self.model_cnn_norm = NormType.get_enum_norm_type(self.model_cnn_norm)
        self.model_mlp_norm = NormType.get_enum_norm_type(self.model_mlp_norm)
        self.model_gru_norm = NormType.get_enum_norm_type(self.model_gru_norm)

        self.int_rew_source = ModelType.get_enum_model_type(self.int_rew_source)
        if self.int_rew_source in [ModelType.DEIR, ModelType.AEGIS] and not self.use_model_rnn:
            print('\nWARNING: Running DEIR or Aegis without RNNs\n')
        if self.int_rew_source in [ModelType.AEGIS, ModelType.DEIR, ModelType.PlainDiscriminator]:
            assert self.n_steps * self.num_processes >= self.batch_size

    def get_cnn_kwargs(self, cnn_activation_fn=nn.ReLU):
        features_extractor_common_kwargs = dict(
            features_dim=self.features_dim,
            activation_fn=cnn_activation_fn,
            model_type=self.policy_cnn_type,
        )

        model_features_extractor_common_kwargs = dict(
            features_dim=self.model_features_dim,
            activation_fn=cnn_activation_fn,
            model_type=self.model_cnn_type,
        )

        if self.policy_cnn_norm == NormType.BatchNorm:
            policy_features_extractor_class = BatchNormCnnFeaturesExtractor
        elif self.policy_cnn_norm == NormType.LayerNorm:
            policy_features_extractor_class = LayerNormCnnFeaturesExtractor
        elif self.policy_cnn_norm == NormType.NoNorm:
            policy_features_extractor_class = CnnFeaturesExtractor
        else:
            raise ValueError

        if self.model_cnn_norm == NormType.BatchNorm:
            model_cnn_features_extractor_class = BatchNormCnnFeaturesExtractor
        elif self.model_cnn_norm == NormType.LayerNorm:
            model_cnn_features_extractor_class = LayerNormCnnFeaturesExtractor
        elif self.model_cnn_norm == NormType.NoNorm:
            model_cnn_features_extractor_class = CnnFeaturesExtractor
        else:
            raise ValueError

        return policy_features_extractor_class, \
            features_extractor_common_kwargs, \
            model_cnn_features_extractor_class, \
            model_features_extractor_common_kwargs





