"""Tests of the supported env suites beyond MiniGrid (Atari, Box2D) and of vector observations."""
import importlib.util

import gymnasium as gym
import numpy as np
import pytest
import torch as th

from src.algo.common_models.mlp_extractors import MlpFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer
from src.utils.configs import TrainingConfig
from src.utils.enum_types import EnvSrc, ModelType
from tests.common import FEATURES_DIM, make_policy_kwargs

requires_ale = pytest.mark.skipif(importlib.util.find_spec("ale_py") is None, reason="ale-py is not installed")
requires_box2d = pytest.mark.skipif(importlib.util.find_spec("Box2D") is None, reason="Box2D is not installed")

# Intrinsic reward models covering the different input handlings (contrastive, RND, episodic)
INT_REW_SOURCES = [ModelType.NoModel, ModelType.AEGIS, ModelType.DEIR, ModelType.RND, ModelType.NGU]


def make_config(env_source, game_name, num_processes=2):
    config = TrainingConfig()
    for key, value in dict(env_source=env_source, num_processes=num_processes, log_dir=None, run_id=0,
                           record_video=0, fully_obs=0, fixed_seed=-1).items():
        setattr(config, key, value)
    config.init_env_name(game_name, None)
    return config


def make_env(config):
    """In-process vec env, as used to generate trajectories"""
    return config.get_env(config.get_wrapper_class(), num_processes=config.num_processes)


def make_trainer(algo, env, env_source, int_rew_source, **kwargs):
    policy_kwargs = make_policy_kwargs(int_rew_source, n_envs=env.num_envs)
    common = dict(env=env, run_id=0, n_steps=16, batch_size=16, policy_kwargs=policy_kwargs, int_rew_source=int_rew_source,
                  int_rew_coef=1e-2, int_rew_norm=1, int_rew_momentum=0.9, env_source=env_source, seed=0)
    common.update(kwargs)
    if algo == 'ppo':
        return PPOTrainer(policy=PPOModel, n_epochs=1, model_n_epochs=1, **common)
    return SACTrainer(policy=SACModel, learning_starts=16, buffer_size=1000, **common)


def test_env_log_names():
    assert make_config('minigrid', 'DoorKey-8x8').env_log_name == 'MiniGrid-DoorKey-8x8-v0'
    config = make_config('atari', 'Pong')
    assert config.env_name == 'ALE/Pong-v5' and config.env_log_name == 'ALE-Pong-v5' == config.project_name
    assert make_config('box2d', 'CarRacingDiscrete').env_name == 'CarRacingDiscrete-v3'


# ----------------------------------------------------------------------------------------------------
# Atari
# ----------------------------------------------------------------------------------------------------

@requires_ale
def test_atari_env():
    env = make_env(make_config('atari', 'Pong'))
    try:
        # 4 stacked 84x84 grayscale frames, channel-first
        assert env.observation_space.shape == (4, 84, 84) and env.observation_space.dtype == np.uint8
        obs = env.reset()
        assert obs.shape == (2, 4, 84, 84)
        obs, rewards, dones, infos = env.step(np.array([1, 2]))
        assert set(np.unique(rewards)) <= {-1.0, 0.0, 1.0}  # Clipped rewards
        assert env.get_images()[0].shape == (210, 160, 3)  # Full frames for videos
    finally:
        env.close()


@requires_ale
@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_atari_learn(algo):
    env = make_env(make_config('atari', 'Pong'))
    try:
        model = make_trainer(algo, env, EnvSrc.Atari, ModelType.AEGIS)
        model.learn(total_timesteps=64)
        assert model.num_timesteps == 64
    finally:
        env.close()


# ----------------------------------------------------------------------------------------------------
# Box2D
# ----------------------------------------------------------------------------------------------------

@requires_box2d
def test_car_racing_discrete_actions():
    env = gym.make('CarRacingDiscrete-v3')
    try:
        env.reset(seed=0)
        assert env.action_space.n == 5
        for action in [3, np.int64(1), np.float64(2.0)]:
            env.step(action)
        with pytest.raises(gym.error.InvalidAction):
            env.step(np.float64(1.5))
    finally:
        env.close()


@requires_box2d
@pytest.mark.parametrize("algo", ["ppo", "sac"])
@pytest.mark.parametrize("int_rew_source", INT_REW_SOURCES)
def test_lunar_lander_learn(algo, int_rew_source):
    # Vector observations: the CNN extractors are replaced by MLPs
    env = make_env(make_config('box2d', 'LunarLander'))
    try:
        assert env.observation_space.shape == (8,)
        model = make_trainer(algo, env, EnvSrc.Box2D, int_rew_source)
        assert isinstance(model.policy.features_extractor, MlpFeaturesExtractor)
        if int_rew_source != ModelType.NoModel:
            assert isinstance(model.policy.int_rew_model.model_cnn_extractor, MlpFeaturesExtractor)
        model.learn(total_timesteps=64)
        assert model.num_timesteps == 64
    finally:
        env.close()


@requires_box2d
def test_car_racing_learn():
    env = make_env(make_config('box2d', 'CarRacingDiscrete'))
    try:
        assert env.observation_space.shape == (3, 96, 96)
        model = make_trainer('ppo', env, EnvSrc.Box2D, ModelType.AEGIS)
        model.learn(total_timesteps=32)
        assert model.num_timesteps == 32
    finally:
        env.close()


# ----------------------------------------------------------------------------------------------------
# Vector observations in the intrinsic reward models
# ----------------------------------------------------------------------------------------------------

def test_fake_obs_for_vector_and_image_observations():
    from src.algo.intrinsic_rewards.aegis import AEGIS
    model = types_free_aegis()
    for shape in [(8,), (3, 7, 7)]:
        model.obs_shape = shape
        model.obs_queue = np.stack([np.zeros(shape), np.ones(shape)])
        model.obs_queue_filled = 2
        next_obs = th.zeros((4,) + shape)
        fake_obs, obs_diff = model._get_fake_obs(next_obs, next_obs)
        assert fake_obs.shape == next_obs.shape
        assert obs_diff.shape == (4,) + (1,) * len(shape)


def types_free_aegis():
    """An AEGIS instance with only the attributes used by `_get_fake_obs`."""
    from src.algo.intrinsic_rewards.aegis import AEGIS
    model = AEGIS.__new__(AEGIS)
    model.obs_rng = np.random.default_rng(0)
    model.lmdp_obs_queue_len = 2
    return model
