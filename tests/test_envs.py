"""Tests of the supported env suites beyond MiniGrid (Atari, Box2D), of vector observations and of the MiniGrid
observation options (--can_see_walls, --image_noise_scale)."""
import importlib.util
import types

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from stable_baselines3.common.vec_env import VecTransposeImage

from src.algo.common_models.mlp_extractors import MlpFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import RewardModelTrainer
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer
from src.env.subproc_vec_env import CustomSubprocVecEnv, set_obs_options
from src.utils.configs import TrainingConfig
from src.utils.enum_types import EnvSrc, ModelType
from tests.common import FEATURES_DIM, make_policy_kwargs, make_minigrid_env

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


# ----------------------------------------------------------------------------------------------------
# MiniGrid observation options
# ----------------------------------------------------------------------------------------------------

def play(env, n_steps=110):
    """The reset and step observations of `env` and the terminal ones (infos), for the same random actions"""
    rng = np.random.default_rng(0)
    observations, terminal_observations = [env.reset()], []
    for _ in range(n_steps):  # Longer than the episodes (100 steps at most)
        obs, _, _, infos = env.step(rng.integers(0, 3, size=env.num_envs))
        observations.append(obs)
        terminal_observations += [info["terminal_observation"] for info in infos if "terminal_observation" in info]
    return observations, terminal_observations


def cells(obs):
    """Channel-first observations as (..., height, width, [type, colour, state])"""
    return np.moveaxis(np.asarray(obs), -3, -1)


@pytest.fixture
def minigrid_envs():
    # The vec env of the trainers (wrapped by SB3) and a reference without the options, both seeded alike
    env = VecTransposeImage(make_minigrid_env(vec_env_cls=CustomSubprocVecEnv))
    reference = VecTransposeImage(make_minigrid_env())
    yield env, reference
    env.close()
    reference.close()


def test_default_obs_options_leave_the_observations_unchanged(minigrid_envs):
    env, reference = minigrid_envs
    assert set_obs_options(env, 1, 0.0, np.random.default_rng(0)) is env.venv
    assert env.venv.can_see_walls is True and env.venv.image_noise_scale == 0.0
    (observations, terminal), (ref_observations, ref_terminal) = play(env), play(reference)
    assert len(terminal) == len(ref_terminal) > 0
    for obs, ref_obs in zip(observations + terminal, ref_observations + ref_terminal):
        np.testing.assert_array_equal(obs, ref_obs)
    # As returned by SubprocVecEnv.reset and by step_wait (float64), terminal observations as the workers keep them
    assert observations[0].dtype == np.uint8 and observations[1].dtype == np.float64 and terminal[0].dtype == np.uint8
    assert (cells(observations[0])[..., 0] == 2).any()  # OBJECT_TO_IDX['wall']


def test_invisible_walls(minigrid_envs):
    # Algorithm A5: unseen, empty and wall cells all read as unseen (zeros), the others are unchanged
    env, reference = minigrid_envs
    set_obs_options(env, 0, 0.0, np.random.default_rng(0))
    assert env.venv.can_see_walls is False
    (observations, terminal), (ref_observations, ref_terminal) = play(env), play(reference)
    assert len(terminal) == len(ref_terminal) > 0
    for obs, ref_obs in zip(observations + terminal, ref_observations + ref_terminal):
        hidden = np.isin(cells(ref_obs)[..., 0], [0, 1, 2])  # OBJECT_TO_IDX 'unseen', 'empty', 'wall'
        assert not np.isin(cells(obs)[..., 0], [1, 2]).any()
        np.testing.assert_array_equal(cells(obs)[hidden], 0)
        np.testing.assert_array_equal(cells(obs)[~hidden], cells(ref_obs)[~hidden])
    assert any((cells(ref_obs)[..., 0] == 2).any() for ref_obs in ref_observations + ref_terminal)


def test_image_noise(minigrid_envs):
    # Algorithm A4: Gaussian noise on every observation, the same for the same generator seed
    env, _ = minigrid_envs
    clean = env.reset()  # The same at every reset in this env
    noisy = []
    for seed in [7, 7, 8]:
        set_obs_options(env, 1, 0.5, np.random.default_rng(seed))
        noisy.append(env.reset())
    np.testing.assert_array_equal(noisy[0], noisy[1])
    assert not np.array_equal(noisy[0], noisy[2])
    noise = noisy[0] - clean
    assert noisy[0].dtype == np.float64 and abs(noise.mean()) < 0.1 and 0.4 < noise.std() < 0.6
    observations, terminal = play(env)
    assert len(terminal) > 0
    for obs in observations + terminal:
        assert (obs != np.round(obs)).all()


def test_obs_options_need_a_custom_subproc_vec_env(minigrid_env):
    env = VecTransposeImage(minigrid_env)  # A DummyVecEnv inside
    assert set_obs_options(env, 1, 0.0) is None  # The defaults: nothing to do
    for can_see_walls, image_noise_scale in [(0, 0.0), (1, 0.1)]:
        with pytest.raises(ValueError, match="CustomSubprocVecEnv"):
            set_obs_options(env, can_see_walls, image_noise_scale, np.random.default_rng(0))


def test_reward_model_trainer_applies_the_obs_options():
    venv = make_minigrid_env(n_envs=1, vec_env_cls=CustomSubprocVecEnv)
    try:
        trainer = RewardModelTrainer(policy=MLPEnsemble, env=venv, env_source=EnvSrc.MiniGrid, can_see_walls=0,
                                     _init_setup_model=False)
        assert isinstance(trainer.env, VecTransposeImage) and trainer.env.venv is venv  # Wrapped by SB3
        trainer.rl_policy = PPOModel(trainer.observation_space, trainer.action_space, lambda _: 3e-4,
                                     **make_policy_kwargs(n_envs=1))
        trainer.on_training_start()
        assert venv.can_see_walls is False
        assert not np.isin(cells(trainer._last_obs)[..., 0], [1, 2]).any()
        # Its noise generator is its own (seeded apart from the agent's env) and kept across reward-learning rounds,
        # so a later round draws new noise
        rng = trainer._image_rng
        assert venv.image_rng is rng
        assert rng.bit_generator.state != np.random.default_rng(trainer.run_id + 1313).bit_generator.state
        trainer.on_training_start()
        assert trainer._image_rng is rng and venv.image_rng is rng
        # The recorded clips of the human-teacher path are not processed: the options are refused there
        with pytest.raises(ValueError, match="recorded preference clips"):
            trainer.learn_from_human(data_path="unused", preference_path="unused")
    finally:
        venv.close()


def test_trajectory_generation_rejects_the_obs_options():
    # Its envs (DummyVecEnv) cannot apply them: it stops before removing any trajectory
    from src.generate_trajectories import generate_trajectories
    for can_see_walls, image_noise_scale in [(0, 0.0), (1, 0.1)]:
        config = types.SimpleNamespace(can_see_walls=can_see_walls, image_noise_scale=image_noise_scale)
        with pytest.raises(ValueError, match="generating trajectories"):
            generate_trajectories(config)
