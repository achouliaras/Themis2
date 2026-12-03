"""Tests of the supported env suites beyond MiniGrid (Atari, Box2D), of vector observations and of the MiniGrid
observation options (--can_see_walls, --image_noise_scale)."""
import importlib.util
import os
import random
import types

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from click.testing import CliRunner
from stable_baselines3.common.vec_env import VecTransposeImage

from src.algo.buffers.preference_buffer import CompactFrameStacks, PreferenceBuffer
from src.algo.common_models.mlp_extractors import MlpFeaturesExtractor
from src.algo.ppo_model import PPOModel
from src.algo.ppo_trainer import PPOTrainer
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from src.algo.reward_models.rm_trainer import RewardModelTrainer
from src.algo.sac_model import SACModel
from src.algo.sac_trainer import SACTrainer
from src.env.atari_envs import ATARI_FRAME_SKIP
from src.env.subproc_vec_env import CustomSubprocVecEnv, set_obs_options
from src import train
from src.utils.configs import TrainingConfig, check_observation_space
from src.utils.enum_types import EnvSrc, ModelType
from tests.common import FEATURES_DIM, make_policy_kwargs, make_minigrid_env

requires_ale = pytest.mark.skipif(importlib.util.find_spec("ale_py") is None, reason="ale-py is not installed")
requires_box2d = pytest.mark.skipif(importlib.util.find_spec("Box2D") is None, reason="Box2D is not installed")

# Intrinsic reward models covering the different input handlings (contrastive, RND, episodic)
INT_REW_SOURCES = [ModelType.NoModel, ModelType.AEGIS, ModelType.DEIR, ModelType.RND, ModelType.NGU]


def make_config(env_source, game_name, num_processes=2, **options):
    config = TrainingConfig()
    for key, value in dict(env_source=env_source, num_processes=num_processes, log_dir=None, run_id=0,
                           record_video=0, fully_obs=0, fixed_seed=-1, **options).items():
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


# ----------------------------------------------------------------------------------------------------
# BabyAI and --max_episode_steps
# ----------------------------------------------------------------------------------------------------

def test_babyai_ids_pass_through_and_other_ids_do_not_change():
    assert make_config('minigrid', 'BabyAI-GoToRedBall-v0').env_name == 'BabyAI-GoToRedBall-v0'
    assert make_config('minigrid', 'DoorKey-8x8').env_name == 'MiniGrid-DoorKey-8x8-v0'
    assert make_config('minigrid', 'MiniGrid-DoorKey-8x8-v0').env_name == 'MiniGrid-DoorKey-8x8-v0'


def test_the_default_passes_no_time_limit(monkeypatch):
    from src.utils import configs
    seen, real_make = {}, gym.make
    # (A stand-in for the vector env, with the image observations that `get_venv` checks)
    built = types.SimpleNamespace(observation_space=gym.spaces.Box(0, 255, (3, 7, 7), np.uint8))
    monkeypatch.setattr(configs, 'make_vec_env', lambda *args, **kwargs: seen.update(kwargs) or built)
    monkeypatch.setattr(configs.gym, 'make', lambda *args, **kwargs: seen.update(make=kwargs) or real_make(*args, **kwargs))
    config = make_config('minigrid', 'DoorKey-8x8')  # As the scripts that build a config without the option
    config.get_venv(None, record_video=False)
    assert seen['env_kwargs'] == {}
    config.get_env(config.get_wrapper_class()).close()
    assert seen['make'] == dict(render_mode='rgb_array')


def play_until_episodes_end(venv, n_steps):
    venv.action_space.seed(0)
    venv.reset()
    for _ in range(n_steps):
        _, _, dones, infos = venv.step(np.array([venv.action_space.sample() for _ in range(venv.num_envs)]))
        if dones.any():
            return infos[int(np.flatnonzero(dones)[0])]
    return None


@pytest.mark.parametrize("env_source, game_name", [
    ('minigrid', 'DoorKey-8x8'), ('minigrid', 'BabyAI-GoToRedBall-v0'), ('classic_control', 'CartPole'),
    pytest.param('atari', 'Pong', marks=requires_ale),
    pytest.param('box2d', 'LunarLander', marks=requires_box2d),
])
def test_max_episode_steps_really_caps_the_episodes(env_source, game_name):
    limit = 5 if env_source != 'atari' else 400  # (in ALE frames, 4 per agent step)
    config = make_config(env_source, game_name, max_episode_steps=limit)
    for venv in [config.get_venv(config.get_wrapper_class(), record_video=False), make_env(config)]:
        try:
            info = play_until_episodes_end(venv, limit + 1)
            assert info is not None and info['TimeLimit.truncated']
            assert venv.get_attr('spec')[0].max_episode_steps == limit
        finally:
            venv.close()


@requires_ale
def test_monitor_sees_the_true_reward_of_episodes_the_limit_cuts():
    # gym.make puts the TimeLimit inside Monitor, which closes the episode with all of its reward, in ALE frames. (Pong's
    # rewards are +1 and -1 and it has no lives, so that the agent's clipped rewards add up to the same)
    config = make_config('atari', 'Pong', num_processes=1, max_episode_steps=1000)
    venv = config.get_venv(config.get_wrapper_class(), record_video=False)
    try:
        venv.action_space.seed(0)
        venv.reset()
        total, dones = 0.0, [False]
        while not dones[0]:
            _, rewards, dones, infos = venv.step(np.array([venv.action_space.sample()]))
            total += rewards[0]
        assert infos[0]['TimeLimit.truncated']
        assert infos[0]['episode']['l'] == 1000 and infos[0]['episode']['r'] == total != 0
    finally:
        venv.close()


def bare_trainer(env, **attributes):
    # A trainer as an older checkpoint: no attribute but those given
    trainer = RewardModelTrainer.__new__(RewardModelTrainer)
    trainer.env = env
    trainer.__dict__.update(attributes)
    return trainer


def babyai_venv(num_processes=2, seed=0, **options):
    config = make_config('minigrid', 'BabyAI-GoToRedBall-v0', num_processes=num_processes, **options)
    return config.get_venv(config.get_wrapper_class(), seed=seed, record_video=False)


def test_option_comes_before_the_env_limit():
    env = make_minigrid_env(n_envs=1)
    try:
        assert bare_trainer(env).max_episode_length == env.get_attr('max_steps')[0]
        assert bare_trainer(env, max_episode_steps=7).max_episode_length == 7
        assert bare_trainer(env, max_episode_steps=0).max_episode_length == env.get_attr('max_steps')[0]
    finally:
        env.close()


def test_the_largest_max_steps_across_the_envs():
    env = make_minigrid_env(n_envs=3)
    try:
        env.envs[1].unwrapped.max_steps = 500
        assert bare_trainer(env).max_episode_length == 500
    finally:
        env.close()


def test_babyai_limit_is_read_after_a_reset_of_a_new_env_only_once(monkeypatch):
    # Its max_steps is 0 until reset, and train_rm.py and train.py's human branch pass the agent's envs: they must not
    # be reset (their seeds, used up, would change the agent's first episodes)
    makes = []
    real_make = gym.make
    monkeypatch.setattr(gym, 'make', lambda *args, **kwargs: makes.append(args) or real_make(*args, **kwargs))
    venv, twin = babyai_venv(), babyai_venv()
    try:
        assert venv.get_attr('max_steps') == [0, 0]
        trainer = bare_trainer(venv)
        assert trainer.max_episode_length == 64 and trainer.max_episode_length == 64
        assert makes == [('BabyAI-GoToRedBall-v0',)]
        assert venv.get_attr('max_steps') == [0, 0]
        assert np.array_equal(venv.reset(), twin.reset())
    finally:
        venv.close()
        twin.close()


def test_reading_the_babyai_limit_leaves_the_global_generators_alone():
    random_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), th.get_rng_state()
    venv = babyai_venv(num_processes=1)
    try:
        bare_trainer(venv).max_episode_length
    finally:
        venv.close()
    assert random.getstate() == random_state and th.equal(th.get_rng_state(), torch_state)
    assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), numpy_state))


def test_limit_from_the_spec_without_max_steps():
    config = make_config('classic_control', 'CartPole')
    venv = config.get_venv(None, record_video=False)
    try:
        assert not venv.has_attr('max_steps')
        assert bare_trainer(venv).max_episode_length == 500
        # The worker is alive: get_attr of a missing attribute would have killed it
        assert len(venv.get_attr('spec')) == 2
    finally:
        venv.close()


@requires_ale
def test_atari_needs_the_option_and_says_so():
    config = make_config('atari', 'Pong')
    venv = config.get_venv(config.get_wrapper_class(), record_video=False)
    try:
        assert not venv.has_attr('max_steps')  # Through VecFrameStack, in a CustomSubprocVecEnv
        with pytest.raises(AttributeError, match="--max_episode_steps"):
            bare_trainer(venv).max_episode_length
        assert venv.get_attr('spec')[0].max_episode_steps is None  # The workers are alive
    finally:
        venv.close()
    config = make_config('atari', 'Pong', max_episode_steps=400)
    venv = config.get_venv(config.get_wrapper_class(), record_video=False)
    try:
        # Also without the option reaching the trainer: gym.make puts the limit in the spec
        assert bare_trainer(venv).max_episode_length == 400
        assert bare_trainer(venv, max_episode_steps=400).max_episode_length == 400
    finally:
        venv.close()


def test_the_reward_model_counts_agent_steps():
    assert make_config('atari', 'Pong', max_episode_steps=4000).get_max_agent_steps() == 1000
    # A last, partial skip is still a step
    assert make_config('atari', 'Pong', max_episode_steps=401).get_max_agent_steps() == 101
    assert make_config('minigrid', 'DoorKey-8x8', max_episode_steps=7).get_max_agent_steps() == 7
    assert make_config('classic_control', 'CartPole', max_episode_steps=7).get_max_agent_steps() == 7


@requires_ale
def test_the_teachers_atari_envs_keep_the_game_rewards():
    """The envs whose episodes a teacher compares give the game's own rewards (a dot of MsPacman is 10 points), the
    agent's envs their signs; the two play the same game otherwise."""
    config = make_config('atari', 'MsPacman', num_processes=1)
    envs = [config.get_env(config.get_wrapper_class(teacher=teacher), num_processes=1, seed=3)
            for teacher in (False, True)]
    try:
        rng = np.random.default_rng(0)
        observations = [env.reset() for env in envs]
        np.testing.assert_array_equal(*observations)
        clipped, true = [], []
        for _ in range(300):
            action = [rng.integers(envs[0].action_space.n)]
            (obs_a, reward_a, done_a, _), (obs_b, reward_b, done_b, _) = [env.step(action) for env in envs]
            np.testing.assert_array_equal(obs_a, obs_b)
            assert done_a[0] == done_b[0]
            clipped.append(reward_a[0])
            true.append(reward_b[0])
        assert set(np.unique(clipped)) <= {-1.0, 0.0, 1.0}
        np.testing.assert_array_equal(np.sign(true), clipped)
        assert max(true) >= 10
    finally:
        for env in envs:
            env.close()


@requires_ale
def test_the_clips_of_atari_games_are_kept_without_their_repeated_frames():
    """Atari's observations are stacks of 4 frames, each step's the previous one moved by a frame, also after a lost
    life: the labelled clips are kept compact (`CompactFrameStacks`) and rebuilt as they were."""
    config = make_config('atari', 'Breakout', num_processes=2)
    env = config.get_env(config.get_wrapper_class(teacher=True), num_processes=2, seed=1)
    steps = 400
    try:
        assert env.observation_space.shape == (4, 84, 84)
        buffer = PreferenceBuffer(steps, env.observation_space, env.action_space, device='cpu', n_envs=2,
                                  dim_policy_traj=2)
        rng = np.random.default_rng(0)
        obs, starts = env.reset(), np.ones(2, dtype=bool)
        for _ in range(steps):
            actions = rng.integers(env.action_space.n, size=2)
            new_obs, rewards, dones, _ = env.step(actions)
            buffer.add(obs, new_obs, th.zeros(2, 1, 2), None, actions.reshape(2, 1), rewards, np.zeros(2), starts,
                       dones, None, None, None)
            obs, starts = new_obs, dones
    finally:
        env.close()
    buffer.separate_episodes()
    assert len(buffer.episode_ids) >= 4  # (a lost life ends an episode)
    queries = buffer.sample_queries(8, segment_length=20)
    teacher = dict(beta=-1, gamma=1.0, eps_mistake=0.0, thres_skip=0.0, thres_equal=0.0, tie="equal")
    assert buffer.prepare_pair_data(queries=queries, teacher=teacher, accumulate=True) == len(queries)
    for side, stored in enumerate((buffer.obs1_array, buffer.obs2_array)):
        whole = buffer._episode_arrays([tuple(query[side]) for query in queries])["obs"]
        assert isinstance(stored, CompactFrameStacks) and stored.nbytes < whole.nbytes / 3
        np.testing.assert_array_equal(stored.full(), whole)
        assert whole.any()


def test_only_atari_has_envs_of_its_own_for_the_teacher():
    for source, game in [('minigrid', 'DoorKey-8x8'), ('classic_control', 'CartPole')]:
        config = make_config(source, game)
        wrappers = [config.get_wrapper_class(teacher=teacher) for teacher in (False, True)]
        assert all(wrapper is None for wrapper in wrappers) or wrappers[0].__code__ is wrappers[1].__code__


def test_the_reward_models_envs_can_have_a_cap_of_their_own():
    # Without the option the reward model's envs follow the agent's cap, as before it
    config = make_config('atari', 'Pong', max_episode_steps=800)
    assert config.get_rm_max_episode_steps() == 800 and config.get_max_agent_steps() == 200
    assert make_config('atari', 'Pong').get_rm_max_episode_steps() == 0
    # With it the agent's envs keep theirs (none here: whole games) and the preference buffer is sized by the option
    config = make_config('atari', 'Pong', max_episode_steps=0, rm_max_episode_steps=400)
    assert config.get_rm_max_episode_steps() == 400 and config.get_max_agent_steps() == 100
    assert config.get_time_limit_kwargs() == {}
    assert config.get_time_limit_kwargs(config.get_rm_max_episode_steps()) == dict(max_episode_steps=400)
    assert make_config('atari', 'Pong', max_episode_steps=800, rm_max_episode_steps=400).get_max_agent_steps() == 100


@requires_ale
def test_the_cap_of_the_reward_models_envs_leaves_the_agents_games_whole():
    config = make_config('atari', 'Pong', max_episode_steps=0, rm_max_episode_steps=400)
    agent_venv = config.get_venv(config.get_wrapper_class(), record_video=False)
    rm_venv = config.get_venv(config.get_wrapper_class(teacher=True), record_video=False,
                              max_episode_steps=config.get_rm_max_episode_steps())
    try:
        assert agent_venv.get_attr('spec')[0].max_episode_steps is None
        assert rm_venv.get_attr('spec')[0].max_episode_steps == 400
    finally:
        agent_venv.close()
        rm_venv.close()


@requires_ale
def test_the_agent_steps_of_an_atari_episode_stay_within_the_limit():
    config = make_config('atari', 'Pong', num_processes=1, max_episode_steps=402)
    venv = config.get_venv(config.get_wrapper_class(), record_video=False)
    try:
        venv.action_space.seed(0)
        venv.reset()
        steps, dones = 0, [False]
        while not dones[0]:
            _, _, dones, infos = venv.step(np.array([venv.action_space.sample()]))
            steps += 1
        assert infos[0]['TimeLimit.truncated'] and infos[0]['episode']['l'] == 402
        # (The no-ops of the reset also count against the limit, in frames)
        assert 402 // ATARI_FRAME_SKIP - 8 <= steps <= config.get_max_agent_steps() == 101
    finally:
        venv.close()


def test_the_scripts_help_names_the_supported_envs():
    for script in ["train", "train_rm", "generate_trajectories"]:
        options = {p.name: p.help for p in __import__(f"src.{script}", fromlist=["main"]).main.params}
        for source in ['minigrid', 'atari', 'box2d', 'mujoco', 'classic_control']:
            assert source in options['env_source']
        assert 'BabyAI-GoToRedBall-v0' in options['game_name'] and 'Pong' in options['game_name']
        # Type 0 has no strides, which on 84x84 frames makes it the largest
        assert 'Atari' in options['policy_cnn_type'] and 'Atari' in options['model_cnn_type']


def test_scripts_expose_max_episode_steps_off_by_default():
    for script in ["train", "train_rm", "generate_trajectories"]:
        module = __import__(f"src.{script}", fromlist=["main"])
        assert {p.name: p.default for p in module.main.params}['max_episode_steps'] == 0
    assert {p.name: p.default for p in train.main.params}['rm_max_episode_steps'] == 0


# ----------------------------------------------------------------------------------------------------
# Tabular envs (Gymnasium's Toy Text) are refused
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("game_name", ["FrozenLake-v1", "FrozenLake8x8-v1", "Taxi-v3", "CliffWalking-v0", "Blackjack-v1",
                                       "Taxi"])
def test_tabular_envs_are_refused_by_name(game_name):
    config = TrainingConfig()
    config.env_source = 'classic_control'
    with pytest.raises(ValueError, match="is a tabular environment"):
        config.init_env_name(game_name, None)


def test_the_cli_refuses_a_tabular_env_before_the_run_starts(tmp_path):
    result = CliRunner().invoke(train.main, [f'--log_dir={tmp_path}', '--env_source=classic_control',
                                             '--game_name=FrozenLake-v1', '--num_processes=2'])
    assert isinstance(result.exception, ValueError) and 'tabular' in str(result.exception)
    assert not os.listdir(tmp_path)


@pytest.mark.parametrize("space", [gym.spaces.Discrete(16), gym.spaces.MultiDiscrete([3, 4]),
                                   gym.spaces.Tuple((gym.spaces.Discrete(2), gym.spaces.Discrete(3)))],
                         ids=["discrete", "multi-discrete", "tuple"])
def test_state_number_observations_are_refused(space):
    with pytest.raises(ValueError, match="image and vector observations only"):
        check_observation_space(space, 'Some-v0')


@pytest.mark.parametrize("game_name", ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"])
def test_vector_envs_are_not_refused(game_name):
    config = TrainingConfig()
    config.env_source = 'classic_control'
    config.init_env_name(game_name, None)
    check_observation_space(gym.make(game_name).observation_space, game_name)
