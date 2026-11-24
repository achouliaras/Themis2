"""Procgen games as Gymnasium envs (src/env/procgen_envs.py). Skipped where procgen-mirror is not installed."""
import numpy as np
import pytest

from src.env.procgen_envs import (PROCGEN_GAMES, ProcgenGymnasiumEnv, make_procgen_env, procgen_env_id,
                                  procgen_timeout)
from src.utils.configs import TrainingConfig
from src.utils.enum_types import EnvSrc

procgen = pytest.importorskip("procgen")


def test_ids_and_timeouts_need_no_procgen_import():
    assert procgen_env_id('coinrun') == 'procgen/coinrun-v0'
    assert procgen_timeout('coinrun') == 1000
    assert procgen_timeout('maze') == 500
    assert procgen_timeout('bigfish') == 6000
    assert procgen_timeout('jumper') == 1000
    assert procgen_timeout('jumper', 'memory') == 2000
    assert set(PROCGEN_GAMES) == set(procgen.env.ENV_NAMES)


def test_passes_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env
    env = make_procgen_env(procgen_env_id('coinrun'), render_mode='rgb_array')
    check_env(env.unwrapped, skip_render_check=False)
    env.close()


def test_spaces_render_and_max_steps():
    env = make_procgen_env(procgen_env_id('coinrun'), render_mode='rgb_array')
    obs, info = env.reset(seed=0)
    assert obs.shape == (64, 64, 3) and obs.dtype == np.uint8
    assert env.action_space.n == 15
    assert env.render().shape == (512, 512, 3)
    assert env.get_wrapper_attr('max_steps') == 1000
    env.close()
    no_render = make_procgen_env(procgen_env_id('coinrun'))
    no_render.reset(seed=0)
    assert no_render.render() is None
    no_render.close()


def test_same_seed_same_level():
    first = [make_procgen_env(procgen_env_id('coinrun')) for _ in range(2)]
    obs = [env.reset(seed=7)[0] for env in first]
    assert np.array_equal(obs[0], obs[1])
    other, _ = make_procgen_env(procgen_env_id('coinrun')).reset(seed=8)
    assert not np.array_equal(obs[0], other)


def test_timeout_truncates_and_other_ends_terminate():
    env = make_procgen_env(procgen_env_id('maze'))
    env.reset(seed=0)
    env.action_space.seed(0)
    for step in range(1, 501):
        # NOOP (action 4) never solves the maze, so the episode runs to its limit
        _, _, terminated, truncated, info = env.step(4)
        if terminated or truncated:
            break
    assert step == 500 and truncated and not terminated and info['level_complete'] is False

    env = make_procgen_env(procgen_env_id('bigfish'))
    env.reset(seed=0)
    env.action_space.seed(0)
    for _ in range(6000):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            break
    assert terminated and not truncated and 'level_complete' in info


def test_reset_after_an_end_keeps_the_new_episode_and_mid_episode_reset_restarts():
    env = ProcgenGymnasiumEnv('bigfish')
    env.reset(seed=0)
    env.action_space.seed(0)
    while True:
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            break
    # Procgen has already started the next episode: reset returns its first observation
    assert np.array_equal(env.reset()[0], obs)
    env.step(0)
    assert env._steps == 1
    env.reset()
    assert env._steps == 0


def test_unknown_game_and_mode_are_refused():
    with pytest.raises(ValueError, match='Unknown Procgen game'):
        ProcgenGymnasiumEnv('pong')
    with pytest.raises(ValueError, match='Unknown Procgen mode'):
        ProcgenGymnasiumEnv('coinrun', distribution_mode='medium')


def test_config_names_procgen_envs():
    config = TrainingConfig()
    config.env_source = 'procgen'
    config.init_env_name('coinrun', None)
    assert config.env_source == EnvSrc.ProcGen
    assert config.env_name == 'procgen/coinrun-v0'
    assert config.env_log_name == 'procgen-coinrun-v0'
    assert config.get_procgen_kwargs() == {'distribution_mode': 'hard'}
    config.procgen_mode = 'easy'
    assert config.get_procgen_kwargs() == {'distribution_mode': 'easy'}
    with pytest.raises(ValueError, match='Unknown Procgen game'):
        config.init_env_name('pong', None)


def test_config_get_env_builds_seeded_channel_first_envs():
    config = TrainingConfig()
    config.env_source = 'procgen'
    config.init_env_name('coinrun', None)
    config.run_id = 0
    config.max_episode_steps = 0
    env = config.get_env(chunk=[(0, 0), (0, 1)], lock_tries=True)
    obs = env.reset()
    assert obs.shape == (2, 3, 64, 64)
    # Both tries of layout 0 share their seed, so they start on the same level
    assert np.array_equal(obs[0], obs[1])
    assert all(frame.shape == (512, 512, 3) for frame in env.get_images())
    env.close()
