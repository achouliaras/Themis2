import pytest
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from tests.common import make_minigrid_env


@pytest.fixture
def minigrid_env():
    env = make_minigrid_env()
    yield env
    env.close()


@pytest.fixture
def pendulum_env():
    env = make_vec_env("Pendulum-v1", vec_env_cls=DummyVecEnv, n_envs=2, seed=0)
    yield env
    env.close()
