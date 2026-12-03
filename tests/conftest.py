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


@pytest.fixture(autouse=True)
def close_script_envs(monkeypatch):
    """
    The scripts leave their envs open when they end, since their process ends with them. Run from a test they would
    leave the env worker processes behind (about 250 MB each) until Python collects them, so close them after the test.
    """
    from src.utils.configs import TrainingConfig
    built = []
    for name in ('get_venv', 'get_env'):
        original = getattr(TrainingConfig, name)

        def recording(self, *args, _original=original, **kwargs):
            env = _original(self, *args, **kwargs)
            built.append(env)
            return env
        monkeypatch.setattr(TrainingConfig, name, recording)
    yield
    for env in built:
        try:
            env.close()
        except Exception:  # (already closed by the script, or by the test)
            pass
