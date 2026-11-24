"""
Atari (ALE) environments with the standard preprocessing of Mnih et al. (2015), as done in SB3.

The env factories are module-level functions so that subprocess workers import this module
(and hence register the ALE environments) when unpickling them.
"""
import gymnasium as gym
from stable_baselines3.common.atari_wrappers import AtariWrapper

try:
    import ale_py
    gym.register_envs(ale_py)
except ImportError:
    ale_py = None

# Number of consecutive frames stacked into one observation
ATARI_FRAME_STACK = 4
# Number of ALE frames of one agent step
ATARI_FRAME_SKIP = 4


def make_ale_env(env_id: str, **kwargs) -> gym.Env:
    """
    ALE env without its built-in frame skipping, since `AtariWrapper` skips frames itself
    (with max-pooling over the last two frames). Sticky actions of v5 envs are kept.
    """
    if ale_py is None:
        raise ImportError("Atari environments require the `ale-py` package (pip install ale-py)")
    kwargs.setdefault("frameskip", 1)
    return gym.make(env_id, **kwargs)


def wrap_atari_env(env: gym.Env) -> gym.Env:
    """84x84 grayscale frames, no-op reset, frame skipping, life loss as terminal, clipped rewards"""
    return AtariWrapper(env, frame_skip=ATARI_FRAME_SKIP)
