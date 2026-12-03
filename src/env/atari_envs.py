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


# The rows of the 84x84 frame that show the score, and in MsPacman and Breakout the lives left (first row, row after
# the last): measured on random play as the rows outside the playing field that change when a point is scored
SCORE_ROWS = {"Pong": (0, 9), "MsPacman": (69, 84), "Breakout": (0, 6)}


def score_rows(game_name: str) -> list:
    """The rows of the agent's frame that show the game's score, for a reward model that must not read it
    (--rm_blank_score)."""
    game = game_name.split("/")[-1].split("-v")[0]
    if game not in SCORE_ROWS:
        raise ValueError(f"--rm_blank_score=1: the score rows of {game_name} are not known (known: "
                         f"{', '.join(SCORE_ROWS)}; add them to SCORE_ROWS in src/env/atari_envs.py)")
    return list(SCORE_ROWS[game])


def make_ale_env(env_id: str, **kwargs) -> gym.Env:
    """
    ALE env without its built-in frame skipping, since `AtariWrapper` skips frames itself
    (with max-pooling over the last two frames). Sticky actions of v5 envs are kept.
    """
    if ale_py is None:
        raise ImportError("Atari environments require the `ale-py` package (pip install ale-py)")
    kwargs.setdefault("frameskip", 1)
    return gym.make(env_id, **kwargs)


def wrap_atari_env(env: gym.Env, clip_reward: bool = True) -> gym.Env:
    """84x84 grayscale frames, no-op reset, frame skipping, life loss as terminal, clipped rewards"""
    return AtariWrapper(env, frame_skip=ATARI_FRAME_SKIP, clip_reward=clip_reward)


def wrap_atari_teacher_env(env: gym.Env) -> gym.Env:
    """
    As `wrap_atari_env` with the game's own rewards, for the envs whose episodes a teacher compares: the teacher
    prefers by the true game score, which the clipping to -1, 0 and 1 changes wherever a game scores more than one
    point at a time (a brick of Breakout's upper rows, a ghost of MsPacman). The agent's envs keep the clipping.
    """
    return wrap_atari_env(env, clip_reward=False)
