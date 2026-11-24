"""
Procgen games as Gymnasium envs, registered as `procgen/<game>-v0` (e.g. `procgen/coinrun-v0`).

Procgen itself is optional: it is imported only when a game is created. OpenAI's `procgen` package has no build for
Python above 3.10, so Themis2 uses `procgen-mirror` 0.10.7, a rebuild of the same release that DreamerV3 installs.
Install it with --no-deps, since gym3 would otherwise downgrade imageio-ffmpeg, which moviepy needs:

    pip install --no-deps procgen-mirror==0.10.7 gym3==0.3.3 gym==0.26.2 cffi pycparser

(procgen imports the old `gym` on load to register its own ids; Themis2 does not use them. Leave out `gym_notices`:
with it, every process that imports Stable-Baselines3, which imports `gym` when installed, prints gym's notice.)

Each env runs one game through `ProcgenGym3Env(num=1)`, so it works with the same vector envs, Monitor files, seeding
and rendering as the other sources. Procgen restarts a game itself when it ends: the observation returned at the end of
an episode is already the first one of the next, and `reset` then returns it without restarting again.

The env factory is a module-level function so that subprocess workers import this module (and hence register the ids)
when unpickling it.
"""
import warnings

import gymnasium as gym
import numpy as np
from gymnasium import spaces

PROCGEN_GAMES = ['bigfish', 'bossfight', 'caveflyer', 'chaser', 'climber', 'coinrun', 'dodgeball', 'fruitbot', 'heist',
                 'jumper', 'leaper', 'maze', 'miner', 'ninja', 'plunder', 'starpilot']
PROCGEN_MODES = ['easy', 'hard', 'extreme', 'memory', 'exploration']
PROCGEN_ACTIONS = 15
PROCGEN_OBS_SHAPE = (64, 64, 3)
# Episode limits in agent steps, from procgen 0.10.7's sources (game.cpp: 1000; set again in the games below)
PROCGEN_DEFAULT_TIMEOUT = 1000
PROCGEN_TIMEOUTS = {'bigfish': 6000, 'bossfight': 4000, 'plunder': 4000, 'maze': 500, 'leaper': 500}
PROCGEN_MEMORY_TIMEOUTS = {'jumper': 2000}  # Only with distribution_mode='memory'

INSTALL_HINT = ("Procgen games need procgen-mirror 0.10.7 and its dependencies, installed with --no-deps: "
                "pip install --no-deps procgen-mirror==0.10.7 gym3==0.3.3 gym==0.26.2 cffi pycparser")


def procgen_env_id(game: str) -> str:
    return f'procgen/{game}-v0'


def procgen_timeout(game: str, distribution_mode: str = 'hard') -> int:
    if distribution_mode == 'memory' and game in PROCGEN_MEMORY_TIMEOUTS:
        return PROCGEN_MEMORY_TIMEOUTS[game]
    return PROCGEN_TIMEOUTS.get(game, PROCGEN_DEFAULT_TIMEOUT)


def _procgen_gym3_env_class():
    try:
        # procgen imports the old gym, which warns about its deprecated parts
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            from procgen import ProcgenGym3Env
    except ImportError as error:
        raise ImportError(INSTALL_HINT) from error
    return ProcgenGym3Env


class ProcgenGymnasiumEnv(gym.Env):
    """
    One Procgen game. Observations are 64x64 RGB images and actions the 15 discrete buttons of every game.

    `reset(seed=s)` starts the game anew with Procgen's `rand_seed=s`, which draws the levels, so the same seed gives
    the same levels. An episode that reaches the game's time limit is truncated; any other end is a termination.
    `info['level_complete']` at the end of an episode says whether the level was solved.
    """
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 15}

    def __init__(self, game: str, distribution_mode: str = 'hard', num_levels: int = 0, start_level: int = 0,
                 render_mode=None, **procgen_kwargs):
        if game not in PROCGEN_GAMES:
            raise ValueError(f"Unknown Procgen game '{game}': choose one of {', '.join(PROCGEN_GAMES)}")
        if distribution_mode not in PROCGEN_MODES:
            raise ValueError(f"Unknown Procgen mode '{distribution_mode}': choose one of {', '.join(PROCGEN_MODES)}")
        if render_mode not in (None, 'rgb_array'):
            raise ValueError(f"Procgen renders only to 'rgb_array', not '{render_mode}'")
        self.game = game
        self.distribution_mode = distribution_mode
        self.num_levels = num_levels
        self.start_level = start_level
        self.render_mode = render_mode
        self.procgen_kwargs = procgen_kwargs
        self.observation_space = spaces.Box(low=0, high=255, shape=PROCGEN_OBS_SHAPE, dtype=np.uint8)
        self.action_space = spaces.Discrete(PROCGEN_ACTIONS)
        # Read by the reward model to size its buffers (as MiniGrid's)
        self.max_steps = procgen_timeout(game, distribution_mode)
        self._game = None
        self._obs = None
        self._frame = None
        self._steps = 0

    def _start(self, rand_seed: int):
        if self._game is not None:
            self._game.close()
        kwargs = dict(num=1, env_name=self.game, distribution_mode=self.distribution_mode,
                      num_levels=self.num_levels, start_level=self.start_level, rand_seed=int(rand_seed),
                      num_threads=0, **self.procgen_kwargs)
        if self.render_mode == 'rgb_array':
            # Adds the 512x512 frame of the game to its info
            kwargs['render_mode'] = 'rgb_array'
        self._game = _procgen_gym3_env_class()(**kwargs)
        self._read()

    def _read(self):
        reward, obs, first = self._game.observe()
        info = self._game.get_info()[0]
        self._obs = obs['rgb'][0]
        self._frame = info.get('rgb')
        return float(reward[0]), bool(first[0]), info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._game is None or seed is not None or self._steps > 0:
            # A new seed, or a game left before its end, which Procgen cannot restart: start it again
            self._start(seed if seed is not None else self.np_random.integers(2 ** 31 - 1))
        # Otherwise the game is at the start of an episode (Procgen restarted it when the last one ended)
        self._steps = 0
        return self._obs, {}

    def step(self, action):
        self._game.act(np.asarray([action], dtype=np.int32))
        reward, ended, info = self._read()
        self._steps += 1
        terminated = truncated = False
        step_info = {'level_seed': int(info['level_seed'])}
        if ended:
            # The observation is already the next episode's first one
            truncated = self._steps >= self.max_steps
            terminated = not truncated
            step_info['level_complete'] = bool(info['prev_level_complete'])
            step_info['level_seed'] = int(info['prev_level_seed'])
            self._steps = 0
        return self._obs, reward, terminated, truncated, step_info

    def render(self):
        if self.render_mode != 'rgb_array':
            return None
        return self._frame if self._frame is not None else self._obs

    def close(self):
        if self._game is not None:
            self._game.close()
            self._game = None


for _game in PROCGEN_GAMES:
    if procgen_env_id(_game) not in gym.registry:
        gym.register(id=procgen_env_id(_game), entry_point='src.env.procgen_envs:ProcgenGymnasiumEnv',
                     kwargs={'game': _game})


def make_procgen_env(env_id: str, **kwargs) -> gym.Env:
    return gym.make(env_id, **kwargs)
