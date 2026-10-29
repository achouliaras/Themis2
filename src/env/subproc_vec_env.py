import warnings
from typing import Callable, List, Optional, Union, Sequence, Dict

import gymnasium as gym
import numpy as np
from numpy import ndarray
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecEnvWrapper
from stable_baselines3.common.vec_env.base_vec_env import tile_images, VecEnvObs, VecEnvStepReturn
from stable_baselines3.common.vec_env.subproc_vec_env import _stack_obs


class CustomSubprocVecEnv(SubprocVecEnv):

    def __init__(self, 
                 env_fns: List[Callable[[], gym.Env]], 
                 start_method: Optional[str] = None):
        super().__init__(env_fns, start_method)
        self.can_see_walls = True
        self.image_noise_scale = 0.0
        self.image_rng = None  # Set with the run id by `set_obs_options` (in the trainers' on_training_start)

    # def set_seeds(self, seeds: List[int] = None) -> List[Union[None, int]]:
    #     self.seeds = seeds
    #     for idx, remote in enumerate(self.remotes):
    #         remote.send(("seed", int(seeds[idx])))
    #     return [remote.recv() for remote in self.remotes]

    # def get_seeds(self) -> List[Union[None, int]]:
    #     return self.seeds

    def send_reset(self, env_id: int, seeds: List[int] = None) -> None:
        self.remotes[env_id].send(("reset", seeds[env_id] if seeds is not None else None))

    def invisibilize_obstacles(self, obs):
        # Algorithm A5 in the Technical Appendix
        # For MiniGrid envs only. The workers return channel-last observations (VecTransposeImage transposes them
        # later), so the object types and colours are the first two entries of the last axis
        obs = np.copy(obs)
        types, colours = obs[..., 0], obs[..., 1]
        # OBJECT_TO_IDX[0,1,2]: 'unseen', 'empty', 'wall'
        hidden = (0 <= types) & (types <= 2)
        # The color of Walls is grey
        # See https://github.com/Farama-Foundation/gym-minigrid/blob/20384cfa59d7edb058e8dbd02e1e107afd1e245d/gym_minigrid/minigrid.py#L215-L223
        # COLOR_TO_IDX['grey']: 5
        colours[hidden & (colours == 5)] = 0
        types[hidden] = 0
        return obs

    def add_noise(self, obs):
        # Algorithm A4 in the Technical Appendix
        # Add noise to observations
        obs = obs.astype(np.float64)
        obs_noise = self.image_rng.normal(loc=0.0, scale=self.image_noise_scale, size=obs.shape)
        return obs + obs_noise

    def process_obs(self, obs):
        """Applies the observation options to an observation or a batch of them (unchanged with the defaults)"""
        if not self.can_see_walls:
            obs = self.invisibilize_obstacles(obs)
        if self.image_noise_scale > 0:
            obs = self.add_noise(obs)
        return obs

    def reset(self) -> VecEnvObs:
        return self.process_obs(super().reset())

    def step_wait(self) -> VecEnvStepReturn:
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs_arr, rews, dones, infos, self.reset_infos = zip(*results)
        obs_arr = self.process_obs(_stack_obs(obs_arr, self.observation_space).astype(np.float64))
        # The episodes' last observations (kept in the infos by the workers before their reset) are processed as the
        # others: the reward models and SAC's replay buffer read them
        for info in infos:
            if "terminal_observation" in info:
                info["terminal_observation"] = self.process_obs(info["terminal_observation"])
        return obs_arr, np.stack(rews), np.stack(dones), infos

    def get_first_image(self) -> Sequence[np.ndarray]:
        for pipe in self.remotes[:1]:
            # gather images from subprocesses
            # `mode` will be taken into account later
            pipe.send(("render", "rgb_array"))
        imgs = [pipe.recv() for pipe in self.remotes[:1]]
        return imgs

    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        try:
            # imgs = self.get_images()
            imgs = self.get_first_image()
        except NotImplementedError:
            warnings.warn(f"Render not defined for {self}")
            return

        # Create a big image by tiling images from subprocesses
        bigimg = tile_images(imgs[:1])
        if mode == "human":
            import cv2  # pytype:disable=import-error
            cv2.imshow("vecenv", bigimg[:, :, ::-1])
            cv2.waitKey(1)
        elif mode == "rgb_array":
            return bigimg
        else:
            raise NotImplementedError(f"Render mode {mode} is not supported by VecEnvs")


def set_obs_options(venv: VecEnv, can_see_walls: int = 1, image_noise_scale: float = 0.0,
                    image_rng: Optional[np.random.Generator] = None) -> Optional[CustomSubprocVecEnv]:
    """
    Sets the MiniGrid observation options (Algorithms A4, A5) on the CustomSubprocVecEnv inside `venv` and returns it.
    VecEnv wrappers (such as the VecTransposeImage added by SB3) forward attribute reads to the env they wrap, but not
    assignments, so the options are set on the CustomSubprocVecEnv itself. Other vec envs cannot apply them: with the
    defaults (walls visible, no noise) there is nothing to do, otherwise this raises rather than ignoring them.
    """
    env = venv
    while isinstance(env, VecEnvWrapper):
        env = env.venv
    if not isinstance(env, CustomSubprocVecEnv):
        if obs_options_changed(can_see_walls, image_noise_scale):
            raise ValueError(f"--can_see_walls=0 and --image_noise_scale>0 are applied by CustomSubprocVecEnv, but the "
                             f"vec env here is a {type(env).__name__}")
        return None
    env.can_see_walls = bool(can_see_walls)
    env.image_noise_scale = float(image_noise_scale)
    env.image_rng = image_rng
    return env


def obs_options_changed(can_see_walls: int, image_noise_scale: float) -> bool:
    """Whether the observation options differ from their defaults (walls visible, no noise)"""
    return not can_see_walls or image_noise_scale > 0
