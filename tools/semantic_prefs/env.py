"""The env, the layout of a seed (the double reset), the seed of a real clip, and the scene fixed at reset."""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from minigrid.core.world_object import Ball, Door, Goal, Key, Wall
from minigrid.wrappers import ImgObsWrapper

import src.env.minigrid_envs  # noqa: F401  registers the repo's envs (BlockedUnlockPickup with a goal square)

ENV_NAME = "MiniGrid-BlockedUnlockPickup-v0"
ACTIONS = dict(left=0, right=1, forward=2, pickup=3, drop=4, toggle=5, done=6)  # MiniGrid's action ids


def make_env():
    """The wrapped single env (ImgObsWrapper, rgb_array rendering) of the repo's BlockedUnlockPickup with a goal
    square. Observations are HWC (7, 7, 3) uint8."""
    env = ImgObsWrapper(gym.make(ENV_NAME, render_mode="rgb_array"))
    # Without the repo env registered, gym.make silently returns MiniGrid's own box-pickup task
    assert type(env.unwrapped).__module__ == "src.env.minigrid_envs", type(env.unwrapped)
    return env


def reset_layout(env, seed):
    """Reset `env` to the layout of `seed` the way trajectory generation does (the double reset: reset(seed=seed),
    then reset(), the seed's second layout, as in the real clips); returns the first observation (HWC)."""
    env.reset(seed=seed)
    img, _ = env.reset()
    return img


def real_seed(run, env):
    """The seed of the real clips traj{run}_{env}_{TT}: the 4 tries of a layout share it (trajectory generation locks
    the trial), played after the double reset."""
    return run * 1000 + env * 100


def model_obs(img):
    """The npz row of an observation: CHW (3, 7, 7) uint8."""
    return np.transpose(img, (2, 0, 1))  # HWC -> CHW, as ImgObsWrapper + VecTransposeImage give the model


def agent_pose(base_env):
    """(x, y, dir) as ints (MiniGrid stores np.int64)."""
    return int(base_env.agent_pos[0]), int(base_env.agent_pos[1]), int(base_env.agent_dir)


@dataclass(frozen=True)
class Scene:
    """Cells fixed at reset. Positions only: objects are re-fetched from the grid, since a deepcopy replaces them."""
    door_pos: tuple
    blocking_cell: tuple  # the ball's reset cell, the only first-room cell next to the door
    goal_pos: tuple


def _task_objects(base_env):
    """{type: (x, y)} of the ball, door, goal and key on the grid, each exactly once (true at reset)."""
    found = {}
    for x in range(base_env.width):
        for y in range(base_env.height):
            cell = base_env.grid.get(x, y)
            if isinstance(cell, (Ball, Door, Goal, Key)):
                assert cell.type not in found, f"more than one {cell.type}"
                found[cell.type] = (x, y)
    assert set(found) == {"ball", "door", "goal", "key"}, f"task objects found: {sorted(found)}"
    return found


def scene_from_reset(base_env):
    """The Scene of a freshly reset env. Objects are identified by type: the ball's colour can equal the door's."""
    objs = _task_objects(base_env)
    dx, dy = objs["door"]
    door = base_env.grid.get(dx, dy)
    assert door.is_locked and not door.is_open, "door not locked at reset"
    # A door in the vertical wall between the rooms, the second room at larger x
    assert isinstance(base_env.grid.get(dx, dy - 1), Wall) and isinstance(base_env.grid.get(dx, dy + 1), Wall)
    assert objs["ball"] == (dx - 1, dy), "the ball is not on the cell left of the door"
    goal = (int(base_env.goal_pos[0]), int(base_env.goal_pos[1]))
    assert objs["goal"] == goal and goal[0] > dx, (objs["goal"], goal)
    assert int(base_env.agent_pos[0]) < dx, "the agent does not start in the first room"
    return Scene(door_pos=(dx, dy), blocking_cell=(dx - 1, dy), goal_pos=goal)
