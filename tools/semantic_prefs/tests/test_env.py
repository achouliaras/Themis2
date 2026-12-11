"""Env helpers: env identity, the double reset, scenes (as ints), and the seeds of the real clips."""
import glob
import os

import numpy as np
import pytest
from minigrid.core.world_object import Ball

from tools.semantic_prefs.env import agent_pose, make_env, model_obs, real_seed, reset_layout, scene_from_reset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REAL_TRAJ_DATA = os.path.join(REPO_ROOT, "logs/MiniGrid-BlockedUnlockPickup-v0/PPO/AEGIS_C_group/test/0/traj_data")


def layout_of(base_env):
    """grid.encode() bytes plus the agent pose."""
    return (base_env.grid.encode().tobytes(),) + agent_pose(base_env)


@pytest.fixture(scope="module")
def env():
    return make_env()


def test_env_is_the_repo_env(env):
    assert type(env.unwrapped).__module__ == "src.env.minigrid_envs"
    img = reset_layout(env, 0)
    assert img.shape == (7, 7, 3) and img.dtype == np.uint8
    row = model_obs(img)
    assert row.shape == (3, 7, 7) and row.dtype == np.uint8 and np.array_equal(row, img.transpose(2, 0, 1))
    assert env.unwrapped.render().shape == (192, 352, 3)


def test_double_reset_plays_the_second_layout(env):
    base = env.unwrapped
    reset_layout(env, 123)
    layout = layout_of(base)
    env.reset(seed=123)
    first = layout_of(base)
    env.step(2)  # steps never use the env's RNG, so they don't change the next layout
    env.step(0)
    env.reset()
    assert layout_of(base) == layout != first
    reset_layout(env, 123)
    assert layout_of(base) == layout


def test_scenes_are_ints(env):
    base = env.unwrapped
    for k in range(200):
        reset_layout(env, 10**6 + k)
        scene = scene_from_reset(base)
        dx, dy = scene.door_pos
        assert dx == 5 and 1 <= dy <= 4 and scene.blocking_cell == (4, dy)
        assert isinstance(base.grid.get(*scene.blocking_cell), Ball)
        assert 6 <= scene.goal_pos[0] <= 9 and 1 <= scene.goal_pos[1] <= 4
        assert all(type(v) is int for v in scene.door_pos + scene.blocking_cell + scene.goal_pos)
        assert all(type(v) is int for v in agent_pose(base))


def test_real_seeds(env):
    """run * 1000 + env * 100 for runs and envs 0-9: 100 distinct layouts."""
    seeds = [real_seed(run, env_id) for run in range(10) for env_id in range(10)]
    assert seeds[:3] == [0, 100, 200] and seeds[-1] == 9900 and len(set(seeds)) == 100
    layouts = set()
    for seed in seeds:
        reset_layout(env, seed)
        layouts.add(layout_of(env.unwrapped))
    assert len(layouts) == 100


@pytest.mark.skipif(not os.path.isdir(REAL_TRAJ_DATA), reason="real group C clips not available")
def test_real_seeds_reproduce_the_real_clips(env):
    """The first observation of each real clip is that of its seed's layout (seed run * 1000 + env * 100)."""
    files = sorted(glob.glob(os.path.join(REAL_TRAJ_DATA, "traj??_??_00.npz")))
    assert len(files) == 100
    for path in files:
        run, env_id = int(os.path.basename(path)[4:6]), int(os.path.basename(path)[7:9])
        with np.load(path) as data:
            assert np.array_equal(model_obs(reset_layout(env, real_seed(run, env_id))), data["last_obs"][0])
