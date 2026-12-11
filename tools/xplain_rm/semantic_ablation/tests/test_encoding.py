"""Observation encoding (SPEC.md "Confirmed observation encoding"): tensor layout, carried-object cell, door states."""
import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX, STATE_TO_IDX
from minigrid.core.world_object import Key

from tools.xplain_rm.common.env_utils import find_object_by_id, obs_img_to_model_input, restore_state, set_agent_state
from tools.xplain_rm.semantic_ablation.tests.helpers import changed_cells, clear_movables, preserved

AGENT_CELL = (3, 6)
FRONT_CELL = (3, 5)


def _obs(base_env):
    raw = base_env.gen_obs()["image"]
    return raw, obs_img_to_model_input(raw)[0]


def _first_episode(episodes):
    return next(e for e in episodes.values() if e.seed_split == "heldout")


def test_model_input_is_channel_first_x_major(base_env, episodes):
    episode = _first_episode(episodes)
    restore_state(base_env, episode.snapshots[0])
    with preserved(base_env):
        clear_movables(base_env, episode.scene)
        set_agent_state(base_env, (2, 2), 0)                    # facing right; front cell (3, 2)
        base_env.grid.set(3, 2, Key("purple"))
        raw, model_obs = _obs(base_env)
        assert raw.shape == (7, 7, 3) and model_obs.shape == (3, 7, 7)
        assert np.array_equal(model_obs, np.transpose(raw, (2, 0, 1)))   # tensor[c, x, y] == raw[x, y, c]
        assert list(model_obs[:, FRONT_CELL[0], FRONT_CELL[1]]) == [OBJECT_TO_IDX["key"], COLOR_TO_IDX["purple"], 0]


def test_empty_handed_agent_cell(base_env, episodes):
    episode = _first_episode(episodes)
    restore_state(base_env, episode.snapshots[0])
    assert base_env.carrying is None
    _, model_obs = _obs(base_env)
    assert list(model_obs[:, AGENT_CELL[0], AGENT_CELL[1]]) == [OBJECT_TO_IDX["empty"], 0, 0]


def test_carried_object_appears_in_agent_cell(base_env, episodes):
    episode = _first_episode(episodes)
    scene = episode.scene
    for obj_id, obj_type in ((scene.ball_id, "ball"), (scene.key_id, "key")):
        restore_state(base_env, episode.snapshots[0])
        _, before = _obs(base_env)
        with preserved(base_env):
            obj, pos = find_object_by_id(base_env, obj_id)
            vacated = base_env.relative_coords(*pos)
            base_env.grid.set(*pos, None)
            base_env.carrying = obj
            _, after = _obs(base_env)
        assert list(after[:, AGENT_CELL[0], AGENT_CELL[1]]) == [OBJECT_TO_IDX[obj_type], COLOR_TO_IDX[obj.color], 0]
        assert changed_cells(before, after) <= {AGENT_CELL} | ({vacated} if vacated else set())


def test_door_state_encoding(base_env, episodes):
    episode = _first_episode(episodes)
    scene = episode.scene
    restore_state(base_env, episode.snapshots[0])
    with preserved(base_env):
        clear_movables(base_env, scene)
        set_agent_state(base_env, scene.blocking_cell, 0)       # on the blocking cell, facing the door
        door, _ = find_object_by_id(base_env, scene.door_id)
        for state, (is_open, is_locked) in {"open": (True, False), "closed": (False, False), "locked": (False, True)}.items():
            door.is_open, door.is_locked = is_open, is_locked
            _, model_obs = _obs(base_env)
            assert list(model_obs[:, FRONT_CELL[0], FRONT_CELL[1]]) == \
                [OBJECT_TO_IDX["door"], COLOR_TO_IDX[door.color], STATE_TO_IDX[state]]
