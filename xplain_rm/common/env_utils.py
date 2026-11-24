"""Env introspection & manipulation helpers.

Reach into the live `MiniGridEnv` instance underneath the wrappers to read/mutate grid state
directly, and to get reproducible layouts via a seeded reset (the raw `gym.Env`, not the
`VecEnv`, supports `reset(seed=...)` directly).
"""
import copy

import numpy as np
import torch as th
from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.grid import Grid
from minigrid.core.world_object import Ball, Door, Goal, Key, Wall

ACTIONS = dict(left=0, right=1, forward=2, pickup=3, drop=4, toggle=5, done=6)
ACTION_NAMES = {v: k for k, v in ACTIONS.items()}

# --- How position & facing direction are encoded ---------------------------------------
#
# Grid position (`base_env.agent_pos`, and every `(x, y)` used below): plain (x, y) integer
# grid-cell coordinates. x increases to the right, y increases *downward*, (0, 0) is the
# top-left cell. The outer ring (x/y == 0 and x/y == width-1/height-1) is always wall, so
# walkable floor is roughly x in [1, width-2], y in [1, height-2] — `free_floor_cells` /
# `is_walkable` below account for this.
#
# Facing direction (`base_env.agent_dir`): an int 0-3, matching MiniGrid's DIR_TO_VEC:
#   0 = right (+x), 1 = down (+y), 2 = left (-x), 3 = up (-y).
# This is a *different* numbering from ACTIONS above — e.g. ACTIONS['right'] (1) is the
# turn-right *command* the agent takes, not a facing direction; agent_dir is the *result* of
# however many left/right turns have happened, and is what determines the agent's field of
# view (and which cell `pickup`/`toggle`/`drop`/`forward` act on).


def get_single_env(vec_env, idx=0):
    # the raw gym.Env (ImgObsWrapper-wrapped), supports the plain 5-tuple step/reset API + reset(seed=...)
    return vec_env.envs[idx]


def get_base_env(vec_env, idx=0):
    return vec_env.envs[idx].unwrapped


def reset_to_seed(vec_env, seed, idx=0):
    single_env = get_single_env(vec_env, idx)
    img, info = single_env.reset(seed=seed)
    return single_env, single_env.unwrapped, img


def obs_img_to_model_input(img):
    # HWC uint8 -> CHW uint8, add batch dim (mirrors ImgObsWrapper + VecTransposeImage)
    return np.transpose(img, (2, 0, 1))[None, ...]


def obs_batch_to_model_input(imgs):
    return np.stack(imgs).transpose(0, 3, 1, 2)


def find_world_objects(base_env):
    found = {}
    for x in range(base_env.width):
        for y in range(base_env.height):
            cell = base_env.grid.get(x, y)
            if isinstance(cell, (Key, Ball, Goal, Door)):
                found.setdefault(type(cell).__name__, []).append((x, y))
    return found


def is_walkable(base_env, pos):
    x, y = pos
    if not (0 <= x < base_env.width and 0 <= y < base_env.height):
        return False
    cell = base_env.grid.get(x, y)
    return cell is None or cell.can_overlap()


def free_floor_cells(base_env, exclude=()):
    exclude = set(exclude) | {tuple(base_env.agent_pos)}
    return [
        (x, y)
        for x in range(1, base_env.width - 1)
        for y in range(1, base_env.height - 1)
        if (x, y) not in exclude and base_env.grid.get(x, y) is None
    ]


def set_agent_state(base_env, pos, direction, validate=True):
    """Teleport the agent to `pos` (x, y) facing `direction` (0=right, 1=down, 2=left, 3=up).

    Set `validate=False` to allow placing the agent on a non-walkable cell (e.g. deliberately
    inside a wall) — not physically reachable by stepping, but sometimes useful for probing.
    """
    if validate and not is_walkable(base_env, pos):
        raise ValueError(f"{pos} isn't a walkable cell in this env instance; pass validate=False to override")
    if not (0 <= direction <= 3):
        raise ValueError(f"direction must be 0-3 (right/down/left/up), got {direction}")
    base_env.agent_pos = tuple(pos)
    base_env.agent_dir = direction


def move_world_object(base_env, obj_type, new_pos):
    """Move the (first) `obj_type` ('Key'|'Ball'|'Goal'|'Door') object to `new_pos`.

    `new_pos` must currently be empty. Returns the object's previous (x, y) position.
    """
    objs = find_world_objects(base_env)
    assert obj_type in objs and len(objs[obj_type]) > 0, f"No {obj_type} found in this env instance"
    old_pos = objs[obj_type][0]
    assert base_env.grid.get(*new_pos) is None, f"Target cell {new_pos} is already occupied"
    obj_ref = base_env.grid.get(*old_pos)
    base_env.grid.set(*old_pos, None)
    base_env.grid.set(*new_pos, obj_ref)
    return old_pos


def remove_world_object(base_env, obj_type):
    """Make the (first) `obj_type` object disappear from the grid entirely.

    Returns (old_pos, obj_ref) so it can be put back later with `place_world_object`
    — or just use `snapshot_state`/`restore_state` around the whole edit instead.
    """
    objs = find_world_objects(base_env)
    assert obj_type in objs and len(objs[obj_type]) > 0, f"No {obj_type} found in this env instance"
    old_pos = objs[obj_type][0]
    obj_ref = base_env.grid.get(*old_pos)
    base_env.grid.set(*old_pos, None)
    return old_pos, obj_ref


def place_world_object(base_env, obj_ref, pos):
    """Place a world object (e.g. one returned by `remove_world_object`) at `pos`."""
    assert base_env.grid.get(*pos) is None, f"Target cell {pos} is already occupied"
    base_env.grid.set(*pos, obj_ref)


def copy_grid(grid):
    """Structural copy of a Grid: a new Grid holding a shallow copy of every object. Equivalent to
    `copy.deepcopy` for MiniGrid 3 objects, whose attributes are strings, bools, tuples/arrays that are
    reassigned (never mutated in place) or None, and ~10x faster. A Box's `contains` is shared, not copied;
    nothing here mutates a box's contents."""
    new = Grid(grid.width, grid.height)
    new.grid = [copy.copy(obj) if obj is not None else None for obj in grid.grid]
    return new


def snapshot_state(base_env):
    return dict(
        grid=copy_grid(base_env.grid),
        agent_pos=tuple(base_env.agent_pos),
        agent_dir=base_env.agent_dir,
        carrying=copy.copy(base_env.carrying),
        step_count=base_env.step_count,
    )


def restore_state(base_env, snap):
    base_env.grid = copy_grid(snap['grid'])
    base_env.agent_pos = snap['agent_pos']
    base_env.agent_dir = snap['agent_dir']
    base_env.carrying = copy.copy(snap['carrying'])
    base_env.step_count = snap['step_count']


def zero_mems(policy, device, batch_size=1, dim_attr='model_features_dim'):
    return th.zeros((batch_size, policy.gru_layers, getattr(policy, dim_attr)), device=device)


# --- Stable object references ------------------------------------------------------------
# `restore_state` deep-copies the grid, so every restore replaces each object with a fresh
# instance and a held Python reference would silently point at a dead copy. Objects are
# instead tagged with an `xrm_id` attribute ("ball_0", "key_1", ...), which deep copies and
# pickling preserve. Code that must act on one specific object holds its id, never its type.

CARRIED = "carried"


def _grid_objects(base_env):
    for x in range(base_env.width):
        for y in range(base_env.height):
            cell = base_env.grid.get(x, y)
            if cell is not None and not isinstance(cell, Wall):
                yield cell, (x, y)
    if base_env.carrying is not None:
        yield base_env.carrying, CARRIED


def tag_objects(base_env):
    """Give every untagged non-wall object (on the grid or carried) an `xrm_id`. Returns {id: type}."""
    for obj, _ in list(_grid_objects(base_env)):
        if getattr(obj, "xrm_id", None) is None:
            obj.xrm_id = new_object_id(base_env, obj.type)
    return {obj.xrm_id: obj.type for obj, _ in _grid_objects(base_env)}


def new_object_id(base_env, obj_type):
    taken = {getattr(obj, "xrm_id", None) for obj, _ in _grid_objects(base_env)}
    n = 0
    while f"{obj_type}_{n}" in taken:
        n += 1
    return f"{obj_type}_{n}"


def find_object_by_id(base_env, obj_id):
    """(obj, pos) for the object tagged `obj_id`: pos is (x, y), or CARRIED; (None, None) if absent."""
    for obj, pos in _grid_objects(base_env):
        if getattr(obj, "xrm_id", None) == obj_id:
            return obj, pos
    return None, None

# DIR_TO_VEC is re-exported for tools that need to reason about agent-facing directions (e.g. BFS pathfinding)
__all__ = [
    "ACTIONS", "ACTION_NAMES", "DIR_TO_VEC",
    "get_single_env", "get_base_env", "reset_to_seed",
    "obs_img_to_model_input", "obs_batch_to_model_input",
    "find_world_objects", "is_walkable", "free_floor_cells",
    "set_agent_state", "move_world_object", "remove_world_object", "place_world_object",
    "copy_grid", "snapshot_state", "restore_state", "zero_mems",
    "CARRIED", "tag_objects", "new_object_id", "find_object_by_id",
]
