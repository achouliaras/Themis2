"""Test helpers: env state signatures, obs diffs, and scene-building utilities."""
from contextlib import contextmanager

import numpy as np

from tools.xplain_rm.common.env_utils import find_object_by_id, restore_state, snapshot_state


@contextmanager
def preserved(base_env):
    """Restore the env to its current state when the block exits."""
    snap = snapshot_state(base_env)
    try:
        yield
    finally:
        restore_state(base_env, snap)


def apply_in_place(edit, base_env, scene):
    """Apply a world, pose or composite edit to the env without restoring (use inside `preserved`)."""
    for sub in getattr(edit, "edits", (edit,)):
        reason = sub.check(base_env, scene)
        assert reason is None, f"{sub.edit_id}: {reason}"
        sub.apply(base_env, scene)


def clear_movables(base_env, scene):
    """Remove the ball and key from the world, leaving walls, the door and the goal (a hand-buildable layout).
    Returns {obj_id: obj} of what was removed, so tests can place those objects back where they want."""
    removed = {}
    for obj_id in (scene.ball_id, scene.key_id):
        obj, pos = find_object_by_id(base_env, obj_id)
        if obj is None:
            continue
        if pos == "carried":
            base_env.carrying = None
        else:
            base_env.grid.set(*pos, None)
        removed[obj_id] = obj
    return removed


def state_signature(base_env):
    """Everything an edit could change, as comparable values: grid encoding (types, colours, door states),
    object tags per cell, agent pose, carried object, step count."""
    ids = tuple(getattr(base_env.grid.get(x, y), "xrm_id", None)
                for x in range(base_env.width) for y in range(base_env.height))
    carrying = base_env.carrying
    return (base_env.grid.encode().tobytes(), ids, tuple(int(v) for v in base_env.agent_pos), int(base_env.agent_dir),
            None if carrying is None else (carrying.type, carrying.color, getattr(carrying, "xrm_id", None)),
            int(base_env.step_count))


def changed_cells(before, after, channels=(0, 1, 2)):
    """Set of (vx, vy) view cells whose values differ in any of `channels` between two (3, 7, 7) frames."""
    diff = np.zeros(before.shape[1:], dtype=bool)
    for c in channels:
        diff |= before[c] != after[c]
    return {tuple(int(v) for v in cell) for cell in np.argwhere(diff)}
