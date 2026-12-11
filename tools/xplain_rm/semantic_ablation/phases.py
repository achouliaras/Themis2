"""Pure function mapping env state to a task-phase label (ball_blocking ... goal_adjacent), with the later-in-task-wins precedence rule of README.md."""
from dataclasses import dataclass

from minigrid.core.world_object import Wall

from tools.xplain_rm.common.env_utils import CARRIED, DIR_TO_VEC, find_object_by_id, tag_objects

# In task order; precedence resolves overlaps in favour of the later phase.
PHASES = (
    "ball_blocking", "carrying_ball", "ball_moved", "carrying_key", "door_w_key",
    "door_unlocked", "door_open", "goal_room", "goal_adjacent",
)
UNCLASSIFIED = "unclassified"


@dataclass(frozen=True)
class Scene:
    """Per-episode facts fixed at reset: ids of the task objects, the ball's initial (blocking) cell, and the door cell."""
    ball_id: str
    key_id: str
    door_id: str
    goal_id: str
    blocking_cell: tuple
    door_pos: tuple


def scene_from_reset(base_env):
    """Tag every object and build the Scene. Must run on a freshly reset env, where each task object
    exists exactly once; this is the only place objects are identified by type."""
    tag_objects(base_env)
    ids = {}
    for x in range(base_env.width):
        for y in range(base_env.height):
            cell = base_env.grid.get(x, y)
            if cell is not None and cell.type in ("ball", "key", "door", "goal"):
                assert cell.type not in ids, f"more than one {cell.type} at reset"
                ids[cell.type] = (cell.xrm_id, (x, y))
    assert set(ids) == {"ball", "key", "door", "goal"}, f"missing task objects: {ids}"
    door_pos, goal_pos = ids["door"][1], ids["goal"][1]
    dx, dy = door_pos
    # Room membership below assumes a door in a vertical wall with the goal room at larger x.
    assert isinstance(base_env.grid.get(dx, dy - 1), Wall) and isinstance(base_env.grid.get(dx, dy + 1), Wall)
    assert goal_pos[0] > dx
    return Scene(ball_id=ids["ball"][0], key_id=ids["key"][0], door_id=ids["door"][0],
                 goal_id=ids["goal"][0], blocking_cell=ids["ball"][1], door_pos=door_pos)


def front_cell(base_env):
    dx, dy = DIR_TO_VEC[base_env.agent_dir]
    return base_env.agent_pos[0] + dx, base_env.agent_pos[1] + dy


def _facts(base_env, scene):
    door, _ = find_object_by_id(base_env, scene.door_id)
    _, ball_pos = find_object_by_id(base_env, scene.ball_id)
    _, key_pos = find_object_by_id(base_env, scene.key_id)
    _, goal_pos = find_object_by_id(base_env, scene.goal_id)
    carrying = getattr(base_env.carrying, "xrm_id", None)
    return dict(
        agent_x=int(base_env.agent_pos[0]), front=tuple(int(v) for v in front_cell(base_env)),
        carrying_ball=carrying == scene.ball_id, carrying_key=carrying == scene.key_id,
        empty_handed=base_env.carrying is None,
        ball_on_floor=ball_pos not in (None, CARRIED), ball_pos=ball_pos,
        key_on_floor=key_pos not in (None, CARRIED), goal_pos=goal_pos,
        door_open=bool(door.is_open), door_locked=bool(door.is_locked),
    )


def ball_on_blocking_cell(base_env, scene):
    _, ball_pos = find_object_by_id(base_env, scene.ball_id)
    return ball_pos == scene.blocking_cell


def raw_phase_matches(base_env, scene):
    """Every phase whose definition, as worded in README.md's phase table, holds for this state (may be several or none)."""
    f, door_x = _facts(base_env, scene), scene.door_pos[0]
    door_in_front = f["front"] == scene.door_pos
    goal_in_front = f["front"] == f["goal_pos"]
    conditions = {
        "ball_blocking": f["ball_pos"] == scene.blocking_cell and f["empty_handed"],
        "carrying_ball": f["carrying_ball"],
        "ball_moved": f["ball_on_floor"] and f["ball_pos"] != scene.blocking_cell
                      and f["key_on_floor"] and f["door_locked"],
        "carrying_key": f["carrying_key"] and f["door_locked"] and not door_in_front,
        "door_w_key": f["carrying_key"] and f["door_locked"] and door_in_front,
        "door_unlocked": not f["door_locked"] and not f["door_open"],
        "door_open": f["door_open"] and f["agent_x"] <= door_x,
        "goal_room": f["agent_x"] > door_x and not goal_in_front,
        "goal_adjacent": f["agent_x"] > door_x and goal_in_front,
    }
    return [p for p in PHASES if conditions[p]]


def phase_of(base_env, scene):
    """The single phase of this state: the checks run latest-in-task first, and the first match wins."""
    f, door_x = _facts(base_env, scene), scene.door_pos[0]
    if f["agent_x"] > door_x:
        return "goal_adjacent" if f["front"] == f["goal_pos"] else "goal_room"
    if f["door_open"]:
        return "door_open"
    if not f["door_locked"]:
        return "door_unlocked"
    if f["carrying_key"]:
        return "door_w_key" if f["front"] == scene.door_pos else "carrying_key"
    if f["ball_on_floor"] and f["ball_pos"] != scene.blocking_cell:
        return "ball_moved"
    if f["carrying_ball"]:
        return "carrying_ball"
    if f["ball_pos"] == scene.blocking_cell and f["empty_handed"]:
        return "ball_blocking"
    return UNCLASSIFIED
