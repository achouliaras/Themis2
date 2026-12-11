"""Descriptor computations used by edits: cell and pose BFS distances, blocked-by flags, egocentric coordinates and bearing, visibility, room membership, blocking-cell distance, front cell.

Distances use `common.navigation`'s geometric predicate (walls only; doors in any state and movable
objects are passable). The blocked-by flags rerun the cell search with one obstacle made real.

Distance conventions (see README.md):
- `bfs_dist_agent_obj`: cells from the agent's cell to the object's cell (an adjacent object is 1).
- `steps_to_interact`: actions until the interaction happens, i.e. the turn/forward actions to a pose
  adjacent to and facing the target, plus the interaction action itself (pickup/toggle/drop, or the
  `forward` that enters the goal). An object directly behind the agent is 1 cell and 3 actions.
"""
from collections import deque

import numpy as np

from tools.xplain_rm.common.env_utils import CARRIED, DIR_TO_VEC, find_object_by_id
from tools.xplain_rm.common.navigation import (
    geometric_with_real_obstacles, interaction_poses, pose_successors, walkable_geometric)

UNREACHABLE = -1
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# --- Distance maps ---------------------------------------------------------------------------

def cell_distance_map(base_env, source, walkable=walkable_geometric):
    """(width, height) int array of 4-neighbour cell distances from `source` (UNREACHABLE where not
    reachable). The source cell is always included. Distances are symmetric, so a map from a target
    also gives every agent cell's distance to it."""
    dist = np.full((base_env.width, base_env.height), UNREACHABLE, dtype=np.int32)
    sx, sy = source
    dist[sx, sy] = 0
    queue = deque([(sx, sy)])
    while queue:
        x, y = queue.popleft()
        for dx, dy in NEIGHBOURS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < base_env.width and 0 <= ny < base_env.height and dist[nx, ny] == UNREACHABLE \
                    and walkable(base_env, (nx, ny)):
                dist[nx, ny] = dist[x, y] + 1
                queue.append((nx, ny))
    return dist


def pose_distance_map(base_env, start_state, walkable=walkable_geometric):
    """Forward map (agent fixed): {(x, y, dir): min turn/forward actions from start_state}."""
    dist = {start_state: 0}
    queue = deque([start_state])
    while queue:
        state = queue.popleft()
        for _, nxt in pose_successors(base_env, state, walkable):
            if nxt not in dist:
                dist[nxt] = dist[state] + 1
                queue.append(nxt)
    return dist


def _pose_predecessors(base_env, state, walkable):
    x, y, d = state
    preds = [(x, y, (d + 1) % 4), (x, y, (d - 1) % 4)]  # undo a left turn / a right turn
    dx, dy = DIR_TO_VEC[d]
    px, py = x - dx, y - dy
    if walkable(base_env, (x, y)) and walkable(base_env, (px, py)):
        preds.append((px, py, d))
    return preds


def reverse_pose_distance_map(base_env, target_pos, walkable=walkable_geometric):
    """Reverse map (target fixed): {(x, y, dir): min turn/forward actions from that pose to a pose
    adjacent to and facing `target_pos`}. One multi-source BFS serves every agent pose."""
    goals = interaction_poses(base_env, target_pos, walkable)
    dist = {g: 0 for g in goals}
    queue = deque(goals)
    while queue:
        state = queue.popleft()
        for prev in _pose_predecessors(base_env, state, walkable):
            if prev not in dist:
                dist[prev] = dist[state] + 1
                queue.append(prev)
    return dist


def steps_from_forward_map(pose_map, base_env, target_pos, walkable=walkable_geometric):
    """steps_to_interact for `target_pos` using a forward map from the agent's pose (None if unreachable)."""
    reached = [pose_map[p] for p in interaction_poses(base_env, target_pos, walkable) if p in pose_map]
    return min(reached) + 1 if reached else None


def steps_from_reverse_map(reverse_map, agent_state):
    """steps_to_interact from `agent_state` using a reverse map built from the target (None if unreachable)."""
    return reverse_map[agent_state] + 1 if agent_state in reverse_map else None


# --- Per-state caches ------------------------------------------------------------------------

class DescriptorCache:
    """Memoises maps within one anchor. Keys hold everything each map depends on (walls are fixed),
    so a sweep that changes only a movable object's cell reuses the agent-side maps, and a pose sweep
    reuses the target-side ones."""

    def __init__(self):
        self._store = {}

    def get(self, key, build):
        if key not in self._store:
            self._store[key] = build()
        return self._store[key]


def _door_state(door):
    return "open" if door.is_open else ("locked" if door.is_locked else "closed")


def _obstacle_key(base_env, scene):
    door, _ = find_object_by_id(base_env, scene.door_id)
    _, ball_pos = find_object_by_id(base_env, scene.ball_id)
    return _door_state(door), ball_pos


# --- Geometry helpers ------------------------------------------------------------------------

def ego_coords(agent_pos, agent_dir, pos):
    """(forward, lateral) offset of `pos` in the agent's frame; lateral is positive to the agent's right."""
    fx, fy = DIR_TO_VEC[agent_dir]
    rx, ry = -fy, fx
    ox, oy = pos[0] - agent_pos[0], pos[1] - agent_pos[1]
    return int(ox * fx + oy * fy), int(ox * rx + oy * ry)


def bearing(forward, lateral):
    """front / behind / left / right sector; exact diagonals count as front or behind."""
    if forward == 0 and lateral == 0:
        return None
    if abs(lateral) <= forward:
        return "front"
    if abs(lateral) <= -forward:
        return "behind"
    return "right" if lateral > 0 else "left"


def view_cell(base_env, pos):
    """(vx, vy) of a world cell in the agent's 7x7 view, i.e. its index in the obs; None if outside."""
    return base_env.relative_coords(*pos)


def visibility_mask(base_env):
    """(7, 7) bool mask over view cells, with occlusion by walls and closed doors (MiniGrid's own)."""
    _, vis_mask = base_env.gen_obs_grid()
    return vis_mask


def in_view(base_env, pos, vis_mask=None):
    rel = view_cell(base_env, pos)
    if rel is None:
        return False
    vis_mask = visibility_mask(base_env) if vis_mask is None else vis_mask
    return bool(vis_mask[rel])


def room_of(pos, door_pos):
    """'first' or 'goal'. The doorway belongs to the first room, matching the door_open phase convention."""
    return "goal" if pos[0] > door_pos[0] else "first"


def front_cell(base_env):
    dx, dy = DIR_TO_VEC[base_env.agent_dir]
    return int(base_env.agent_pos[0] + dx), int(base_env.agent_pos[1] + dy)


# --- Descriptor dicts ------------------------------------------------------------------------

def state_descriptors(base_env, scene):
    """Descriptors of the whole state, filled on every row: what the agent carries and the door state."""
    door, _ = find_object_by_id(base_env, scene.door_id)
    return {"carrying": base_env.carrying.type if base_env.carrying is not None else "nothing",
            "door_state": _door_state(door)}


def _blocked(base_env, cache, target_pos, obstacle_pos, geo_dist, agent_cell, strategy, obstacle_key):
    """True if making the obstacle real lengthens or cuts the geometric shortest path."""
    if obstacle_pos in (None, CARRIED) or tuple(obstacle_pos) == tuple(target_pos):
        return False
    walkable = geometric_with_real_obstacles([obstacle_pos])
    source = agent_cell if strategy == "forward" else tuple(target_pos)
    dmap = cache.get(("cells_real", source, obstacle_pos, obstacle_key),
                     lambda: cell_distance_map(base_env, source, walkable))
    d = dmap[tuple(target_pos)] if strategy == "forward" else dmap[agent_cell]
    return bool(d == UNREACHABLE or d > geo_dist)


def position_descriptors(base_env, scene, target_pos, target_type, cache=None, strategy="forward"):
    """Descriptors of one target cell relative to the agent, in the current state.

    strategy="forward" builds maps from the agent (one BFS serves every target cell: object sweeps);
    strategy="reverse" builds them from the target (one BFS serves every agent pose: pose sweeps).
    Both give identical values.
    """
    cache = DescriptorCache() if cache is None else cache
    target_pos = tuple(int(v) for v in target_pos)
    agent_cell = tuple(int(v) for v in base_env.agent_pos)
    agent_state = (*agent_cell, int(base_env.agent_dir))
    door_state, ball_pos = _obstacle_key(base_env, scene)

    if strategy == "forward":
        geo = cache.get(("cells", agent_cell), lambda: cell_distance_map(base_env, agent_cell))
        geo_dist = int(geo[target_pos])
        pose_map = cache.get(("poses", agent_state), lambda: pose_distance_map(base_env, agent_state))
        steps = steps_from_forward_map(pose_map, base_env, target_pos)
    elif strategy == "reverse":
        geo = cache.get(("cells", target_pos), lambda: cell_distance_map(base_env, target_pos))
        geo_dist = int(geo[agent_cell])
        rev = cache.get(("rposes", target_pos), lambda: reverse_pose_distance_map(base_env, target_pos))
        steps = steps_from_reverse_map(rev, agent_state)
    else:
        raise ValueError(strategy)

    forward, lateral = ego_coords(agent_cell, base_env.agent_dir, target_pos)
    vis = cache.get(("vis", agent_state, door_state), lambda: visibility_mask(base_env))
    blocking = cache.get(("cells", tuple(scene.blocking_cell)), lambda: cell_distance_map(base_env, scene.blocking_cell))
    return {
        "target_obj": target_type,
        "bfs_dist_agent_obj": None if geo_dist == UNREACHABLE else geo_dist,
        "steps_to_interact": steps,
        "blocked_by_door": _blocked(base_env, cache, target_pos, scene.door_pos, geo_dist, agent_cell, strategy, door_state),
        "blocked_by_ball": _blocked(base_env, cache, target_pos, ball_pos, geo_dist, agent_cell, strategy, door_state),
        "manhattan_dist": abs(target_pos[0] - agent_cell[0]) + abs(target_pos[1] - agent_cell[1]),
        "ego_forward": forward,
        "ego_lateral": lateral,
        "bearing": bearing(forward, lateral),
        "in_view": in_view(base_env, target_pos, vis),
        "same_room_as_agent": room_of(target_pos, scene.door_pos) == room_of(agent_cell, scene.door_pos),
        "dist_to_blocking_cell": None if blocking[target_pos] == UNREACHABLE else int(blocking[target_pos]),
        "is_front_cell": target_pos == front_cell(base_env),
    }


# --- Several objects at once (pose sweeps) -----------------------------------------------------

OBJECT_PREFIXES = ("key", "ball", "door", "goal")
MULTI_OBJECT_FIELDS = ("steps_to_interact", "bfs_dist_agent_obj", "is_front_cell", "in_view",
                       "blocked_by_door", "blocked_by_ball")


def multi_object_descriptors(base_env, scene, cache=None, strategy="reverse"):
    """Prefixed descriptor columns (key_*, ball_*, door_*, goal_*) for every task object on the grid, plus
    `front_is_blocking_cell`. A carried or absent object's columns are None. One call describes one frame,
    so a pose sweep needs a single edit per pose."""
    cache = DescriptorCache() if cache is None else cache
    ids = (scene.key_id, scene.ball_id, scene.door_id, scene.goal_id)
    out = {}
    for prefix, obj_id in zip(OBJECT_PREFIXES, ids):
        obj, pos = find_object_by_id(base_env, obj_id)
        if obj is None or pos == CARRIED:
            out.update({f"{prefix}_{f}": None for f in MULTI_OBJECT_FIELDS})
            continue
        desc = position_descriptors(base_env, scene, pos, obj.type, cache, strategy)
        out.update({f"{prefix}_{f}": desc[f] for f in MULTI_OBJECT_FIELDS})
    out["front_is_blocking_cell"] = front_cell(base_env) == tuple(scene.blocking_cell)
    return out


def min_distance_to_task_objects(base_env, scene, pos, cache=None):
    """Smallest geometric cell distance from `pos` to the agent and to the key, door and goal
    (a carried key counts at the agent's cell)."""
    cache = DescriptorCache() if cache is None else cache
    pos = tuple(int(v) for v in pos)
    dmap = cache.get(("cells", pos), lambda: cell_distance_map(base_env, pos))
    cells = [tuple(int(v) for v in base_env.agent_pos)]
    for obj_id in (scene.key_id, scene.door_id, scene.goal_id):
        _, obj_pos = find_object_by_id(base_env, obj_id)
        if obj_pos not in (None, CARRIED):
            cells.append(tuple(obj_pos))
    dists = [int(dmap[c]) for c in cells if dmap[c] != UNREACHABLE]
    return min(dists) if dists else None


__all__ = [
    "UNREACHABLE", "cell_distance_map", "pose_distance_map", "reverse_pose_distance_map",
    "steps_from_forward_map", "steps_from_reverse_map", "DescriptorCache", "ego_coords", "bearing",
    "view_cell", "visibility_mask", "in_view", "room_of", "front_cell", "state_descriptors",
    "position_descriptors", "OBJECT_PREFIXES", "MULTI_OBJECT_FIELDS", "multi_object_descriptors",
    "min_distance_to_task_objects",
]
