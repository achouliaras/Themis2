"""Breadth-first search over agent poses (x, y, dir) with a pluggable walkability predicate.

A pose changes by one action at a time: `left`/`right` rotate in place, `forward` moves one cell
along `DIR_TO_VEC[dir]` if the predicate allows entering that cell. Successors are always
generated in the order (left, right, forward); BFS tie-breaking depends on this order, so keep it.

Walkability predicates, all with signature `(base_env, pos) -> bool`:

- `walkable_real` (== `env_utils.is_walkable`): the env's current dynamics, i.e. a cell is
  enterable iff it is empty or its object's `can_overlap()` is True. For MiniGrid objects:
    * Door: passable only when *open*. Locked and closed-but-unlocked doors both block
      (forward into a closed door does nothing; it must be toggled first).
    * Key, Ball, Box, Wall: never passable.
    * Goal, Floor, Lava: passable (Lava doesn't occur in BlockedUnlockPickup).
- `walkable_geometric`: walls only. Every non-wall in-bounds cell is passable, including doors
  in any state and movable objects (ball, key, box), i.e. distance through the room layout.
- `geometric_with_real_obstacles(positions)`: `walkable_geometric` everywhere except the given
  cells, which use `walkable_real`. Used to ask "does *this* obstacle (e.g. the door, or the
  ball) lengthen or cut the geometric shortest path?".
"""
from collections import deque

from minigrid.core.world_object import Wall

from tools.xplain_rm.common.env_utils import DIR_TO_VEC, is_walkable

walkable_real = is_walkable


def walkable_geometric(base_env, pos):
    x, y = pos
    if not (0 <= x < base_env.width and 0 <= y < base_env.height):
        return False
    return not isinstance(base_env.grid.get(x, y), Wall)


def geometric_with_real_obstacles(positions):
    real_cells = {tuple(p) for p in positions}

    def walkable(base_env, pos):
        if tuple(pos) in real_cells:
            return walkable_real(base_env, pos)
        return walkable_geometric(base_env, pos)

    return walkable


WALKABILITY = {'real': walkable_real, 'geometric': walkable_geometric}


def pose_successors(base_env, state, walkable):
    x, y, d = state
    out = [('left', (x, y, (d - 1) % 4)), ('right', (x, y, (d + 1) % 4))]
    dx, dy = DIR_TO_VEC[d]
    nx, ny = x + dx, y + dy
    if walkable(base_env, (nx, ny)):
        out.append(('forward', (nx, ny, d)))
    return out


def interaction_poses(base_env, target_pos, walkable, start_pos=None):
    """Poses adjacent to `target_pos` and facing it: the poses from which pickup/toggle/drop act
    on the target, or from which `forward` enters it (e.g. the goal). The agent's own start cell
    always qualifies as a standing cell, whatever the predicate says about it."""
    goal_states = set()
    for d in range(4):
        dx, dy = DIR_TO_VEC[d]
        adj = (target_pos[0] - dx, target_pos[1] - dy)
        if adj == start_pos or walkable(base_env, adj):
            goal_states.add((adj[0], adj[1], d))
    return goal_states


def bfs_to_poses(base_env, start_state, goal_states, walkable):
    """Shortest list of action names from `start_state` to any pose in `goal_states`, or None."""
    if not goal_states:
        return None
    if start_state in goal_states:
        return []
    visited = {start_state}
    queue = deque([(start_state, [])])
    while queue:
        state, path = queue.popleft()
        for action_name, next_state in pose_successors(base_env, state, walkable):
            if next_state in visited:
                continue
            new_path = path + [action_name]
            if next_state in goal_states:
                return new_path
            visited.add(next_state)
            queue.append((next_state, new_path))
    return None


def bfs_actions_to_interact(base_env, target_pos, walkable=walkable_real):
    """Shortest turn/forward sequence from the agent's current pose to a pose adjacent to and
    facing `target_pos`, under the given walkability predicate. None if unreachable."""
    start_pos = tuple(base_env.agent_pos)
    start_state = (start_pos[0], start_pos[1], base_env.agent_dir)
    goal_states = interaction_poses(base_env, target_pos, walkable, start_pos=start_pos)
    return bfs_to_poses(base_env, start_state, goal_states, walkable)
