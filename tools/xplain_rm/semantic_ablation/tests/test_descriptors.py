"""Descriptors: hand-built distance cases, blocked-by flags, ego coordinates, occlusion, and map consistency."""
from contextlib import contextmanager

import numpy as np
import pytest
from minigrid.core.world_object import Key

from tools.xplain_rm.common.env_utils import find_object_by_id, restore_state, set_agent_state
from tools.xplain_rm.common.navigation import bfs_actions_to_interact, walkable_geometric
from tools.xplain_rm.semantic_ablation.descriptors import (
    DescriptorCache, cell_distance_map, ego_coords, in_view, position_descriptors)
from tools.xplain_rm.semantic_ablation.edits import SetAgentPose
from tools.xplain_rm.semantic_ablation.tests.helpers import apply_in_place, clear_movables, preserved


@pytest.fixture
def episode(episodes):
    return next(e for e in episodes.values() if e.seed_split == "heldout")


@contextmanager
def empty_first_room(base_env, episode, agent=(2, 2), direction=0, door="locked"):
    """Reset state with the ball and key removed, the agent placed, and the door forced. Yields
    (scene, removed objects by id). Restored on exit."""
    restore_state(base_env, episode.snapshots[0])
    with preserved(base_env):
        removed = clear_movables(base_env, episode.scene)
        door_obj, _ = find_object_by_id(base_env, episode.scene.door_id)
        door_obj.is_open, door_obj.is_locked = door == "open", door == "locked"
        set_agent_state(base_env, agent, direction)
        yield episode.scene, removed


@pytest.mark.parametrize("target, cells, actions, ego, bearing, front", [
    ((3, 2), 1, 1, (1, 0), "front", True),     # in front: pickup
    ((1, 2), 1, 3, (-1, 0), "behind", False),  # directly behind: turn, turn, pickup
    ((2, 3), 1, 2, (0, 1), "right", False),    # facing right, +y is the agent's right: turn right, pickup
    ((2, 1), 1, 2, (0, -1), "left", False),
    ((4, 2), 2, 2, (2, 0), "front", False),    # two ahead: forward, pickup
    ((3, 3), 2, 3, (1, 1), "front", False),    # diagonal: forward, turn right, pickup
])
def test_hand_built_distances(base_env, episode, target, cells, actions, ego, bearing, front):
    with empty_first_room(base_env, episode) as (scene, _):
        base_env.grid.set(*target, Key("purple"))
        d = position_descriptors(base_env, scene, target, "key")
        assert d["bfs_dist_agent_obj"] == cells
        assert d["steps_to_interact"] == actions
        assert (d["ego_forward"], d["ego_lateral"]) == ego
        assert d["bearing"] == bearing and d["is_front_cell"] is front
        assert d["steps_to_interact"] == len(bfs_actions_to_interact(base_env, target, walkable_geometric)) + 1


def test_goal_directly_behind_is_one_cell_three_actions(base_env, episode):
    with empty_first_room(base_env, episode) as (scene, _):
        goal, goal_pos = find_object_by_id(base_env, scene.goal_id)
        base_env.grid.set(*goal_pos, None)
        base_env.grid.set(1, 2, goal)                       # turn, turn, forward onto it
        d = position_descriptors(base_env, scene, (1, 2), "goal")
        assert (d["bfs_dist_agent_obj"], d["steps_to_interact"]) == (1, 3)


def test_ego_coordinates_in_all_four_directions():
    agent = (2, 2)
    expected = {0: {(3, 1): (1, -1), (2, 3): (0, 1)},    # facing right
                1: {(3, 1): (-1, -1), (2, 3): (1, 0)},   # facing down
                2: {(3, 1): (-1, 1), (2, 3): (0, -1)},   # facing left
                3: {(3, 1): (1, 1), (2, 3): (-1, 0)}}    # facing up
    for direction, cases in expected.items():
        for pos, ego in cases.items():
            assert ego_coords(agent, direction, pos) == ego, (direction, pos)


def test_blocked_by_door(base_env, episode):
    for door, blocked in (("locked", True), ("closed", True), ("open", False)):
        with empty_first_room(base_env, episode, door=door) as (scene, _):
            _, goal_pos = find_object_by_id(base_env, scene.goal_id)
            d = position_descriptors(base_env, scene, goal_pos, "goal")
            assert d["blocked_by_door"] is blocked, door
            assert d["blocked_by_ball"] is False                     # ball absent


def test_blocked_by_ball(base_env, episode):
    with empty_first_room(base_env, episode, agent=(1, 1), door="open") as (scene, removed):
        ball = removed[scene.ball_id]
        _, goal_pos = find_object_by_id(base_env, scene.goal_id)
        with preserved(base_env):
            base_env.grid.set(*scene.blocking_cell, ball)            # the only approach to the door
            d = position_descriptors(base_env, scene, goal_pos, "goal")
            assert d["blocked_by_ball"] is True and d["blocked_by_door"] is False
            assert position_descriptors(base_env, scene, scene.blocking_cell, "ball")["blocked_by_ball"] is False
        with preserved(base_env):
            base_env.grid.set(1, 4, ball)                            # off the path
            assert position_descriptors(base_env, scene, goal_pos, "goal")["blocked_by_ball"] is False


def test_in_view_respects_wall_and_door_occlusion(base_env, episode):
    dy = episode.scene.door_pos[1]
    for door in ("locked", "open"):
        with empty_first_room(base_env, episode, agent=(2, dy), direction=0, door=door) as (scene, _):
            straight = (scene.door_pos[0] + 2, dy)                  # in the goal room, in line with the door
            beside = (scene.door_pos[0] + 2, dy + (1 if dy < base_env.height - 2 else -1))
            # None: no fixed expectation (with the door open MiniGrid's visibility spreads diagonally past it)
            expected = {straight: door == "open", beside: False if door == "locked" else None, (3, dy): True}
            for pos, visible in expected.items():
                with preserved(base_env):
                    if base_env.grid.get(*pos) is None:
                        base_env.grid.set(*pos, Key("purple"))
                    assert base_env.relative_coords(*pos) is not None      # inside the 7x7 square...
                    if visible is not None:
                        assert in_view(base_env, pos) is visible, (door, pos)  # ...but occluded or not
                    assert in_view(base_env, pos) == base_env.agent_sees(*pos)


def test_forward_and_reverse_maps_agree_with_per_pair_bfs(base_env, episodes, anchors):
    rng = np.random.default_rng(0)
    interior = [(x, y) for x in range(1, base_env.width - 1) for y in range(1, base_env.height - 1)]
    checked = 0
    for anchor in rng.choice(anchors, size=min(6, len(anchors)), replace=False):
        episode = episodes[anchor.episode_key]
        restore_state(base_env, episode.snapshots[anchor.step])
        scene, cells = episode.scene, [c for c in interior if walkable_geometric(base_env, c)]
        forward_cache, reverse_cache = DescriptorCache(), DescriptorCache()
        for i in rng.choice(len(cells), size=8, replace=False):          # object sweep: agent fixed
            target = cells[i]
            if target == tuple(base_env.agent_pos):
                continue
            fwd = position_descriptors(base_env, scene, target, "key", forward_cache, "forward")
            per_pair = bfs_actions_to_interact(base_env, target, walkable_geometric)
            assert fwd["steps_to_interact"] == (None if per_pair is None else len(per_pair) + 1)
            assert fwd["bfs_dist_agent_obj"] == cell_distance_map(base_env, target)[tuple(base_env.agent_pos)]
            checked += 1
        target = cells[rng.integers(len(cells))]
        for i in rng.choice(len(cells), size=8, replace=False):          # pose sweep: target fixed
            pose = SetAgentPose(pos=cells[i], direction=int(rng.integers(4)))
            if pose.check(base_env, scene) is not None or cells[i] == target:
                continue
            with preserved(base_env):
                apply_in_place(pose, base_env, scene)
                rev = position_descriptors(base_env, scene, target, "key", reverse_cache, "reverse")
                per_pair = bfs_actions_to_interact(base_env, target, walkable_geometric)
                assert rev["steps_to_interact"] == (None if per_pair is None else len(per_pair) + 1)
                assert rev == position_descriptors(base_env, scene, target, "key", DescriptorCache(), "forward")
                checked += 1
    assert checked >= 40
