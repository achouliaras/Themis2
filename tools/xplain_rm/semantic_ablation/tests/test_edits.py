"""Edits: expected obs changes, exact env restoration, invalid-target rejection, and object identity."""
from contextlib import contextmanager

import numpy as np
import pytest

from tools.xplain_rm.common.env_utils import find_object_by_id, new_object_id, restore_state, set_agent_state
from tools.xplain_rm.semantic_ablation.edits import (
    AddObject, ChannelKnockout, Composite, MoveObject, SetAgentPose, SetCarrying, SetColor, SetDoorState, model_obs_of)
from tools.xplain_rm.semantic_ablation.tests.helpers import (
    apply_in_place, changed_cells, clear_movables, preserved, state_signature)

AGENT, KEY, BALL = (2, 2), (3, 3), (4, 2)     # agent faces right: key and ball are in plain view


@contextmanager
def layout(base_env, episode, carrying_ball=False):
    """Episode start state with the agent at AGENT facing right, the key on KEY and the ball on BALL
    (or in hand); the door keeps its reset state. Restored on exit."""
    scene = episode.scene
    restore_state(base_env, episode.snapshots[0])
    with preserved(base_env):
        key, _ = find_object_by_id(base_env, scene.key_id)
        ball, _ = find_object_by_id(base_env, scene.ball_id)
        clear_movables(base_env, scene)
        base_env.grid.set(*KEY, key)
        if carrying_ball:
            base_env.carrying = ball
        else:
            base_env.grid.set(*BALL, ball)
        set_agent_state(base_env, AGENT, 0)
        yield scene


@pytest.fixture
def episode(episodes):
    return next(e for e in episodes.values() if e.seed_split == "heldout")


def vc(base_env, pos):
    """View cell of a world cell, or None if it's outside the view."""
    rel = base_env.relative_coords(*pos)
    return None if rel is None else tuple(int(v) for v in rel)


def goal_room_free_cell(base_env, scene):
    return next((x, y) for x in range(scene.door_pos[0] + 1, base_env.width - 1)
                for y in range(1, base_env.height - 1) if base_env.grid.get(x, y) is None)


def test_world_edits_change_the_obs_only_at_expected_cells(base_env, episode):
    with layout(base_env, episode) as scene:
        before = model_obs_of(base_env)
        door_pos = scene.door_pos
        free = (3, 1)
        cases = [
            (MoveObject(obj_id=scene.key_id, target=(4, 4)), {vc(base_env, KEY), vc(base_env, (4, 4))}, (0, 1, 2)),
            (SetCarrying(obj_id=scene.key_id), {(3, 6), vc(base_env, KEY)}, (0, 1, 2)),
            (SetColor(obj_id=scene.ball_id, color="green"), {vc(base_env, BALL)}, (1,)),
            (AddObject(obj_type="box", color="purple", target=free), {vc(base_env, free)}, (0, 1, 2)),
            (ChannelKnockout(channel="colour", variant="constant", scope="object", obj_id=scene.key_id),
             {vc(base_env, KEY)}, (1,)),
        ]
        if base_env.relative_coords(*door_pos) is not None:
            cases.append((SetDoorState(door_id=scene.door_id, state="closed"), {vc(base_env, door_pos)}, (2,)))
        for edit, expected, channels in cases:
            out = edit.render(base_env, scene)
            assert out.skip_reason is None, (edit.edit_id, out.skip_reason)
            assert changed_cells(before, out.model_obs) == expected, edit.edit_id
            others = tuple(c for c in (0, 1, 2) if c not in channels)
            assert not changed_cells(before, out.model_obs, others), f"{edit.edit_id} touched channels {others}"


def test_opening_the_door_changes_only_the_door_and_cells_behind_it(base_env, episode):
    with layout(base_env, episode) as scene:
        base_env.grid.set(*BALL, None)          # the ball may sit on the blocking cell
        set_agent_state(base_env, scene.blocking_cell, 0)
        before = model_obs_of(base_env)
        out = SetDoorState(door_id=scene.door_id, state="open").render(base_env, scene)
        behind = {vc(base_env, (x, y)) for x in range(scene.door_pos[0], base_env.width) for y in range(base_env.height)
                  if base_env.relative_coords(x, y) is not None}
        assert vc(base_env, scene.door_pos) in changed_cells(before, out.model_obs)
        assert changed_cells(before, out.model_obs) <= behind


def test_pose_and_view_knockout_edits(base_env, episode):
    with layout(base_env, episode) as scene:
        before = model_obs_of(base_env)
        out = SetAgentPose(pos=(1, 4), direction=3).render(base_env, scene)
        with preserved(base_env):
            set_agent_state(base_env, (1, 4), 3)
            assert np.array_equal(out.model_obs, model_obs_of(base_env))
        for channel, c in (("type", 0), ("colour", 1), ("state", 2)):
            out = ChannelKnockout(channel=channel, variant="permute", scope="view", draw=3).render(base_env, scene)
            assert not changed_cells(before, out.model_obs, tuple(k for k in (0, 1, 2) if k != c))
            assert out.descriptors["n_cells_changed"] == len(changed_cells(before, out.model_obs, (c,)))
            assert np.array_equal(out.model_obs[c][before[0] == 0], before[c][before[0] == 0])


def _edit_zoo(scene, base_env):
    goal, goal_pos = find_object_by_id(base_env, scene.goal_id)
    return [
        MoveObject(obj_id=scene.key_id, target=(4, 4)), MoveObject(obj_id=scene.key_id, target=(0, 0)),
        MoveObject(obj_id=scene.goal_id, target=goal_pos),
        SetDoorState(door_id=scene.door_id, state="open"), SetDoorState(door_id=scene.door_id, state="closed"),
        SetCarrying(obj_id=scene.key_id), SetCarrying(obj_id=None), SetCarrying(obj_id=scene.goal_id),
        SetColor(obj_id=scene.key_id, color="grey"),
        AddObject(obj_type="ball", color="green", target=(1, 1)),
        SetAgentPose(pos=(1, 4), direction=2, descriptor_target_id=scene.key_id),
        Composite(edits=(SetAgentPose(pos=(1, 1), direction=0), SetCarrying(obj_id=scene.ball_id))),
        Composite(edits=(MoveObject(obj_id=scene.goal_id, target=(8, 4)), SetDoorState(door_id=scene.door_id, state="locked"))),
        ChannelKnockout(channel="type", variant="permute", scope="view", draw=1),
        ChannelKnockout(channel="state", variant="constant", scope="object", obj_id=scene.door_id),
    ]


def test_render_leaves_the_env_exactly_as_it_found_it(base_env, episodes, anchors):
    for anchor in anchors[:10]:
        episode = episodes[anchor.episode_key]
        restore_state(base_env, episode.snapshots[anchor.step])
        before = state_signature(base_env)
        for edit in _edit_zoo(episode.scene, base_env):
            edit.render(base_env, episode.scene)
            assert state_signature(base_env) == before, edit.edit_id


def test_invalid_targets_are_rejected(base_env, episode):
    with layout(base_env, episode) as scene:
        goal, goal_pos = find_object_by_id(base_env, scene.goal_id)
        cases = {
            MoveObject(obj_id=scene.key_id, target=(0, 0)): "target_occupied",               # wall
            MoveObject(obj_id=scene.key_id, target=(-1, 2)): "target_out_of_bounds",
            MoveObject(obj_id=scene.key_id, target=scene.door_pos): "target_occupied",       # door
            MoveObject(obj_id=scene.key_id, target=AGENT): "target_is_agent_cell",
            MoveObject(obj_id=scene.key_id, target=BALL): "target_occupied",                 # another object
            MoveObject(obj_id=scene.key_id, target=goal_pos): "target_occupied",             # goal
            MoveObject(obj_id="ball_9", target=(1, 1)): "object_absent",
            AddObject(obj_type="ball", color="green", target=KEY): "target_occupied",
            AddObject(obj_type="goal", color="green", target=(1, 1)): "invalid_object_type",
            SetAgentPose(pos=(0, 2), direction=0): "pose_cell_blocked",                      # wall
            SetAgentPose(pos=KEY, direction=0): "pose_cell_blocked",                         # object
            SetAgentPose(pos=(1, 1), direction=4): "invalid_direction",
            SetCarrying(obj_id=scene.goal_id): "not_pickable",
            SetColor(obj_id=scene.key_id, color="pink"): "invalid_color",
            ChannelKnockout(channel="rgb", variant="constant", scope="view"): "invalid_channel",
            Composite(edits=(SetDoorState(door_id=scene.door_id, state="open"),
                             SetAgentPose(pos=goal_room_free_cell(base_env, scene), direction=0),
                             SetDoorState(door_id=scene.door_id, state="locked"))): "agent_past_locked_door",
            Composite(edits=(SetDoorState(door_id=scene.door_id, state="open"),
                             SetAgentPose(pos=scene.door_pos, direction=0),
                             SetDoorState(door_id=scene.door_id, state="closed"))): "agent_in_doorway",
        }
        if not find_object_by_id(base_env, scene.door_id)[0].is_open:
            cases[SetAgentPose(pos=scene.door_pos, direction=0)] = "pose_cell_blocked"      # closed door
        for edit, reason in cases.items():
            assert edit.render(base_env, scene).skip_reason == reason, edit.edit_id
    with layout(base_env, episode, carrying_ball=True) as scene:
        assert MoveObject(obj_id=scene.ball_id, target=(1, 1)).render(base_env, scene).skip_reason == "object_not_on_floor"


def test_edits_act_only_on_the_referenced_object_of_a_type(base_env, episode):
    with layout(base_env, episode) as scene:
        second_id = new_object_id(base_env, "ball")
        assert second_id != scene.ball_id
        with preserved(base_env):
            apply_in_place(Composite(edits=(AddObject(obj_type="ball", color="green", target=(1, 1)),
                                            MoveObject(obj_id=scene.ball_id, target=(4, 4)))), base_env, scene)
            assert find_object_by_id(base_env, scene.ball_id)[1] == (4, 4)
            assert find_object_by_id(base_env, second_id)[1] == (1, 1)
            original_colour = find_object_by_id(base_env, scene.ball_id)[0].color

            before = model_obs_of(base_env)
            out = MoveObject(obj_id=second_id, target=(1, 3)).render(base_env, scene)
            assert changed_cells(before, out.model_obs) <= {vc(base_env, (1, 1)), vc(base_env, (1, 3))} - {None}
            with preserved(base_env):
                apply_in_place(MoveObject(obj_id=second_id, target=(1, 3)), base_env, scene)
                assert find_object_by_id(base_env, scene.ball_id)[1] == (4, 4)
                apply_in_place(SetColor(obj_id=second_id, color="grey"), base_env, scene)
                assert find_object_by_id(base_env, scene.ball_id)[0].color == original_colour
                assert find_object_by_id(base_env, second_id)[0].color == "grey"


def test_set_carrying_records_displacement_and_visibility(base_env, episode):
    with layout(base_env, episode, carrying_ball=True) as scene:
        out = SetCarrying(obj_id=scene.key_id).render(base_env, scene)
        assert out.descriptors["displaced_obj"] == "ball"
        assert out.descriptors["carried_obj_was_in_view"] is True
        assert out.descriptors["carrying"] == "key"
        out = SetCarrying(obj_id=None).render(base_env, scene)
        assert out.descriptors["displaced_obj"] == "ball" and out.descriptors["carried_obj_was_in_view"] is None
        set_agent_state(base_env, AGENT, 2)                       # facing away: the key is behind the agent
        out = SetCarrying(obj_id=scene.key_id).render(base_env, scene)
        assert out.descriptors["carried_obj_was_in_view"] is False
    with layout(base_env, episode) as scene:
        out = SetCarrying(obj_id=scene.key_id).render(base_env, scene)
        assert out.descriptors["displaced_obj"] is None
