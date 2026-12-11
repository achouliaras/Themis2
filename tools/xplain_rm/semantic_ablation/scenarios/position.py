"""Scenario family A: object position sweeps (A1-A3), goal x door-state sweep (A4), agent-pose sweep (A5).

A2 and A3 are plots of A1's rows and need no scenario of their own.
"""
import zlib

import numpy as np
from minigrid.core.world_object import Door

from tools.xplain_rm.common.env_utils import CARRIED, find_object_by_id, free_floor_cells
from tools.xplain_rm.semantic_ablation.edits import Composite, MoveObject, SetAgentPose, SetCarrying, SetDoorState
from tools.xplain_rm.semantic_ablation.scenarios import Scenario


def floor_position(base_env, obj_id):
    _, pos = find_object_by_id(base_env, obj_id)
    return None if pos in (None, CARRIED) else pos


def a1_edits(anchor, episode, base_env, cfg):
    """Each of key, ball, goal that is on the floor, moved to every valid free cell (the object's own cell is
    occupied by it, so not a placement; the unedited anchor is the baseline)."""
    scene, edits = episode.scene, []
    for obj_id in (scene.key_id, scene.ball_id, scene.goal_id):
        if floor_position(base_env, obj_id) is not None:
            edits += [MoveObject(scenario_id="A1", obj_id=obj_id, target=c) for c in free_floor_cells(base_env)]
    return edits


def a4_edits(anchor, episode, base_env, cfg):
    """The goal sweep with the door forced open, and forced locked (skipped where the agent is past the door)."""
    scene = episode.scene
    return [Composite(scenario_id="A4", edits=(MoveObject(obj_id=scene.goal_id, target=c),
                                               SetDoorState(door_id=scene.door_id, state=state)))
            for state in ("open", "locked") for c in free_floor_cells(base_env)]


def _a5_cells(anchor, base_env, scene, cfg):
    """Cells the agent can stand on at the anchor: empty floor, its own cell, and the doorway if the door is
    open; subsampled to cfg.a5_max_cells with an RNG fixed by (anchor_seed, anchor id)."""
    cells = sorted(set(free_floor_cells(base_env)) | {tuple(int(v) for v in base_env.agent_pos)})
    door, door_pos = find_object_by_id(base_env, scene.door_id)
    if isinstance(door, Door) and door.is_open:
        cells.append(tuple(door_pos))
    if cfg.a5_max_cells is not None and len(cells) > cfg.a5_max_cells:
        rng = np.random.default_rng([cfg.anchor_seed, zlib.crc32(anchor.anchor_id.encode())])
        cells = [cells[i] for i in sorted(rng.choice(len(cells), size=cfg.a5_max_cells, replace=False))]
    return cells


def a5_edits(anchor, episode, base_env, cfg):
    """Agent teleported to every valid cell x 4 directions x carrying {nothing, ball, key} x door {as at the
    anchor, forced open}. The forced-open variant is omitted when the door is already open (it would repeat
    the frame). Each pose is one edit carrying descriptors for every task object."""
    scene = episode.scene
    door, _ = find_object_by_id(base_env, scene.door_id)
    door_factors = [None] if door.is_open else [None, "open"]
    edits = []
    for cell in _a5_cells(anchor, base_env, scene, cfg):
        for direction in range(4):
            for carry in (None, scene.ball_id, scene.key_id):
                for door_state in door_factors:
                    parts = ([SetDoorState(door_id=scene.door_id, state=door_state)] if door_state else []) + [
                        SetAgentPose(pos=cell, direction=direction, describe_objects=True),
                        SetCarrying(obj_id=carry)]
                    edits.append(Composite(scenario_id="A5", edits=tuple(parts)))
    return edits


SCENARIOS = (
    Scenario("A1", a1_edits, description="key/ball/goal moved to every free cell"),
    Scenario("A4", a4_edits, description="goal sweep with the door forced open / locked"),
    Scenario("A5", a5_edits, modes=("zero", "stale"), description="agent pose x carrying x door-open sweep"),
)
