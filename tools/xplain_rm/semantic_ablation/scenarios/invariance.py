"""Scenario family F: distractor objects (F1) and irrelevant recolouring (F2)."""
import zlib

import numpy as np
from minigrid.core.constants import COLOR_NAMES
from minigrid.core.world_object import Wall

from tools.xplain_rm.common.env_utils import find_object_by_id, free_floor_cells
from tools.xplain_rm.semantic_ablation.descriptors import DescriptorCache, min_distance_to_task_objects
from tools.xplain_rm.semantic_ablation.edits import AddObject, SetColor
from tools.xplain_rm.semantic_ablation.scenarios import Scenario

MIN_DISTRACTOR_DIST = 3


def scene_colours(base_env):
    """Colours of every non-wall object on the grid or in hand."""
    colours = {o.color for o in base_env.grid.grid if o is not None and not isinstance(o, Wall)}
    if base_env.carrying is not None:
        colours.add(base_env.carrying.color)
    return colours


def distractor_cells(anchor, base_env, scene, cfg):
    """Free cells at geometric distance >= 3 from the agent, key, door and goal; subsampled to cfg.f1_max_cells
    with an RNG fixed by (anchor_seed, anchor id)."""
    cache = DescriptorCache()
    cells = [c for c in free_floor_cells(base_env)
             if (min_distance_to_task_objects(base_env, scene, c, cache) or 0) >= MIN_DISTRACTOR_DIST]
    if cfg.f1_max_cells is not None and len(cells) > cfg.f1_max_cells:
        rng = np.random.default_rng([cfg.anchor_seed, zlib.crc32(anchor.anchor_id.encode())])
        cells = [cells[i] for i in sorted(rng.choice(len(cells), size=cfg.f1_max_cells, replace=False))]
    return cells


def f1_edits(anchor, episode, base_env, cfg):
    """At each distractor cell: an irrelevant ball and an irrelevant box (first colour absent from the scene),
    and a confusable key (first colour that isn't the door's)."""
    scene = episode.scene
    door, _ = find_object_by_id(base_env, scene.door_id)
    absent = [c for c in COLOR_NAMES if c not in scene_colours(base_env)]
    confusable = next(c for c in COLOR_NAMES if c != door.color)
    edits = []
    for cell in distractor_cells(anchor, base_env, scene, cfg):
        if absent:
            edits += [AddObject(scenario_id="F1", obj_type=t, color=absent[0], target=cell, distractor_type="irrelevant")
                      for t in ("ball", "box")]
        edits.append(AddObject(scenario_id="F1", obj_type="key", color=confusable, target=cell,
                               distractor_type="confusable"))
    return edits


def f2_edits(anchor, episode, base_env, cfg):
    """The ball (on the floor or carried) recoloured to every other colour."""
    ball, _ = find_object_by_id(base_env, episode.scene.ball_id)
    if ball is None:
        return []
    return [SetColor(scenario_id="F2", obj_id=episode.scene.ball_id, color=c) for c in COLOR_NAMES if c != ball.color]


SCENARIOS = (
    Scenario("F1", f1_edits, description="irrelevant / confusable distractors >= 3 cells from everything"),
    Scenario("F2", f2_edits, description="ball recoloured"),
)
