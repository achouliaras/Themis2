"""Scenario family E: key-colour edits (E1) and channel knockouts (E2)."""
from minigrid.core.constants import COLOR_NAMES

from tools.xplain_rm.common.env_utils import find_object_by_id
from tools.xplain_rm.semantic_ablation.edits import ChannelKnockout, SetColor
from tools.xplain_rm.semantic_ablation.scenarios import Scenario

CHANNELS = ("type", "colour", "state")


def e1_edits(anchor, episode, base_env, cfg):
    """The key (on the floor or carried) set to each colour; the door keeps its colour. The key's own colour
    is included as a no-op reference point (Δ = 0)."""
    key, _ = find_object_by_id(base_env, episode.scene.key_id)
    if key is None:
        return []
    return [SetColor(scenario_id="E1", obj_id=episode.scene.key_id, color=c) for c in COLOR_NAMES]


def e2_edits(anchor, episode, base_env, cfg):
    """Each channel x {constant, permute with K draws} x scope {whole view, one task object's cell}.
    Object scopes whose object isn't visible are skipped (`object_not_in_view`)."""
    scene = episode.scene
    scopes = [("view", None)] + [("object", oid) for oid in (scene.key_id, scene.ball_id, scene.door_id, scene.goal_id)]
    edits = []
    for channel in CHANNELS:
        for scope, obj_id in scopes:
            edits.append(ChannelKnockout(scenario_id="E2", channel=channel, variant="constant", scope=scope, obj_id=obj_id))
            edits += [ChannelKnockout(scenario_id="E2", channel=channel, variant="permute", scope=scope, obj_id=obj_id,
                                      draw=d, seed=cfg.anchor_seed) for d in range(cfg.e2_permute_draws)]
    return edits


SCENARIOS = (
    Scenario("E1", e1_edits, description="key recoloured to every colour"),
    Scenario("E2", e2_edits, description="type/colour/state channel knockouts, whole view or one object"),
)
