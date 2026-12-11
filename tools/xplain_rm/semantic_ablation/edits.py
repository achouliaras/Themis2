"""Edit primitives. Each edit applies itself to a base env (world and pose edits) or to a model-input tensor (tensor edits), checks its own validity (including retro validity), and returns its descriptor values for the results table.

Every edit is rendered through `render(base_env, scene)`, which validates, applies, produces the edited
model-input frame (3, 7, 7) and its descriptors, and always restores the env to the exact state it
found. Edits name objects by their `xrm_id` tag (see `common.env_utils`), never by type, so they stay
correct when a second key or ball exists.
"""
import dataclasses
import json
from dataclasses import dataclass
from typing import Optional

import numpy as np
from minigrid.core.constants import COLOR_NAMES
from minigrid.core.world_object import Ball, Box, Door, Key

from tools.xplain_rm.common.env_utils import (
    CARRIED, find_object_by_id, new_object_id, obs_img_to_model_input, restore_state, snapshot_state)
from tools.xplain_rm.semantic_ablation.descriptors import (
    in_view, min_distance_to_task_objects, multi_object_descriptors, position_descriptors, state_descriptors, view_cell)

AGENT_VIEW_CELL = (3, 6)
CHANNELS = {"type": 0, "colour": 1, "state": 2}
DOOR_STATES = ("open", "closed", "locked")
PLACEABLE = {"key": Key, "ball": Ball, "box": Box}


@dataclass(frozen=True)
class Rendered:
    """An edited frame and its descriptors, or a skip reason (then model_obs is None)."""
    model_obs: Optional[np.ndarray]
    descriptors: dict
    skip_reason: Optional[str] = None


def model_obs_of(base_env):
    return obs_img_to_model_input(base_env.gen_obs()["image"])[0]


def placement_skip_reason(base_env, pos, moving_obj=None):
    """Why an object can't be placed on `pos`. Only empty floor qualifies (plus the moving object's own
    cell, which makes a move-to-self a no-op): never the agent's cell, a wall, a door or another object."""
    x, y = int(pos[0]), int(pos[1])
    if not (0 <= x < base_env.width and 0 <= y < base_env.height):
        return "target_out_of_bounds"
    if (x, y) == tuple(int(v) for v in base_env.agent_pos):
        return "target_is_agent_cell"
    cell = base_env.grid.get(x, y)
    if cell is not None and cell is not moving_obj:
        return "target_occupied"
    return None


@dataclass(frozen=True, kw_only=True)
class Edit:
    """Base world edit. Subclasses implement check / apply and optionally pre_descriptors / descriptors."""
    scenario_id: str = ""

    kind = "world"
    supports_retro = True
    descriptor_strategy = "forward"

    # --- identity -----------------------------------------------------------------------
    def spec(self):
        fields = {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "scenario_id"}
        return {"edit": type(self).__name__, **{k: _jsonable(v) for k, v in fields.items()}}

    @property
    def edit_id(self):
        return json.dumps(self.spec(), sort_keys=True, separators=(",", ":"))

    def params(self):
        """Flattened typed parameters, keyed by results-table column."""
        return {}

    # --- retro -------------------------------------------------------------------------
    def edited_object_ids(self):
        """Objects whose status must stay constant through the prefix for retro to be valid."""
        return ()

    def target_cells(self):
        """Cells this edit writes an object into; they must be free of the agent and other objects in the prefix."""
        return ()

    # --- world-edit hooks ----------------------------------------------------------------
    def check(self, base_env, scene):
        return None

    def pre_descriptors(self, base_env, scene):
        """Descriptors that need the state before the edit."""
        return {}

    def apply(self, base_env, scene):
        """Mutate the env. May return descriptors only known while applying."""
        raise NotImplementedError

    def descriptors(self, base_env, scene, cache, strategy):
        """Descriptors of the edited state."""
        return {}

    # --- rendering ----------------------------------------------------------------------
    def render(self, base_env, scene, cache=None, prefix_frame=False):
        """Validate, apply, render. Always restores the env. `prefix_frame` skips descriptor work (retro)."""
        snap = snapshot_state(base_env)
        try:
            reason = self.check(base_env, scene)
            if reason is not None:
                return Rendered(None, {}, reason)
            desc = {} if prefix_frame else dict(self.pre_descriptors(base_env, scene))
            desc.update(self.apply(base_env, scene) or {})
            obs = model_obs_of(base_env)
            if not prefix_frame:
                desc.update(state_descriptors(base_env, scene))
                desc.update(self.descriptors(base_env, scene, cache, self.descriptor_strategy))
            return Rendered(obs, desc)
        finally:
            restore_state(base_env, snap)


def _jsonable(v):
    if isinstance(v, Edit):
        return v.spec()
    if isinstance(v, (tuple, list)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    return v


def _on_floor(pos):
    return pos is not None and pos != CARRIED


# --- World edits -----------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class MoveObject(Edit):
    """Move one object to an empty floor cell (its own cell is allowed: a no-op)."""
    obj_id: str
    target: tuple

    def params(self):
        return {"target_id": self.obj_id, "target_x": int(self.target[0]), "target_y": int(self.target[1])}

    def edited_object_ids(self):
        return (self.obj_id,)

    def target_cells(self):
        return (tuple(self.target),)

    def check(self, base_env, scene):
        obj, pos = find_object_by_id(base_env, self.obj_id)
        if obj is None:
            return "object_absent"
        if not _on_floor(pos):
            return "object_not_on_floor"
        return placement_skip_reason(base_env, self.target, moving_obj=obj)

    def apply(self, base_env, scene):
        obj, pos = find_object_by_id(base_env, self.obj_id)
        base_env.grid.set(*pos, None)
        base_env.grid.set(*self.target, obj)
        obj.cur_pos = np.array(self.target)

    def descriptors(self, base_env, scene, cache, strategy):
        obj, _ = find_object_by_id(base_env, self.obj_id)
        return position_descriptors(base_env, scene, self.target, obj.type, cache, strategy)


@dataclass(frozen=True, kw_only=True)
class SetDoorState(Edit):
    """Force a door open, closed (unlocked) or locked."""
    door_id: str
    state: str

    def params(self):
        return {"forced_door_state": self.state}

    def edited_object_ids(self):
        return (self.door_id,)

    def check(self, base_env, scene):
        door, pos = find_object_by_id(base_env, self.door_id)
        if door is None:
            return "object_absent"
        if not isinstance(door, Door):
            return "not_a_door"
        if self.state not in DOOR_STATES:
            return "invalid_door_state"
        if self.state == "locked" and base_env.agent_pos[0] >= pos[0]:
            return "agent_past_locked_door"
        if self.state == "closed" and tuple(base_env.agent_pos) == tuple(pos):
            return "agent_in_doorway"
        return None

    def apply(self, base_env, scene):
        door, _ = find_object_by_id(base_env, self.door_id)
        door.is_open = self.state == "open"
        door.is_locked = self.state == "locked"


@dataclass(frozen=True, kw_only=True)
class SetCarrying(Edit):
    """Put an object in the agent's hand (None: empty-handed). A floor object is lifted from its cell;
    an object already in hand that isn't the requested one is removed from the world (`displaced_obj`)."""
    obj_id: Optional[str] = None

    supports_retro = False

    def params(self):
        return {"carry_request": self.obj_id if self.obj_id is not None else "nothing"}

    def check(self, base_env, scene):
        if self.obj_id is None:
            return None
        obj, _ = find_object_by_id(base_env, self.obj_id)
        if obj is None:
            return "object_absent"
        if not obj.can_pickup():
            return "not_pickable"
        return None

    def pre_descriptors(self, base_env, scene):
        if self.obj_id is None:
            return {"carried_obj_was_in_view": None}
        _, pos = find_object_by_id(base_env, self.obj_id)
        return {"carried_obj_was_in_view": in_view(base_env, pos) if _on_floor(pos) else None}

    def apply(self, base_env, scene):
        current = base_env.carrying
        if self.obj_id is None:
            base_env.carrying = None
            return {"displaced_obj": current.type if current is not None else None}
        obj, pos = find_object_by_id(base_env, self.obj_id)
        if current is obj:
            return {"displaced_obj": None}
        if _on_floor(pos):
            base_env.grid.set(*pos, None)
        obj.cur_pos = np.array([-1, -1])
        base_env.carrying = obj
        return {"displaced_obj": current.type if current is not None else None}


@dataclass(frozen=True, kw_only=True)
class SetColor(Edit):
    """Recolour one object (on the floor or carried)."""
    obj_id: str
    color: str

    def params(self):
        return {"target_id": self.obj_id, "color": self.color}

    def edited_object_ids(self):
        return (self.obj_id,)

    def check(self, base_env, scene):
        obj, _ = find_object_by_id(base_env, self.obj_id)
        if obj is None:
            return "object_absent"
        if self.color not in COLOR_NAMES:
            return "invalid_color"
        return None

    def apply(self, base_env, scene):
        obj, _ = find_object_by_id(base_env, self.obj_id)
        obj.color = self.color

    def descriptors(self, base_env, scene, cache, strategy):
        obj, _ = find_object_by_id(base_env, self.obj_id)
        desc = {"target_obj": obj.type}
        if obj.type == "key":
            door, _ = find_object_by_id(base_env, scene.door_id)
            desc["key_color_matches_door"] = obj.color == door.color
        return desc


@dataclass(frozen=True, kw_only=True)
class AddObject(Edit):
    """Add a new key, ball or box on an empty floor cell. It gets the next free `xrm_id` of its type."""
    obj_type: str
    color: str
    target: tuple
    distractor_type: Optional[str] = None

    def params(self):
        return {"added_type": self.obj_type, "color": self.color,
                "target_x": int(self.target[0]), "target_y": int(self.target[1])}

    def target_cells(self):
        return (tuple(self.target),)

    def check(self, base_env, scene):
        if self.obj_type not in PLACEABLE:
            return "invalid_object_type"
        if self.color not in COLOR_NAMES:
            return "invalid_color"
        return placement_skip_reason(base_env, self.target)

    def apply(self, base_env, scene):
        obj = PLACEABLE[self.obj_type](self.color)
        obj.xrm_id = new_object_id(base_env, self.obj_type)
        base_env.grid.set(*self.target, obj)
        obj.cur_pos = np.array(self.target)

    def descriptors(self, base_env, scene, cache, strategy):
        desc = position_descriptors(base_env, scene, self.target, self.obj_type, cache, strategy)
        desc["distractor_type"] = self.distractor_type
        desc["distractor_min_dist"] = min_distance_to_task_objects(base_env, scene, self.target, cache)
        return desc


@dataclass(frozen=True, kw_only=True)
class SetAgentPose(Edit):
    """Teleport the agent to a free cell (empty floor or an open doorway) facing `direction`
    (0=right, 1=down, 2=left, 3=up). Optionally describe one object relative to the new pose."""
    pos: tuple
    direction: int
    descriptor_target_id: Optional[str] = None
    describe_objects: bool = False     # add key_*/ball_*/door_*/goal_* columns for every task object

    kind = "pose"
    supports_retro = False
    descriptor_strategy = "reverse"

    def params(self):
        return {"agent_x": int(self.pos[0]), "agent_y": int(self.pos[1]), "agent_dir": int(self.direction),
                "target_id": self.descriptor_target_id}

    def check(self, base_env, scene):
        x, y = int(self.pos[0]), int(self.pos[1])
        if not (0 <= x < base_env.width and 0 <= y < base_env.height):
            return "pose_out_of_bounds"
        if self.direction not in (0, 1, 2, 3):
            return "invalid_direction"
        cell = base_env.grid.get(x, y)
        if cell is not None and not (isinstance(cell, Door) and cell.is_open):
            return "pose_cell_blocked"
        return None

    def apply(self, base_env, scene):
        base_env.agent_pos = (int(self.pos[0]), int(self.pos[1]))
        base_env.agent_dir = int(self.direction)

    def descriptors(self, base_env, scene, cache, strategy):
        desc = multi_object_descriptors(base_env, scene, cache, strategy) if self.describe_objects else {}
        if self.descriptor_target_id is None:
            return desc
        obj, pos = find_object_by_id(base_env, self.descriptor_target_id)
        if not _on_floor(pos):
            desc["target_obj"] = obj.type if obj is not None else None
            return desc
        desc.update(position_descriptors(base_env, scene, pos, obj.type, cache, strategy))
        return desc


@dataclass(frozen=True, kw_only=True)
class Composite(Edit):
    """Several world/pose edits applied in order (each checked against the state its predecessors left).
    Descriptors describe the final state; later sub-edits' descriptors take precedence."""
    edits: tuple

    @property
    def kind(self):
        return "pose" if any(e.kind == "pose" for e in self.edits) else "world"

    @property
    def supports_retro(self):
        return all(e.supports_retro for e in self.edits)

    @property
    def descriptor_strategy(self):
        return "reverse" if any(isinstance(e, SetAgentPose) for e in self.edits) else "forward"

    def __post_init__(self):
        if any(e.kind not in ("world", "pose") for e in self.edits):
            raise ValueError("Composite only combines world and pose edits")

    def params(self):
        merged = {}
        for e in self.edits:
            for k, v in e.params().items():
                if k in merged and merged[k] != v and v is not None and merged[k] is not None:
                    raise ValueError(f"sub-edits disagree on column {k}: {merged[k]} vs {v}")
                if v is not None or k not in merged:
                    merged[k] = v
        return merged

    def edited_object_ids(self):
        return tuple(dict.fromkeys(oid for e in self.edits for oid in e.edited_object_ids()))

    def target_cells(self):
        return tuple(dict.fromkeys(c for e in self.edits for c in e.target_cells()))

    def render(self, base_env, scene, cache=None, prefix_frame=False):
        snap = snapshot_state(base_env)
        try:
            desc = {}
            for e in self.edits:
                reason = e.check(base_env, scene)
                if reason is not None:
                    return Rendered(None, {}, reason)
                if not prefix_frame:
                    desc.update(e.pre_descriptors(base_env, scene))
                desc.update(e.apply(base_env, scene) or {})
            obs = model_obs_of(base_env)
            if not prefix_frame:
                desc.update(state_descriptors(base_env, scene))
                for e in self.edits:
                    desc.update(e.descriptors(base_env, scene, cache, self.descriptor_strategy))
            return Rendered(obs, desc)
        finally:
            restore_state(base_env, snap)


# --- Tensor edits ----------------------------------------------------------------------------

def object_view_cell(base_env, obj_id, obs):
    """The (vx, vy) cell where a tagged object appears in the obs: the agent cell if carried, its view cell
    if on the floor and visible; None if absent, outside the view, or occluded."""
    obj, pos = find_object_by_id(base_env, obj_id)
    if obj is None:
        return None
    if pos == CARRIED:
        return AGENT_VIEW_CELL
    rel = view_cell(base_env, pos)
    if rel is None or obs[0][rel] == 0:
        return None
    return rel


@dataclass(frozen=True, kw_only=True)
class ChannelKnockout(Edit):
    """Overwrite one obs channel (type, colour or state) on the visible cells of the view, or on one object's cell.

    - constant: set the masked cells to the channel's most frequent value among the view's visible cells
    - permute: draw one permutation of the visible cells' values (seeded by `seed` and `draw`) and give each
      masked cell its permuted value. With scope "view" this shuffles the whole visible view; with scope
      "object" the object's cell takes the value of a random visible cell.
    Unseen (occluded or out-of-bounds) cells are never used or changed. On a retro prefix frame where the
    object isn't visible, the frame is left unchanged.
    """
    channel: str
    variant: str
    scope: str
    obj_id: Optional[str] = None
    draw: int = 0
    seed: int = 0

    kind = "tensor"

    def params(self):
        return {"channel": self.channel, "knockout_type": self.variant, "scope": self.scope,
                "target_id": self.obj_id, "draw": int(self.draw)}

    def _check_params(self):
        if self.channel not in CHANNELS:
            return "invalid_channel"
        if self.variant not in ("constant", "permute"):
            return "invalid_variant"
        if self.scope not in ("view", "object") or (self.scope == "object" and self.obj_id is None):
            return "invalid_scope"
        return None

    def render(self, base_env, scene, cache=None, prefix_frame=False):
        reason = self._check_params()
        if reason is not None:
            return Rendered(None, {}, reason)
        obs = model_obs_of(base_env).copy()
        visible = obs[0] != 0
        if self.scope == "object":
            cell = object_view_cell(base_env, self.obj_id, obs)
            if cell is None:
                return Rendered(obs, {}) if prefix_frame else Rendered(None, {}, "object_not_in_view")
            mask = np.zeros_like(visible)
            mask[cell] = True
        else:
            mask = visible
        c = CHANNELS[self.channel]
        before = obs[c].copy()
        values = obs[c][visible]
        if self.variant == "constant":
            obs[c][mask] = np.bincount(values).argmax()
        else:
            permuted = np.zeros_like(obs[c])
            permuted[visible] = values[np.random.default_rng([self.seed, self.draw]).permutation(len(values))]
            obs[c][mask] = permuted[mask]
        if prefix_frame:
            return Rendered(obs, {})
        desc = dict(state_descriptors(base_env, scene))
        desc["n_cells_changed"] = int((obs[c] != before).sum())
        if self.obj_id is not None:
            obj, _ = find_object_by_id(base_env, self.obj_id)
            desc["target_obj"] = obj.type
        return Rendered(obs, desc)


# --- Rebuilding edits from results ----------------------------------------------------------------

EDIT_TYPES = {cls.__name__: cls for cls in (MoveObject, SetDoorState, SetCarrying, SetColor, AddObject,
                                              SetAgentPose, Composite, ChannelKnockout)}


def edit_from_spec(spec):
    """Rebuild an edit from its `spec()` dict (e.g. a results row's `edit_params_json`, parsed)."""
    fields = dict(spec)
    cls = EDIT_TYPES[fields.pop("edit")]
    if cls is Composite:
        fields["edits"] = tuple(edit_from_spec(e) for e in fields["edits"])
    for name in ("target", "pos"):
        if isinstance(fields.get(name), list):
            fields[name] = tuple(fields[name])
    return cls(**fields)
