"""Memory providers (memory entering an anchor step, computed from its prefix) and the zero / stale / retro memory modes."""
from abc import ABC, abstractmethod

import numpy as np
import torch as th
from stable_baselines3.common.utils import obs_as_tensor

from tools.xplain_rm.common.env_utils import CARRIED, find_object_by_id, restore_state

# --- Fixed-shape policy forwards -------------------------------------------------------------
# GPU results are bitwise reproducible only at a fixed batch shape, so every policy forward in this
# package (rollout, stale replay, retro replay) pads to exactly `batch` rows. Recorded and replayed
# memories are then bitwise equal, and a no-op edit reproduces the stale memory exactly.


def _pad_rows(x, batch):
    n = x.shape[0]
    if n == batch:
        return x
    pad = x[:1].repeat(batch - n, *([1] * (x.dim() - 1))) if th.is_tensor(x) else np.repeat(x[:1], batch - n, axis=0)
    return th.cat([x, pad]) if th.is_tensor(x) else np.concatenate([x, pad])


def policy_step(model, obs, mems, batch):
    """One policy step for n <= batch rows: returns (action probabilities (n, A), next memories (n, L, D))."""
    n = obs.shape[0]
    assert 0 < n <= batch, (n, batch)
    with th.no_grad():
        latent_pi, _, memories = model.policy.extract_features(
            obs_as_tensor(_pad_rows(obs, batch), model.device), _pad_rows(mems, batch))
        probs = model.policy._get_action_dist_from_latent(latent_pi).distribution.probs
    return probs[:n], memories[:n]


def policy_memory_step(model, obs, mems, batch):
    """Memories after one step for any number of rows, via `model.policy.forward` in fixed-size chunks."""
    out = []
    with th.no_grad():
        for i in range(0, obs.shape[0], batch):
            o, m = obs[i:i + batch], mems[i:i + batch]
            memories = model.policy.forward(
                obs_as_tensor(_pad_rows(o, batch), model.device), _pad_rows(m, batch), deterministic=True)[3]
            out.append(memories[:o.shape[0]])
    return th.cat(out)


# --- Providers --------------------------------------------------------------------------------

class MemoryProvider(ABC):
    """Computes h_{t-1}, the memory entering an anchor step, from the prefix of model-input frames 0..t-1."""

    @property
    @abstractmethod
    def memory_shape(self):
        """(layers, dim) of one memory state."""

    @property
    @abstractmethod
    def device(self):
        """Device the memories live on."""

    @abstractmethod
    def memory_before_batch(self, prefixes):
        """prefixes: uint8 array (N, t, 3, 7, 7) -> memories (N, layers, dim). t may be 0."""

    def memory_before(self, prefix_model_obs):
        """prefix_model_obs: uint8 array (t, 3, 7, 7) -> memory (1, layers, dim)."""
        return self.memory_before_batch(np.asarray(prefix_model_obs)[None])

    def zero(self, n=1):
        return th.zeros((n, *self.memory_shape), device=self.device)

    def check_stale(self, anchor_id, stale_memory, recorded_memory):
        """Hook for validating a stale replay against what was recorded during the rollout; no-op by default."""

    @property
    @abstractmethod
    def memory_key(self):
        """Hashable identity of the memory this provider computes. Providers with equal keys return identical
        memories for identical prefixes, so the runner computes them once and shares them across RMs."""


class PolicyMemoryProvider(MemoryProvider):
    """Replays the prefix through `model.policy.forward` from zeroed memory (the memory the RM currently trains on)."""

    def __init__(self, model, batch, atol):
        self.model, self.batch, self.atol = model, batch, atol
        self._checked = set()

    @property
    def memory_shape(self):
        return (self.model.policy.gru_layers, self.model.policy.dim_policy_features)

    @property
    def device(self):
        return self.model.device

    def memory_before_batch(self, prefixes):
        prefixes = np.asarray(prefixes)
        h = self.zero(prefixes.shape[0])
        for s in range(prefixes.shape[1]):
            h = policy_memory_step(self.model, prefixes[:, s], h, self.batch)
        return h

    @property
    def memory_key(self):
        return ("policy", id(self.model), self.batch)

    def check_stale(self, anchor_id, stale_memory, recorded_memory):
        """Once per anchor: the replayed memory must match the one recorded during the anchor's rollout."""
        if anchor_id in self._checked:
            return
        diff = np.abs(stale_memory.detach().cpu().numpy().reshape(recorded_memory.shape) - recorded_memory).max()
        if diff > self.atol:
            raise AssertionError(f"stale replay for {anchor_id} deviates from the recorded memory by {diff:.3g} (> {self.atol})")
        self._checked.add(anchor_id)


def rm_memory_step(r_model, obs, mems, batch):
    """The RM's own memories after one step for any number of rows, in fixed-size chunks (as `policy_memory_step`)."""
    out = []
    with th.no_grad():
        for i in range(0, obs.shape[0], batch):
            o, m = obs[i:i + batch], mems[i:i + batch]
            memories = r_model.policy.next_memories(obs_as_tensor(_pad_rows(o, batch), r_model.device),
                                                    _pad_rows(m, batch))
            out.append(memories[:o.shape[0]])
    return th.cat(out)


class RMMemoryProvider(MemoryProvider):
    """Runs the RM's own GRU over the prefix from zeroed memory, for RMs with their own memories (trained with
    --rm_own_memories=1: in training and in RL their GRU runs over each trajectory from the episode start, see
    `MLPEnsemble.rm_memories_of_trajectories`). The RM's GRU weights differ from the policy's, so its memories are
    not copies of the policy's."""

    def __init__(self, r_model, batch):
        self.r_model, self.batch = r_model, batch

    @property
    def memory_key(self):
        return ("rm", id(self.r_model), self.batch)

    @property
    def memory_shape(self):
        return (self.r_model.policy.gru_layers, self.r_model.policy.model_features_dim)

    @property
    def device(self):
        return self.r_model.device

    def memory_before_batch(self, prefixes):
        prefixes = np.asarray(prefixes)
        h = self.zero(prefixes.shape[0])
        for s in range(prefixes.shape[1]):
            h = rm_memory_step(self.r_model, prefixes[:, s], h, self.batch)
        return h


def make_memory_provider(kind, model, r_model, cfg):
    """The provider named by `cfg.memory_provider`: "policy" replays the anchor policy's GRU (for RMs that read
    the agent's memories), "rm" runs the RM's own GRU (for RMs with their own memories). Each RM must be
    analysed with the memories it was trained with."""
    own_memories = getattr(r_model.policy, 'own_memories', False)
    if kind == "policy":
        if own_memories:
            raise ValueError("This reward model has its own memories: analyse it with memory_provider='rm'")
        return PolicyMemoryProvider(model, cfg.policy_batch, cfg.stale_replay_atol)
    if kind == "rm":
        if not own_memories:
            raise ValueError("This reward model reads the agent's memories (it was trained without "
                             "--rm_own_memories): analyse it with memory_provider='policy'")
        return RMMemoryProvider(r_model, cfg.policy_batch)
    raise ValueError(f"unknown memory provider {kind!r}")


# --- Memory modes -----------------------------------------------------------------------------

def object_status(base_env, obj_id):
    """(position or CARRIED, (is_open, is_locked) for doors) of a tagged object; None if absent."""
    obj, pos = find_object_by_id(base_env, obj_id)
    return _status(obj, pos)


def _status(obj, pos):
    if obj is None:
        return None
    door = (bool(obj.is_open), bool(obj.is_locked)) if obj.type == "door" else None
    return pos, door


def _snapshot_object(snap, obj_id):
    """(obj, pos) of a tagged object inside a snapshot, read without restoring it."""
    grid = snap["grid"]
    for i, obj in enumerate(grid.grid):
        if obj is not None and getattr(obj, "xrm_id", None) == obj_id:
            return obj, (i % grid.width, i // grid.width)
    carrying = snap["carrying"]
    if carrying is not None and getattr(carrying, "xrm_id", None) == obj_id:
        return carrying, CARRIED
    return None, None


def retro_skip_reason(edit, episode, t, base_env=None):
    """Why `edit` can't be applied retroactively to the prefix of step t, or None if it can.

    Retro requires every object the edit touches to keep the same status (location, carried, door state)
    throughout the prefix as at the anchor, and every cell the edit writes into to be free of the agent
    and of any other object in every prefix frame. Reads the stored snapshots; the env is not touched
    (the argument is kept for call compatibility).
    """
    if not edit.supports_retro:
        return "retro_not_supported"
    edited = edit.edited_object_ids()
    anchor_status = {oid: _status(*_snapshot_object(episode.snapshots[t], oid)) for oid in edited}
    cells = [tuple(c) for c in edit.target_cells()]
    for s in range(t):
        snap = episode.snapshots[s]
        if any(_status(*_snapshot_object(snap, oid)) != status for oid, status in anchor_status.items()):
            return "retro_object_changed"
        for cell in cells:
            if tuple(snap["agent_pos"]) == cell:
                return "retro_target_had_agent"
            occupant = snap["grid"].get(*cell)
            if occupant is not None and getattr(occupant, "xrm_id", None) not in edited:
                return "retro_target_occupied"
    return None


def retro_prefix_obs(edit, episode, t, base_env, scene):
    """The prefix frames 0..t-1 with `edit` applied to each: (array (t, 3, 7, 7), None) or (None, skip_reason).
    Leaves base_env at the anchor state."""
    frames = []
    try:
        for s in range(t):
            restore_state(base_env, episode.snapshots[s])
            out = edit.render(base_env, scene, prefix_frame=True)
            if out.skip_reason is not None:
                return None, f"retro_prefix_invalid:{out.skip_reason}"
            frames.append(out.model_obs)
    finally:
        restore_state(base_env, episode.snapshots[t])
    return (np.stack(frames) if frames else np.zeros((0, 3, 7, 7), dtype=np.uint8)), None
