"""Single-anchor position heatmap: sweep one object over every free cell with the agent pose and
action held fixed, and return r_hat / disagreement as grid-shaped arrays (the original Tool 1)."""
import numpy as np
import torch as th
from stable_baselines3.common.utils import obs_as_tensor

from tools.xplain_rm.common.env_utils import (
    find_world_objects,
    free_floor_cells,
    get_base_env,
    obs_batch_to_model_input,
    restore_state,
    set_agent_state,
    snapshot_state,
    zero_mems,
)


def run_position_ablation(env, r_model, obj_type, agent_pos, agent_dir, fixed_action, last_mems=None):
    """Sweep `obj_type` ('Key'|'Ball'|'Goal') across every free cell, holding agent pos/dir and action fixed.

    The RM is recurrent, so `r_hat` needs a GRU memory state. Each candidate placement here is a
    synthetic, one-off frame (not a real step in a trajectory), so by default it's fed zeroed memory
    — i.e. "what would the RM say about this frame as the very first observation of an episode?".
    Pass a live GRU state via `last_mems=` for a mid-episode reading instead.

    Returns (reward heatmap [height,width], disagreement heatmap, reference frame).
    """
    base_env = get_base_env(env)
    snap = snapshot_state(base_env)
    try:
        objs = find_world_objects(base_env)
        assert obj_type in objs and len(objs[obj_type]) > 0, f"No {obj_type} found in this env instance"
        ox, oy = objs[obj_type][0]
        obj_ref = base_env.grid.get(ox, oy)

        set_agent_state(base_env, agent_pos, agent_dir)
        base_env.grid.set(ox, oy, None)
        candidates = [c for c in free_floor_cells(base_env) if c != tuple(agent_pos)]

        imgs = []
        for (x, y) in candidates:
            base_env.grid.set(x, y, obj_ref)
            imgs.append(base_env.gen_obs()['image'])
            base_env.grid.set(x, y, None)
        base_env.grid.set(ox, oy, obj_ref)

        device = r_model.device
        obs_tensor = obs_as_tensor(obs_batch_to_model_input(imgs), device)
        act_tensor = th.full((len(candidates),), fixed_action, dtype=th.int64, device=device)
        mems = zero_mems(r_model.policy, device, len(candidates)) if last_mems is None \
            else last_mems.repeat(len(candidates), 1, 1)

        with th.no_grad():
            r_vals, disagreement = r_model.policy.r_hat(obs_tensor, act_tensor, mems, get_disagreement=True)
        r_vals = r_vals.cpu().numpy()
        disagreement = disagreement.squeeze(-1).cpu().numpy()

        heatmap = np.full((base_env.height, base_env.width), np.nan)
        dis_heatmap = np.full((base_env.height, base_env.width), np.nan)
        for (x, y), v, d in zip(candidates, r_vals, disagreement):
            heatmap[y, x] = v
            dis_heatmap[y, x] = d

        frame = base_env.render()
    finally:
        restore_state(base_env, snap)
    return heatmap, dis_heatmap, frame
