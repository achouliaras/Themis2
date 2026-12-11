"""For each anchor x scenario x memory mode: build all edited frames, evaluate them in batches under torch.no_grad(), and append rows to the results table.

The loop is scenario-agnostic: it takes anchors, the edits to apply (a list, or a callable building
them from the anchor's state), memory modes, and one or more RMs. Edited frames, validity checks and
retro-edited prefix frames are built once per anchor; only memory recomputation and evaluation repeat
per RM, and memories are shared between RMs whose providers compute the same memory (`memory_key`).
For every mode the Δ baseline is the unedited anchor under the same mode, except retro, whose baseline
is the stale one.
"""
import json
import logging
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch as th

from tools.xplain_rm.common.env_utils import get_base_env, restore_state
from tools.xplain_rm.semantic_ablation.descriptors import DescriptorCache, state_descriptors
from tools.xplain_rm.semantic_ablation.edits import model_obs_of
from tools.xplain_rm.semantic_ablation.memory import retro_prefix_obs, retro_skip_reason
from tools.xplain_rm.semantic_ablation.results import results_from_frames, skips_frame, write_parquet

log = logging.getLogger("tools.xplain_rm.semantic_ablation")

BASELINE_EDIT_ID = "none"
BATCH_CHECK_FRAMES = 16


@dataclass
class RMBundle:
    """One RM under evaluation: its label, the memory provider feeding it, and its evaluator."""
    rm_seed: str
    provider: object
    evaluator: object


@dataclass
class RunOutput:
    results: object      # DataFrame, schema in results.result_columns
    skips: object        # DataFrame, schema in results.SKIP_COLUMNS
    seconds_per_anchor: dict


def _anchor_meta(anchor, anchor_policy):
    return {"anchor_policy": anchor_policy, "anchor_id": anchor.anchor_id, "seed": anchor.seed,
            "seed_split": anchor.seed_split, "episode_step": anchor.step, "phase": anchor.phase,
            "ball_on_blocking_cell": anchor.ball_on_blocking_cell, "action_taken": anchor.action_taken}


def _edit_meta(edit):
    if edit is None:
        return {"edit_id": BASELINE_EDIT_ID}
    return {"scenario_id": edit.scenario_id, "edit_id": edit.edit_id, "edit_kind": edit.kind,
            "edit_params_json": json.dumps(edit.spec(), sort_keys=True), **edit.params()}


# --- RM-independent work per anchor ------------------------------------------------------------

def _render_edits(edit_list, modes, base_env, scene):
    """Edited anchor frames; invalid edits are skipped for every mode."""
    cache, rendered, skips = DescriptorCache(), [], []
    for edit in edit_list:
        out = edit.render(base_env, scene, cache)
        if out.skip_reason is not None:
            skips.extend((edit, mode, out.skip_reason) for mode in modes)
        else:
            rendered.append((edit, out))
    return rendered, skips


def _retro_frames(rendered, anchor, episode, base_env):
    """Retro-edited prefix frames per valid edit, and (edit, reason) for invalid ones."""
    frames, skipped = {}, []
    for edit, _ in rendered:
        reason = retro_skip_reason(edit, episode, anchor.step, base_env)
        prefix = None
        if reason is None:
            prefix, reason = retro_prefix_obs(edit, episode, anchor.step, base_env, episode.scene)
        if reason is not None:
            skipped.append((edit, reason))
        else:
            frames[edit.edit_id] = prefix
    return frames, skipped


# --- Per-RM work -------------------------------------------------------------------------------

def _memories(anchor, episode, modes, provider, retro_frames, memory_cache):
    """zero / stale / retro memories for one provider, reusing `memory_cache` entries of an equivalent provider."""
    key, t = provider.memory_key, anchor.step
    mems = {}
    if "zero" in modes:
        mems["zero"] = provider.zero(1)
    if "stale" in modes or "retro" in modes:
        if (key, "stale") not in memory_cache:
            stale = provider.memory_before(episode.model_obs[:t])
            provider.check_stale(anchor.anchor_id, stale, episode.policy_mem_in[t])
            memory_cache[(key, "stale")] = stale
        mems["stale"] = memory_cache[(key, "stale")]
    retro = {}
    if "retro" in modes and retro_frames:
        missing = [eid for eid in retro_frames if (key, eid) not in memory_cache]
        if missing:
            h = provider.memory_before_batch(np.stack([retro_frames[eid] for eid in missing]))
            for i, eid in enumerate(missing):
                memory_cache[(key, eid)] = h[i:i + 1]
        retro = {eid: memory_cache[(key, eid)] for eid in retro_frames}
    return mems, retro


def _evaluate_jobs(jobs, evaluator):
    obs = np.stack([j["obs"] for j in jobs])
    mem = th.cat([j["mem"] for j in jobs])
    edited = [i for i, j in enumerate(jobs) if j["edit"] is not None][:BATCH_CHECK_FRAMES]
    check = edited if len(edited) >= 2 else list(range(len(jobs)))[:BATCH_CHECK_FRAMES]
    evaluator.startup_checks(obs[check], mem[check])
    return evaluator.evaluate(obs, mem)


def _job_frame(jobs, res, base_index, saturation):
    """Columnar rows: one metadata record per job expanded to one row per action."""
    n_actions = res.r_hat.shape[1]
    meta = pd.DataFrame([j["meta"] for j in jobs])
    frame = meta.loc[meta.index.repeat(n_actions)].reset_index(drop=True)
    base_r = res.r_hat[base_index]
    base_logit = res.mean_logit[base_index]
    frame["action"] = np.tile(np.arange(n_actions), len(jobs))
    frame["r_hat"] = res.r_hat.reshape(-1)
    frame["disagreement"] = res.disagreement.reshape(-1)
    frame["mean_logit"] = res.mean_logit.reshape(-1)
    frame["r_hat_base"] = base_r.reshape(-1)
    frame["mean_logit_base"] = base_logit.reshape(-1)
    frame["delta_r"] = res.r_hat.reshape(-1).astype(np.float64) - base_r.reshape(-1).astype(np.float64)
    frame["delta_logit"] = res.mean_logit.reshape(-1).astype(np.float64) - base_logit.reshape(-1).astype(np.float64)
    # An extreme baseline logit, measured on the sigmoid scale of the mean logit (r_hat itself is the unsquashed mean
    # logit, the reward RL receives, so delta_r equals delta_logit)
    base_p = 1.0 / (1.0 + np.exp(-base_logit.reshape(-1).astype(np.float64)))
    frame["baseline_saturated"] = (base_p < saturation[0]) | (base_p > saturation[1])
    members = res.member_logits.reshape(-1, res.member_logits.shape[-1])
    for k in range(members.shape[1]):
        frame[f"r_logit_{k}"] = members[:, k]
    return frame


def _rm_rows(anchor, episode, modes, rm, rendered, retro_frames, base_obs, base_desc, memory_cache,
             anchor_policy, saturation):
    mems, retro = _memories(anchor, episode, modes, rm.provider, retro_frames, memory_cache)
    anchor_meta = {**_anchor_meta(anchor, anchor_policy), "rm_seed": rm.rm_seed}
    base_keys = [k for k in ("zero", "stale") if k in mems]
    jobs = [{"edit": None, "obs": base_obs, "mem": mems[k], "base": k,
             "meta": {**anchor_meta, **_edit_meta(None), **base_desc, "mem_mode": k}} for k in base_keys]
    # retro's baseline rows repeat the stale baseline
    if "retro" in modes:
        jobs.append({"edit": None, "obs": base_obs, "mem": mems["stale"], "base": "stale",
                     "meta": {**anchor_meta, **_edit_meta(None), **base_desc, "mem_mode": "retro"}})
    for edit, out in rendered:
        meta = {**anchor_meta, **_edit_meta(edit), **out.descriptors}
        for mode in modes:
            if mode != "retro":
                jobs.append({"edit": edit, "obs": out.model_obs, "mem": mems[mode], "base": mode,
                             "meta": {**meta, "mem_mode": mode}})
            elif edit.edit_id in retro:
                jobs.append({"edit": edit, "obs": out.model_obs, "mem": retro[edit.edit_id], "base": "stale",
                             "meta": {**meta, "mem_mode": "retro"}})
    res = _evaluate_jobs(jobs, rm.evaluator)
    base_index = np.array([base_keys.index(j["base"]) for j in jobs])
    return _job_frame(jobs, res, base_index, saturation)


def run_anchor(anchor, episode, edits, modes, base_env, rms, anchor_policy="", saturation=(0.02, 0.98)):
    """Result frames (one per RM) and skip records for one anchor. Leaves base_env at the anchor state."""
    t, scene = anchor.step, episode.scene
    restore_state(base_env, episode.snapshots[t])
    base_obs = model_obs_of(base_env)
    if not np.array_equal(base_obs, episode.model_obs[t]):
        raise AssertionError(f"{anchor.anchor_id}: snapshot does not reproduce the recorded frame")
    base_desc = state_descriptors(base_env, scene)
    edit_list = list(edits(anchor, episode, base_env) if callable(edits) else edits)

    rendered, skips = _render_edits(edit_list, modes, base_env, scene)
    retro_frames = {}
    if "retro" in modes:
        retro_frames, retro_skips = _retro_frames(rendered, anchor, episode, base_env)
        skips.extend((edit, "retro", reason) for edit, reason in retro_skips)

    memory_cache = {}
    frames = [_rm_rows(anchor, episode, modes, rm, rendered, retro_frames, base_obs, base_desc, memory_cache,
                       anchor_policy, saturation) for rm in rms]
    skip_rows = [{"anchor_policy": anchor_policy, "anchor_id": anchor.anchor_id, "seed_split": anchor.seed_split,
                  "phase": anchor.phase, "scenario_id": edit.scenario_id, "edit_id": edit.edit_id,
                  "mem_mode": mode, "skip_reason": reason} for edit, mode, reason in skips]
    restore_state(base_env, episode.snapshots[t])
    return frames, skip_rows


def run(anchors, episodes, edits, memory_modes, env, rms, anchor_policy="", saturation=(0.02, 0.98)):
    """Evaluate `edits` at every anchor under every memory mode and every RM (a list of RMBundle)."""
    base_env = get_base_env(env)
    frames, skip_rows, seconds = [], [], {}
    for anchor in anchors:
        start = time.perf_counter()
        f, s = run_anchor(anchor, episodes[anchor.episode_key], edits, tuple(memory_modes), base_env, rms,
                          anchor_policy, saturation)
        seconds[anchor.anchor_id] = time.perf_counter() - start
        frames += f
        skip_rows += s
    n_members = rms[0].evaluator.n_members
    return RunOutput(results_from_frames(frames, n_members), skips_frame(skip_rows), seconds)


def run_metadata(cfg, checkpoints, rms=()):
    """Metadata stored with every table of a run."""
    return {"config": json.loads(cfg.to_json()), "checkpoints": checkpoints,
            "eval_batch_rows": cfg.eval_batch_rows, "policy_batch": cfg.policy_batch,
            "memory_provider": cfg.memory_provider,
            "raw_batch_max_abs_diff": {r.rm_seed: r.evaluator.raw_batch_max_abs_diff for r in rms}}


def save_run(output, cfg, checkpoints, rms=()):
    """Write results.parquet and skips.parquet under cfg.run_dir, with the run metadata."""
    os.makedirs(cfg.run_dir, exist_ok=True)
    metadata = run_metadata(cfg, checkpoints, rms)
    log.info("saving run to %s (checkpoints %s)", cfg.run_dir, checkpoints)
    write_parquet(output.results, os.path.join(cfg.run_dir, "results.parquet"), metadata)
    write_parquet(output.skips, os.path.join(cfg.run_dir, "skips.parquet"), metadata)
