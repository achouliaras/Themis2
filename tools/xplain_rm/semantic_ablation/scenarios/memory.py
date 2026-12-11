"""Scenario family D: obs x memory factorial over paired same-episode anchors (D1).

A pair (A, B) is two anchors of the same episode (same layout) where A comes earlier both in time and in
task order. For frames {A, B} x memories {h_A, h_B} the RM is evaluated for all actions. D2 (stale vs
retro vs zero) needs no scenario: it's the mem_mode column of every A/E/F row.

D1 cells don't fit the one-row-per-(anchor, edit) results table, so they get their own table (`d1.parquet`).
"""
import numpy as np
import pandas as pd
import torch as th

from tools.xplain_rm.semantic_ablation.phases import PHASES

CELLS = ("A_hA", "B_hA", "A_hB", "B_hB")      # frame_memory
D1_COLUMNS = ["anchor_policy", "rm_seed", "seed_split", "episode_key", "anchor_a", "anchor_b", "phase_a", "phase_b",
              "step_a", "step_b", "transition", "action", "action_taken_b"] \
    + [f"r_{c}" for c in CELLS] + [f"logit_{c}" for c in CELLS]


def d1_pairs(anchors):
    """(A, B) anchor pairs from the same episode with A earlier in time and in task order."""
    by_episode = {}
    for a in anchors:
        by_episode.setdefault(a.episode_key, []).append(a)
    pairs = []
    for group in by_episode.values():
        group = sorted(group, key=lambda a: a.step)
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if PHASES.index(a.phase) < PHASES.index(b.phase):
                    pairs.append((a, b))
    return pairs


def _stale(provider, anchor, episode, cache):
    key = (provider.memory_key, anchor.anchor_id)
    if key not in cache:
        h = provider.memory_before(episode.model_obs[:anchor.step])
        provider.check_stale(anchor.anchor_id, h, episode.policy_mem_in[anchor.step])
        cache[key] = h
    return cache[key]


def run_d1(anchors, episodes, rms, anchor_policy="", cache=None):
    """The D1 table: one row per (pair, RM, action) with r and mean logit for the four frame x memory cells.
    `cache` holds stale memories by provider; pass the same dict across calls to share them between RMs."""
    pairs = d1_pairs(anchors)
    if not pairs:
        return pd.DataFrame(columns=D1_COLUMNS)
    frames = []
    cache = {} if cache is None else cache
    for rm in rms:
        obs, mems = [], []
        for a, b in pairs:
            ep = episodes[a.episode_key]
            h_a, h_b = _stale(rm.provider, a, ep, cache), _stale(rm.provider, b, ep, cache)
            for frame_anchor, mem in ((a, h_a), (b, h_a), (a, h_b), (b, h_b)):      # CELLS order
                obs.append(ep.model_obs[frame_anchor.step])
                mems.append(mem)
        res = rm.evaluator.evaluate(np.stack(obs), th.cat(mems))
        n_actions = res.r_hat.shape[1]
        r = res.r_hat.reshape(len(pairs), 4, n_actions)
        logit = res.mean_logit.reshape(len(pairs), 4, n_actions)
        for i, (a, b) in enumerate(pairs):
            for act in range(n_actions):
                row = {"anchor_policy": anchor_policy, "rm_seed": rm.rm_seed, "seed_split": a.seed_split,
                       "episode_key": a.episode_key, "anchor_a": a.anchor_id, "anchor_b": b.anchor_id,
                       "phase_a": a.phase, "phase_b": b.phase, "step_a": a.step, "step_b": b.step,
                       "transition": f"{a.phase}->{b.phase}", "action": act, "action_taken_b": b.action_taken}
                row.update({f"r_{c}": float(r[i, k, act]) for k, c in enumerate(CELLS)})
                row.update({f"logit_{c}": float(logit[i, k, act]) for k, c in enumerate(CELLS)})
                frames.append(row)
    return pd.DataFrame(frames, columns=D1_COLUMNS)
