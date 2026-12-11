"""Roll out the frozen policy over seeded episodes, record per-step snapshots / observations / actions / memories, tag each step with its phase, sample anchors per phase with a fixed RNG, and cache episodes and anchors to disk."""
import glob
import hashlib
import json
import logging
import os
import pickle
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch as th

from tools.xplain_rm.common.env_utils import get_single_env, obs_img_to_model_input, snapshot_state
from tools.xplain_rm.common.model_loading import make_single_env
from tools.xplain_rm.semantic_ablation.memory import policy_step
from tools.xplain_rm.semantic_ablation.phases import PHASES, ball_on_blocking_cell, phase_of, scene_from_reset

log = logging.getLogger("tools.xplain_rm.semantic_ablation")

SEED_SPLITS = ("heldout", "rm_train", "rm_train_unverified")
CACHE_VERSION = 1


# --- Seeds -----------------------------------------------------------------------------------
# Trajectory generation (src/generate_trajectories.py via TrainingConfig.get_env) seeds episode
# env_id of run run_id with run_id*1000 + env_id*100 + trial, where trial is 0 unless
# lock_env_tries=False (and then small). Every seed of that scheme is congruent to trial mod 100.
# Held-out seeds are all congruent to 50..99 mod 100, so they cannot collide with it for any
# run_id / env_id and any trial < 50.

def heldout_seed(k):
    return (k // 50) * 100 + 50 + (k % 50)


def heldout_seeds(n):
    return [heldout_seed(k) for k in range(n)]


def rm_train_seeds(n, run_id):
    """The seeds trajectory generation used for run `run_id` (trial locked to 0, the default)."""
    return [run_id * 1000 + env_id * 100 for env_id in range(n)]


def reset_like_trajectory_generation(single_env, seed):
    """Trajectory generation seeds each env with reset(seed=...) and then the VecEnv resets it again
    without a seed, so the layout it actually plays is the *second* one drawn from that seed."""
    single_env.reset(seed=seed)
    img, _ = single_env.reset()
    return img


# --- RM-training layouts ----------------------------------------------------------------------
# Stored trajectories come in two namings: traj{run}_{env}_{trial}.npz (current generator) and
# traj{run:02}{index:03}.npz (an older one). The current generator's seed is run*1000 + env*100 (trial
# locked). For the older naming no rule is known; the reconstruction treats the index as env_id, and the
# verification below reports whether that reproduces the stored layouts.
TRAJ_CURRENT = re.compile(r"^traj(\d+)_(\d+)_(\d+)\.npz$")
TRAJ_OLDER = re.compile(r"^traj(\d{2})(\d{3})\.npz$")


def reconstructed_seed(filename):
    """(seed, naming) reconstructed from a stored trajectory's filename, or (None, "unknown")."""
    m = TRAJ_CURRENT.match(filename)
    if m:
        run, env_id, _trial = map(int, m.groups())
        return run * 1000 + env_id * 100, "current"
    m = TRAJ_OLDER.match(filename)
    if m:
        run, index = map(int, m.groups())
        return run * 1000 + index * 100, "older"
    return None, "unknown"


def verify_rm_train_layouts(traj_dirs, env_name):
    """Per directory: reconstruct each stored trajectory's layout from its filename and compare the first
    observation with the stored last_obs[0]. Returns (DataFrame per directory, set of reconstructed seeds)."""
    single_env = make_single_env(env_name)()
    rows, seeds = [], set()
    for directory in traj_dirs:
        files = sorted(glob.glob(os.path.join(directory, "*.npz")))
        matched, namings = 0, set()
        for path in files:
            seed, naming = reconstructed_seed(os.path.basename(path))
            namings.add(naming)
            if seed is None:
                continue
            seeds.add(seed)
            first = obs_img_to_model_input(reset_like_trajectory_generation(single_env, seed))[0]
            with np.load(path) as data:
                matched += int(np.array_equal(first, data["last_obs"][0]))
        rows.append({"traj_dir": directory, "naming": ",".join(sorted(namings)), "n_files": len(files),
                     "n_matched": matched, "match_rate": matched / len(files) if files else float("nan")})
    single_env.close()
    return pd.DataFrame(rows), seeds


def rm_train_layouts(cfg):
    """Seeds for the RM-training-layout split: the union of every seed directory's reconstructed layouts
    (first n_rm_train_episodes, sorted). The split is labelled "rm_train" only if every directory
    reproduces 100%, else "rm_train_unverified". Returns (seeds, label, verification DataFrame)."""
    if not cfg.rm_train_traj_dirs or cfg.n_rm_train_episodes == 0:
        return [], "rm_train", pd.DataFrame()
    verification, seeds = verify_rm_train_layouts(cfg.rm_train_traj_dirs, cfg.env_name)
    verified = len(verification) > 0 and (verification.match_rate == 1.0).all()
    label = "rm_train" if verified else "rm_train_unverified"
    if not verified:
        log.warning("RM-training layouts not reproduced (match rates %s); split labelled %s",
                    verification.match_rate.round(3).tolist(), label)
    return sorted(seeds)[:cfg.n_rm_train_episodes], label, verification


# --- Records ---------------------------------------------------------------------------------

@dataclass
class Episode:
    """One rollout. Step t holds the state *before* action t; its prefix is steps 0..t-1."""
    key: str
    seed: int
    seed_split: str
    policy_checkpoint: str
    scene: object
    snapshots: list
    raw_obs: np.ndarray        # (T, 7, 7, 3) uint8, MiniGrid [x, y, c]
    model_obs: np.ndarray      # (T, 3, 7, 7) uint8
    actions: np.ndarray        # (T,) int64
    policy_mem_in: np.ndarray  # (T, layers, dim) float32, memory entering step t
    phases: list
    ball_on_blocking_cell: np.ndarray  # (T,) bool
    rewards: np.ndarray        # (T,) float32
    terminated: bool

    @property
    def n_steps(self):
        return len(self.actions)


@dataclass(frozen=True)
class Anchor:
    anchor_id: str
    episode_key: str
    seed: int
    seed_split: str
    step: int
    phase: str
    action_taken: int
    ball_on_blocking_cell: bool
    anchor_policy: str = ""


def episode_key(seed_split, seed):
    return f"{seed_split}_{seed}"


# --- Rollouts --------------------------------------------------------------------------------

def _sample_action(probs, rng):
    """Inverse-CDF sample from one row of action probabilities with a numpy Generator (device-independent)."""
    p = probs.detach().cpu().numpy().astype(np.float64)
    cdf = np.cumsum(p / p.sum())
    return int(min(np.searchsorted(cdf, rng.random(), side="right"), len(p) - 1))


def rollout_episode(env, model, seed, seed_split, cfg, policy_checkpoint):
    """Play one episode with the policy, sampling actions stochastically from its distribution."""
    single_env = get_single_env(env)
    img = reset_like_trajectory_generation(single_env, seed)
    base_env = single_env.unwrapped
    scene = scene_from_reset(base_env)
    rng = np.random.default_rng([cfg.action_seed, seed])
    h = th.zeros((1, model.policy.gru_layers, model.policy.dim_policy_features), device=model.device)

    rec = {k: [] for k in ("snapshots", "raw_obs", "model_obs", "actions", "mems", "phases", "bob", "rewards")}
    terminated = False
    for _ in range(cfg.max_episode_steps):
        model_obs = obs_img_to_model_input(img)[0]
        probs, h_next = policy_step(model, model_obs[None], h, cfg.policy_batch)
        action = _sample_action(probs[0], rng)
        rec["snapshots"].append(snapshot_state(base_env))
        rec["raw_obs"].append(img)
        rec["model_obs"].append(model_obs)
        rec["actions"].append(action)
        rec["mems"].append(h[0].detach().cpu().numpy())
        rec["phases"].append(phase_of(base_env, scene))
        rec["bob"].append(ball_on_blocking_cell(base_env, scene))
        img, reward, terminated, truncated, _ = single_env.step(action)
        rec["rewards"].append(reward)
        h = h_next
        if terminated or truncated:
            break

    return Episode(
        key=episode_key(seed_split, seed), seed=seed, seed_split=seed_split,
        policy_checkpoint=policy_checkpoint, scene=scene, snapshots=rec["snapshots"],
        raw_obs=np.stack(rec["raw_obs"]).astype(np.uint8), model_obs=np.stack(rec["model_obs"]).astype(np.uint8),
        actions=np.array(rec["actions"], dtype=np.int64), policy_mem_in=np.stack(rec["mems"]).astype(np.float32),
        phases=rec["phases"], ball_on_blocking_cell=np.array(rec["bob"], dtype=bool),
        rewards=np.array(rec["rewards"], dtype=np.float32), terminated=bool(terminated),
    )


# --- Cache -----------------------------------------------------------------------------------

def _cache_dir(cfg, policy_checkpoint):
    stat = os.stat(policy_checkpoint)
    ident = json.dumps([os.path.abspath(policy_checkpoint), stat.st_size, cfg.env_name, cfg.max_episode_steps,
                        cfg.action_seed, cfg.policy_batch, CACHE_VERSION])
    return os.path.join(cfg.output_dir, "episode_cache", hashlib.sha1(ident.encode()).hexdigest()[:16])


class _CacheUnpickler(pickle.Unpickler):
    """Reads episodes cached before the package moved under tools/: they name its modules as xplain_rm.*"""

    def find_class(self, module, name):
        if module.startswith("xplain_rm."):
            module = "tools." + module
        return super().find_class(module, name)


def load_cached_episode(path):
    with open(path, "rb") as f:
        return _CacheUnpickler(f).load()


def _episode(cfg, env, model, seed, seed_split, policy_checkpoint):
    """One episode, from the disk cache if available."""
    path = os.path.join(_cache_dir(cfg, policy_checkpoint), f"{episode_key(seed_split, seed)}.pkl")
    if cfg.use_cache and os.path.exists(path):
        return load_cached_episode(path)
    episode = rollout_episode(env, model, seed, seed_split, cfg, os.path.abspath(policy_checkpoint))
    if cfg.use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(episode, f)
    return episode


def build_episodes(cfg, env, model, policy_checkpoint, rm_train=None):
    """The initial episodes: n_heldout_episodes held-out seeds plus the RM-training layouts
    `rm_train = (seeds, label)` (skipped if None). Returns {episode key: Episode}."""
    log.info("anchor rollouts use policy checkpoint %s", os.path.abspath(policy_checkpoint))
    plan = [("heldout", s) for s in heldout_seeds(cfg.n_heldout_episodes)]
    if rm_train is not None:
        seeds, label = rm_train
        plan += [(label, s) for s in seeds]
    episodes = {}
    for seed_split, seed in plan:
        episode = _episode(cfg, env, model, seed, seed_split, policy_checkpoint)
        episodes[episode.key] = episode
    return episodes


# --- Anchor sampling -------------------------------------------------------------------------

def sample_anchors(episode, per_phase, anchor_seed, anchor_policy="", phases=PHASES):
    """Up to `per_phase` steps of each phase in `phases`, drawn without replacement with an RNG fixed by
    (anchor_seed, seed, seed split), so the draw doesn't depend on which other episodes exist."""
    rng = np.random.default_rng([anchor_seed, episode.seed, SEED_SPLITS.index(episode.seed_split)])
    prefix = f"{anchor_policy}/" if anchor_policy else ""
    anchors = []
    for phase in PHASES:
        steps = [t for t, p in enumerate(episode.phases) if p == phase]
        if not steps:
            continue
        chosen = sorted(rng.choice(steps, size=min(per_phase, len(steps)), replace=False).tolist())
        if phase not in phases:
            continue    # drawn anyway, so the RNG stream doesn't depend on which phases are requested
        for t in chosen:
            anchors.append(Anchor(
                anchor_id=f"{prefix}{episode.key}_t{t}", episode_key=episode.key, seed=episode.seed,
                seed_split=episode.seed_split, step=t, phase=phase, action_taken=int(episode.actions[t]),
                ball_on_blocking_cell=bool(episode.ball_on_blocking_cell[t]), anchor_policy=anchor_policy))
    return anchors


def build_anchors(cfg, episodes, anchor_policy=""):
    anchors = []
    for episode in episodes.values():
        anchors.extend(sample_anchors(episode, cfg.anchors_per_phase_per_episode, cfg.anchor_seed, anchor_policy))
    return anchors


def _short_phases(anchors, cfg):
    counts = {p: 0 for p in PHASES}
    for a in anchors:
        if a.seed_split == "heldout":
            counts[a.phase] += 1
    return [p for p in PHASES if p not in cfg.topup_exempt_phases and counts[p] < cfg.min_anchors_per_phase]


def top_up(cfg, env, model, policy_checkpoint, episodes, anchors, anchor_policy=""):
    """Add held-out episodes until every non-exempt phase has min_anchors_per_phase held-out anchors, or the
    held-out episode budget runs out. Top-up episodes only contribute anchors to phases that are still short,
    so the abundant early phases don't grow. Returns (episodes, anchors, report dict)."""
    k = cfg.n_heldout_episodes
    short = _short_phases(anchors, cfg)
    while short and k < cfg.topup_episode_budget:
        episode = _episode(cfg, env, model, heldout_seed(k), "heldout", policy_checkpoint)
        new = sample_anchors(episode, cfg.anchors_per_phase_per_episode, cfg.anchor_seed, anchor_policy, phases=short)
        if new:
            episodes[episode.key] = episode
            anchors = anchors + new
        k += 1
        short = _short_phases(anchors, cfg)
    report = {"heldout_episodes_used": k, "initial_heldout_episodes": cfg.n_heldout_episodes,
              "topup_episodes": k - cfg.n_heldout_episodes, "episode_budget": cfg.topup_episode_budget,
              "budget_exhausted": bool(short), "phases_short": short,
              "min_anchors_per_phase": cfg.min_anchors_per_phase}
    if short:
        log.warning("top-up budget of %d held-out episodes ran out; phases below %d anchors: %s",
                    cfg.topup_episode_budget, cfg.min_anchors_per_phase, short)
    return episodes, anchors, report


def build_anchor_set(cfg, env, model, policy_spec):
    """Episodes, anchors and the anchor report for one anchor policy: initial held-out and RM-training-layout
    episodes, per-phase anchor sampling, then the late-phase top-up."""
    seeds, label, verification = rm_train_layouts(cfg)
    episodes = build_episodes(cfg, env, model, policy_spec.policy_checkpoint,
                              rm_train=(seeds, label) if seeds else None)
    anchors = build_anchors(cfg, episodes, policy_spec.anchor_policy)
    episodes, anchors, report = top_up(cfg, env, model, policy_spec.policy_checkpoint, episodes, anchors,
                                       policy_spec.anchor_policy)
    report["rm_train_label"] = label
    report["layout_verification"] = verification.to_dict("records")
    report["anchor_counts"] = anchors_frame(anchors).groupby(["phase", "seed_split"]).size().unstack(fill_value=0) \
        .reindex(PHASES, fill_value=0).to_dict()
    return episodes, anchors, report


def anchors_frame(anchors):
    return pd.DataFrame([a.__dict__ for a in anchors])


def phase_counts(episodes):
    """Steps per phase and seed split, over every step of every episode."""
    rows = [(e.seed_split, p) for e in episodes.values() for p in e.phases]
    return pd.DataFrame(rows, columns=["seed_split", "phase"]).value_counts().unstack(0, fill_value=0)
