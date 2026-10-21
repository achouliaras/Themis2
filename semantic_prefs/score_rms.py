"""Score saved reward models on the held-out synthetic pairs (the RM comparison of run_synth_rm.sh):

    python3 -m semantic_prefs.score_rms [--log_dir DIR] [--synth_dir DIR] [--groups G ...] [--seeds S ...]
                                        [--mode RM_TEST] [--out DIR]

Every run <log_dir>/MiniGrid-BlockedUnlockPickup-v0/PPO/<group>/<mode>/<seed> with a reward model
(reward_models/reward_model_*.zip) is scored; the default groups are the AEGIS_C_synth_* folders there (a folder whose
name names no rule is skipped with a warning), and a group's train rule is the one its name starts with
(AEGIS_C_synth_<rule>[_<setting>]; the plus_bfs rules, e.g. AEGIS_C_synth_single_plus_bfs, are rules of their own, not
a setting). The RM is loaded on CPU in eval mode, with the run's pretraining checkpoint as
its rl_policy. A clip's return R is the sum over its steps of r_hat(last_obs, action, memories), with the stored
last_policy_mems, or for an RM with its own memories the RM's GRU run over the clip from the episode start (as RL
queries it); a transition-aware RM (--rm_transition=1) also reads the stored next_obs, except after a success (the next
layout's reset observation), as in training. Per label file of the held-out pool
(synth_test_labels/<rule>, every rule present):
  accuracy   on the decisive pairs, P(B preferred) predicted by sign(R_B - R_A), equal returns 0.5: overall, on the
             length-decisive pairs, per category (SS/SF/FF), label reason, single type, number of differing events
             and memory (matched: the pairs whose clips carry the memories of the run seed's own agent, memory_seed ==
             seed, as in RL; foreign: another seed's, 9 in 10 of the pairs with 10 memory seeds; both clips of a pair
             share a layout, so a memory seed). Without own memories the RM is fed these stored memories, so matched
             is the RL setting; with own memories they are not used;
  bce        the training loss, BCE of sigmoid(R_B - R_A) against the labels (Equal 0.5), over every pair;
  equal_gap  mean |R_A - R_B| on the Equal pairs over that on the decisive pairs (0: the Equal pairs tie);
and the same on the RM's own train label file (split train: the fit, validation pairs included). From the run's
rm_train.csv (its last training; split train, metric training):
  training   kept_epoch, the epoch whose weights were saved (the trainer keeps the first with the lowest validation
             loss), epochs, kept_val_loss, kept_train_loss (at the kept epoch) and final_train_loss (at the last
             epoch). A kept epoch of 1 or 2 means a nearly untrained RM (on 100 pairs the trainer validates on 10).
On the held-out pool's family (tree) clips and fast clips (the single pair clips, cut at their event, are scored
through single's label file only):
  credit     per event (annotator.EVENTS, every occurrence, by re-annotation): the mean reward of the steps where it
             fires minus the mean reward of all steps; credit_next on the steps right after (the RM sees an event's
             result one step later); credit_z, credit_next_z in units of the pool's step-reward std. Milestones should
             be positive, penalties negative;
  return_z   the mean standardised return per variant, and spearman, the rank correlation of R with the clip score
             (all clips, failures only);
  filler_gap per failure variant, the mean reward of its idle steps after its behaviour (from filler_start) minus
             that of its steps before, in step-reward stds (filler_gap_z). Positive: idling in the state a clip
             reached pays more per step than reaching it, the pay RL agents loitered for (SPEC.md, Decisions log,
             2026-10-20 pair-first single).
The values are aggregated per group over its seeds (mean, std, 95% t interval, number of seeds) and printed next to the
shortcut baselines of synth_report.json (synth_report_plus_bfs.json for the plus_bfs files) for the same files. Outputs in --out (default <synth_dir>/rm_scores_synth, not
synth_*, which gen_synth_data.sh treats as its own outputs), rewritten by each call with only the runs it scored (so
restrict with --groups or --seeds only together with another --out; the cache makes rescoring everything cheap):
  scores.csv     one row per group, seed, split, file, metric, breakdown and key (value, n: pairs or steps)
  baselines.csv  the shortcut baselines of the same files (fit: the train file of a Bradley-Terry baseline)
  summary.json   the scored runs, the per-group aggregates and the baselines
  cache/         each run's per-step rewards per pool, reused while its reward model file is unchanged (md5)"""
import argparse
import datetime
import functools
import gc
import glob
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch as th
from scipy import stats

from semantic_prefs.annotator import EVENTS, MILESTONES, PENALTIES, replay
from semantic_prefs.behaviours import CONTRAST_TYPES, PLUS_CONTRAST_TYPES
from semantic_prefs.config import (ALL_RULES, ALL_VARIANTS, DEFAULT_GROUP_ROOT, FAST, PAIR_INDEX_BASE, VARIANTS,
                                   base_rule, is_plus_bfs)
from semantic_prefs.env import ENV_NAME, make_env
from semantic_prefs.pairing import CATEGORIES, LABEL_CSV, LABEL_DIRS, REASONS, REPORT_JSON, REPORTS, read_labels
from semantic_prefs.writer import CLIPS_CSV, DATA_DIRS, aggregate_dir, read_clips_csv, read_npz
from src.algo.buffers.preference_buffer import recorded_next_valid

DEFAULT_LOG_DIR = "./logs"
DEFAULT_SYNTH_DIR = aggregate_dir(DEFAULT_GROUP_ROOT)
DEFAULT_MODE = "RM_TEST"
OUT_NAME = "rm_scores_synth"  # not writer.PREFIX: generate_clips would count (and overwrite) it
GROUP_PREFIX = "AEGIS_C_synth_"
LABEL_P = dict(Left=0.0, Right=1.0, Equal=0.5)  # P(B preferred), as the trainer maps the labels
OBS_FREE = ("shorter", "success_then_shorter", "fewer_noops", "fewer_drops", "more_forwards")
BT = ("bt_actions", "bt_actions_inert")
ROW_KEYS = ("group", "train_rule", "seed", "split", "file", "metric", "breakdown", "key")
STEP_NUMBER = re.compile(r"_(\d+)\.zip$")
TRAIN_LOG = "rm_train.csv"  # the trainer's per-epoch log in the run dir (time/epochs, train/loss, val/loss)
TRAINING = ("kept_epoch", "epochs", "kept_val_loss", "kept_train_loss", "final_train_loss")


# --- runs -----------------------------------------------------------------------------------------------------------
@dataclass
class Run:
    group: str
    train_rule: str
    seed: int
    run_dir: str
    rm_path: str
    policy_path: str


def train_rule(group):
    """The rule a group's reward models trained on: the longest rule its name starts with after AEGIS_C_synth_."""
    if not group.startswith(GROUP_PREFIX):
        raise ValueError(f"group {group} is not {GROUP_PREFIX}<rule>[_<setting>]")
    rest = group[len(GROUP_PREFIX):]
    for rule in sorted(ALL_RULES, key=len, reverse=True):  # single_plus_bfs before single
        if rest == rule or rest.startswith(rule + "_"):
            return rule
    raise ValueError(f"group {group} names no rule of {ALL_RULES}")


def latest_step(pattern):
    """The file matching `pattern` with the highest step number in its name (never chosen by mtime), or None."""
    paths = [p for p in glob.glob(pattern) if STEP_NUMBER.search(p)]
    return max(paths, key=lambda p: int(STEP_NUMBER.search(p).group(1))) if paths else None


def names_rule(group):
    try:
        train_rule(group)
        return True
    except ValueError:
        return False


def find_runs(log_dir, groups=None, seeds=None, mode=DEFAULT_MODE, log=print):
    """The runs with a reward model, by group then seed (default groups: every AEGIS_C_synth_* folder with `mode`
    whose name names a rule; the others are skipped with a warning)."""
    base = os.path.join(log_dir, f"{ENV_NAME}", "PPO")
    if groups is None:
        found = sorted(g for g in (os.listdir(base) if os.path.isdir(base) else [])
                       if g.startswith(GROUP_PREFIX) and os.path.isdir(os.path.join(base, g, mode)))
        groups = [g for g in found if names_rule(g)]
        for g in sorted(set(found) - set(groups)):
            log(f"WARNING: skipping {g}: its name names no rule of {ALL_RULES} ({GROUP_PREFIX}<rule>[_<setting>])")
    runs = []
    for group in groups:
        rule, mode_dir = train_rule(group), os.path.join(base, group, mode)
        found = sorted(int(s) for s in os.listdir(mode_dir) if s.isdigit()) if os.path.isdir(mode_dir) else []
        for seed in (found if seeds is None else seeds):
            run_dir = os.path.join(mode_dir, str(seed))
            rm_path = latest_step(os.path.join(run_dir, "reward_models", "reward_model_*.zip"))
            if rm_path is None:
                continue
            policy_path = latest_step(os.path.join(run_dir, "pretrain_model_*.zip"))
            if policy_path is None:
                raise FileNotFoundError(f"no pretrain_model_*.zip in {run_dir} (the RM's rl_policy)")
            runs.append(Run(group, rule, seed, run_dir, rm_path, policy_path))
    return runs


def training_log(run_dir):
    """{TRAINING name: value} of the run's last reward model training in rm_train.csv (the rows from the last epoch
    1 on; the logger appends), or None without the log. The kept epoch is the first with the lowest validation loss, the
    one RewardModelTrainer.train restores."""
    path = os.path.join(run_dir, TRAIN_LOG)
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    starts = np.flatnonzero(df["time/epochs"].to_numpy() == 1)
    if not len(starts):
        return None
    df = df.iloc[starts[-1]:]
    val = df["val/loss"].to_numpy(float)
    kept = int(np.argmin(np.where(np.isnan(val), np.inf, val)))
    return dict(kept_epoch=int(df["time/epochs"].iloc[kept]), epochs=len(df), kept_val_loss=float(val[kept]),
                kept_train_loss=float(df["train/loss"].iloc[kept]), final_train_loss=float(df["train/loss"].iloc[-1]))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_rm(run, env):
    """The run's reward model network (MLPEnsemble) on CPU in eval mode, and its settings."""
    from xplain_rm.common.model_loading import load_policy, load_reward_model
    agent = load_policy(run.policy_path, env)
    r_model = load_reward_model(run.rm_path, env, agent.policy)
    rm = r_model.policy.cpu().eval()
    settings = dict(rm_init=getattr(r_model, "rm_init_from_rl", "none"), own_memories=bool(rm.own_memories),
                    transition=bool(getattr(rm, "transition", False)))
    del agent, r_model
    gc.collect()
    return rm, settings


# --- pools ----------------------------------------------------------------------------------------------------------
@dataclass
class Pool:
    split: str
    clips: pd.DataFrame  # the clips CSV (writer.read_clips_csv)
    obs: list            # per clip: last_obs (T, 3, 7, 7) uint8
    actions: list        # actions (T,) int64
    mems: list           # last_policy_mems (T, 1, 64) float32
    digest: str = ""     # SHA-256 of the clips' contents (the reward cache's key, with the RM's md5)
    next_obs: list = None    # next_obs (T, 3, 7, 7) uint8, read by transition-aware RMs only
    next_valid: list = None  # (T,) bool: next_obs[t] is step t's outcome (not after a success, see recorded_next_valid)

    @property
    def files(self):
        return list(self.clips["file"])

    @property
    def lengths(self):
        return np.array([len(a) for a in self.actions])


def pool_digest(obs, actions, mems):
    """SHA-256 over every clip's observations, actions and memories, in order: a regenerated clip with its name and
    length unchanged (e.g. a pair clip under another branch rule) changes it."""
    h = hashlib.sha256()
    for parts in zip(obs, actions, mems):
        for x in parts:
            h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def load_pool(synth_dir, split):
    clips = read_clips_csv(os.path.join(synth_dir, CLIPS_CSV[split]))
    arrays = [read_npz(os.path.join(synth_dir, DATA_DIRS[split], f"{f}.npz")) for f in clips["file"]]
    lengths = [len(a["actions"]) for a in arrays]
    if lengths != list(clips["length"]):
        raise ValueError(f"the {split} pool's npz lengths differ from {CLIPS_CSV[split]}")
    obs, actions, mems, next_obs = ([a[k] for a in arrays] for k in ("last_obs", "actions", "last_policy_mems",
                                                                     "next_obs"))
    next_valid = [recorded_next_valid(a["rewards"], a["dones"]) for a in arrays]
    # The digest leaves out next_obs, which follows from the rest (last_obs shifted, and the layout's reset)
    return Pool(split, clips, obs, actions, mems, pool_digest(obs, actions, mems), next_obs, next_valid)


def tree_subset(pool):
    """(the pool's family and fast clips as a Pool, their indices in `pool`): the pool metrics' clips."""
    keep = np.flatnonzero(pool.clips["clip_index"].to_numpy() < PAIR_INDEX_BASE)
    obs, actions, mems = ([part[i] for i in keep] for part in (pool.obs, pool.actions, pool.mems))
    next_obs, next_valid = ((None if part is None else [part[i] for i in keep]) for part in (pool.next_obs,
                                                                                            pool.next_valid))
    return Pool(pool.split, pool.clips.iloc[keep].reset_index(drop=True), obs, actions, mems,
                pool_digest(obs, actions, mems), next_obs, next_valid), keep


def pool_events(pool):
    """{event: (clip indices, steps)} of every occurrence, re-annotated by replaying each clip from its layout (the
    clips CSV keeps the first step only); the replay must reproduce the CSV's first steps and counts."""
    env, occurrences = make_env(), {e: ([], []) for e in EVENTS}
    for i, row in enumerate(pool.clips.to_dict("records")):
        ann, _, _ = replay(env, int(row["env_seed"]), pool.actions[i])
        for e in EVENTS:
            first = row[f"first_{e}"]
            if ann.counts.get(e, 0) != row[f"count_{e}"] or ann.first.get(e) != (None if pd.isna(first) else first):
                raise ValueError(f"replaying {row['file']} does not reproduce its {e} annotation")
        for t, events in enumerate(ann.events):
            for e in events:
                occurrences[e][0].append(i)
                occurrences[e][1].append(t)
    return {e: (np.array(c, dtype=int), np.array(t, dtype=int)) for e, (c, t) in occurrences.items()}


# --- rewards --------------------------------------------------------------------------------------------------------
def clip_rewards(rm, pool, batch_clips=64):
    """Per-step rewards of every clip (a list of float64 arrays), clips batched `batch_clips` at a time (in eval mode
    each step's reward does not depend on the batch). With own memories, the RM's GRU runs over each clip from zero
    memories (rm_memories_of_trajectories, as in training); otherwise the stored last_policy_mems are used. A
    transition-aware RM also reads the stored next_obs (not after a success, as in training)."""
    rewards = []
    with th.no_grad():
        for start in range(0, len(pool.actions), batch_clips):
            chunk = range(start, min(start + batch_clips, len(pool.actions)))
            lengths = [len(pool.actions[i]) for i in chunk]
            actions = th.as_tensor(np.concatenate([pool.actions[i] for i in chunk]), dtype=th.long)
            if rm.own_memories:
                padded = np.zeros((len(lengths), max(lengths)) + pool.obs[start].shape[1:], dtype=np.float32)
                valid = np.zeros((len(lengths), max(lengths)), dtype=bool)
                for j, i in enumerate(chunk):
                    padded[j, :lengths[j]] = pool.obs[i]
                    valid[j, :lengths[j]] = True
                padded, valid = th.as_tensor(padded), th.as_tensor(valid)
                mems = rm.rm_memories_of_trajectories(padded, valid)[valid]  # clip-major, as the concatenation
                obs = padded[valid]
            else:
                obs = th.as_tensor(np.concatenate([pool.obs[i] for i in chunk]), dtype=th.float32)
                mems = th.as_tensor(np.concatenate([pool.mems[i] for i in chunk]), dtype=th.float32)
            rm_next = {}
            if getattr(rm, "transition", False):
                rm_next = dict(next_obs=th.as_tensor(np.concatenate([pool.next_obs[i] for i in chunk]), dtype=th.float32),
                               next_valid=th.as_tensor(np.concatenate([pool.next_valid[i] for i in chunk])))
            r = rm.r_hat(obs, actions, mems, **rm_next).double().numpy()
            rewards.extend(np.split(r, np.cumsum(lengths)[:-1]))
    return rewards


def cached_rewards(path, rm_md5, pool, compute):
    """compute() (per-step rewards per clip), or the cached ones at `path` if they belong to the same reward model
    file and clips (names, lengths and contents: pool.digest)."""
    lengths = pool.lengths
    if os.path.isfile(path):
        with np.load(path) as z:
            if str(z["rm_md5"]) == rm_md5 and list(z["files"]) == pool.files and np.array_equal(z["lengths"], lengths) \
                    and "digest" in z.files and str(z["digest"]) == pool.digest:
                return np.split(z["rewards"], np.cumsum(lengths)[:-1])
    rewards = compute()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, rm_md5=rm_md5, files=np.array(pool.files), lengths=lengths, digest=pool.digest,
             rewards=np.concatenate(rewards))
    return rewards


# --- metrics --------------------------------------------------------------------------------------------------------
def pair_returns(labels, returns):
    """(R_A, R_B) of a label file's pairs, from {clip file: return} (or any other per-clip value)."""
    names = labels["filename"].str.removesuffix(".mp4").str.split("__")
    a, b = names.str[0], names.str[1]
    missing = sorted(set(a[~a.isin(returns)]) | set(b[~b.isin(returns)]))
    if missing:
        raise ValueError(f"{len(missing)} labelled clips are not in the pool, e.g. {missing[:3]}")
    return a.map(returns).to_numpy(float), b.map(returns).to_numpy(float)


def pair_memory_seeds(labels, clips):
    """The memory seed of each pair (both clips share a layout, so a memory seed), from the clips CSV."""
    seed_a, seed_b = pair_returns(labels, dict(zip(clips["file"], clips["memory_seed"])))
    if (seed_a != seed_b).any():
        raise ValueError("pairs whose clips carry different memory seeds")
    return seed_a.astype(int)


def pair_metrics(labels, r_a, r_b, matched=None):
    """[(metric, breakdown, key, value, n)] of a label file (module docstring); `matched` (per pair: its clips carry
    the run seed's memories) adds the memory breakdown."""
    y = labels["label"].map(LABEL_P).to_numpy(float)
    if np.isnan(y).any():
        raise ValueError("labels must be Left, Right or Equal")
    d = r_b - r_a
    decisive = labels["label"].to_numpy() != "Equal"
    correct = 1.0 - np.abs(0.5 * (1.0 + np.sign(d)) - y)
    bce = np.logaddexp(0.0, d) - y * d
    rows = []

    def add(metric, values, mask, breakdown, key=""):
        if mask.any():
            rows.append((metric, breakdown, key, float(values[mask].mean()), int(mask.sum())))

    def accuracy(mask, breakdown, key=""):
        add("accuracy", correct, mask & decisive, breakdown, key)

    every = np.ones(len(labels), dtype=bool)
    accuracy(every, "overall")
    accuracy(labels["length_a"].to_numpy() != labels["length_b"].to_numpy(), "length_decisive")
    for cat in CATEGORIES:
        accuracy(labels["category"].to_numpy() == cat, "category", cat)
    for reason in REASONS:
        accuracy(labels["reason"].to_numpy() == reason, "reason", reason)
    for t in PLUS_CONTRAST_TYPES:  # len: single_plus_bfs only
        accuracy(labels["type"].to_numpy() == t, "type", t)
    n_diff = labels["n_diff_events"].to_numpy()
    for k in sorted(set(n_diff.tolist())):
        accuracy(n_diff == k, "n_diff_events", str(k))
    if matched is not None:
        matched = np.asarray(matched, dtype=bool)
        accuracy(matched, "memory", "matched")
        accuracy(~matched, "memory", "foreign")
    add("bce", bce, every, "overall")
    for cat in CATEGORIES:
        add("bce", bce, labels["category"].to_numpy() == cat, "category", cat)
    if (~decisive).any() and decisive.any():
        gap = np.abs(d)
        rows.append(("equal_gap", "overall", "", float(gap[~decisive].mean() / gap[decisive].mean())
                     if gap[decisive].mean() > 0 else float("nan"), int((~decisive).sum())))
        types = labels["type"].to_numpy()
        for t in PLUS_CONTRAST_TYPES:  # single's control designs: their Equal pairs against the type's decisive ones
            eq, dec = (types == t) & ~decisive, (types == t) & decisive
            if eq.any() and dec.any():
                rows.append(("equal_gap", "type", t, float(gap[eq].mean() / gap[dec].mean())
                             if gap[dec].mean() > 0 else float("nan"), int(eq.sum())))
    return rows


def credit_metrics(rewards, events):
    """[(metric, breakdown, key, value, n)]: the step rewards of the pool and each event's credit (module
    docstring)."""
    lengths = np.array([len(r) for r in rewards])
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    flat = np.concatenate(rewards)
    mean, std = float(flat.mean()), float(flat.std())
    rows = [("step_reward", "mean", "", mean, len(flat)), ("step_reward", "std", "", std, len(flat))]
    for e in EVENTS:
        clips, steps = events[e]
        if not len(clips):
            continue
        at = offsets[clips] + steps
        nxt = at[steps + 1 < lengths[clips]] + 1
        for metric, idx in (("credit", at), ("credit_next", nxt)):
            if len(idx):
                credit = float(flat[idx].mean()) - mean
                rows.append((metric, "event", e, credit, len(idx)))
                rows.append((f"{metric}_z", "event", e, credit / std if std > 0 else float("nan"), len(idx)))
    return rows


def return_metrics(returns, clips):
    """[(metric, breakdown, key, value, n)]: the mean standardised return per variant, and the rank correlation of the
    return with the score."""
    std = returns.std()
    z = (returns - returns.mean()) / std if std > 0 else np.zeros_like(returns)
    variants, rows = clips["variant"].to_numpy(), []
    for v in ALL_VARIANTS:
        if (variants == v).any():
            rows.append(("return_z", "variant", v, float(z[variants == v].mean()), int((variants == v).sum())))
    score, failures = clips["score"].to_numpy(float), ~clips["success"].to_numpy(bool)
    for key, mask in (("all", np.ones(len(z), dtype=bool)), ("failures", failures)):
        if mask.sum() > 2 and len(set(score[mask])) > 1 and len(set(returns[mask])) > 1:  # else undefined
            rows.append(("spearman", "score", key, float(stats.spearmanr(returns[mask], score[mask])[0]),
                         int(mask.sum())))
    return rows


def filler_metrics(rewards, clips):
    """[(metric, breakdown, key, value, n)]: per failure variant with idle steps after its behaviour (filler_start
    within the clip), the mean reward of those steps minus that of its steps before, in the step-reward std of the
    clips given (filler_gap_z; module docstring)."""
    flat = np.concatenate(rewards)
    std = float(flat.std())
    rows = []
    starts = clips["filler_start"].to_numpy()
    for v in VARIANTS:
        idx = [i for i, (variant, f) in enumerate(zip(clips["variant"], starts))
               if variant == v and not pd.isna(f) and 0 < int(f) < len(rewards[i])]
        if not idx:
            continue
        after = np.concatenate([rewards[i][int(starts[i]):] for i in idx])
        before = np.concatenate([rewards[i][:int(starts[i])] for i in idx])
        gap = float(after.mean() - before.mean())
        rows.append(("filler_gap_z", "variant", v, gap / std if std > 0 else float("nan"), len(idx)))
    return rows


def score_run(run, rm, rm_md5, pools, events, labels, out_dir, batch_clips=64, log=print):
    """The score rows (ROW_KEYS + value, n) of one run: every test label file, the fit on its train file, its
    training log, and the test pool's credit, returns and filler gaps (on its family and fast clips: tree_subset;
    `events` from pool_events of those)."""
    rewards = {split: cached_rewards(os.path.join(out_dir, "cache", run.group, str(run.seed), f"{split}_rewards.npz"),
                                     rm_md5, pool, functools.partial(clip_rewards, rm, pool, batch_clips))
               for split, pool in pools.items()}
    returns = {split: np.array([r.sum() for r in rewards[split]]) for split in pools}
    rows = []

    def add(split, file, metrics):
        rows.extend((run.group, run.train_rule, run.seed, split, file, *m) for m in metrics)

    for (split, rule), df in labels.items():
        if split == "test" or rule == run.train_rule:
            matched = pair_memory_seeds(df, pools[split].clips) == run.seed
            add(split, rule, pair_metrics(df, *pair_returns(df, dict(zip(pools[split].files, returns[split]))),
                                          matched))
    training = training_log(run.run_dir)
    if training is not None:
        add("train", run.train_rule, [("training", name, "", float(training[name]), training["epochs"])
                                      for name in TRAINING])
    tree, keep = tree_subset(pools["test"])
    tree_rewards = [rewards["test"][i] for i in keep]
    add("test", "pool", credit_metrics(tree_rewards, events))
    add("test", "pool", return_metrics(returns["test"][keep], tree.clips))
    add("test", "pool", filler_metrics(tree_rewards, tree.clips))
    return rows


# --- aggregation and baselines --------------------------------------------------------------------------------------
def aggregate(scores):
    """Mean, std, 95% t interval half-width and number of seeds of every value over a group's seeds."""
    keys = [k for k in ROW_KEYS if k != "seed"]
    rows = []
    for key, g in scores.groupby(keys, sort=False):
        v = g["value"].to_numpy(float)
        n = len(v)
        std = float(v.std(ddof=1)) if n > 1 else float("nan")
        ci = float(stats.t.ppf(0.975, n - 1) * std / np.sqrt(n)) if n > 1 else float("nan")
        rows.append(dict(zip(keys, key), mean=float(v.mean()), std=std, ci95=ci, n_seeds=n,
                         n=int(g["n"].median())))
    return pd.DataFrame(rows)


def read_reports(synth_dir):
    """synth_report.json with the baselines of synth_report_plus_bfs.json merged in (if it exists): {"baselines":
    {rule: ...}} over every rule either report holds."""
    merged = {"baselines": {}}
    for name in REPORTS.values():
        path = os.path.join(synth_dir, name)
        if os.path.isfile(path):
            with open(path) as f:
                merged["baselines"].update(json.load(f)["baselines"])
    return merged


def baseline_rows(report, files):
    """The shortcut baselines of the reports (read_reports) on the test files `files`, as rows: the observation-free
    ones, the Bradley-Terry ones fitted on the file's own train file, and on `all` (all_plus_bfs) those fitted on each
    other rule of its group."""
    b, rows = report["baselines"], []

    def add(name, fit, file, entry):
        rows.append(dict(baseline=name, fit=fit, file=file, breakdown="overall", key="", value=entry["accuracy"],
                         n=entry["pairs"]))
        rows.append(dict(baseline=name, fit=fit, file=file, breakdown="length_decisive", key="",
                         value=entry["length_decisive"]["accuracy"], n=entry["length_decisive"]["pairs"]))
        for cat, c in entry["categories"].items():
            rows.append(dict(baseline=name, fit=fit, file=file, breakdown="category", key=cat, value=c["accuracy"],
                             n=c["pairs"]))

    for file in files:
        if file not in b:
            continue
        for name in OBS_FREE:
            add(name, "", file, b[file][name])
        for name in BT:
            add(name, file, file, b[file][name]["test"])
        if base_rule(file) == "all":  # baseline_report scored each rule's BT on its group's all file
            for rule in b:
                if rule != file and is_plus_bfs(rule) == is_plus_bfs(file):
                    for name in BT:
                        add(name, rule, file, b[rule][name]["all"])
    return pd.DataFrame(rows, columns=["baseline", "fit", "file", "breakdown", "key", "value", "n"])


# --- printing -------------------------------------------------------------------------------------------------------
def _short(group):
    return group[len(GROUP_PREFIX):]


def _fmt(mean, ci=float("nan")):
    if mean is None or pd.isna(mean):
        return "-"
    return f"{mean:.3f}" if pd.isna(ci) else f"{mean:.3f}±{ci:.3f}"


def _table(header, rows):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    return "\n".join([line(header), line(["-" * w for w in widths])] + [line(r) for r in rows])


def summary_tables(agg, baselines, scores=None):
    """The printed summary: the training (kept epochs, from `scores`), per test file the accuracy (mean ± 95% CI over
    seeds) with the baselines, the accuracy by memory, then the single types, the milestone credit and the returns per
    variant."""
    if agg.empty:
        return "no reward models scored"
    lookup = {tuple(r[k] for k in ("group", "split", "file", "metric", "breakdown", "key")): r
              for r in agg.to_dict("records")}
    groups = list(dict.fromkeys(agg["group"]))
    rule_of = dict(zip(agg["group"], agg["train_rule"]))
    cell = lambda g, split, file, metric, bd, key="": (lambda r: _fmt(r["mean"], r["ci95"]) if r else "-")(
        lookup.get((g, split, file, metric, bd, key)))
    parts = []
    if scores is not None:
        kept = scores[(scores["metric"] == "training") & (scores["breakdown"] == "kept_epoch")]
        if not kept.empty:
            rows = []
            for g in groups:
                k = kept.loc[kept["group"] == g, "value"].to_numpy(int)
                if len(k):
                    rows.append([_short(g), len(k), cell(g, "train", rule_of[g], "training", "kept_epoch"),
                                 f"{k.min()}-{k.max()}", int((k <= 2).sum()),
                                 cell(g, "train", rule_of[g], "training", "epochs")]
                                + [cell(g, "train", rule_of[g], "training", n) for n in TRAINING[2:]])
            parts.append("Training (rm_train.csv): the kept epoch has the lowest validation loss; kept at epoch 1-2 "
                         "means nearly untrained\n" + _table(["group", "seeds", "kept epoch", "min-max", "runs <=2",
                                                             "epochs", "val loss", "train loss", "final train"], rows))
    cols = [("overall", ""), ("length_decisive", "")] + [("category", c) for c in CATEGORIES]
    test_files = [f for f in ALL_RULES if f in set(agg.loc[agg["split"] == "test", "file"])]
    for file in test_files:
        n = next((r["n"] for k, r in lookup.items() if k[1:] == ("test", file, "accuracy", "overall", "")), "?")
        header = ["test " + file, "seeds", "acc", "len-dec", *CATEGORIES, "bce", "eq-gap", "fit (train acc)"]
        rows = []
        for g in groups:
            r = lookup.get((g, "test", file, "accuracy", "overall", ""))
            rows.append([_short(g), r["n_seeds"] if r else 0] + [cell(g, "test", file, "accuracy", *c) for c in cols]
                        + [cell(g, "test", file, "bce", "overall"), cell(g, "test", file, "equal_gap", "overall"),
                           cell(g, "train", rule_of[g], "accuracy", "overall")])
        bl = baselines[baselines["file"] == file]
        for (name, fit), b in bl.groupby(["baseline", "fit"], sort=False):
            vals = {(r["breakdown"], r["key"]): r["value"] for r in b.to_dict("records")}
            label = name if not fit else f"{name} (fit {fit})"
            rows.append([label, ""] + [_fmt(vals.get(c)) for c in cols] + ["", "", ""])
        parts.append(f"Held-out '{file}': accuracy on its {n} decisive pairs, mean±95% CI over seeds; then the "
                     f"shortcut baselines\n" + _table(header, rows))
    rows = []
    for g in groups:
        for file in test_files:
            if (g, "test", file, "accuracy", "memory", "matched") in lookup:
                rows.append([_short(g), file] + [cell(g, "test", file, "accuracy", "memory", k)
                                                 for k in ("matched", "foreign")])
    if rows:
        parts.append("Held-out accuracy by memory: matched (the clips carry the run seed's own agent's memories, as "
                     "in RL) / foreign\n" + _table(["group", "file", "matched", "foreign"], rows))
    for file, types in (("single", CONTRAST_TYPES), ("single_plus_bfs", PLUS_CONTRAST_TYPES)):
        if file in test_files:
            rows = [[_short(g)] + [cell(g, "test", file, "accuracy", "type", t) for t in types] for g in groups]
            parts.append(f"Held-out '{file}' accuracy per type\n" + _table(["group", *types], rows))
    rows = []
    for e in EVENTS:
        if any((g, "test", "pool", "credit_z", "event", e) in lookup for g in groups):
            kind = "+" if e in MILESTONES else ("-" if e in PENALTIES else " ")
            rows.append([f"{kind} {e}"] + [f"{cell(g, 'test', 'pool', 'credit_z', 'event', e)} / "
                                            f"{cell(g, 'test', 'pool', 'credit_next_z', 'event', e)}" for g in groups])
    parts.append("Milestone credit on the held-out pool's family and fast clips, in step-reward stds: at the event "
                 "step / the step after (+ milestone, - penalty)\n" + _table(["event", *map(_short, groups)], rows))
    rows = [[v] + [cell(g, "test", "pool", "return_z", "variant", v) for g in groups] for v in ALL_VARIANTS
            if v != FAST or any((g, "test", "pool", "return_z", "variant", v) in lookup for g in groups)]
    rows += [[f"spearman(R, score) {k}"] + [cell(g, "test", "pool", "spearman", "score", k) for g in groups]
             for k in ("all", "failures")]
    parts.append("Standardised return per variant on the held-out pool's family and fast clips\n"
                 + _table(["variant", *map(_short, groups)], rows))
    rows = [[v] + [cell(g, "test", "pool", "filler_gap_z", "variant", v) for g in groups] for v in VARIANTS
            if any((g, "test", "pool", "filler_gap_z", "variant", v) in lookup for g in groups)]
    if rows:
        parts.append("Idle steps after a failure's behaviour minus its steps before, in step-reward stds (positive: "
                     "idling in the state reached pays more, which RL agents can farm by loitering)\n"
                     + _table(["variant", *map(_short, groups)], rows))
    return "\n\n".join(parts)


# --- main -----------------------------------------------------------------------------------------------------------
def score(log_dir=DEFAULT_LOG_DIR, synth_dir=DEFAULT_SYNTH_DIR, groups=None, seeds=None, mode=DEFAULT_MODE, out=None,
          batch_clips=64, log=print, loader=None):
    """Score the runs and write the outputs (module docstring); returns (scores, aggregates, baselines). `loader(run,
    env)` returns (rm, settings) (default load_rm)."""
    out = out or os.path.join(synth_dir, OUT_NAME)
    runs = find_runs(log_dir, groups, seeds, mode, log)
    log(f"{len(runs)} reward models under {log_dir} ({mode}): "
        + ", ".join(f"{_short(g)} x{sum(r.group == g for r in runs)}" for g in dict.fromkeys(r.group for r in runs)))
    if not runs:
        return pd.DataFrame(columns=list(ROW_KEYS) + ["value", "n"]), pd.DataFrame(), pd.DataFrame()
    pools = {split: load_pool(synth_dir, split) for split in ("train", "test")}
    labels = {}
    for split in ("train", "test"):
        for rule in ALL_RULES:
            path = os.path.join(synth_dir, LABEL_DIRS[split], rule, LABEL_CSV)
            if os.path.isfile(path):
                labels[(split, rule)] = read_labels(path)
    events = pool_events(tree_subset(pools["test"])[0])
    loader = loader or load_rm
    env = None
    if loader is load_rm:
        from xplain_rm.common.model_loading import make_vec_env
        env = make_vec_env(ENV_NAME)
    rows, records = [], []
    for run in runs:
        rm_md5 = md5(run.rm_path)
        rm, settings = loader(run, env)
        rows += score_run(run, rm, rm_md5, pools, events, labels, out, batch_clips, log)
        records.append(dict(group=run.group, train_rule=run.train_rule, seed=run.seed, rm_path=run.rm_path,
                            rm_md5=rm_md5, policy_path=run.policy_path, **settings,
                            training=training_log(run.run_dir)))
        log(f"  scored {run.group} seed {run.seed} ({settings})")
        del rm
        gc.collect()
    scores = pd.DataFrame(rows, columns=list(ROW_KEYS) + ["value", "n"])
    agg = aggregate(scores)
    if not os.path.isfile(os.path.join(synth_dir, REPORT_JSON)):
        raise FileNotFoundError(os.path.join(synth_dir, REPORT_JSON))
    baselines = baseline_rows(read_reports(synth_dir), [rule for split, rule in labels if split == "test"])
    os.makedirs(out, exist_ok=True)
    scores.to_csv(os.path.join(out, "scores.csv"), index=False)
    baselines.to_csv(os.path.join(out, "baselines.csv"), index=False)
    summary = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), log_dir=log_dir,
                   synth_dir=synth_dir, mode=mode, runs=records,
                   groups={g: dict(train_rule=train_rule(g), seeds=sorted(r["seed"] for r in records
                                                                            if r["group"] == g),
                                   aggregates=json.loads(agg[agg["group"] == g].to_json(orient="records")))
                           for g in dict.fromkeys(r["group"] for r in records)},
                   baselines=json.loads(baselines.to_json(orient="records")))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log(summary_tables(agg, baselines, scores))
    early = [r for r in records if r["training"] and r["training"]["kept_epoch"] <= 2]
    if early:
        log(f"\nWARNING: {len(early)} of {len(records)} reward models kept the weights of epoch 1 or 2 (their lowest "
            f"validation loss), so they are nearly untrained: "
            + ", ".join(f"{_short(r['group'])} seed {r['seed']}" for r in early[:10]) + (" ..." if len(early) > 10 else ""))
    missing = [r for r in records if r["training"] is None]
    if missing:
        log(f"\n{len(missing)} reward models have no {TRAIN_LOG}: their kept epoch is unknown")
    log(f"\nscores.csv, baselines.csv and summary.json in {out}")
    return scores, agg, baselines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m semantic_prefs.score_rms", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log_dir", default=DEFAULT_LOG_DIR, help="the runs' log dir (default: %(default)s)")
    parser.add_argument("--synth_dir", default=DEFAULT_SYNTH_DIR,
                        help="the dataset's test/0 folder (pools, label files, report; default: %(default)s)")
    parser.add_argument("--groups", nargs="+", help=f"groups to score (default: every {GROUP_PREFIX}* group)")
    parser.add_argument("--seeds", nargs="+", type=int, help="seeds to score (default: every seed with an RM)")
    parser.add_argument("--mode", default=DEFAULT_MODE, help="the runs' group_name folder (default: %(default)s)")
    parser.add_argument("--out", help=f"output folder, rewritten with only the runs scored (default: "
                                      f"<synth_dir>/{OUT_NAME})")
    parser.add_argument("--batch_clips", type=int, default=64, help="clips per forward pass (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.groups:
        for g in args.groups:
            try:
                train_rule(g)
            except ValueError as e:
                parser.error(str(e))
    # The reward models are scored on CPU (set before torch initialises CUDA)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    log = functools.partial(print, flush=True)
    _, agg, _ = score(args.log_dir, args.synth_dir, args.groups, args.seeds, args.mode, args.out, args.batch_clips,
                      log)
    if agg.empty:
        sys.exit("score_rms: no reward models found")


if __name__ == "__main__":
    main()
