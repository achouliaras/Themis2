"""Hierarchical aggregation shared by plots and the summary: per-anchor values -> per-RM-seed means -> the mean
across seeds, with a bootstrap that resamples seeds first and anchors within seeds. With a single seed it
falls back to an anchor-level bootstrap. Reads only results-table-shaped frames.
"""
import numpy as np
import pandas as pd

from tools.xplain_rm.semantic_ablation.phases import PHASES

EXCLUDED_PHASES = ("door_unlocked",)
DELTA_COLUMN = {"sigmoid": "delta_r", "logit": "delta_logit"}
MIN_N_FOR_CI = 5


def select_rows(df, seed_split="heldout", exclude_saturated=False, action=None, include_baselines=False):
    """Rows for plotting: one seed split, door_unlocked dropped, optionally saturated baselines dropped and one action kept."""
    rows = df
    if "edit_id" in rows and not include_baselines:
        rows = rows[rows.edit_id != "none"]
    if seed_split is not None and "seed_split" in rows:
        rows = rows[rows.seed_split == seed_split]
    if "phase" in rows:
        rows = rows[~rows.phase.isin(EXCLUDED_PHASES)]
    if exclude_saturated and "baseline_saturated" in rows:
        rows = rows[~rows.baseline_saturated.fillna(False).astype(bool)]
    if action is not None and "action" in rows:
        rows = rows[rows.action == action]
    return rows


def anchor_values(rows, x, value, groups=()):
    """Mean of `value` per (rm_seed, anchor, groups, x): averages over edits and actions sharing an x."""
    keys = ["rm_seed", "anchor_id", *groups, x]
    frame = rows[keys + [value]].dropna(subset=[x]).copy()
    frame[value] = frame[value].astype("float64")
    return frame.groupby(keys, dropna=False, observed=True)[value].mean().reset_index()


def _bootstrap(per_seed_values, n_boot, rng):
    """95% CI of the mean of seed means, resampling seeds and then anchors within each chosen seed (a seed drawn
    twice gets two independent anchor resamples). Vectorised over bootstrap samples."""
    values = list(per_seed_values.values())
    n_seeds = len(values)
    chosen = rng.integers(0, n_seeds, size=(n_boot, n_seeds)) if n_seeds > 1 else np.zeros((n_boot, 1), int)
    seed_means = np.empty(chosen.shape)
    for slot in range(chosen.shape[1]):
        for s, v in enumerate(values):
            boots = np.flatnonzero(chosen[:, slot] == s)
            if len(boots):
                seed_means[boots, slot] = v[rng.integers(0, len(v), size=(len(boots), len(v)))].mean(axis=1)
    return np.percentile(seed_means.mean(axis=1), [2.5, 97.5])


def hierarchical_summary(anchor_df, x, value, groups=(), n_boot=1000, seed=0, min_n=MIN_N_FOR_CI):
    """Per (groups, x): mean across seeds of per-seed anchor means, 95% CI (NaN where n_anchors < min_n),
    n_anchors and n_seeds."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, sub in anchor_df.groupby([*groups, x], dropna=False, observed=True, sort=True):
        per_seed = {s: g[value].to_numpy() for s, g in sub.groupby("rm_seed", observed=True)}
        n_anchors = sub.anchor_id.nunique()
        mean = float(np.mean([v.mean() for v in per_seed.values()]))
        lo, hi = _bootstrap(per_seed, n_boot, rng) if n_anchors >= min_n else (np.nan, np.nan)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip([*groups, x], key)), "mean": mean, "lo": lo, "hi": hi,
                     "n_anchors": n_anchors, "n_seeds": len(per_seed)})
    return pd.DataFrame(rows, columns=[*groups, x, "mean", "lo", "hi", "n_anchors", "n_seeds"])


def per_seed_curves(anchor_df, x, value, groups=()):
    """Per (rm_seed, groups, x): the mean over anchors (one curve per seed)."""
    return anchor_df.groupby(["rm_seed", *groups, x], dropna=False, observed=True)[value].mean().reset_index()


def cross_seed_agreement(anchor_df, x, value):
    """Mean pairwise Pearson correlation between the RM seeds' mean curves over x (NaN with < 2 seeds,
    < 2 shared x values, or a flat curve)."""
    curves = per_seed_curves(anchor_df, x, value).pivot(index=x, columns="rm_seed", values=value).dropna()
    seeds = list(curves.columns)
    if len(seeds) < 2 or len(curves) < 2:
        return np.nan
    corrs = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            a, b = curves[seeds[i]].to_numpy(), curves[seeds[j]].to_numpy()
            if a.std() == 0 or b.std() == 0:
                continue
            corrs.append(np.corrcoef(a, b)[0, 1])
    return float(np.mean(corrs)) if corrs else np.nan


def ordered_phases(phases):
    """Present phases in task order, door_unlocked excluded."""
    present = set(phases)
    return [p for p in PHASES if p in present and p not in EXCLUDED_PHASES]
