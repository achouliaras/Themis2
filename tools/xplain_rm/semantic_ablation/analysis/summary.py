"""Summary table per scenario x phase x mem_mode x seed_split, including skip counts by reason.

Columns (both scales where a Δ is involved: `_r` sigmoid, `_logit` mean logit):
- n_anchors, n_edits, n_rm_seeds
- mean_delta_*, mean_abs_delta_*: action-averaged per (anchor, edit), then the mean of per-RM-seed means
- mean_delta_taken_*: the same for the action actually taken at the anchor
- mean_disagreement
- stale_retro_gap_*: mean |stale - retro| (repeated on every mem_mode row of its scenario x phase x seed_split)
- invariance_score_*: F rows only (F1 split into F1:irrelevant / F1:confusable)
- cross_seed_agreement: mean pairwise correlation of the per-seed mean Δ curves (NaN with one seed)
- skip_<reason>: skipped (anchor, edit) counts (F1 skips can't be attributed to a distractor type, so both F1 rows
  show the F1 totals)
- d1_obs_effect_*, d1_memory_effect_*, d1_interaction_*, n_pairs: D1 rows (phase = the "a->b" transition)
- door_unlocked_anchors: anchors in the door_unlocked phase, which the plots exclude
"""
import warnings

import pandas as pd

from tools.xplain_rm.semantic_ablation.analysis.aggregate import anchor_values, cross_seed_agreement, per_seed_curves
from tools.xplain_rm.semantic_ablation.analysis.invariance import check_labels, invariance_scores
from tools.xplain_rm.semantic_ablation.analysis.memory import d1_effects, stale_retro_gap

GROUP = ["scenario", "scenario_id", "phase", "mem_mode", "seed_split"]
SCALES = {"r": "delta_r", "logit": "delta_logit"}
AGREEMENT_X = {"A1": "bfs_dist_agent_obj", "A4": "bfs_dist_agent_obj", "F1": "bfs_dist_agent_obj",
               "E1": "color", "F2": "color", "E2": "channel"}     # others: per-edit curve


def _labelled(results):
    rows = results[results.edit_id != "none"].copy()
    labels = check_labels(rows)
    rows["scenario"] = labels.fillna(rows.scenario_id.astype("string"))
    return rows


def _seed_mean(frame, value, by):
    """Mean over RM seeds of the per-seed mean of `value`."""
    per_seed = frame.groupby([*by, "rm_seed"], dropna=False)[value].mean().reset_index()
    return per_seed.groupby(by, dropna=False)[value].mean()


def _delta_block(rows):
    state_keys = ["anchor_policy", "rm_seed", "anchor_id", "edit_id", *GROUP]
    x = rows.assign(**{f"abs_{c}": rows[c].astype("float64").abs() for c in SCALES.values()},
                    **{c: rows[c].astype("float64") for c in SCALES.values()})
    states = x.groupby(state_keys, dropna=False).agg(
        **{f"mean_delta_{k}": (c, "mean") for k, c in SCALES.items()},
        **{f"mean_abs_delta_{k}": (f"abs_{c}", "mean") for k, c in SCALES.items()},
        mean_disagreement=("disagreement", "mean")).reset_index()
    taken = x[x.action == x.action_taken].groupby(state_keys, dropna=False).agg(
        **{f"mean_delta_taken_{k}": (c, "mean") for k, c in SCALES.items()}).reset_index()
    states = states.merge(taken, on=state_keys, how="left")
    value_cols = [c for c in states.columns if c.startswith("mean_")]
    out = pd.concat([_seed_mean(states, c, GROUP) for c in value_cols], axis=1).reset_index()
    counts = states.groupby(GROUP, dropna=False).agg(n_anchors=("anchor_id", "nunique"), n_edits=("edit_id", "nunique"),
                                                     n_rm_seeds=("rm_seed", "nunique")).reset_index()
    return counts.merge(out, on=GROUP)


def agreement_curves(results):
    """Per GROUP key: each RM seed's mean Δr̂ curve over the scenario's agreement x (AGREEMENT_X; x as string).
    Small, so saved per seed and combined across seeds for the cross-seed agreement."""
    rows = _labelled(results) if len(results) else results
    out = []
    for key, g in rows.groupby(GROUP, dropna=False) if len(rows) else ():
        x = AGREEMENT_X.get(key[1], "edit_id")
        curves = per_seed_curves(anchor_values(g, x, "delta_r"), x, "delta_r")
        out.append(curves.rename(columns={x: "x"}).assign(x=lambda d: d.x.astype("string"),
                                                          **dict(zip(GROUP, key))))
    columns = [*GROUP, "rm_seed", "x", "delta_r"]
    return pd.concat(out, ignore_index=True)[columns] if out else pd.DataFrame(columns=columns)


def agreement_from_curves(curves):
    """cross_seed_agreement per GROUP key from (possibly several seeds') agreement_curves."""
    out = [{**dict(zip(GROUP, key)), "cross_seed_agreement": cross_seed_agreement(g, "x", "delta_r")}
           for key, g in curves.groupby(GROUP, dropna=False)] if len(curves) else []
    return pd.DataFrame(out, columns=[*GROUP, "cross_seed_agreement"])


def _agreement(rows):
    return agreement_from_curves(agreement_curves(rows))


def _gaps(results):
    labelled = _labelled(results)
    labelled["scenario_id"] = labelled["scenario"]           # compute the gap per scenario label
    parts = [stale_retro_gap(labelled, scale, by=("scenario_id", "phase", "seed_split"))
             .rename(columns={"scenario_id": "scenario", "stale_retro_gap": f"stale_retro_gap_{k}"})
             .drop(columns="n_pairs") for k, scale in (("r", "sigmoid"), ("logit", "logit"))]
    return parts[0].merge(parts[1], on=["scenario", "phase", "seed_split"], how="outer")


def _invariance(results, a1_std=None):
    parts = []
    for k, scale in (("r", "sigmoid"), ("logit", "logit")):
        scores = invariance_scores(results, scale, a1_std=None if a1_std is None else a1_std[scale])
        if scores.empty:
            continue
        per = _seed_mean(scores, "invariance_score", ["check", "phase", "mem_mode", "seed_split"])
        parts.append(per.rename(f"invariance_score_{k}"))
    if not parts:
        return pd.DataFrame(columns=["scenario", "phase", "mem_mode", "seed_split"])
    return pd.concat(parts, axis=1).reset_index().rename(columns={"check": "scenario"})


def _skips(skips):
    if len(skips) == 0:
        return pd.DataFrame(columns=["scenario_id", "phase", "mem_mode", "seed_split"])
    per_edit = skips.drop_duplicates(["anchor_policy", "anchor_id", "edit_id", "mem_mode", "skip_reason"])
    table = per_edit.groupby(["scenario_id", "phase", "mem_mode", "seed_split", "skip_reason"], dropna=False).size()
    table = table.unstack("skip_reason", fill_value=0)
    table.columns = [f"skip_{c}" for c in table.columns]
    return table.reset_index()


def _d1_rows(d1):
    if len(d1) == 0:
        return pd.DataFrame(columns=GROUP)
    frames = []
    for k, scale in (("r", "sigmoid"), ("logit", "logit")):
        eff = d1_effects(d1, scale)
        per_pair = eff.groupby(["rm_seed", "anchor_a", "anchor_b", "transition", "seed_split"])[
            ["obs_effect", "memory_effect", "interaction"]].mean().reset_index()
        cols = {c: _seed_mean(per_pair, c, ["transition", "seed_split"]).rename(f"d1_{c}_{k}")
                for c in ("obs_effect", "memory_effect", "interaction")}
        frames.append(pd.concat(cols.values(), axis=1))
    n_pairs = d1.drop_duplicates(["anchor_a", "anchor_b"]).groupby(["transition", "seed_split"]).size().rename("n_pairs")
    out = pd.concat([*frames, n_pairs], axis=1).reset_index().rename(columns={"transition": "phase"})
    out["scenario"], out["scenario_id"], out["mem_mode"] = "D1", "D1", "stale"
    return out


def summary_table(results, skips, d1, anchors, a1_std=None):
    """The summary DataFrame (see module docstring for columns). `a1_std`: {"sigmoid": frame, "logit": frame}
    of invariance.pooled_a1_std, for summarising F rows without the A1 rows in `results`."""
    rows = _labelled(results)
    table = _delta_block(rows) if len(rows) else pd.DataFrame(columns=GROUP)
    if len(rows):
        table = table.merge(_agreement(rows), on=GROUP, how="left")
        table = table.merge(_gaps(results), on=["scenario", "phase", "seed_split"], how="left")
        table = table.merge(_invariance(results, a1_std), on=["scenario", "phase", "mem_mode", "seed_split"], how="left")
    skip_table = _skips(skips)
    if len(skip_table):
        keys = ["scenario_id", "phase", "mem_mode", "seed_split"]
        only_skipped = skip_table.merge(table[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        only_skipped = only_skipped[only_skipped._merge == "left_only"][keys].assign(scenario=lambda d: d.scenario_id)
        table = pd.concat([table, only_skipped], ignore_index=True).merge(skip_table, on=keys, how="left")
    table = pd.concat([table, _d1_rows(d1)], ignore_index=True)
    door_unlocked = anchors[anchors.phase == "door_unlocked"].groupby("seed_split").size()
    table["door_unlocked_anchors"] = table.seed_split.map(door_unlocked).fillna(0).astype(int)
    skip_cols = [c for c in table.columns if c.startswith("skip_")]
    table[skip_cols] = table[skip_cols].fillna(0).astype(int)
    for col in ("n_anchors", "n_edits", "n_rm_seeds", "n_pairs"):
        if col in table:
            table[col] = table[col].astype("Int64")
    lead = [c for c in [*GROUP, "n_anchors", "n_edits", "n_rm_seeds"] if c in table]
    return table[lead + [c for c in table.columns if c not in lead]].sort_values(GROUP).reset_index(drop=True)


def write_summary(table, path):
    table.to_csv(path, index=False)
    return path


# Columns of per-seed summaries combined by aggregate_summaries: counts identical across seeds (anchors, edits,
# skips: nothing there depends on the RM) take the max, n_rm_seeds sums, cross_seed_agreement is recomputed
# from the seeds' curves, and every other number is a per-seed value averaged across seeds (the seed mean).
MAX_COLUMNS = ("n_anchors", "n_edits", "n_pairs", "door_unlocked_anchors")


def aggregate_summaries(tables, curves=None):
    """One summary from per-RM-seed summary tables (and their agreement_curves)."""
    with warnings.catch_warnings():     # all-NA columns are expected (see analyze_seed)
        warnings.simplefilter("ignore", FutureWarning)
        table = pd.concat([t for t in tables if len(t)], ignore_index=True)
    keys = [c for c in GROUP if c in table]
    table[keys] = table[keys].astype("object").where(table[keys].notna(), None)
    numeric = [c for c in table.columns if c not in keys and c != "cross_seed_agreement"]
    agg = {c: ("max" if (c in MAX_COLUMNS or c.startswith("skip_"))
               else (lambda v: v.sum(min_count=1)) if c == "n_rm_seeds" else "mean") for c in numeric}
    out = table.groupby(keys, dropna=False, sort=False).agg(agg).reset_index()
    if curves is not None and len(curves):
        curves = curves.copy()
        curves[keys] = curves[keys].astype("object").where(curves[keys].notna(), None)
        out = out.merge(agreement_from_curves(curves), on=keys, how="left")
    else:
        out["cross_seed_agreement"] = float("nan")
    for col in ("n_anchors", "n_edits", "n_rm_seeds", "n_pairs"):
        if col in out:
            out[col] = out[col].astype("Int64")
    lead = [c for c in [*GROUP, "n_anchors", "n_edits", "n_rm_seeds"] if c in out]
    ordered = lead + [c for c in tables[0].columns if c not in lead and c in out] + \
        [c for c in out.columns if c not in lead and c not in tables[0].columns]
    return out[ordered].sort_values(GROUP).reset_index(drop=True)


__all__ = ["agreement_curves", "aggregate_summaries", "summary_table", "write_summary"]
