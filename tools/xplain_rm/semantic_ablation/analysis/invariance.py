"""Invariance scores: mean |delta_r| over the pooled std of delta_r across the A1 sweeps."""
import pandas as pd

DELTA_COLUMN = {"sigmoid": "delta_r", "logit": "delta_logit"}
POOL_KEYS = ["anchor_policy", "rm_seed", "mem_mode", "seed_split"]


def check_labels(results):
    """The invariance check each F row belongs to: F1:irrelevant, F1:confusable or F2 (None elsewhere)."""
    label = pd.Series(pd.NA, index=results.index, dtype="string")
    f1 = results.scenario_id == "F1"
    label[f1] = "F1:" + results.loc[f1, "distractor_type"].astype("string")
    label[results.scenario_id == "F2"] = "F2"
    return label


def pooled_a1_std(results, scale="sigmoid"):
    """Std of Δ over every A1 edit row, per (anchor policy, RM seed, memory mode, seed split)."""
    col = DELTA_COLUMN[scale]
    a1 = results[(results.scenario_id == "A1") & (results.edit_id != "none")]
    return a1.groupby(POOL_KEYS, dropna=False)[col].std().rename("pooled_a1_std").reset_index()


def invariance_scores(results, scale="sigmoid", by=("phase",), a1_std=None):
    """Mean |Δ| of each F check divided by the matching pooled A1 std, per check and group. Near 0 = invariant.
    Groups without an A1 std (or with a zero one) get NaN rather than a division by zero. `a1_std`: a
    pooled_a1_std frame to use instead of computing it from `results` (for F rows analysed without A1 rows)."""
    col = DELTA_COLUMN[scale]
    rows = results[(results.edit_id != "none") & results.scenario_id.isin(["F1", "F2"])].copy()
    if rows.empty:
        return pd.DataFrame(columns=["check", *POOL_KEYS, *by, "mean_abs_delta", "pooled_a1_std", "invariance_score"])
    rows["check"] = check_labels(rows)
    rows["abs_delta"] = rows[col].astype("float64").abs()
    grouped = rows.groupby(["check", *POOL_KEYS, *by], dropna=False).abs_delta.mean().rename("mean_abs_delta").reset_index()
    std = pooled_a1_std(results, scale) if a1_std is None else a1_std
    out = grouped.merge(std, on=POOL_KEYS, how="left")
    std = out.pooled_a1_std.where(out.pooled_a1_std > 0)
    out["invariance_score"] = out.mean_abs_delta / std
    return out
