"""D1 obs/memory/interaction decomposition and the stale-retro gap."""
import pandas as pd

from tools.xplain_rm.semantic_ablation.phases import PHASES

SCALE_PREFIX = {"sigmoid": "r", "logit": "logit"}
DELTA_COLUMN = {"sigmoid": "delta_r", "logit": "delta_logit"}


def d1_effects(d1, scale="sigmoid"):
    """Per D1 row: obs effect, memory effect, interaction and total change (on the chosen scale).
    obs + memory == total exactly (up to float rounding); interaction is reported alongside."""
    p = SCALE_PREFIX[scale]
    aa, ba, ab, bb = (d1[f"{p}_{c}"].astype("float64") for c in ("A_hA", "B_hA", "A_hB", "B_hB"))
    out = d1.drop(columns=[c for c in d1.columns if c.startswith(("r_", "logit_"))]).copy()
    out["obs_effect"] = 0.5 * ((ba - aa) + (bb - ab))
    out["memory_effect"] = 0.5 * ((ab - aa) + (bb - ba))
    out["interaction"] = bb - ba - ab + aa
    out["total"] = bb - aa
    out["scale"] = scale
    return out


def transition_order(transitions):
    """Sort 'a->b' transition labels by (task index of a, task index of b)."""
    def key(t):
        a, b = t.split("->")
        return PHASES.index(a), PHASES.index(b)
    return sorted(set(transitions), key=key)


def stale_retro_pairs(results, scale="sigmoid"):
    """Rows present in both stale and retro mode, with their deltas side by side and the absolute gap.
    Retro's baseline is the stale one, so the gap is |r_hat(stale) - r_hat(retro)| on that scale."""
    col = DELTA_COLUMN[scale]
    keys = ["anchor_policy", "rm_seed", "anchor_id", "seed_split", "phase", "scenario_id", "edit_id", "action"]
    edits = results[results.edit_id != "none"]
    stale = edits[edits.mem_mode == "stale"][keys + [col]].rename(columns={col: "delta_stale"})
    retro = edits[edits.mem_mode == "retro"][keys + [col]].rename(columns={col: "delta_retro"})
    pairs = stale.merge(retro, on=keys)
    pairs["gap"] = (pairs.delta_stale.astype("float64") - pairs.delta_retro.astype("float64")).abs()
    return pairs


def stale_retro_gap(results, scale="sigmoid", by=("scenario_id", "phase", "seed_split")):
    """Mean |stale - retro| gap per group (action-averaged first, per anchor and edit)."""
    pairs = stale_retro_pairs(results, scale)
    if pairs.empty:
        return pd.DataFrame(columns=[*by, "stale_retro_gap", "n_pairs"])
    per_state = pairs.groupby(["anchor_policy", "rm_seed", "anchor_id", "edit_id", *by], dropna=False).gap.mean()
    per_state = per_state.reset_index()
    out = per_state.groupby(list(by), dropna=False).gap.agg(["mean", "size"]).reset_index()
    return out.rename(columns={"mean": "stale_retro_gap", "size": "n_pairs"})
