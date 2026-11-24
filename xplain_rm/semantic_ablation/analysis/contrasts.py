"""Scenario family C: per-action contrasts computed from A1/A5 rows (and A4 for the goal).

contrast_a(s) = x(s, a) - mean over a' != a of x(s, a'), for x = r_hat (sigmoid scale, `contrast_r`)
and x = mean_logit (logit scale, `contrast_logit`). A state s is one (anchor policy, RM seed, anchor,
scenario, edit, memory mode); its 7 contrasts sum to zero.
"""
import pandas as pd

ACTIONS = {"left": 0, "right": 1, "forward": 2, "pickup": 3, "drop": 4, "toggle": 5, "done": 6}
STATE_KEYS = ["anchor_policy", "rm_seed", "anchor_id", "scenario_id", "edit_id", "mem_mode"]
VIEW_COLUMNS = ["view", "source", "anchor_policy", "rm_seed", "anchor_id", "seed_split", "phase", "mem_mode",
                "baseline_saturated", "edit_id", "dist", "is_front", "split", "contrast_r", "contrast_logit",
                "disagreement"]

# name: (action, target object, split column, split values kept)
TARGET_VIEWS = {
    "pickup_vs_key": ("pickup", "key", "carrying", ("nothing", "ball")),     # ball in hand: pickup impossible
    "pickup_vs_ball": ("pickup", "ball", "carrying", ("nothing", "key")),    # key in hand: pickup impossible
    "toggle_vs_door": ("toggle", "door", "carrying", ("key", "nothing", "ball")),
    "forward_vs_goal": ("forward", "goal", "door_state", None),
}
VIEWS = tuple(TARGET_VIEWS) + ("drop_ball_on_blocking_cell",)


def add_action_contrasts(df):
    """Copy of `df` with contrast_r and contrast_logit columns (float64)."""
    out = df.copy()
    keys = [out[k] for k in STATE_KEYS]
    for value, name in (("r_hat", "contrast_r"), ("mean_logit", "contrast_logit")):
        x = out[value].astype("float64")          # sum in float64: float32 sums leave ~1e-7 residues
        grouped = x.groupby(keys, dropna=False)
        total, n = grouped.transform("sum"), grouped.transform("count")
        out[name] = x - (total - x) / (n - 1)
    return out


def _view_rows(rows, view, source, dist_col, front_col, split_col):
    frame = pd.DataFrame({
        "view": view, "source": source, "anchor_policy": rows.anchor_policy, "rm_seed": rows.rm_seed,
        "anchor_id": rows.anchor_id, "seed_split": rows.seed_split, "phase": rows.phase, "mem_mode": rows.mem_mode,
        "baseline_saturated": rows.baseline_saturated, "edit_id": rows.edit_id,
        "dist": rows[dist_col] if dist_col else pd.NA, "is_front": rows[front_col],
        "split": rows[split_col] if split_col else pd.NA,
        "contrast_r": rows.contrast_r, "contrast_logit": rows.contrast_logit, "disagreement": rows.disagreement,
    })
    return frame[VIEW_COLUMNS]


def contrast_view(df, view):
    """Tidy rows for one C analysis: the contrast of its action, with distance (`dist`, cells to the object),
    facing flag (`is_front`) and split column (`split`). `df` must carry the contrast columns."""
    if view == "drop_ball_on_blocking_cell":
        rows = df[(df.scenario_id == "A5") & (df.edit_id != "none") & (df.action == ACTIONS["drop"])
                  & (df.carrying == "ball")]
        return _view_rows(rows, view, "A5", None, "front_is_blocking_cell", None)
    action, target, split_col, keep = TARGET_VIEWS[view]
    rows = df[(df.action == ACTIONS[action]) & (df.edit_id != "none")]
    parts = []
    single = rows[rows.scenario_id.isin(["A1", "A4"]) & (rows.target_obj == target)]
    parts.append(_view_rows(single, view, single.scenario_id, "bfs_dist_agent_obj", "is_front_cell", split_col))
    pose = rows[(rows.scenario_id == "A5") & rows[f"{target}_bfs_dist_agent_obj"].notna()]
    parts.append(_view_rows(pose, view, "A5", f"{target}_bfs_dist_agent_obj", f"{target}_is_front_cell", split_col))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) \
        else pd.DataFrame(columns=VIEW_COLUMNS)
    if keep is not None:
        out = out[out.split.isin(keep)]
    return out.reset_index(drop=True)


def all_contrast_views(df):
    """{view name: tidy frame} for every C analysis (computes the contrasts once)."""
    with_contrasts = add_action_contrasts(df)
    return {view: contrast_view(with_contrasts, view) for view in VIEWS}
