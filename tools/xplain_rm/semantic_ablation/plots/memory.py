"""Memory plots: D1 effect lines across phase transitions, mode overlays, stale-retro gap bars."""
import matplotlib.pyplot as plt
import pandas as pd

from tools.xplain_rm.semantic_ablation.analysis.aggregate import (
    DELTA_COLUMN, EXCLUDED_PHASES, MIN_N_FOR_CI, hierarchical_summary, select_rows)
from tools.xplain_rm.semantic_ablation.phases import PHASES
from tools.xplain_rm.semantic_ablation.analysis.memory import d1_effects, stale_retro_pairs, transition_order
from tools.xplain_rm.semantic_ablation.plots.curves import SCALE_LABEL, curve_plot, empty_figure, seed_label
from tools.xplain_rm.semantic_ablation.plots.figure_data import FigureData, collecting
from tools.xplain_rm.semantic_ablation.plots.summary import bar_plot

EFFECTS = ("obs_effect", "memory_effect", "interaction")


def plot_d1(d1, scale="sigmoid", seed_split="heldout", transitions="adjacent", n_boot=1000, min_n=MIN_N_FOR_CI):
    """D1: obs effect, memory effect and interaction across ordered phase transitions (mean ± CI; pairs are the
    units), action-averaged (left) and for the action taken at B (right). transitions="adjacent" keeps pairs whose
    phases are consecutive in task order (door_unlocked skipped), so the x-axis follows the task; "all" keeps every
    earlier->later pair."""
    if len(d1) == 0:
        return empty_figure("D1")
    eff = d1_effects(select_rows(d1, seed_split), scale)
    eff = eff[~eff.phase_a.eq("door_unlocked") & ~eff.phase_b.eq("door_unlocked")]
    if transitions == "adjacent":
        order = [p for p in PHASES if p not in EXCLUDED_PHASES]
        nxt = dict(zip(order, order[1:]))
        eff = eff[eff.phase_a.map(nxt) == eff.phase_b]
    if eff.empty:
        return empty_figure("D1")
    eff = eff.assign(anchor_id=eff.anchor_a + "|" + eff.anchor_b)          # a pair is the resampling unit
    panels = [("action-averaged", eff), ("action taken at B", eff[eff.action == eff.action_taken_b])]
    data = pd.concat([rows.groupby(["rm_seed", "anchor_id", "transition"])[list(EFFECTS)].mean().reset_index()
                      .assign(panel=label) for label, rows in panels], ignore_index=True)
    fd = FigureData("d1", data, dict(scale=scale, n_boot=n_boot, min_n=min_n))
    return fd if collecting() else draw_d1(data, **fd.options)


def draw_d1(data, scale="sigmoid", n_boot=1000, min_n=MIN_N_FOR_CI):
    """Draw plot_d1's figure from its per-pair frame (columns rm_seed, anchor_id, transition, panel, effects)."""
    order = transition_order(data.transition)
    fig, axes = plt.subplots(1, 2, figsize=(min(max(5, 1.1 * len(order)), 12) * 2, 4.4), sharey=True, squeeze=False)
    for ax, label in zip(axes[0], ("action-averaged", "action taken at B")):
        rows = data[data.panel == label]
        for k, name in enumerate(EFFECTS):
            summ = hierarchical_summary(rows, "transition", name, n_boot=n_boot, min_n=min_n)
            summ = summ.assign(pos=[order.index(t) for t in summ.transition]).sort_values("pos")    # task order
            pos = summ["pos"].to_numpy()
            ax.plot(pos, summ["mean"], marker="o", color=f"C{k}", label=name)
            ok = summ["lo"].notna().to_numpy()
            ax.fill_between(pos[ok], summ["lo"][ok], summ["hi"][ok], color=f"C{k}", alpha=0.2, lw=0)
        counts = rows.groupby("transition").anchor_id.nunique()
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{t}\n(n={counts.get(t, 0)})" for t in order], rotation=40, ha="right", fontsize=7)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(label, fontsize=9)
    axes[0, 0].set_ylabel(f"effect ({scale})")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"D1 obs × memory decomposition  [{seed_label(data)}; CI only where n ≥ {min_n} pairs]", fontsize=10)
    fig.tight_layout()
    return fig


def plot_mode_overlay(results, scenario_id="A1", obj="key", x="bfs_dist_agent_obj", scale="sigmoid",
                      seed_split="heldout", exclude_saturated=False, action=None, n_boot=1000):
    """D2: the same curve under zero, stale and retro memory, overlaid."""
    rows = results[(results.scenario_id == scenario_id)]
    if "target_obj" in rows and obj is not None:
        rows = rows[rows.target_obj == obj]
    rows = select_rows(rows, seed_split, exclude_saturated, action)
    return curve_plot(rows, x, DELTA_COLUMN[scale], hue="mem_mode", title=f"D2 {scenario_id} {obj or ''}: memory modes",
                      ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_stale_retro_gap(results, scale="sigmoid", seed_split="heldout", n_boot=1000):
    """D2 summary: mean |stale - retro| gap per scenario and phase."""
    pairs = stale_retro_pairs(select_rows(results, seed_split), scale)
    if pairs.empty:
        return empty_figure("D2 stale-retro gap")
    per_state = pairs.groupby(["rm_seed", "anchor_id", "edit_id", "scenario_id", "phase"]).gap.mean().reset_index()
    return bar_plot(per_state, "scenario_id", "gap", title="D2 mean |stale − retro| gap", ylabel=f"|gap| ({scale})",
                    n_boot=n_boot, disagreement=None)


__all__ = ["draw_d1", "plot_d1", "plot_mode_overlay", "plot_stale_retro_gap"]
