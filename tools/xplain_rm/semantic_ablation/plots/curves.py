"""Dose-response / ICE curves: thin per-anchor lines, thick mean with 95% bootstrap CI, disagreement panel on a shared x-axis.

Every function reads only results-table-shaped frames. Common options: `scale` ("sigmoid" / "logit"),
`seed_split` (default held-out), `exclude_saturated` (default keep), `action` (None: average over actions),
`mem_mode` (default stale). Aggregation across RM seeds is hierarchical (see analysis.aggregate); the CI is
drawn only where at least 5 anchors contribute, and empty inputs give an annotated empty figure.
"""
import matplotlib.pyplot as plt
import pandas as pd

from tools.xplain_rm.semantic_ablation.analysis.aggregate import (
    DELTA_COLUMN, MIN_N_FOR_CI, anchor_values, hierarchical_summary, ordered_phases, select_rows)
from tools.xplain_rm.semantic_ablation.plots.figure_data import FigureData, collecting, reduce_rows

SCALE_LABEL = {"sigmoid": "Δr̂ (sigmoid)", "logit": "Δ mean logit"}
CONTRAST_COLUMN = {"sigmoid": "contrast_r", "logit": "contrast_logit"}


def empty_figure(title, message="no data for this selection"):
    if collecting():
        return FigureData("empty", pd.DataFrame(), {"title": title})
    fig, ax = plt.subplots(figsize=(4, 2))
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9)
    return fig


def _facets(df, facet):
    if facet is None:
        return [None]
    return ordered_phases(df[facet]) if facet == "phase" else sorted(df[facet].dropna().unique())


MAX_FACET_COLUMNS = 4


def facet_grid(n_facets, panel_width, height, two_panels=True):
    """Figure with facets wrapped at MAX_FACET_COLUMNS columns; each facet gets a value panel and (optionally) a
    disagreement panel below it. Returns (fig, [(value_ax, lower_ax), ...]); unused axes are hidden."""
    ncols = min(n_facets, MAX_FACET_COLUMNS)
    nrows = -(-n_facets // ncols)
    per = 2 if two_panels else 1
    ratios = ([2.2, 1] if two_panels else [1]) * nrows
    fig, axes = plt.subplots(per * nrows, ncols, figsize=(panel_width * ncols + 0.8, height * nrows), squeeze=False,
                             gridspec_kw={"height_ratios": ratios})
    pairs = []
    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        top, low = axes[per * r, c], axes[per * r + per - 1, c]
        if i < n_facets:
            if two_panels:
                low.sharex(top)
            pairs.append((top, low))
        else:
            top.set_axis_off()
            low.set_axis_off()
    return fig, pairs


def seed_label(df):
    n = df.rm_seed.nunique() if "rm_seed" in df and len(df) else 0
    return "single-seed (anchor-level CI)" if n <= 1 else f"{n} RM seeds (seed-then-anchor bootstrap)"


def curve_plot(df, x, value, *, hue=None, facet="phase", title="", xlabel=None, ylabel=None,
               n_boot=1000, min_n=MIN_N_FOR_CI, max_anchor_lines=40, disagreement="disagreement"):
    """Generic figure from already-selected rows: per facet, a Δ panel over a disagreement panel. The rows are
    first reduced to anchor level (figure_data.reduce_rows); under figure_data.collect() that reduced
    FigureData is returned instead of a figure."""
    options = dict(x=x, value=value, hue=hue, facet=facet, title=title, xlabel=xlabel, ylabel=ylabel, n_boot=n_boot,
                   min_n=min_n, max_anchor_lines=max_anchor_lines, disagreement=disagreement)
    fd = FigureData("curve", reduce_rows(df, x, [value, disagreement], hue, facet), options)
    return fd if collecting() else draw_curves(fd.data, **options)


def draw_curves(df, x, value, *, hue=None, facet="phase", title="", xlabel=None, ylabel=None,
                n_boot=1000, min_n=MIN_N_FOR_CI, max_anchor_lines=40, disagreement="disagreement"):
    """Draw curve_plot's figure from its anchor-level frame."""
    facets = _facets(df, facet) if len(df) else []
    if not facets:
        return empty_figure(title)
    hue_levels = sorted(df[hue].dropna().unique(), key=str) if hue else [None]
    fig, panels = facet_grid(len(facets), 3.4, 5.4)
    for j, f in enumerate(facets):
        sub = df if f is None else df[df[facet] == f]
        ax, axd = panels[j]
        for k, level in enumerate(hue_levels):
            part = sub if level is None else sub[sub[hue] == level]
            if part.empty:
                continue
            color = f"C{k}"
            av = anchor_values(part, x, value)
            per_anchor = av.groupby(["anchor_id", x])[value].mean().reset_index()
            for i, (_, g) in enumerate(per_anchor.groupby("anchor_id")):
                if i >= max_anchor_lines:
                    break
                ax.plot(g[x].astype(float), g[value], color=color, alpha=0.15, lw=0.7)
            summ = hierarchical_summary(av, x, value, n_boot=n_boot, min_n=min_n)
            xs = summ[x].astype(float)
            ax.plot(xs, summ["mean"], color=color, lw=2.2, marker="o", ms=3,
                    label=f"{hue}={level}" if level is not None else None)
            ok = summ["lo"].notna().to_numpy()
            ax.fill_between(xs[ok], summ["lo"][ok], summ["hi"][ok], color=color, alpha=0.25, lw=0)
            dsumm = hierarchical_summary(anchor_values(part, x, disagreement), x, disagreement, n_boot=n_boot, min_n=min_n)
            axd.plot(dsumm[x].astype(float), dsumm["mean"], color=color, lw=1.5, marker="o", ms=2)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{f if f is not None else ''}\nn={sub.anchor_id.nunique()} anchors", fontsize=9)
        axd.set_xlabel(xlabel or x, fontsize=8)
        if j % MAX_FACET_COLUMNS == 0:
            ax.set_ylabel(ylabel or value, fontsize=8)
            axd.set_ylabel("disagreement\n(logit var)", fontsize=8)
        if hue and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="best")
    fig.suptitle(f"{title}  [{seed_label(df)}; CI only where n ≥ {min_n}]", fontsize=10)
    fig.tight_layout()
    return fig


def _results_rows(results, scenario_id, mem_mode, seed_split, exclude_saturated, action, **eq):
    rows = results[results.scenario_id == scenario_id]
    rows = rows[rows.mem_mode == mem_mode] if mem_mode is not None else rows
    for col, v in eq.items():
        rows = rows[rows[col] == v]
    return select_rows(rows, seed_split, exclude_saturated, action)


def plot_a1(results, obj="key", x="bfs_dist_agent_obj", scale="sigmoid", mem_mode="stale", seed_split="heldout",
            exclude_saturated=False, action=None, n_boot=1000):
    """A1: Δ vs a position descriptor of the moved object, in-view vs out-of-view lines, faceted by phase."""
    rows = _results_rows(results, "A1", mem_mode, seed_split, exclude_saturated, action, target_obj=obj)
    return curve_plot(rows, x, DELTA_COLUMN[scale], hue="in_view", title=f"A1 {obj} sweep ({mem_mode})",
                      ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_a2_forward(results, obj="key", scale="sigmoid", mem_mode="stale", seed_split="heldout",
                    exclude_saturated=False, action=None, n_boot=1000):
    """A2: Δ vs egocentric forward offset, at lateral offset 0."""
    rows = _results_rows(results, "A1", mem_mode, seed_split, exclude_saturated, action, target_obj=obj)
    rows = rows[rows.ego_lateral == 0]
    return curve_plot(rows, "ego_forward", DELTA_COLUMN[scale], title=f"A2 {obj}: Δ vs forward offset (lateral 0)",
                      ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_a2_lateral(results, obj="key", scale="sigmoid", mem_mode="stale", seed_split="heldout",
                    exclude_saturated=False, action=None, n_boot=1000):
    """A2: Δ vs egocentric lateral offset (right positive), one line per forward offset 1 and 2."""
    rows = _results_rows(results, "A1", mem_mode, seed_split, exclude_saturated, action, target_obj=obj)
    rows = rows[rows.ego_forward.isin([1, 2])]
    return curve_plot(rows, "ego_lateral", DELTA_COLUMN[scale], hue="ego_forward",
                      title=f"A2 {obj}: Δ vs lateral offset", ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_a3(results, scale="sigmoid", mem_mode="stale", seed_split="heldout", exclude_saturated=False, action=None,
            n_boot=1000):
    """A3: Δ vs the moved ball's distance to the blocking cell (phases where the ball is on the floor)."""
    rows = _results_rows(results, "A1", mem_mode, seed_split, exclude_saturated, action, target_obj="ball")
    return curve_plot(rows, "dist_to_blocking_cell", DELTA_COLUMN[scale], title="A3 ball vs blocking cell",
                      ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_a4(results, scale="sigmoid", mem_mode="stale", seed_split="heldout", exclude_saturated=False, action=None,
            n_boot=1000):
    """A4: goal sweep, one line per forced door state, against BFS distance to the goal."""
    rows = _results_rows(results, "A4", mem_mode, seed_split, exclude_saturated, action)
    return curve_plot(rows, "bfs_dist_agent_obj", DELTA_COLUMN[scale], hue="forced_door_state",
                      title="A4 goal × door", ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_contrast(view, scale="sigmoid", mem_mode="stale", seed_split="heldout", exclude_saturated=False, n_boot=1000):
    """C: an action contrast vs cells to the object, one line per split level (carrying / door state)."""
    if len(view) == 0:
        return empty_figure("C contrast")
    rows = view[view.mem_mode == mem_mode] if mem_mode is not None else view
    rows = select_rows(rows, seed_split, exclude_saturated)
    name = view.view.iloc[0]
    return curve_plot(rows, "dist", CONTRAST_COLUMN[scale], hue="split", title=f"C {name}",
                      xlabel="cells to object", ylabel=f"contrast ({scale})", n_boot=n_boot)


def plot_f1(results, scale="sigmoid", mem_mode="stale", seed_split="heldout", exclude_saturated=False, action=None,
            n_boot=1000):
    """F1: Δ vs the distractor's distance from the agent, one line per distractor type."""
    rows = _results_rows(results, "F1", mem_mode, seed_split, exclude_saturated, action)
    return curve_plot(rows, "bfs_dist_agent_obj", DELTA_COLUMN[scale], hue="distractor_type",
                      title="F1 distractors", xlabel="distractor cells from agent", ylabel=SCALE_LABEL[scale],
                      n_boot=n_boot)


__all__ = ["curve_plot", "draw_curves", "empty_figure", "plot_a1", "plot_a2_forward", "plot_a2_lateral", "plot_a3", "plot_a4",
           "plot_contrast", "plot_f1"]
