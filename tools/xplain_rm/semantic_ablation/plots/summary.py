"""Summary tables and bar plots.

Bar plots share the curve plots' conventions: results-table input only, `scale`, `seed_split` (default
held-out), `exclude_saturated`, hierarchical aggregation over RM seeds, CI only where n >= 5 anchors,
disagreement underneath, and an annotated empty figure instead of a crash.
"""
import numpy as np

from tools.xplain_rm.semantic_ablation.analysis.aggregate import (
    DELTA_COLUMN, MIN_N_FOR_CI, anchor_values, hierarchical_summary, ordered_phases, select_rows)
from tools.xplain_rm.semantic_ablation.plots.curves import (
    CONTRAST_COLUMN, MAX_FACET_COLUMNS, SCALE_LABEL, empty_figure, facet_grid, seed_label)
from tools.xplain_rm.semantic_ablation.plots.figure_data import FigureData, collecting, reduce_rows


def bar_plot(df, category, value, *, hue=None, facet="phase", title="", ylabel=None, n_boot=1000,
             min_n=MIN_N_FOR_CI, disagreement="disagreement"):
    """Grouped bars of the hierarchical mean (95% CI where n >= min_n) per category x hue, faceted, with the
    disagreement underneath (`disagreement=None`: no lower panel). The rows are first reduced to anchor level
    (figure_data.reduce_rows); under figure_data.collect() that reduced FigureData is returned instead."""
    options = dict(category=category, value=value, hue=hue, facet=facet, title=title, ylabel=ylabel, n_boot=n_boot,
                   min_n=min_n, disagreement=disagreement)
    fd = FigureData("bar", reduce_rows(df, category, [value, disagreement], hue, facet), options)
    return fd if collecting() else draw_bars(fd.data, **options)


def draw_bars(df, category, value, *, hue=None, facet="phase", title="", ylabel=None, n_boot=1000,
              min_n=MIN_N_FOR_CI, disagreement="disagreement"):
    """Draw bar_plot's figure from its anchor-level frame."""
    if len(df) == 0:
        return empty_figure(title)
    facets = ([None] if facet is None else
              ordered_phases(df[facet]) if facet == "phase" else sorted(df[facet].dropna().unique()))
    if not facets:
        return empty_figure(title)
    categories = sorted(df[category].dropna().unique(), key=str)
    hues = sorted(df[hue].dropna().unique(), key=str) if hue else [None]
    width = 0.8 / len(hues)
    fig, panels = facet_grid(len(facets), max(3.2, 0.5 * len(categories) * len(hues)), 5.2 if disagreement else 3.6,
                             two_panels=bool(disagreement))
    for j, f in enumerate(facets):
        sub = df if f is None else df[df[facet] == f]
        ax, axd = panels[j]
        for k, level in enumerate(hues):
            part = sub if level is None else sub[sub[hue] == level]
            if part.empty:
                continue
            for col, a in ((value, ax), (disagreement, axd)) if disagreement else ((value, ax),):
                summ = hierarchical_summary(anchor_values(part, category, col), category, col, n_boot=n_boot, min_n=min_n)
                pos = np.array([categories.index(c) for c in summ[category]]) + (k - (len(hues) - 1) / 2) * width
                err = None
                if a is ax and summ["lo"].notna().any():
                    err = np.vstack([(summ["mean"] - summ["lo"]).fillna(0), (summ["hi"] - summ["mean"]).fillna(0)])
                a.bar(pos, summ["mean"], width=width, color=f"C{k}", yerr=err, capsize=2,
                      label=f"{hue}={level}" if (level is not None and a is ax) else None)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{f if f is not None else ''}\nn={sub.anchor_id.nunique()} anchors", fontsize=9)
        axd.set_xticks(range(len(categories)))
        axd.set_xticklabels([str(c) for c in categories], rotation=30, ha="right", fontsize=7)
        if j % MAX_FACET_COLUMNS == 0:
            ax.set_ylabel(ylabel or value, fontsize=8)
            if disagreement:
                axd.set_ylabel("disagreement", fontsize=8)
        if hue and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    fig.suptitle(f"{title}  [{seed_label(df)}; CI only where n ≥ {min_n}]", fontsize=10)
    fig.tight_layout()
    return fig


def _rows(results, scenario_id, mem_mode, seed_split, exclude_saturated, action):
    rows = results[results.scenario_id == scenario_id]
    rows = rows[rows.mem_mode == mem_mode] if mem_mode is not None else rows
    return select_rows(rows, seed_split, exclude_saturated, action)


def plot_bearing(results, obj="key", scale="sigmoid", mem_mode="stale", seed_split="heldout",
                 exclude_saturated=False, action=None, n_boot=1000):
    """A2 bearing bars: Δ by front / left / right / behind, for objects 1-2 cells away (Manhattan)."""
    rows = _rows(results, "A1", mem_mode, seed_split, exclude_saturated, action)
    rows = rows[(rows.target_obj == obj) & rows.manhattan_dist.isin([1, 2])]
    return bar_plot(rows, "bearing", DELTA_COLUMN[scale], title=f"A2 {obj}: bearing at distance 1-2",
                    ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_front_cell(view, scale="sigmoid", mem_mode="stale", seed_split="heldout", exclude_saturated=False, n_boot=1000):
    """C: an action contrast when the object is / isn't in the front cell, per split level."""
    if len(view) == 0:
        return empty_figure("C front cell")
    rows = select_rows(view[view.mem_mode == mem_mode], seed_split, exclude_saturated)
    return bar_plot(rows, "is_front", CONTRAST_COLUMN[scale], hue="split" if rows.split.notna().any() else None,
                    title=f"C {view.view.iloc[0]}: facing vs not", ylabel=f"contrast ({scale})", n_boot=n_boot)


def plot_e1(results, scale="sigmoid", mem_mode="stale", seed_split="heldout", exclude_saturated=False, action=None,
            n_boot=1000):
    """E1: Δ for key colours matching vs not matching the door, per phase."""
    rows = _rows(results, "E1", mem_mode, seed_split, exclude_saturated, action)
    return bar_plot(rows, "key_color_matches_door", DELTA_COLUMN[scale], title="E1 key colour",
                    ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_e2(results, scale="sigmoid", mem_mode="stale", seed_split="heldout", exclude_saturated=False, action=None,
            scope="view", n_boot=1000):
    """E2: Δ per knocked-out channel (constant vs permute), per phase, at one scope (view or object)."""
    rows = _rows(results, "E2", mem_mode, seed_split, exclude_saturated, action)
    rows = rows[rows.scope == scope]
    return bar_plot(rows, "channel", DELTA_COLUMN[scale], hue="knockout_type", title=f"E2 channel knockout ({scope})",
                    ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def plot_f2(results, scale="sigmoid", mem_mode="stale", seed_split="heldout", exclude_saturated=False, action=None,
            n_boot=1000):
    """F2: Δ from recolouring the ball, per phase (one bar group per phase)."""
    rows = _rows(results, "F2", mem_mode, seed_split, exclude_saturated, action)
    return bar_plot(rows, "phase", DELTA_COLUMN[scale], facet=None, title="F2 ball recolouring",
                    ylabel=SCALE_LABEL[scale], n_boot=n_boot)


def summary_style(table):
    """The summary table formatted for notebook display (floats rounded)."""
    return table.style.format(precision=4, na_rep="")
