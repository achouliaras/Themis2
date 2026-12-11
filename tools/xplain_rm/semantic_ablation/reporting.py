"""Figures and summaries of a saved study: per RM seed, and aggregated across RM seeds.

`analyze_seed` loads one RM seed's rows scenario group by scenario group (never all at once), and writes
- plot_data/<rm_seed>/<figure>.parquet: every figure's anchor-level data (plots.figure_data),
- figures/<rm_seed>/<figure>.png (unless draw=False),
- summary/<rm_seed>.csv and summary/<rm_seed>_curves.parquet (the seed's curves for cross-seed agreement).
`aggregate` combines those files for any set of seeds (hierarchical seed-then-anchor bootstrap) into
figures/aggregate/<figure>.png and summary/aggregate.csv. It never reads result rows, so it is fast and light.
"""
import gc
import glob
import logging
import os
import warnings
from dataclasses import dataclass
from typing import Callable

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from tools.xplain_rm.semantic_ablation.analysis.contrasts import all_contrast_views
from tools.xplain_rm.semantic_ablation.analysis.invariance import pooled_a1_std
from tools.xplain_rm.semantic_ablation.analysis.summary import (
    aggregate_summaries, agreement_curves, summary_table, write_summary)
from tools.xplain_rm.semantic_ablation.plots import curves, figure_data, memory, summary
from tools.xplain_rm.semantic_ablation.study import load_d1, load_results
from tools.xplain_rm.semantic_ablation.results import read_parquet, results_frame

log = logging.getLogger("tools.xplain_rm.semantic_ablation")

AGGREGATE = "aggregate"


@dataclass(frozen=True)
class FigureSpec:
    name: str
    group: str                         # the scenario group whose rows it needs (see GROUPS); "each": every
    make: Callable                     # single-scenario group, the parts combined
    description: str = ""


def _res(ctx):
    return ctx["results"]


FIGURES = [
    FigureSpec("A1_key", "A1", lambda c: curves.plot_a1(_res(c), "key"), "A1: Δr̂ vs BFS distance to the moved key"),
    FigureSpec("A1_ball", "A1", lambda c: curves.plot_a1(_res(c), "ball"), "A1: moved ball"),
    FigureSpec("A1_goal", "A1", lambda c: curves.plot_a1(_res(c), "goal"), "A1: moved goal"),
    FigureSpec("A1_key_logit_unsaturated", "A1",
               lambda c: curves.plot_a1(_res(c), "key", scale="logit", exclude_saturated=True),
               "A1 key on the logit scale, saturated baselines excluded"),
    FigureSpec("A2_key_forward", "A1", lambda c: curves.plot_a2_forward(_res(c), "key"), "A2: forward offset"),
    FigureSpec("A2_key_lateral", "A1", lambda c: curves.plot_a2_lateral(_res(c), "key"), "A2: lateral offset"),
    FigureSpec("A2_key_bearing", "A1", lambda c: summary.plot_bearing(_res(c), "key"), "A2: bearing bars"),
    FigureSpec("A3_ball_blocking_cell", "A1", lambda c: curves.plot_a3(_res(c)), "A3: ball vs blocking cell"),
    FigureSpec("A4_goal_door", "A4", lambda c: curves.plot_a4(_res(c)), "A4: goal sweep x door state"),
    FigureSpec("C_pickup_vs_key", "C", lambda c: curves.plot_contrast(c["views"]["pickup_vs_key"])),
    FigureSpec("C_pickup_vs_ball", "C", lambda c: curves.plot_contrast(c["views"]["pickup_vs_ball"])),
    FigureSpec("C_toggle_vs_door", "C", lambda c: curves.plot_contrast(c["views"]["toggle_vs_door"])),
    FigureSpec("C_forward_vs_goal", "C", lambda c: curves.plot_contrast(c["views"]["forward_vs_goal"])),
    FigureSpec("C_front_pickup_vs_key", "C", lambda c: summary.plot_front_cell(c["views"]["pickup_vs_key"])),
    FigureSpec("C_front_pickup_vs_ball", "C", lambda c: summary.plot_front_cell(c["views"]["pickup_vs_ball"])),
    FigureSpec("C_front_toggle_vs_door", "C", lambda c: summary.plot_front_cell(c["views"]["toggle_vs_door"])),
    FigureSpec("C_front_forward_vs_goal", "C", lambda c: summary.plot_front_cell(c["views"]["forward_vs_goal"])),
    FigureSpec("C_front_drop_ball_on_blocking_cell", "C",
               lambda c: summary.plot_front_cell(c["views"]["drop_ball_on_blocking_cell"])),
    FigureSpec("D1_obs_memory", "D1", lambda c: memory.plot_d1(c["d1"]), "D1: obs x memory decomposition"),
    FigureSpec("D2_A1_key_memory_modes", "A1", lambda c: memory.plot_mode_overlay(_res(c), "A1", "key")),
    FigureSpec("D2_A4_memory_modes", "A4", lambda c: memory.plot_mode_overlay(_res(c), "A4", "goal")),
    FigureSpec("D2_stale_retro_gap", "each", lambda c: memory.plot_stale_retro_gap(_res(c))),
    FigureSpec("E1_key_color", "E1", lambda c: summary.plot_e1(_res(c))),
    FigureSpec("E2_channels_view", "E2", lambda c: summary.plot_e2(_res(c), scope="view")),
    FigureSpec("E2_channels_object", "E2", lambda c: summary.plot_e2(_res(c), scope="object")),
    FigureSpec("F1_distractors", "F1", lambda c: curves.plot_f1(_res(c))),
    FigureSpec("F2_ball_color", "F2", lambda c: summary.plot_f2(_res(c))),
]
FIGURE_NAMES = [f.name for f in FIGURES]

# Scenario groups, loaded one at a time. Single-scenario groups also feed the summary; C needs A1/A4/A5 together
# (A1 and A4 only in stale mode, the mode C plots use), and its A5 rows feed A5's summary.
SINGLE = ("A1", "A4", "E1", "E2", "F1", "F2")
C_COLUMNS = ["anchor_policy", "rm_seed", "anchor_id", "seed", "seed_split", "episode_step", "phase", "action_taken",
             "scenario_id", "edit_id", "mem_mode", "action", "r_hat", "mean_logit", "disagreement", "delta_r",
             "delta_logit", "baseline_saturated", "target_obj", "bfs_dist_agent_obj", "is_front_cell", "carrying",
             "door_state", "front_is_blocking_cell", "distractor_type"] + \
    [f"{o}_{f}" for o in ("key", "ball", "door", "goal") for f in ("bfs_dist_agent_obj", "is_front_cell")]


def _paths(run_dir, rm_seed=None):
    return {"plot_data": os.path.join(run_dir, "plot_data", rm_seed or ""),
            "figures": os.path.join(run_dir, "figures", rm_seed or ""),
            "summary": os.path.join(run_dir, "summary")}


def _collect(specs, ctx, parts):
    for spec in specs:
        with figure_data.collect():
            fd = spec.make(ctx)
        parts.setdefault(spec.name, []).append(fd)


def _scenario_skips(skips, scenarios):
    return skips[skips.scenario_id.isin(scenarios)].reset_index(drop=True)


def analyze_seed(run_dir, rm_seed, draw=True, n_boot=None, figures=None):
    """Figure data, figures and summary of one RM seed (see module docstring). Returns the summary table."""
    matplotlib.use("Agg")
    paths = _paths(run_dir, rm_seed)
    anchors = read_parquet(os.path.join(run_dir, "anchors.parquet"))[0]
    skips = read_parquet(os.path.join(run_dir, "skips.parquet"))[0]
    specs = [f for f in FIGURES if figures is None or f.name in figures]
    parts, tables, curve_parts, a1_std = {}, [], [], None

    for group in (*SINGLE, "C", "D1"):
        if group == "D1":
            d1 = load_d1(run_dir, [rm_seed])
            _collect([f for f in specs if f.group == "D1"], {"d1": d1}, parts)
            if len(d1):
                tables.append(summary_table(results_frame([], 0), skips.iloc[:0], d1, anchors))
            continue
        if group == "C":
            rows = pd.concat([load_results(run_dir, [rm_seed], ["A1", "A4"], columns=C_COLUMNS,
                                           filters=[("mem_mode", "=", "stale")], compact=True),
                              load_results(run_dir, [rm_seed], ["A5"], columns=C_COLUMNS, compact=True)],
                             ignore_index=True)
            if not len(rows):
                continue
            _collect([f for f in specs if f.group == "C"], {"views": all_contrast_views(rows)}, parts)
            a5 = rows[rows.scenario_id == "A5"]
            if len(a5):
                tables.append(summary_table(a5, _scenario_skips(skips, ["A5"]), pd.DataFrame(), anchors))
                curve_parts.append(agreement_curves(a5))
        else:
            rows = load_results(run_dir, [rm_seed], [group], compact=True)
            if not len(rows):
                continue
            if group == "A1":
                a1_std = {scale: pooled_a1_std(rows, scale) for scale in ("sigmoid", "logit")}
            _collect([f for f in specs if f.group in (group, "each")], {"results": rows}, parts)
            tables.append(summary_table(rows, _scenario_skips(skips, [group]), pd.DataFrame(), anchors, a1_std=a1_std))
            curve_parts.append(agreement_curves(rows))
        log.info("%s: %s analysed (%d rows)", rm_seed, group, len(rows))
        del rows
        gc.collect()

    os.makedirs(paths["summary"], exist_ok=True)
    with warnings.catch_warnings():     # all-NA columns (e.g. invariance scores outside F) are expected here
        warnings.simplefilter("ignore", FutureWarning)
        table = pd.concat([t for t in tables if len(t)], ignore_index=True)
    table = table.sort_values(["scenario", "scenario_id", "phase", "mem_mode", "seed_split"]).reset_index(drop=True)
    write_summary(table, os.path.join(paths["summary"], f"{rm_seed}.csv"))
    curves_frame = pd.concat(curve_parts, ignore_index=True) if curve_parts else pd.DataFrame()
    curves_frame.to_parquet(os.path.join(paths["summary"], f"{rm_seed}_curves.parquet"), index=False)

    for name, fds in parts.items():
        fd = figure_data.combine(fds)
        figure_data.save(fd, os.path.join(paths["plot_data"], f"{name}.parquet"))
        if draw:
            _draw_to_file(fd, os.path.join(paths["figures"], f"{name}.png"), n_boot)
    return table


def _draw_to_file(fd, path, n_boot=None):
    fig = figure_data.draw(fd, **({"n_boot": n_boot} if n_boot else {}))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def analyzed_seeds(run_dir):
    """RM seeds whose plot data exist."""
    root = os.path.join(run_dir, "plot_data")
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))) if os.path.isdir(root) else []


def aggregate_figure(run_dir, name, rm_seeds):
    """The FigureData of figure `name` combined over `rm_seeds` (seeds without that file are skipped)."""
    parts = [figure_data.load(p) for s in rm_seeds
             for p in [os.path.join(run_dir, "plot_data", s, f"{name}.parquet")] if os.path.exists(p)]
    return figure_data.combine(parts)


def aggregate_summary(run_dir, rm_seeds):
    tables = [pd.read_csv(os.path.join(run_dir, "summary", f"{s}.csv")) for s in rm_seeds]
    curve_frames = [pd.read_parquet(os.path.join(run_dir, "summary", f"{s}_curves.parquet")) for s in rm_seeds]
    curve_frames = [c for c in curve_frames if len(c)]
    return aggregate_summaries(tables, pd.concat(curve_frames, ignore_index=True) if curve_frames else None)


def aggregate(run_dir, rm_seeds=None, figures=None, n_boot=None, draw=True):
    """Aggregate figures (figures/aggregate/*.png) and summary (summary/aggregate.csv) over `rm_seeds` (default:
    every analysed seed). Returns (summary table, {figure name: png path})."""
    matplotlib.use("Agg")
    rm_seeds = list(rm_seeds) if rm_seeds is not None else analyzed_seeds(run_dir)
    if not rm_seeds:
        raise FileNotFoundError(f"no analysed seeds under {run_dir}/plot_data (run the analysis first)")
    table = aggregate_summary(run_dir, rm_seeds)
    write_summary(table, os.path.join(run_dir, "summary", f"{AGGREGATE}.csv"))
    pngs = {}
    for name in figures or FIGURE_NAMES:
        if draw:
            pngs[name] = _draw_to_file(aggregate_figure(run_dir, name, rm_seeds),
                                       os.path.join(run_dir, "figures", AGGREGATE, f"{name}.png"), n_boot)
    log.info("aggregate over %s written to %s", rm_seeds, run_dir)
    return table, pngs


def figure_files(run_dir, rm_seed=AGGREGATE):
    return sorted(glob.glob(os.path.join(run_dir, "figures", rm_seed, "*.png")))
