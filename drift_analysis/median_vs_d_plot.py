"""Figure for median_vs_d.py: d, robust d and median/MAD per drifting run, median/MAD over all runs, the median gap
d - median/MAD, and the median detector "large median/MAD or small median gap" (section 5.5 of DRIFT_DETECTION.md).
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>  (writes figures/drifting_ablations/reward_rm_test_median_vs_d.png)."""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    m = runpy.run_path(f"{HERE}/median_vs_d.py")
fig_mod, data, runs, drifting, stable, fires, MCOMBO = (m[k] for k in ("fig", "data", "runs", "drifting", "stable",
                                                                       "fires", "MCOMBO"))
GREEN, ORANGE, LC, COHEN, PRE, TRAIL = (fig_mod[k] for k in ("GREEN", "ORANGE", "LEVEL_COLOURS", "COHEN", "PRE", "TRAIL"))
D_COL, RD_COL, MM_COL = "#222222", "#9b3fb5", "#c8901a"
fl = m["floors"]()
ts = runs[stable[0]]["ts"].to_numpy()
name = fig_mod["run_name"]


def fire(meas, k, lv):
    return runs[k].attrs.get((meas, lv)) if meas == "d" else fires[(meas, lv)][k]


# the single-measure detectors marked in the median-gap panel: (measure, marker)
DETECTORS = (("d", "o"), ("median_mad", "v"))

R = -(-len(drifting) // 3)   # rows of per-run panels, 3 per row
f = plt.figure(figsize=(13, 23 * (R + 3.45) / 6.45))
gs = f.add_gridspec(R + 3, 3, height_ratios=[1] * R + [1.15, 1.15, 1.15], hspace=0.42, wspace=0.18)
for j, k in enumerate(drifting):
    ax = f.add_subplot(gs[j // 3, j % 3])
    r, o = runs[k], data[k]
    for lv in ("medium", "large"):
        ax.axhline(COHEN[lv], color=LC[lv], linestyle="--", linewidth=1)
    ax.axhline(0, color="#cccccc", linewidth=0.8)
    ax.plot(r["ts"], o["d"], color=D_COL, linewidth=1.4)
    ax.plot(r["ts"], o["robust_d"], color=RD_COL, linewidth=1.2, alpha=0.6)
    ax.plot(r["ts"], o["median_mad"], color=MM_COL, linewidth=1.4)
    ax.axvline(r["ts"].iloc[r.attrs["onset"]], color="black", linestyle=(0, (1, 2)), linewidth=1.1)
    ax.axvline(r["ts"].iloc[r.attrs["confirmed"]], color=ORANGE, linestyle="--", linewidth=1.3)
    ax.set_title(name(k), fontsize=11)
    ax.set_ylim(-0.6, 2.2)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    ax.tick_params(labelsize=9)
    if j % 3 == 0:
        ax.set_ylabel("effect, in baseline sds", fontsize=10)


def band(ax, col, ylabel, title):
    w = pd.DataFrame({k: data[k][col].to_numpy() for k in stable}, index=ts)
    ax.plot(ts, w.median(axis=1), color=GREEN, linewidth=2.2, zorder=3)
    ax.fill_between(ts, w.min(axis=1), w.max(axis=1), color=GREEN, alpha=0.10, linewidth=0)
    ax.fill_between(ts, w.quantile(0.25, axis=1), w.quantile(0.75, axis=1), color=GREEN, alpha=0.22, linewidth=0)
    for k in drifting:
        r, y = runs[k], data[k][col]
        ax.plot(r["ts"], y, color=ORANGE, linewidth=1.0, alpha=0.9, zorder=4)
        for at, mk, c, s in (("onset", "D", "black", 5), ("confirmed", "X", ORANGE, 7)):
            i = r.attrs[at]
            ax.plot(r["ts"].iloc[i], y.iloc[i], mk, color=c, markersize=s, markeredgecolor="white",
                    markeredgewidth=0.7, zorder=6)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    margin = 0.01 * (ts[-1] - PRE)
    ax.set_xlim(PRE - margin, ts[-1] + margin)


ax = f.add_subplot(gs[R, :])
band(ax, "median_mad", "median shift / MAD\n(baseline sds)",
     "Median/MAD: the shift of the median in units of 1.4826 × MAD of the baseline, with Cohen's levels")
ax.axhline(0, color="#555555", linewidth=0.8)
for lv in ("small", "medium", "large"):
    for side in (COHEN[lv], -COHEN[lv]):
        ax.axhline(side, color=LC[lv], linestyle="--", linewidth=1.1)
for k in drifting:
    r, y = runs[k], data[k]["median_mad"]
    for lv in ("medium", "large"):
        if (i := fire("median_mad", k, lv)) is not None:
            ax.plot(r["ts"].iloc[i], y.iloc[i], "v", markersize=6.5, zorder=5, color=LC[lv], markeredgecolor="white",
                    markeredgewidth=0.7)

ax = f.add_subplot(gs[R + 1, :])
band(ax, "median_gap", "median gap\nd − median/MAD",
     "d against median/MAD: the mean's shift minus the median's, plus a units term (negative = the median runs ahead)")
floor = 2 * fl["median_gap"] / np.sqrt(TRAIL)
ax.axhspan(-floor, floor, color="#777777", alpha=0.25, linewidth=0, zorder=1)
ax.axhline(0, color="#555555", linewidth=0.8)
for side in (MCOMBO["median_gap"], -MCOMBO["median_gap"]):
    ax.axhline(side, color=LC["small"], linestyle="--", linewidth=1.1)
for k in drifting:
    r, y = runs[k], data[k]["median_gap"]
    for meas, mk in DETECTORS:
        for lv in ("medium", "large"):
            if (i := fire(meas, k, lv)) is not None:
                ax.plot(r["ts"].iloc[i], y.iloc[i], mk, markersize=6.5, zorder=5, color=LC[lv],
                        markeredgecolor="white", markeredgewidth=0.7)

ax = f.add_subplot(gs[R + 2, :])
band(ax, "mcombo", "median detector\nmax(|median/MAD| / 0.8, |gap| / 0.2)",
     "Median detector: fires when |median/MAD| > 0.8 (large) or |d − median/MAD| > 0.2 (small), i.e. above 1")
ax.axhline(1, color=LC["large"], linestyle="--", linewidth=1.1)
for k in drifting:
    r, c = runs[k], data[k]["mcombo"].to_numpy()
    if len(hit := np.where(c > 1)[0]):
        i = int(hit[0])
        by_rd = bool(data[k]["mcombo_by_first"].iloc[i])
        ax.plot(r["ts"].iloc[i], c[i], "s", markersize=7, zorder=5, color=LC["large"],
                markerfacecolor=LC["large"] if by_rd else "white", markeredgecolor="white" if by_rd else LC["large"],
                markeredgewidth=0.7 if by_rd else 1.5)
ax.set_ylim(bottom=0)
ax.set_xlabel("Steps", fontsize=13)

handles = [Line2D([], [], color=D_COL, linewidth=1.4), Line2D([], [], color=RD_COL, linewidth=1.2, alpha=0.6),
           Line2D([], [], color=MM_COL, linewidth=1.4),
           Line2D([], [], color=LC["small"], linestyle="--"), Line2D([], [], color=LC["medium"], linestyle="--"),
           Line2D([], [], color=LC["large"], linestyle="--"),
           Line2D([], [], color="black", linestyle=(0, (1, 2))), Line2D([], [], color=ORANGE, linestyle="--"),
           Line2D([], [], color=GREEN, linewidth=2.2), Patch(color=GREEN, alpha=0.22), Patch(color=GREEN, alpha=0.10),
           Line2D([], [], color=ORANGE, linewidth=1.0), Patch(color="#777777", alpha=0.25)]
labels = ["Cohen's d", "robust d (20% trimmed, for reference)", "median shift / (1.4826 MAD)",
          "small (0.2): also the median gap's threshold", "medium (0.5)", "large (0.8; 1 for the detector's score)", "drift onset", "drift confirmed",
          f"stable runs ({len(stable)}): median", "stable runs: IQR", "stable runs: range",
          f"drifting runs ({len(drifting)})", "±2 sd of the median gap for iid normal rollouts"]
for meas, mk in DETECTORS:
    for lv in ("medium", "large"):
        handles.append(Line2D([], [], marker=mk, linestyle="none", markersize=6.5, color=LC[lv],
                              markeredgecolor="white"))
        labels.append(f"{'d' if meas == 'd' else 'median/MAD'} detector fires: {lv}")
handles += [Line2D([], [], marker="s", linestyle="none", markersize=7, color=LC["large"], markeredgecolor="white"),
            Line2D([], [], marker="s", linestyle="none", markersize=7, color=LC["large"], markerfacecolor="white",
                   markeredgewidth=1.5)]
labels += ["median detector fires, through median/MAD", "median detector fires, through the median gap"]
f.legend(handles, labels, loc="lower center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
f.subplots_adjust(bottom=0.125, top=0.978, left=0.08, right=0.97)
os.makedirs("figures/drifting_ablations", exist_ok=True)
f.savefig("figures/drifting_ablations/reward_rm_test_median_vs_d.png", dpi=200)
