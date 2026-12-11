"""Figure for ks_vs_d.py: d, |d| and KS on d's scale per drifting run, KS D over all runs with the levels translated
from Cohen's U2, the KS gap z_KS - |d|, and the KS detector "large d or small KS gap" (section 5.6 of DRIFT_DETECTION.md).
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>  (writes figures/drifting_ablations/reward_rm_test_ks_vs_d.png)."""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    m = runpy.run_path(f"{HERE}/ks_vs_d.py")
fig_mod, data, runs, drifting, stable, fires, KCOMBO, KS_LEVELS = (m[k] for k in (
    "fig", "data", "runs", "drifting", "stable", "fires", "KCOMBO", "KS_LEVELS"))
GREEN, ORANGE, LC, COHEN, PRE, YLIM = (fig_mod[k] for k in ("GREEN", "ORANGE", "LEVEL_COLOURS", "COHEN", "PRE",
                                                         "DETECTOR_YLIM"))
D_COL, W_COL = "#222222", "#2a9d8f"
fl = m["floors"]()
ts = runs[stable[0]]["ts"].to_numpy()
name = fig_mod["run_name"]
LEVELS = ("medium", "large")
DETECTORS = (("d", "o"), ("KS", "v"))   # single-measure detectors marked in the KS-gap panel


def fire(meas, k, lv):
    return runs[k].attrs.get((meas, lv)) if meas == "d" else fires[(meas, lv)][k]


R = -(-len(drifting) // 3)   # rows of per-run panels, 3 per row
f = plt.figure(figsize=(13, 23 * (R + 3.45) / 6.45))
gs = f.add_gridspec(R + 3, 3, height_ratios=[1] * R + [1.15, 1.15, 1.15], hspace=0.42, wspace=0.18)
for j, k in enumerate(drifting):
    ax = f.add_subplot(gs[j // 3, j % 3])
    r, o = runs[k], data[k]
    for lv in LEVELS:
        ax.axhline(COHEN[lv], color=LC[lv], linestyle="--", linewidth=1)
    ax.axhline(0, color="#cccccc", linewidth=0.8)
    ax.plot(r["ts"], o["d"], color=D_COL, linewidth=1.2)
    ax.plot(r["ts"], o["abs_d"], color=D_COL, linewidth=1.2, linestyle=":")
    ax.plot(r["ts"], o["z_ks"], color=W_COL, linewidth=1.4)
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
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    margin = 0.01 * (ts[-1] - PRE)
    ax.set_xlim(PRE - margin, ts[-1] + margin)


def floor_line(ax, value, text):
    ax.axhline(value, color="#555555", linestyle="--", linewidth=1)
    ax.annotate(text, (0.995, value), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                fontsize=9, ha="right", va="bottom", color="#444444")


ax = f.add_subplot(gs[R, :])
band(ax, "KS", "KS distance D",
     "KS D: the largest CDF gap, with Cohen's levels translated through D = 2·U2 − 1 (0.080 / 0.197 / 0.311, unsigned)")
for lv in ("small", "medium", "large"):
    ax.axhline(KS_LEVELS[lv], color=LC[lv], linestyle="--", linewidth=1.1)
for k in drifting:
    r, y = runs[k], data[k]["KS"]
    for lv in LEVELS:
        if (i := fire("KS", k, lv)) is not None:
            ax.plot(r["ts"].iloc[i], y.iloc[i], "v", markersize=6.5, zorder=5, color=LC[lv], markeredgecolor="white",
                    markeredgewidth=0.7)
ax.set_ylim(bottom=0)

ax = f.add_subplot(gs[R + 1, :])
band(ax, "KS_gap", "KS gap\nz_KS − |d|",
     "KS gap: KS on d's scale, 2·Φ⁻¹((1 + D)/2), minus |d| (0 = a pure shift of a normal)")
for side in (KCOMBO["KS_gap"], -KCOMBO["KS_gap"]):
    ax.axhline(side, color=LC["small"], linestyle="--", linewidth=1.1)
floor_line(ax, fl["gap_p95_smoothed"], f"no change, iid normal: 95th pct |gap| {fl['gap_p95_smoothed']:.3f}")
for k in drifting:
    r, y = runs[k], data[k]["KS_gap"]
    for meas, mk in DETECTORS:
        for lv in LEVELS:
            if (i := fire(meas, k, lv)) is not None:
                ax.plot(r["ts"].iloc[i], y.iloc[i], mk, markersize=6.5, zorder=5, color=LC[lv],
                        markeredgecolor="white", markeredgewidth=0.7)

ax = f.add_subplot(gs[R + 2, :])
band(ax, "kcombo", "KS detector\nmax(|d| / 0.8, |KS gap| / 0.2)",
     "KS detector: fires when |d| > 0.8 (large) or |z_KS − |d|| > 0.2 (small), i.e. above 1")
ax.axhline(1, color=LC["large"], linestyle="--", linewidth=1.1)
for k in drifting:
    r, c = runs[k], data[k]["kcombo"].to_numpy()
    if len(hit := np.where(c > 1)[0]):
        i = int(hit[0])
        by_d = bool(data[k]["kcombo_by_first"].iloc[i])
        ax.plot(r["ts"].iloc[i], c[i], "s", markersize=7, zorder=5, color=LC["large"],
                markerfacecolor=LC["large"] if by_d else "white", markeredgecolor="white" if by_d else LC["large"],
                markeredgewidth=0.7 if by_d else 1.5)
ax.set_ylim(*YLIM)
ax.set_xlabel("Steps", fontsize=13)

handles = [Line2D([], [], color=D_COL, linewidth=1.2), Line2D([], [], color=D_COL, linewidth=1.2, linestyle=":"),
           Line2D([], [], color=W_COL, linewidth=1.4),
           Line2D([], [], color=LC["small"], linestyle="--"), Line2D([], [], color=LC["medium"], linestyle="--"),
           Line2D([], [], color=LC["large"], linestyle="--"), Line2D([], [], color="#555555", linestyle="--"),
           Line2D([], [], color="black", linestyle=(0, (1, 2))), Line2D([], [], color=ORANGE, linestyle="--"),
           Line2D([], [], color=GREEN, linewidth=2.2), Patch(color=GREEN, alpha=0.22), Patch(color=GREEN, alpha=0.10),
           Line2D([], [], color=ORANGE, linewidth=1.0)]
labels = ["Cohen's d", "|d|", "z_KS = 2·Φ⁻¹((1 + D)/2): KS on d's scale", "small (0.2 on d; 0.080 on D): also the KS gap's threshold",
          "medium (0.5 on d; 0.197 on D)", "large (0.8 on d; 0.311 on D; 1 for the detector's score)", "no-change level for iid normal rollouts",
          "drift onset", "drift confirmed", f"stable runs ({len(stable)}): median", "stable runs: IQR",
          "stable runs: range", f"drifting runs ({len(drifting)})"]
for meas, mk in DETECTORS:
    for lv in LEVELS:
        handles.append(Line2D([], [], marker=mk, linestyle="none", markersize=6.5, color=LC[lv],
                              markeredgecolor="white"))
        labels.append(f"{'d' if meas == 'd' else 'KS'} detector fires: {lv}")
handles += [Line2D([], [], marker="s", linestyle="none", markersize=7, color=LC["large"], markeredgecolor="white"),
            Line2D([], [], marker="s", linestyle="none", markersize=7, color=LC["large"], markerfacecolor="white",
                   markeredgewidth=1.5)]
labels += ["KS detector fires, through d", "KS detector fires, through the KS gap"]
f.legend(handles, labels, loc="lower center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
f.subplots_adjust(bottom=0.125, top=0.978, left=0.08, right=0.97)
os.makedirs("figures/drifting_ablations", exist_ok=True)
f.savefig("figures/drifting_ablations/reward_rm_test_ks_vs_d.png", dpi=200)
