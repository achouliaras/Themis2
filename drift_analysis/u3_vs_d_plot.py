"""Figure for u3_vs_d.py: d against Phi^-1(U3) per drifting run, the gap and its parts, and each rollout's distance
from a normal. Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>  (writes figures/drifting_ablations/reward_rm_test_u3_vs_d.png)."""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    m = runpy.run_path(f"{HERE}/u3_vs_d.py")
fig_mod, data, runs, drifting, stable = m["fig"], m["data"], m["runs"], m["drifting"], m["stable"]
GREEN, ORANGE, LC, COHEN, PRE = (fig_mod[k] for k in ("GREEN", "ORANGE", "LEVEL_COLOURS", "COHEN", "PRE"))
D_COL, U_COL, R_COL = "#222222", "#2a7fd4", "#9a9a9a"
gap_sd, dn_pct = m["floors"]()
ts = runs[stable[0]]["ts"].to_numpy()
name = fig_mod["run_name"]

R = -(-len(drifting) // 3)   # rows of per-run panels, 3 per row
f = plt.figure(figsize=(13, 21.5 * (R + 3.45) / 6.45))
gs = f.add_gridspec(R + 3, 3, height_ratios=[1] * R + [1.15, 1.15, 1.15], hspace=0.42, wspace=0.18)
for j, k in enumerate(drifting):
    ax = f.add_subplot(gs[j // 3, j % 3])
    r, o = runs[k], data[k]
    for lv in ("medium", "large"):
        ax.axhline(COHEN[lv], color=LC[lv], linestyle="--", linewidth=1)
    ax.axhline(0, color="#cccccc", linewidth=0.8)
    ax.plot(r["ts"], o["d_over_r"], color=R_COL, linestyle=":", linewidth=1.4)
    ax.plot(r["ts"], o["d"], color=D_COL, linewidth=1.4)
    ax.plot(r["ts"], o["z_u3_det"], color=U_COL, linewidth=1.4)
    ax.axvline(r["ts"].iloc[r.attrs["onset"]], color="black", linestyle=(0, (1, 2)), linewidth=1.1)
    ax.axvline(r["ts"].iloc[r.attrs["confirmed"]], color=ORANGE, linestyle="--", linewidth=1.3)
    ax.set_title(name(k), fontsize=11)
    ax.set_ylim(-0.6, 1.9)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    ax.tick_params(labelsize=9)
    if j % 3 == 0:
        ax.set_ylabel("effect, in baseline sds", fontsize=10)


def band(ax, col, ylabel, marks=True):
    w = pd.DataFrame({k: data[k][col].to_numpy() for k in stable}, index=ts)
    ax.plot(ts, w.median(axis=1), color=GREEN, linewidth=2.2, zorder=3)
    ax.fill_between(ts, w.min(axis=1), w.max(axis=1), color=GREEN, alpha=0.10, linewidth=0)
    ax.fill_between(ts, w.quantile(0.25, axis=1), w.quantile(0.75, axis=1), color=GREEN, alpha=0.22, linewidth=0)
    for k in drifting:
        r = runs[k]
        ax.plot(r["ts"], data[k][col], color=ORANGE, linewidth=1.0, alpha=0.9, zorder=4)
        for at, mk, c, s in (("onset", "D", "black", 5), ("confirmed", "X", ORANGE, 7)):
            i = r.attrs[at]
            ax.plot(r["ts"].iloc[i], data[k][col].iloc[i], mk, color=c, markersize=s, markeredgecolor="white",
                    markeredgewidth=0.7, zorder=6)
        # where the d (filled) and U3 (hollow) detectors first fire
        for meas, face in (("d", None), ("U3", "white")) if marks else ():
            for lv in ("medium", "large"):
                if (i := r.attrs[(meas, lv)]) is not None:
                    ax.plot(r["ts"].iloc[i], data[k][col].iloc[i], "o", markersize=6.5, zorder=5,
                            color=LC[lv], markerfacecolor=face or LC[lv],
                            markeredgecolor=LC[lv] if face else "white", markeredgewidth=1.4 if face else 0.7)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    margin = 0.01 * (ts[-1] - PRE)
    ax.set_xlim(PRE - margin, ts[-1] + margin)


ax = f.add_subplot(gs[R, :])
band(ax, "gap_det", "gap  Φ⁻¹(U3) − d\n(baseline sds)")
floor = gap_sd / np.sqrt(fig_mod["TRAIL"])
ax.axhspan(-2 * floor, 2 * floor, color="#777777", alpha=0.25, linewidth=0, zorder=1)
ax.axhline(0, color="#555555", linewidth=0.8)
ax.set_title("Where U3 and d disagree (0 = they agree, as for two normals of equal sd)", fontsize=11, loc="left")
ax = f.add_subplot(gs[R + 1, :])
band(ax, "combo", "combined detector\nmax(|d| / 0.8, |gap| / 0.2)", marks=False)
ax.axhline(1, color=LC["large"], linestyle="--", linewidth=1.1)
for k in drifting:
    r, c = runs[k], data[k]["combo"].to_numpy()
    if len(hit := np.where(c > 1)[0]):
        i = int(hit[0])
        by_d = data[k]["d_arm"].iloc[i] > 1
        ax.plot(r["ts"].iloc[i], c[i], "s", markersize=7, zorder=5, color=LC["large"],
                markerfacecolor=LC["large"] if by_d else "white", markeredgecolor="white" if by_d else LC["large"],
                markeredgewidth=0.7 if by_d else 1.5)
ax.set_ylim(bottom=0)
ax.set_title("Combined detector: fires when |d| > 0.8 (large) or |Φ⁻¹(U3) − d| > 0.2 (small), i.e. above 1",
             fontsize=11, loc="left")
ax = f.add_subplot(gs[R + 2, :])
band(ax, "d_n", "distance from a normal\nD_N (current rollout)")
ax.axhline(dn_pct[2], color="#555555", linestyle="--", linewidth=1)
ax.annotate(f"iid normal, 99th pct {dn_pct[2]:.3f}", (0.995, dn_pct[2]), xycoords=("axes fraction", "data"),
            xytext=(0, -3), textcoords="offset points", fontsize=9, ha="right", va="top", color="#444444")
ax.set_title("How far each rollout's rewards are from a normal of the same mean and sd", fontsize=11, loc="left")
ax.set_xlabel("Steps", fontsize=13)

handles = [Line2D([], [], color=D_COL, linewidth=1.4), Line2D([], [], color=U_COL, linewidth=1.4),
           Line2D([], [], color=R_COL, linestyle=":", linewidth=1.4),
           Line2D([], [], color=LC["medium"], linestyle="--"), Line2D([], [], color=LC["large"], linestyle="--"),
           Line2D([], [], color="black", linestyle=(0, (1, 2))), Line2D([], [], color=ORANGE, linestyle="--"),
           Line2D([], [], color=GREEN, linewidth=2.2), Patch(color=GREEN, alpha=0.22), Patch(color=GREEN, alpha=0.10),
           Line2D([], [], color=ORANGE, linewidth=1.0), Patch(color="#777777", alpha=0.25)] + [
           Line2D([], [], marker="o", linestyle="none", markersize=6.5, color=LC[lv], markeredgecolor="white")
           for lv in ("medium", "large")] + [
           Line2D([], [], marker="o", linestyle="none", markersize=6.5, color=LC[lv], markerfacecolor="white",
                  markeredgewidth=1.4) for lv in ("medium", "large")] + [
           Line2D([], [], marker="s", linestyle="none", markersize=7, color=LC["large"], markeredgecolor="white"),
           Line2D([], [], marker="s", linestyle="none", markersize=7, color=LC["large"], markerfacecolor="white",
                  markeredgewidth=1.5)]
labels = ["Cohen's d", "Φ⁻¹(U3): U3 on d's scale (crosses the lines where the U3 detector fires)",
          "d / sd ratio: what U3 would be if both rollouts were normal", "medium (d 0.5 = U3 0.691)",
          "large (d 0.8 = U3 0.788)", "drift onset", "drift confirmed",
          f"stable runs ({len(stable)}): median", "stable runs: IQR", "stable runs: range",
          f"drifting runs ({len(drifting)})", "±2 sd of the gap for iid normal rollouts",
          "d detector fires: medium", "d detector fires: large",
          "U3 detector fires: medium", "U3 detector fires: large",
          "combined detector fires, through d", "combined detector fires, through the gap"]
f.legend(handles, labels, loc="lower center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
f.subplots_adjust(bottom=0.115, top=0.975, left=0.07, right=0.88)
os.makedirs("figures/drifting_ablations", exist_ok=True)
f.savefig("figures/drifting_ablations/reward_rm_test_u3_vs_d.png", dpi=200)
