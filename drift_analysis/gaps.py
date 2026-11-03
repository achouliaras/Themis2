"""The gap arms of the three combined detectors on the stable and drifting runs, at the thesis' printed size, and the
variations table of the admissible detectors (DRIFT_DETECTION.md sections 5.4, 5.7, 5.10).
  U3 gap    Phi^-1(U3) - d      two-sided, paired with d
  W1 gap    W1/sd - |d|         >= 0, paired with d
  tail gap  d - robust d        two-sided, paired with robust d
Variations: each reference arm at medium or large, with its own gap at none / 0.2 / 0.5, and each gap alone; pairs that
break the same-reference or no-double-counting rules are left out (section 5.7).
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>  (writes figures/reward_rm_test_gaps.png)."""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
runs, drifting, stable, COHEN, PRE, DROP = (fig[k] for k in ("runs", "drifting", "stable", "COHEN", "PRE", "DROP"))
first_fire, score, GREEN, ORANGE, LC = (fig[k] for k in ("first_fire", "score", "GREEN", "ORANGE", "LEVEL_COLOURS"))
TEXTWIDTH, FS = fig["TEXTWIDTH"], fig["FS"]
ts = runs[stable[0]]["ts"].to_numpy()

for r in runs.values():
    r["U3_gap"] = norm.ppf(np.clip(r["U3"] + 0.5, 1e-6, 1 - 1e-6)) - r["d"]
    r["W1_gap"] = r["W1"] - r["d"].abs()
    r["tail_gap"] = r["d"] - r["robust_d"]

# gap -> (panel name, the reference arm it is paired with, signed)
GAPS = {"U3_gap": ("U3 gap  Φ⁻¹(U3) − d", "d", True),
        "W1_gap": ("W1 gap  W1/sd − |d|", "d", False),
        "tail_gap": ("tail gap  d − robust d", "robust_d", True)}
YLIM = {"U3_gap": (-0.9, 1.0), "W1_gap": (-0.05, 0.85), "tail_gap": (-0.6, 0.45)}
PER_UNIT, PANEL_IN, LEGEND_H, OVERHEAD = 0.75, 1.0, 0.55, 1.05


def any_fire(*arms):
    """OR of (column, threshold) arms: the first point any arm is beyond its threshold, per run."""
    def one(k):
        hits = [h for c, t in arms if (h := first_fire(runs[k][c].to_numpy(), t)) is not None]
        return min(hits) if hits else None
    return {k: one(k) for k in runs}


def variations():
    rows = []
    for gap, (_, ref, _) in GAPS.items():
        for lv in ("medium", "large"):
            for g in (None, COHEN["small"], 0.5):
                rows.append((ref.replace("_", " "), lv, gap.replace("_", " ") if g else "none", g,
                             any_fire((ref, COHEN[lv]), *([(gap, g)] if g else []))))
        for g in (COHEN["small"], 0.5):
            rows.append(("none", "-", gap.replace("_", " "), g, any_fire((gap, g))))
    seen, out = set(), []
    for ref, lv, gap, g, fi in rows:   # d alone appears under both d-referenced gaps
        if (ref, lv, gap, g) not in seen:
            seen.add((ref, lv, gap, g))
            out.append((ref, lv, gap, g, fi))
    return out


def main():
    ratios = [PER_UNIT * (YLIM[g][1] - YLIM[g][0]) for g in GAPS]
    f, axes = plt.subplots(len(GAPS), 1, figsize=(TEXTWIDTH, OVERHEAD + LEGEND_H + PANEL_IN * sum(ratios)),
                           sharex=True, gridspec_kw={"height_ratios": ratios})
    for ax, (gap, (name, _, signed)) in zip(axes, GAPS.items()):
        w = pd.DataFrame({k: runs[k][gap].to_numpy() for k in stable}, index=ts)
        ax.plot(ts, w.median(axis=1), color=GREEN, linewidth=1.6, zorder=3)
        ax.fill_between(ts, w.quantile(0.25, axis=1), w.quantile(0.75, axis=1), color=GREEN, alpha=0.18, linewidth=0)
        ax.fill_between(ts, w.min(axis=1), w.max(axis=1), color=GREEN, alpha=0.13, linewidth=0)
        for k in drifting:
            r, y = runs[k], runs[k][gap]
            ax.plot(r["ts"], y, color=ORANGE, linewidth=0.8, alpha=0.9, zorder=4)
            if (i := first_fire(y.to_numpy(), COHEN["small"])) is not None:
                ax.plot(r["ts"].iloc[i], y.iloc[i], "s", color=LC["large"], markersize=4.5, markerfacecolor="white",
                        markeredgewidth=1.1, zorder=5)
            for at, marker, colour, size in (("onset", "D", "black", 3.8), ("confirmed", "X", ORANGE, 5.2)):
                i = r.attrs[at]
                ax.plot(r["ts"].iloc[i], y.iloc[i], marker, color=colour, markersize=size, markeredgecolor="white",
                        markeredgewidth=0.6, zorder=6, clip_on=False)
        smax = max(np.nanmax(np.abs(runs[k][gap].to_numpy())) for k in stable)
        for side in ((1, -1) if signed else (1,)):
            ax.axhline(side * COHEN["small"], color=LC["medium"], linestyle="--", linewidth=0.9, zorder=2)
            ax.annotate(f"{side * COHEN['small']:+.1f}".replace("-", "−"), (1.008, side * COHEN["small"]),
                        xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=FS["note"],
                        color="#444444", annotation_clip=False)
        ax.axhline(0, color="#888888", linewidth=0.6, zorder=1)
        ax.set_ylim(*YLIM[gap])
        ax.set_ylabel("baseline sds", fontsize=FS["label"])
        ax.text(0.008, 0.95, f"{name}   (stable max |gap| {smax:.3f})", transform=ax.transAxes, ha="left", va="top",
                fontsize=FS["label"], bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5), zorder=7)
        ax.tick_params(axis="both", which="major", labelsize=FS["tick"])
        ax.xaxis.get_offset_text().set_fontsize(FS["tick"])
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    axes[-1].set_xlabel("Steps", fontsize=FS["xlabel"])
    axes[-1].ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    margin = 0.01 * (ts[-1] - PRE)
    axes[-1].set_xlim(PRE - margin, ts[-1] + margin)
    handles = [Line2D([], [], color=GREEN, linewidth=1.6), Patch(color=GREEN, alpha=0.18), Patch(color=GREEN, alpha=0.13),
               Line2D([], [], color=ORANGE, linewidth=0.8),
               Line2D([], [], marker="D", color="black", linestyle="none", markersize=3.8),
               Line2D([], [], marker="X", color=ORANGE, linestyle="none", markersize=5.2),
               Line2D([], [], color=LC["medium"], linestyle="--", linewidth=0.9),
               Line2D([], [], marker="s", color=LC["large"], linestyle="none", markersize=4.5, markerfacecolor="white",
                      markeredgewidth=1.1)]
    labels = [f"stable runs ({len(stable)}): median", "stable runs: IQR", "stable runs: range",
              f"drifting runs ({len(drifting)})", "drift onset (last best before the fall)",
              f"drift confirmed (true reward fell > {DROP} below its best so far)",
              "gap threshold (Cohen's small effect, 0.2)", "gap arm first fires"]
    f.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=FS["legend"],
             frameon=False, handlelength=1.6, columnspacing=1.2, labelspacing=0.35)
    plt.tight_layout(rect=(0, LEGEND_H / f.get_figheight(), 1, 1), h_pad=0.3)
    plt.savefig("figures/reward_rm_test_gaps.png", dpi=400)   # no bbox_inches="tight": it would change the size

    rows = []
    for ref, lv, gap, g, fi in variations():
        c, w, fa = score(fi)
        rows.append(dict(ref=ref, level=lv, gap=gap, gap_thr=g, **c, stable=fa,
                         warn_median=np.median(w) if w else np.nan))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nstable max |gap|:", {g: round(max(np.nanmax(np.abs(runs[k][g].to_numpy())) for k in stable), 3)
                                  for g in GAPS})
    print({g: [round(float(np.nanmin(np.r_[[np.nanmin(runs[k][g]) for k in runs]])), 3),
               round(float(np.nanmax(np.r_[[np.nanmax(runs[k][g]) for k in runs]])), 3)] for g in GAPS})


if __name__ == "__main__":
    main()
