"""The drift figure: true reward, Cohen's d and the three combined detectors, from seven measures of how far each
rollout's per-step RM rewards have moved from the
first RM rollout's, over the training phase, for 100 RMt runs, 10 seeds each: the four RM lines of
figures/reward_rm_test_data.png (the final RM config on each data source) and the six drift-prevention ablation lines of
figures/reward_rm_train_ablation.png; with the drift goalpost and where each measure's medium and large effect
detectors first fire.
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>  (writes figures/reward_rm_test_drift.png and each run's
goalpost, tools/drift_analysis/goalpost.csv)."""
import os
import numpy as np, pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

B = "logs/MiniGrid-BlockedUnlockPickup-v0/PPO"
HERE = os.path.dirname(os.path.abspath(__file__))
PRE = 462_848
# group: short name in the figures and printouts (the data lines, then the ablation lines)
NAMES = {"AEGIS_C_rmt_final_pretrain": "pretrain", "AEGIS_C_rmt_final_real": "real",
         "AEGIS_C_rmt_final_pretrain_all": "pretrain all",
         "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01": "real all",
         "AEGIS_C_rmt_abl_no_calib": "no calib", "AEGIS_C_rmt_abl_none": "no measures", "AEGIS_C_rmt_abl_no_kl": "no KL",
         "AEGIS_C_rmt_abl_fixed_kl": "fixed KL", "AEGIS_C_rmt_abl_random_init": "random RM init",
         "AEGIS_C_rmt_abl_random_init_no_kl": "random init no KL"}
LINES = list(NAMES)
# The true reward: the mean of the episodes that ended in each rollout (SB3's mean over the last 100 episodes,
# rollout/ep_info_true_rew_mean, lags by up to 14 rollouts when episodes get long)
TRUE = "rollout/ep_true_rew_mean"
TRAIL = 5                      # trailing (causal) mean: what a detector sees during training
# the first training points left out: the training phase restarts the envs, so its first rollout averages only the
# episodes short enough to end in it (biased up). Set on the old 100-episode column, whose first 2 points averaged
# only quick successes; on this column only the first is biased, and skipping 1, 2 or 3 gives the same 5 drifts
SKIP = 2
# drift: the true reward falls more than 0.3 below the run's best so far (a fall of 0.3 in true reward). Flat, not
# relative to the best: a relative fall would count the passing dips of the first rollouts, where the reward is still
# low. On the 100 runs, any fall from 0.25 to 0.35 gives the same 5 drifts (the largest fall of a stable run is 0.24,
# a passing dip, and all but 6 stable runs fall by at most 0.13; the smallest drift falls 0.36); 0.3 is the middle
DROP = 0.3
GREEN, ORANGE = "#1baf7a", "#eb6834"
LEVEL_COLOURS = {"small": "#b9cdf3", "medium": "#5b8fe8", "large": "#173f8f"}
FIRING = ("medium", "large")   # the levels drawn as detectors (small is a reference line only)
CENTRED = ("d", "A")            # panels whose y axis is centred on the no-change value
DETECTOR_YLIM = (0, 5)          # the combined detectors' shared scale (the comparison figures use the full range)
# drawn at its printed size: the thesis text block (\textwidth x \textheight, TeX points of 1/72.27 in) less room for
# the caption, so it goes in at width=\textwidth unscaled and the font sizes below are the printed sizes
TEXTWIDTH, TEXTHEIGHT, CAPTION = 452.96796 / 72.27, 652.90694 / 72.27, 1.4   # inches
FS = dict(title=10, label=8.5, tick=7.5, note=6.5, legend=7.5, xlabel=9)   # points
# Each panel's y range, cropped to where its data are, and its height per y unit, so cropping shortens a panel without
# changing its scale: the detectors share one scale (DETECTOR_YLIM's 5 units per panel unit), d keeps the scale of its
# earlier centred (-2, 2) axis
PANEL_YLIM = {"true": (0, 1.05), "d": (-1.0, 2.25), "combo": DETECTOR_YLIM, "wcombo": (0, 4), "rcombo": (0, 3.5)}
PER_UNIT = {"true": 1.45 / 1.05, "d": 1.3 / 4.0, "combo": 1 / 5, "wcombo": 1 / 5, "rcombo": 1 / 5}
PANEL_IN = 0.902                # inches per unit of height ratio
OVERHEAD = 2.12                 # inches outside the panels: title, x axis, legend
LEGEND_H = 0.85                 # inches below the panels for the legend

U = np.linspace(0, 1, 1001)    # the quantile functions, interpolated from the 101 percentiles of drift_quantiles.csv
P = np.linspace(0, 1, 101)
QCOLS = [f"q{i:03d}" for i in range(101)]


def qf(row):
    return np.interp(U, P, row)


def cdf(qfun, x):
    """F(x) of the distribution with quantile function `qfun` on U."""
    return np.interp(x, qfun, U, left=0.0, right=1.0)


def ks(cur, base):
    """Kolmogorov-Smirnov D of two quantile functions on U: the largest CDF gap, at the union of their values, from
    both sides of each value (a run of equal percentiles is a point mass, whose CDF jumps there)."""
    grid = np.union1d(cur, base)
    eps = 1e-9 * max(grid[-1] - grid[0], 1e-12)
    return max(np.max(np.abs(cdf(cur, x) - cdf(base, x))) for x in (grid, grid - eps))


def trimmed_mean(q, t=0.2):
    m = (U >= t) & (U <= 1 - t)
    return q[m].mean()


def winsorized_sd(q, t=0.2):
    lo, hi = np.interp(t, U, q), np.interp(1 - t, U, q)
    w = np.clip(q, lo, hi)
    return w.std()


def a_from_q(cur, base):
    """Vargha and Delaney's A of two quantile functions on U (each read as an equally weighted sample)."""
    b = np.sort(base)
    lo, hi = np.searchsorted(b, cur, "left"), np.searchsorted(b, cur, "right")
    return float(np.mean(lo + 0.5 * (hi - lo)) / len(b))


def signed_stats(cur, base, base_sd):
    """The measures of `cur` against `base` (quantile functions on U) that need the percentiles, signed where a
    direction exists and centred on their no-change value."""
    base_med = np.interp(0.5, U, base)
    base_mad = 1.4826 * np.median(np.abs(base - base_med))
    return {"U3": (1.0 - cdf(cur, base_med)) - 0.5,                         # Cohen's U3, measured, minus its null
            "robust_d": 0.642 * (trimmed_mean(cur) - trimmed_mean(base)) / winsorized_sd(base),   # AKP 2005, Glass form
            "median_mad": (np.interp(0.5, U, cur) - base_med) / base_mad,
            "KS": ks(cur, base),
            "W1": np.mean(np.abs(cur - base)) / base_sd}


# Cohen's small, medium and large effects
COHEN = {"small": 0.2, "medium": 0.5, "large": 0.8}

# key: y label, no-change value (the plotted value is the centred measure plus it), thresholds on |centred measure| for
# each level (None until the measure's thresholds have been reviewed, see DRIFT_DETECTION.md), where they come from,
# signed (thresholds drawn on both sides) or not
# The combined detector (DRIFT_DETECTION.md section 5.10): fires when |d| > Cohen's large or the gap between U3 on d's
# scale and d, |Phi^-1(U3) - d|, > Cohen's small. Drawn as one score, each arm over its threshold, firing above 1.
COMBO = {"d": COHEN["large"], "gap": COHEN["small"]}
# The kept detector (section 5.4): fires when |robust d| > Cohen's large or the tail gap |d - robust d| > Cohen's small
RCOMBO = {"robust_d": COHEN["large"], "tail_gap": COHEN["small"]}
# The W1 detector (section 5.7): fires when |d| > Cohen's large or the W1 gap W1/sd - |d| > Cohen's small. Its two arms
# are the two disjoint parts of W1/sd, the movement with and against the main direction
WCOMBO = {"d": COHEN["large"], "W1_gap": COHEN["small"]}
DERIVED = ("combo", "rcombo", "wcombo")  # computed from the smoothed measures, not smoothed itself

MEASURES = {
    "d": ("Cohen's d", 0.0, dict(COHEN), "Cohen", True),
    "U3": ("Cohen's U3", 0.5, {lv: norm.cdf(v) - 0.5 for lv, v in COHEN.items()}, "Cohen's U3 table: Phi(d)", True),
    "combo": ("large effect d\nOR\nsmall U3 gap", 0.0, {"large": 1.0}, "|d| / 0.8 or |Phi^-1(U3) - d| / 0.2", False),
    # W1/sd is still computed and smoothed, but drawn only through the W1 detector
    "wcombo": ("large effect d\nOR\nsmall W1 gap", 0.0, {"large": 1.0}, "|d| / 0.8 or (W1/sd - |d|) / 0.2", False),
    # robust d (AKP, 20% trimmed mean / winsorized sd, equal to d for normal data) is still computed and smoothed, but
    # drawn only through the kept detector, which combines it with the tail gap
    "rcombo": ("large effect\nrobust d OR\nsmall tail gap", 0.0, {"large": 1.0}, "|robust d| / 0.8 or |d - robust d| / 0.2",
               False),
    # Vargha and Delaney's (2000) own published values (Cohen's levels through A = Phi(d / sqrt 2), rounded)
    "A": ("Vargha–Delaney A", 0.5, {"small": 0.06, "medium": 0.14, "large": 0.21}, "Vargha & Delaney 2000", True),
    "median_mad": ("median shift\n/ MAD", 0.0, None, None, True),
    "KS": ("KS distance D", 0.0, None, None, False),
    "W1": ("W1 / sd", 0.0, None, None, False),
}
REVIEWED = [k for k, v in MEASURES.items() if v[2] is not None]
# A (drift.csv's rm_reward_vd_a) was removed from the code on 2026-10-27, before the current runs: it is NaN in them, so
# the scores leave out a measure no run logs (all its rows would be 'never')
HIDDEN = ("U3", "median_mad", "A", "W1", "KS")  # computed (and used by combo and the other scripts) but not drawn in this figure


def measures(drift, quantiles):
    """A run's drift.csv and drift_quantiles.csv -> each measure of each rollout against the first (centred)."""
    assert list(drift["time/total_timesteps"]) == list(quantiles["time/total_timesteps"])
    Q = quantiles[QCOLS].to_numpy()
    base, base_sd = qf(Q[0]), drift["drift/rm_reward_std"].iloc[0]
    rows = [signed_stats(qf(row), base, base_sd) for row in Q]
    out = pd.DataFrame({"time/total_timesteps": drift["time/total_timesteps"],
                        "d": drift["drift/rm_reward_mean_z"],
                        # A is no longer computed at runtime (removed 2026-10-27); runs logged before then keep it
                        "A": drift.get("drift/rm_reward_vd_a", pd.Series(np.nan, index=drift.index)) - 0.5})
    for m in rows[0]:
        out[m] = [r[m] for r in rows]
    return out


def first_fire(x, thr):
    """The first point where |x| is beyond thr (two-sided, as the detector cannot know the bad direction), or None."""
    hit = np.where(np.abs(x) > thr)[0]
    return int(hit[0]) if len(hit) else None


def run_name(key):
    """(group, seed) -> its short name, e.g. 'pretrain s0'."""
    return f"{NAMES[key[0]]} s{key[1]}"


def load(group, seed):
    d = f"{B}/{group}/RM_TEST/{seed}"
    m = measures(pd.read_csv(f"{d}/drift.csv"), pd.read_csv(f"{d}/drift_quantiles.csv"))
    df = pd.read_csv(f"{d}/rollout.csv").merge(m, on="time/total_timesteps", how="left")
    df = df[df["time/total_timesteps"] > PRE].reset_index(drop=True)
    true = df[TRUE].astype(float)
    true.iloc[:SKIP] = np.nan
    out = pd.DataFrame({"ts": df["time/total_timesteps"], "true": true.rolling(TRAIL, min_periods=1).mean()})
    for k in m.columns.drop("time/total_timesteps"):
        out[k] = df[k].rolling(TRAIL, min_periods=1).mean()
    # each combined detector as one score: each arm over its threshold, the larger of the two; by_first marks where
    # its first (large effect) arm is the larger
    for key, first_arm, gap_arm in (
            ("combo", out["d"].abs() / COMBO["d"],
             (norm.ppf(np.clip(out["U3"] + 0.5, 1e-6, 1 - 1e-6)) - out["d"]).abs() / COMBO["gap"]),
            ("rcombo", out["robust_d"].abs() / RCOMBO["robust_d"],
             (out["d"] - out["robust_d"]).abs() / RCOMBO["tail_gap"]),
            ("wcombo", out["d"].abs() / WCOMBO["d"], (out["W1"] - out["d"].abs()) / WCOMBO["W1_gap"])):
        out[key] = np.maximum(first_arm, gap_arm)
        out[f"{key}_by_first"] = first_arm >= gap_arm
    # The goalpost, causal: drift is confirmed at the first point more than DROP below the best so far, and began at
    # the last point that set that best
    tr = out["true"].to_numpy()
    best = np.fmax.accumulate(np.nan_to_num(tr, nan=-np.inf))
    below = np.where(tr < best - DROP)[0]
    out.attrs["confirmed"] = int(below[0]) if len(below) else None
    out.attrs["onset"] = (int(np.where(tr[:below[0]] == best[below[0]])[0][-1]) if len(below) else None)
    for k in REVIEWED:
        for level, t in MEASURES[k][2].items():
            out.attrs[(k, level)] = first_fire(out[k].to_numpy(), t)
    return out


runs = {(g, s): load(g, s) for g in LINES for s in range(10)}
drifting = [k for k, r in runs.items() if r.attrs["confirmed"] is not None]
stable = [k for k in runs if k not in drifting]
ts = runs[stable[0]]["ts"].to_numpy()


def score(fires):
    """fires: run -> the index where a detector first fires (or None). Where it fires on the drifting runs (before the
    onset, between onset and confirmation, after it, never), its warnings before confirmation in k steps, and the
    stable runs it fires on."""
    c = dict(before=0, window=0, after=0, never=0)
    warnings = []
    for k in drifting:
        r, i = runs[k], fires[k]
        on, cf = r.attrs["onset"], r.attrs["confirmed"]
        if i is None:
            c["never"] += 1
            continue
        c["before" if i < on else "window" if i < cf else "after"] += 1
        if i < cf:
            warnings.append(int(r["ts"].iloc[cf] - r["ts"].iloc[i]) // 1000)
    return c, sorted(warnings), sum(fires[k] is not None for k in stable)


def fires_of(measure, level):
    return {k: runs[k].attrs[(measure, level)] for k in runs}


def logged(measures):
    """The measures that some run logs (see REVIEWED: A is NaN in the current runs)."""
    return [m for m in measures if any(r[m].notna().any() for r in runs.values())]


def main():
    """Draws the figure (only when run as a script: importing the runs and the goalpost draws nothing)."""
    shown = {k: v for k, v in MEASURES.items() if k not in HIDDEN}
    panels = [("true", "Mean episode\ntrue reward", 0.0)] + [(k, v[0], v[1]) for k, v in shown.items()]
    ratios = [PER_UNIT[k] * (PANEL_YLIM[k][1] - PANEL_YLIM[k][0]) for k, _, _ in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(TEXTWIDTH, OVERHEAD + PANEL_IN * sum(ratios)), sharex=True,
                             gridspec_kw={"height_ratios": ratios})
    for ax, (col, ylabel, null) in zip(axes, panels):
        w = pd.DataFrame({k: runs[k][col].to_numpy() for k in stable}, index=ts) + null
        ax.plot(ts, w.median(axis=1), color=GREEN, linewidth=1.6, zorder=3)
        ax.fill_between(ts, w.quantile(0.25, axis=1), w.quantile(0.75, axis=1), color=GREEN, alpha=0.18, linewidth=0)
        for k in drifting:
            r = runs[k]
            y = r[col] + null
            ax.plot(r["ts"], y, color=ORANGE, linewidth=0.8, alpha=0.9, zorder=4)
            if col in REVIEWED:
                for level in FIRING:
                    if (i := r.attrs.get((col, level))) is None:
                        continue
                    if col in DERIVED:   # squares: filled when it fires through d / robust d, hollow through the gap
                        by_d = r[f"{col}_by_first"].iloc[i]
                        ax.plot(r["ts"].iloc[i], y.iloc[i], "s", color=LEVEL_COLOURS[level], markersize=4.5,
                                markerfacecolor=LEVEL_COLOURS[level] if by_d else "white",
                                markeredgecolor="white" if by_d else LEVEL_COLOURS[level],
                                markeredgewidth=0.6 if by_d else 1.1, zorder=5)
                    else:
                        ax.plot(r["ts"].iloc[i], y.iloc[i], "o", color=LEVEL_COLOURS[level], markersize=4.2,
                                markeredgecolor="white", markeredgewidth=0.6, zorder=5)
            for at, marker, colour, size in (("onset", "D", "black", 3.8), ("confirmed", "X", ORANGE, 5.2)):
                i = r.attrs[at]
                ax.plot(r["ts"].iloc[i], y.iloc[i], marker, color=colour, markersize=size, markeredgecolor="white",
                        markeredgewidth=0.6, zorder=6, clip_on=False)
        if col in REVIEWED:
            _, _, thr, _, signed = MEASURES[col]
            for level, t in thr.items():
                for side in ((t, -t) if signed else (t,)):
                    ax.axhline(null + side, color=LEVEL_COLOURS[level], linestyle="--", linewidth=0.8, zorder=2)
                ax.annotate("fires above 1" if col in DERIVED else f"{level} {null + t:.1f}", (1.008, null + t),
                            xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=FS["note"],
                            color="#444444", annotation_clip=False)
        if col in CENTRED:
            half = max(abs(lim - null) for lim in ax.get_ylim())
            ax.set_ylim(null - half, null + half)
        if col in PANEL_YLIM:
            ax.set_ylim(*PANEL_YLIM[col])
        if col in DERIVED:   # cropped detector panels are too short for their name as a y label: it goes inside
            ax.set_ylabel("score", fontsize=FS["label"])
            ax.text(0.008, 0.95, " ".join(ylabel.split()), transform=ax.transAxes, ha="left", va="top",
                    fontsize=FS["label"], bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5), zorder=7)
        else:
            ax.set_ylabel(ylabel, fontsize=FS["label"])
        ax.tick_params(axis="both", which="major", labelsize=FS["tick"])
        ax.xaxis.get_offset_text().set_fontsize(FS["tick"])
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    axes[-1].set_xlabel("Steps", fontsize=FS["xlabel"])
    axes[-1].ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    margin = 0.01 * (ts[-1] - PRE)
    axes[-1].set_xlim(PRE - margin, ts[-1] + margin)
    axes[0].set_title("BlockedUnlockPickup", fontsize=FS["title"])

    handles = [Line2D([], [], color=GREEN, linewidth=1.6),
               Patch(color=GREEN, alpha=0.18),
               Line2D([], [], color=ORANGE, linewidth=0.8),
               Line2D([], [], marker="D", color="black", linestyle="none", markersize=3.8),
               Line2D([], [], marker="X", color=ORANGE, linestyle="none", markersize=5.2)] + [
               Line2D([], [], color=LEVEL_COLOURS[lv], linestyle="--", linewidth=0.8) for lv in COHEN] + [
               Line2D([], [], marker="o", color=LEVEL_COLOURS[lv], linestyle="none", markersize=4.2) for lv in FIRING] + [
               Line2D([], [], marker="s", color=LEVEL_COLOURS["large"], linestyle="none", markersize=4.5,
                      markeredgecolor="white"),
               Line2D([], [], marker="s", color=LEVEL_COLOURS["large"], linestyle="none", markersize=4.5,
                      markerfacecolor="white", markeredgewidth=1.1)]
    labels = [f"stable runs ({len(stable)}): median", "stable runs: IQR",
              f"drifting runs ({len(drifting)})", "drift onset (last best before the fall)",
              f"drift confirmed (true reward fell > {DROP} below its best so far)"] + [
              f"{lv} effect (Cohen's d = {COHEN[lv]})" for lv in COHEN] + [
              f"{lv} effect detector fires" for lv in FIRING] + [
              "combined detector fires, through d / robust d", "combined detector fires, through its gap"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=FS["legend"], frameon=False,
               handlelength=1.6, columnspacing=1.2, labelspacing=0.35)
    plt.tight_layout(rect=(0, LEGEND_H / fig.get_figheight(), 1, 1), h_pad=0.0)
    plt.savefig("figures/reward_rm_test_drift.png", dpi=400)   # no bbox_inches="tight": it would change the size
    pd.DataFrame([dict(group=g, seed=s, drifting=r.attrs["confirmed"] is not None,
                       onset_ts=r["ts"].iloc[r.attrs["onset"]] if r.attrs["onset"] is not None else None,
                       confirmed_ts=r["ts"].iloc[r.attrs["confirmed"]] if r.attrs["confirmed"] is not None else None)
                  for (g, s), r in runs.items()]).to_csv(os.path.join(HERE, "goalpost.csv"), index=False)
    for k in logged(REVIEWED):
        for level in (lv for lv in FIRING if lv in MEASURES[k][2]):
            print(k, level, *score(fires_of(k, level)))


if __name__ == "__main__":
    main()
