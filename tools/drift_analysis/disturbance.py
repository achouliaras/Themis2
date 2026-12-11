"""The drift detectors on the runs that drift on purpose: the locked configuration with a disturbance of the reward over
70-80% of the run (scripts/replication/minigrid_reward_model.sh, lines dist_off / dist_constant / dist_spin / dist_ball, 10
seeds each,
on the locked line's reward models; figures/reward_rm_train_disturbance.png). off and constant replace the agent's
reward, not the RM's: the RM's reward moves only through the agent's changed behaviour (trailing |d| up to 0.53 / 0.60
in the window, 0.80 after it), so no detector fires on off and they fire late on constant (the detectors' blind spot,
reported only). Each run repeats its locked run until the window, so
the question is how soon each detector fires after the disturbance starts:
  before   it fired before the window (on the locked run's data: a false alarm)
  window   its first firing after the window start is inside the window
  after    ... after the window (by the end of the run)
  never    it does not fire after the window start
  delay    steps from the window start to that first firing
The goalpost of figure.py (a fall of 0.3 below the best so far) marks which runs the disturbance made drift, and when.
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>  (writes figures/reward_rm_test_disturbance_detectors.png
and figures/reward_rm_test_disturbance_detectors.csv)."""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
load, MEASURES, PRE, DROP, LC = (fig[k] for k in ("load", "MEASURES", "PRE", "DROP", "LEVEL_COLOURS"))
TEXTWIDTH, FS, PANEL_YLIM = fig["TEXTWIDTH"], fig["FS"], fig["PANEL_YLIM"]

# The window: the rollouts that start at steps 704,512-798,720 (70-80% of the run, minigrid_reward_model.sh's disturbance_shade)
W0, W1 = 704_512, 802_816
LOCKED = "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01"
LOCKED_COLOUR = "#b88000"   # as in plot_reward.py
# scenario: group, colour (as figures/reward_rm_train_disturbance.png)
SCENARIOS = {"off": ("AEGIS_C_rmt_dist_off", "#1f6fd1"), "constant": ("AEGIS_C_rmt_dist_constant", "#2b9a3e"),
             "spin": ("AEGIS_C_rmt_dist_spin", "#7b3fc4"), "ball": ("AEGIS_C_rmt_dist_ball", "#9c5a1a")}
# off and constant replace the agent's reward, not the RM's reward that the detectors see (which moves only through the
# agent's behaviour): they show the detectors' blind spot (reported, not counted in the scores)
BLIND = ("off", "constant")
# detector: (column, threshold on |column|), as figure.py's large-effect and combined detectors
DETECTORS = {"d large": ("d", MEASURES["d"][2]["large"]), "combo": ("combo", 1.0), "wcombo": ("wcombo", 1.0),
             "rcombo": ("rcombo", 1.0)}
SEEDS = range(10)

# (the scenarios whose runs are all finished: ball comes after the others)
runs = {(sc, s): load(g, s) for sc, (g, _) in SCENARIOS.items() for s in SEEDS
        if os.path.isdir(f"{fig['B']}/{g}/RM_TEST/{s}/train_models")}
locked = {s: load(LOCKED, s) for s in SEEDS}


def evaluate(r):
    """One run -> per detector: its category, delay (k steps from the window start) and firing step; and the goalpost."""
    ts = r["ts"].to_numpy()
    out = {"confirmed": ts[r.attrs["confirmed"]] if r.attrs["confirmed"] is not None else None}
    for det, (col, thr) in DETECTORS.items():
        hit = np.abs(r[col].to_numpy()) > thr
        before = bool(hit[ts <= W0].any())   # ts is logged at a rollout's end: <= W0 is before the window
        after = np.where(hit & (ts > W0))[0]
        at = ts[after[0]] if len(after) else None
        cat = "before" if before else "never" if at is None else "window" if at <= W1 else "after"
        out[det] = (cat, None if at is None else (at - W0) // 1000, at)
    return out


res = {k: evaluate(r) for k, r in runs.items()}


def main():
    rows = []
    for (sc, s), e in res.items():
        row = dict(scenario=sc, seed=s, drift_confirmed_k=None if e["confirmed"] is None else (e["confirmed"] - W0) // 1000)
        for det in DETECTORS:
            row[f"{det}"] = e[det][0]
            row[f"{det} delay_k"] = e[det][1]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv("figures/reward_rm_test_disturbance_detectors.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    print(table.to_string(index=False))
    print("\nper scenario (window/after/never/before; median delay in k steps from the window start, over the runs it "
          "fires on after it):")
    for sc in SCENARIOS:
        t = table[table.scenario == sc]
        if t.empty:
            continue
        n_drift = t.drift_confirmed_k.notna().sum()
        line = f"{sc:<9} drifts (goalpost): {n_drift}/{len(t)}, median confirmation +{t.drift_confirmed_k.median():.0f}k | "
        for det in DETECTORS:
            c = t[det].value_counts()
            d = t.loc[t[det].isin(["window", "after"]), f"{det} delay_k"]
            line += (f"{det}: {c.get('window', 0)}/{c.get('after', 0)}/{c.get('never', 0)}/{c.get('before', 0)}"
                     f" ({'-' if d.empty else f'+{d.median():.0f}k'})  ")
        print(line)
    draw()


def draw():
    panels = [("true", "Mean episode\ntrue reward")] + [(c, " ".join(MEASURES[c][0].split())) for c, _ in DETECTORS.values()]
    fig_, axes = plt.subplots(len(panels), 1, figsize=(TEXTWIDTH, 1.6 + 1.25 * len(panels)), sharex=True)
    lts = locked[0]["ts"].to_numpy()
    for ax, (col, label) in zip(axes, panels):
        ax.axvspan(W0, W1, color="#e03131", alpha=0.18, linewidth=0, zorder=0)
        w = pd.DataFrame({s: locked[s][col].to_numpy() for s in SEEDS}, index=lts)
        ax.plot(lts, w.median(axis=1), color=LOCKED_COLOUR, linewidth=1.4, zorder=3)
        ax.fill_between(lts, w.quantile(0.25, axis=1), w.quantile(0.75, axis=1), color=LOCKED_COLOUR, alpha=0.15,
                        linewidth=0)
        for (sc, s), r in runs.items():
            colour = SCENARIOS[sc][1]
            m = r["ts"] > W0 - 40_000   # identical to the locked run before the window
            ax.plot(r["ts"][m], r[col][m], color=colour, linewidth=0.7, alpha=0.8, zorder=4)
            if col == "true":
                if (i := r.attrs["confirmed"]) is not None:
                    ax.plot(r["ts"].iloc[i], r[col].iloc[i], "X", color=colour, markersize=4.5, markeredgecolor="white",
                            markeredgewidth=0.5, zorder=6)
                continue
            det = next(k for k, (c, _) in DETECTORS.items() if c == col)
            cat, _, at = res[(sc, s)][det]
            if at is not None and cat != "before":
                ax.plot(at, r[col][r["ts"] == at].iloc[0], "o", color=colour, markersize=4, markeredgecolor="white",
                        markeredgewidth=0.5, zorder=6)
        if col != "true":
            thr = DETECTORS[next(k for k, (c, _) in DETECTORS.items() if c == col)][1]
            ax.axhline(thr, color=LC["large"], linestyle="--", linewidth=0.8, zorder=2)
            if col == "d":
                ax.axhline(-thr, color=LC["large"], linestyle="--", linewidth=0.8, zorder=2)
            ax.annotate(f"fires above {thr:g}" if col != "d" else f"large ±{thr:g}", (1.008, thr),
                        xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=FS["note"], color="#444444",
                        annotation_clip=False)
        ax.set_ylim(*PANEL_YLIM.get(col, (None, None)))
        if col == "d":
            lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, -1.0), max(hi, 2.0))
        ax.set_ylabel(label if col in ("true", "d") else "score", fontsize=FS["label"])
        if col not in ("true", "d"):
            ax.text(0.008, 0.95, label, transform=ax.transAxes, ha="left", va="top", fontsize=FS["label"],
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5), zorder=7)
        ax.tick_params(axis="both", which="major", labelsize=FS["tick"])
        ax.xaxis.get_offset_text().set_fontsize(FS["tick"])
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    axes[-1].set_xlabel("Steps", fontsize=FS["xlabel"])
    axes[-1].ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    axes[-1].set_xlim(600_000, lts[-1] + 4_000)
    axes[0].set_title("BlockedUnlockPickup: drift detectors on the disturbance runs", fontsize=FS["title"])
    handles = [Line2D([], [], color=LOCKED_COLOUR, linewidth=1.4), Patch(color=LOCKED_COLOUR, alpha=0.15)] + [
        Line2D([], [], color=c, linewidth=0.9) for _, c in SCENARIOS.values()] + [
        Patch(color="#e03131", alpha=0.18), Line2D([], [], marker="X", color="grey", linestyle="none", markersize=4.5),
        Line2D([], [], marker="o", color="grey", linestyle="none", markersize=4)]
    labels = ["Locked RM config (10 runs): median", "Locked RM config: IQR"] + [
        {"off": "reward off", "constant": "constant reward", "spin": "spinning rewarded",
         "ball": "carrying the ball rewarded"}[sc] for sc in SCENARIOS] + [
        "disturbance window", f"drift confirmed (true reward fell > {DROP} below its best so far)",
        "detector's first firing after the window start"]
    fig_.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=FS["legend"],
                frameon=False, handlelength=1.6, columnspacing=1.2, labelspacing=0.35)
    plt.tight_layout(rect=(0, 0.75 / fig_.get_figheight(), 1, 1), h_pad=0.0)
    plt.savefig("figures/reward_rm_test_disturbance_detectors.png", dpi=400)


if __name__ == "__main__":
    main()
