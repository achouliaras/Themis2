"""Per-seed figures of the drift-prevention ablation (absolute values, no differences).

Per-seed dot plot: one column per line, in chains that each start from Locked and remove one more measure per column;
faint grey lines join the same seed (same pretrained checkpoint) along a chain.
Metrics (training phase only, i.e. after the switch at PRE, without its first SKIP points, as the training curves, the
AUC and the drift goalpost):
  q1..q4 = mean true return over each quarter of the training-phase iterations (q1 = early return)
  auc    = mean true return over the whole training phase
  final  = mean true return over the last 10 iterations
  collapsed = final < 0.5 (never recovered by the end of the run)
Run from the repo root: python3 scripts/replication/plot_ablation_seeds.py  (writes figures/reward_rm_train_ablation_seeds.png and
figures/reward_rm_train_ablation_table.csv).
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

B = "logs/MiniGrid-BlockedUnlockPickup-v0/PPO"; PRE = 462_848
# Training-phase points left out after the restart from the pretraining checkpoint (as plot_reward.py's RESTART_SKIP
# and tools/drift_analysis/figure.py's SKIP): the restarted envs let only quick episodes end in the first rollout
SKIP = 2
# (label, group, colour, marker): colours and markers as in plot_reward.py
G = [
     ("Locked", "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01", "#b88000", "*"),
     ("no critic\ncalib.", "AEGIS_C_rmt_abl_no_calib", "#1baf7a", "h"),
     ("no\nmeasures", "AEGIS_C_rmt_abl_none", "#555555", "X"),
     ("no KL", "AEGIS_C_rmt_abl_no_kl", "#eb6834", "^"),
     ("fixed KL", "AEGIS_C_rmt_abl_fixed_kl", "#e87ba4", "D"),
     ("random\nRM init", "AEGIS_C_rmt_abl_random_init", "#2a78d6", "v"),
     ("random\ninit, no KL", "AEGIS_C_rmt_abl_random_init_no_kl", "#4a3aa7", "P")]
GAP_AFTER = 3  # a gap between the calibration columns and the KL / RM-init columns (seed lines broken there)
SHOW = {"Locked": "Locked RM\nconfig"}  # display names
SEEDS = range(10)
YLABEL = "True episode return"
QUARTERS = ["q1", "q2", "q3", "q4"]  # (all in the table)
PLOT = ["q1"]  # the quarters in the figure


def run(g, s):
    df = pd.read_csv(f"{B}/{g}/RM_TEST/{s}/rollout.csv")
    df = df[df["time/total_timesteps"] > PRE].iloc[SKIP:].reset_index(drop=True)
    # the true reward of the episodes that ended in each rollout (as tools/drift_analysis/figure.py; SB3's 100-episode mean
    # lags when episodes get long)
    raw = df["rollout/ep_true_rew_mean"].astype(float).to_numpy()
    n = len(raw); q = np.array_split(np.arange(n), 4)
    out = {f"q{i + 1}": np.nanmean(raw[idx]) for i, idx in enumerate(q)}
    steps = df["time/total_timesteps"].to_numpy()
    out.update(auc=np.nanmean(raw), final=np.nanmean(raw[-10:]),
               **{f"q{i + 1}_steps": (steps[idx[0]], steps[idx[-1]]) for i, idx in enumerate(q)})
    return out


R = {lab: pd.DataFrame([run(g, s) for s in SEEDS]) for lab, g, _, _ in G}
for d in R.values():
    d["collapsed"] = d.final < 0.5


def iqm(x):
    x = np.sort(np.asarray(x)); k = len(x) // 4
    return x[k: len(x) - k].mean()


def boot_ci(x, f=iqm, n=10_000, rng=np.random.default_rng(0)):
    x = np.asarray(x); b = np.array([f(rng.choice(x, len(x))) for _ in range(n)])
    return np.percentile(b, [2.5, 97.5])


def below(lab, k):
    x = R[lab][k].to_numpy() - R["Locked"][k].to_numpy()
    return int((x < 0).sum()), wilcoxon(x).pvalue


# ---- table ----
rows = []
for lab, *_ in G:
    d = R[lab]; row = {"line": SHOW.get(lab, lab).replace("\n", " ")}
    for k in QUARTERS + ["auc"]:
        lo, hi = boot_ci(d[k]); row[f"{k} IQM [95% CI]"] = f"{iqm(d[k]):.3f} [{lo:.3f}, {hi:.3f}]"
        if lab == "Locked":
            row[f"{k}: seeds below Locked"] = "-"
        else:
            nb, p = below(lab, k); row[f"{k}: seeds below Locked"] = f"{nb}/{len(SEEDS)} (p={p:.3f})"
    row["final IQM"] = f"{iqm(d.final):.3f}"
    row["collapsed"] = f"{int(d.collapsed.sum())}"
    rows.append(row)
T = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(T.to_string(index=False))
os.makedirs("figures", exist_ok=True)
T.to_csv("figures/reward_rm_train_ablation_table.csv", index=False)
print("\nper seed")
for k in QUARTERS:
    print(k); [print(f"  {lab.replace(chr(10), ' '):24s}", np.round(R[lab][k].to_numpy(), 3)) for lab, *_ in G]

plt.rcParams.update({"font.size": 12})


def mark(ax, x, y, c, m, collapsed, s=60):
    """Seed markers; a collapsed seed (never recovers) gets an open marker."""
    size = s * (1.8 if m == "*" else 1)
    ax.scatter(x[~collapsed], y[~collapsed], color=c, marker=m, s=size, edgecolor="white", linewidth=0.8, zorder=3)
    ax.scatter(x[collapsed], y[collapsed], facecolor="white", edgecolor=c, marker=m, s=size, linewidth=1.6, zorder=3)


# ---- figure: per-seed dot plot, in chains starting from Locked ----
CHAINS = [
          ("critic calibration", ["Locked", "no critic\ncalib."]),
          ("KL: decaying, constant, none", ["Locked", "fixed KL", "no KL"]),
          ("measures removed one by one", ["Locked", "random\nRM init", "random\ninit, no KL", "no\nmeasures"])]
STYLE = {lab: (c, m) for lab, g, c, m in G}
cols, x, xs = [], 0.0, []
for title, labs in CHAINS:
    xs.append(np.arange(len(labs)) + x); cols.append(labs); x += len(labs) + 0.15
off = (np.arange(len(SEEDS)) - 4.5) * 0.025  # a fixed offset per seed, the same in every column
STEPS = {k: R["Locked"][f"{k}_steps"].iloc[0] for k in QUARTERS}  # (the same in every run)
fig, axes = plt.subplots(len(PLOT), 1, figsize=(8.8, 5.0 if len(PLOT) == 1 else 4.3 * len(PLOT)), squeeze=False)
axes = axes[:, 0]
for j, (ax, k) in enumerate(zip(axes, PLOT)):
    lockq = iqm(R["Locked"][k])
    ax.axhline(lockq, color=STYLE["Locked"][0], ls="--", lw=1, alpha=0.8, zorder=0)
    y0, y1 = 0.0, 1.0  # the full range of the return, in every panel
    pad = 0.03
    for (ctitle, labs), cx in zip(CHAINS, xs):
        V = np.stack([R[lab][k].to_numpy() for lab in labs])
        Vc = np.maximum(V, y0 + 0.4 * pad)
        for s in SEEDS:
            ax.plot(cx + off[s], Vc[:, s], color="0.78", lw=0.8, zorder=1)
        for i, lab in enumerate(labs):
            c, m = STYLE[lab]
            if lab != "Locked":  # (Locked's IQM is the dashed line across the panel)
                ax.hlines(iqm(V[i]), cx[i] - 0.32, cx[i] + 0.32, color="black", lw=2.2, zorder=2)
            col = R[lab].collapsed.to_numpy()
            mark(ax, cx[i] + off, Vc[i], c, m, col)
            for s9 in np.flatnonzero(col):
                txt = "never recovers" + (f"\n(off scale: {V[i, s9]:.2f})" if V[i, s9] < y0 else "")
                ax.annotate(txt, (cx[i] + off[s9], Vc[i, s9]), (cx[i] + 0.25, Vc[i, s9] + 3 * pad), fontsize=9,
                            color="0.3", arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8))
        if j == 0:
            ax.text(cx.mean(), 1.02, ctitle, ha="center", va="bottom", transform=ax.get_xaxis_transform(),
                    fontsize=11, color="0.25")
    allx = np.concatenate(xs)
    ax.set_xticks(allx, [SHOW.get(lab, lab) for labs in cols for lab in labs], fontsize=9.5)
    # The Locked RM config columns (the same runs, repeated at the start of each group): bold label, faint band
    for t, lab, xx in zip(ax.get_xticklabels(), [lab for labs in cols for lab in labs], allx):
        if lab == "Locked":
            t.set_fontweight("bold")
            ax.axvspan(xx - 0.4, xx + 0.4, color=STYLE["Locked"][0], alpha=0.08, lw=0, zorder=0)
    ax.set_xlim(allx[0] - 0.45, allx[-1] + 0.45)
    ax.set_ylim(y0, y1)
    a0, a1 = STEPS[k]
    if len(PLOT) > 1:  # (one panel: no title, for the thesis; the caption gives the window)
        ax.set_title(f"Quarter {k[1]} of the training phase: mean return over steps {a0 / 1e3:.0f}k\u2013{a1 / 1e3:.0f}k",
                     fontsize=12.5, pad=26 if j == 0 else 8)
    ax.set_ylabel("Early return (true episode return)" if k == "q1" else YLABEL)
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].legend([Line2D([], [], color="0.78", lw=0.8), Line2D([], [], color="black", lw=2.2),
            Line2D([], [], color=STYLE["Locked"][0], ls="--", lw=1),
            Line2D([], [], color="0.3", marker="^", mfc="white", ls="")],
           ["one seed (same pretrained checkpoint)", "IQM over seeds", "Locked RM config IQM", "seed that never recovers"],
           loc="lower left", ncol=2, frameon=True, framealpha=0.9, edgecolor="0.85", fontsize=10)  # (in the empty bottom)
fig.tight_layout(h_pad=1.5)
fig.savefig("figures/reward_rm_train_ablation_seeds.png", dpi=300)
print("saved")
