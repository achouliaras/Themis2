"""3. Per-run calibrated KS thresholds: the KS distance between a run's baseline (its first RM rollout, read from its
101 percentiles) and the same distribution shifted by delta baseline sds (drift.csv's rm_reward_std, np.std of the 4096
rewards), delta = 0.2 / 0.5 / 0.8. And why they differ from the normal values 0.0797 / 0.1974 / 0.3108.

Key identity: shifting F right by s gives G(x) = F(x - s) <= F(x), so
    D(s) = sup_x [F(x) - F(x - s)] = sup_x P(x - s < X <= x)
the largest probability that any reward interval of width s = delta*sd holds. The calibrated threshold is a
concentration measure: for small delta, D ~ delta * (sd * peak density); for a normal, sd * peak density = 0.399.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import norm
from common import load_run, all_runs, SHORT, qfun, cdf_of, ks_pct, U1001, pct

DELTAS = (0.2, 0.5, 0.8)
NORMAL = {dl: 2 * norm.cdf(dl / 2) - 1 for dl in DELTAS}


def window_mass(q, s):
    """max_x F(x) - F(x - s) over the knots of the piecewise-linear CDF (and the knots + s): the densest interval of
    width s, its mass, and its centre's quantile level."""
    x = np.union1d(q, q + s)
    m = cdf_of(q, x) - cdf_of(q, x - s)
    i = int(np.argmax(m))
    return float(m[i]), float(cdf_of(q, np.array([x[i] - s / 2]))[0])


rows = []
for g, s in all_runs():
    Q, dr = load_run(g, s)
    p = Q[0]
    q = qfun(p)
    sd = float(dr["drift/rm_reward_std"].iloc[0])
    mean = float(dr["drift/rm_reward_mean"].iloc[0])
    r = {"group": SHORT[g], "seed": s, "sd_logged": sd}
    for dl in DELTAS:
        r[f"cal_{dl}"] = ks_pct(p + dl * sd, p)
        wm, lev = window_mass(q, dl * sd)
        r[f"win_{dl}"] = wm
        r[f"winlevel_{dl}"] = lev
    # shapes of the baseline, from its quantile function read as 1001 equally weighted points
    z = (q - q.mean()) / q.std()
    med = np.interp(.5, U1001, q)
    Pq = lambda u: float(np.interp(u, U1001, q))
    r.update(
        sd_from_pct_over_logged=q.std() / sd,
        mean_from_pct_minus_logged_over_sd=(q.mean() - mean) / sd,
        skew=float(np.mean(z ** 3)),
        exkurt=float(np.mean(z ** 4) - 3),
        bowley=(Pq(.75) + Pq(.25) - 2 * med) / (Pq(.75) - Pq(.25)),
        kelly=(Pq(.9) + Pq(.1) - 2 * med) / (Pq(.9) - Pq(.1)),
        moors=((Pq(.875) - Pq(.625)) + (Pq(.375) - Pq(.125))) / (Pq(.75) - Pq(.25)),
        madsd_over_sd=1.4826 * np.median(np.abs(q - med)) / sd,
        iqr_over_sd=(Pq(.75) - Pq(.25)) / sd,
        # peak density in sd units: the densest 1-percentile band (normal: 0.399 at the mode)
        peak_dens_sd=float(np.max(0.01 / np.maximum(np.diff(p), 1e-15)) * sd),
        peak_band=int(np.argmax(0.01 / np.maximum(np.diff(p), 1e-15))),
        # 5%-wide bands, less noisy
        peak_dens5_sd=float(np.max(0.05 / (p[5:] - p[:-5])) * sd),
        lo_tail_sd=(p[1] - p[0]) / sd, hi_tail_sd=(p[100] - p[99]) / sd,
        range_sd=(p[100] - p[0]) / sd,
        mean_z_of_median=(med - mean) / sd,
        n_tied_adjacent=int(np.sum(np.diff(p) == 0)),
    )
    rows.append(r)
df = pd.DataFrame(rows)
# next to this script, where ks_vs_d.py reads it (whatever the working directory)
df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a3_calibrated.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print("identity check, KS of the shift == densest-window mass: max |diff| =",
      max(abs(df[f"cal_{dl}"] - df[f"win_{dl}"]).max() for dl in DELTAS))
print("logged sd vs sd of the 1001-point quantile function: ratio median %.4f range %.4f-%.4f" %
      (df.sd_from_pct_over_logged.median(), df.sd_from_pct_over_logged.min(), df.sd_from_pct_over_logged.max()))
print("\ncalibrated KS thresholds over the 40 runs (normal theory in brackets)")
for dl in DELTAS:
    c = df[f"cal_{dl}"]
    print(f"  delta {dl}: median {c.median():.4f}  mean {c.mean():.4f}  range {c.min():.4f}-{c.max():.4f}  "
          f"IQR {c.quantile(.25):.4f}-{c.quantile(.75):.4f}  [{NORMAL[dl]:.4f}]  runs above normal: "
          f"{(c > NORMAL[dl]).sum()}/40;  ratio to normal median {np.median(c / NORMAL[dl]):.3f}")
print("\nper group (median [min-max]) of the large (0.8) calibrated threshold")
print(df.groupby("group")["cal_0.8"].agg(["median", "min", "max"]).round(4))

cols = ["group", "seed", "cal_0.2", "cal_0.5", "cal_0.8", "winlevel_0.8", "skew", "exkurt", "bowley", "kelly", "moors",
        "madsd_over_sd", "peak_dens_sd", "peak_dens5_sd", "peak_band", "lo_tail_sd", "hi_tail_sd", "range_sd",
        "mean_z_of_median"]
print("\n", df[cols].round(3).to_string(index=False))

print("\nshape summaries over 40 baselines (median [min, max]); normal reference in brackets")
ref = {"skew": 0, "exkurt": 0, "bowley": 0, "kelly": 0, "moors": 1.233, "madsd_over_sd": 1.0, "iqr_over_sd": 1.349,
       "peak_dens_sd": 0.399, "peak_dens5_sd": 0.399, "mean_z_of_median": 0.0, "range_sd": float("nan")}
for k, v in ref.items():
    print(f"  {k:18s} {df[k].median():+.3f} [{df[k].min():+.3f}, {df[k].max():+.3f}]   ({v})")
print("\nSpearman correlation with the large calibrated threshold:")
for k in ["peak_dens5_sd", "peak_dens_sd", "moors", "exkurt", "madsd_over_sd", "iqr_over_sd", "skew", "kelly",
          "bowley", "range_sd", "lo_tail_sd"]:
    print(f"  {k:16s} {df['cal_0.8'].corr(df[k], method='spearman'):+.3f}")
print("ties in baseline percentiles: total", df.n_tied_adjacent.sum())

# procedure noise: the same calibration on iid normal samples of 4096 (percentiles, sd = np.std)
rng = np.random.default_rng(3)
sim = {dl: [] for dl in DELTAS}
for _ in range(500):
    x = rng.standard_normal(4096).astype(np.float32)
    p = pct(x).astype(float)
    for dl in DELTAS:
        sim[dl].append(ks_pct(p + dl * float(np.std(x)), p))
print("\nthe calibration applied to iid normal samples of n = 4096 (500 reps): mean [2.5%, 97.5%]")
for dl in DELTAS:
    a = np.array(sim[dl])
    print(f"  delta {dl}: {a.mean():.4f} [{np.quantile(a, .025):.4f}, {np.quantile(a, .975):.4f}]  (theory {NORMAL[dl]:.4f})")

# reference families with sd 1: what the densest delta-window holds
print("\ndensest-window (= shift KS) for reference shapes with the same sd, delta 0.2/0.5/0.8:")
from scipy import stats
fams = {"normal": stats.norm(), "uniform": stats.uniform(-np.sqrt(3), 2 * np.sqrt(3)), "laplace": stats.laplace(scale=1 / np.sqrt(2)),
        "logistic": stats.logistic(scale=np.sqrt(3) / np.pi), "t(5)": stats.t(5, scale=np.sqrt(3 / 5)),
        "gamma(4) skew 1": stats.gamma(4, scale=0.5), "gamma(2) skew 1.41": stats.gamma(2, scale=1 / np.sqrt(2)),
        "exponential": stats.expon(), "bimodal +-0.9, sd .436": stats.norm(0.9, 0.4359)}
for name, f in fams.items():
    out = []
    for dl in DELTAS:
        if name.startswith("bimodal"):
            F = lambda x: 0.5 * stats.norm.cdf(x, -0.9, 0.4359) + 0.5 * stats.norm.cdf(x, 0.9, 0.4359)
        else:
            F = f.cdf
        xs = np.linspace(-8, 8, 160001)
        out.append(np.max(F(xs) - F(xs - dl)))
    print(f"  {name:24s} " + "  ".join(f"{v:.4f}" for v in out))
