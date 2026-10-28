"""Where Cohen's U3 and Cohen's d disagree, and why. Both are put on d's scale: under two normal distributions of equal
sd, U3 = Phi(d), so z_U3 = Phi^-1(U3) equals d. Since Phi^-1 is increasing, the U3 detector fires exactly where z_U3 of
the smoothed U3 crosses d's thresholds, so one axis compares the two detectors.

The gap z_U3 - d is split in two, per rollout, then smoothed like the detectors:
  spread part  d / r - d, with r = sd_cur / sd_base. For two normals of unequal sd, U3 = Phi((mu_cur - mu_base) / sd_cur)
               = Phi(d / r), so this is the whole gap when both rollouts are normal.
  shape part   z_U3 - d / r: what normality with a changed sd does not explain.
And how far each rollout is from a normal: D_N = max |F(x) - Phi((x - mean) / sd)|, the KS distance to the normal of
the same mean and sd (the Lilliefors statistic, used descriptively), from the percentiles.
Noise floors: 2,000 simulated pairs of iid normal rollouts of 4,096 steps through the same percentile pipeline. Steps
are not iid here (section 1 of DRIFT_DETECTION.md), so these are lower bounds on the noise.
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>"""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
B, PRE, QCOLS, TRAIL, U = fig["B"], fig["PRE"], fig["QCOLS"], fig["TRAIL"], fig["U"]
qf, cdf, runs, drifting, stable = fig["qf"], fig["cdf"], fig["runs"], fig["drifting"], fig["stable"]
COMBO = fig["COMBO"]   # the combined detector: |d| > Cohen large or |Phi^-1(U3) - d| > Cohen small
N = 4096


def d_normal(q, mean, sd):
    """KS distance of the rollout (quantile function on U) to the normal of its own mean and sd."""
    return float(np.max(np.abs(U - norm.cdf((q - mean) / sd))))


def per_rollout(mean, sd, Q):
    """Raw (unsmoothed) per-rollout quantities, rollout 0 the baseline."""
    base = qf(Q[0])
    base_med = np.interp(0.5, U, base)
    rows = []
    for i in range(len(Q)):
        cur = qf(Q[i])
        u3 = 1.0 - cdf(cur, base_med)
        d = (mean[i] - mean[0]) / sd[0]
        r = sd[i] / sd[0]
        rows.append(dict(d=d, z_u3=norm.ppf(np.clip(u3, 1e-6, 1 - 1e-6)), r=r, d_over_r=d / r,
                         d_n=d_normal(cur, mean[i], sd[i])))
    return pd.DataFrame(rows)


def load(key):
    g, s = key
    d = pd.read_csv(f"{B}/{g}/RM_TEST/{s}/drift.csv")
    q = pd.read_csv(f"{B}/{g}/RM_TEST/{s}/drift_quantiles.csv")
    keep = d["time/total_timesteps"] > PRE
    d, q = d[keep].reset_index(drop=True), q[q["time/total_timesteps"] > PRE].reset_index(drop=True)
    assert (d["time/total_timesteps"].to_numpy() == runs[key]["ts"].to_numpy()).all()
    raw = per_rollout(d["drift/rm_reward_mean"].to_numpy(), d["drift/rm_reward_std"].to_numpy(), q[QCOLS].to_numpy())
    out = raw.rolling(TRAIL, min_periods=1).mean()
    out["gap"] = out["z_u3"] - out["d"]
    out["spread"] = out["d_over_r"] - out["d"]
    out["shape"] = out["z_u3"] - out["d_over_r"]
    # what the U3 detector sees, on d's scale: Phi^-1 of the smoothed U3 (exactly the U3 detector's crossings)
    out["z_u3_det"] = norm.ppf(np.clip(runs[key]["U3"].to_numpy() + 0.5, 1e-6, 1 - 1e-6))
    # the gap between exactly what the two detectors see (the gap detector's input). It differs from `gap` (mean of
    # per-rollout Phi^-1) by a median 0.001 per run, but up to 0.28 late in runs where U3 nears 1 and Phi^-1 is steep
    out["gap_det"] = out["z_u3_det"] - out["d"]
    # the combined detector "large d or small gap" (section 5.10 of DRIFT_DETECTION.md) as one score: each arm's |value|
    # over its threshold, so it fires where the larger of the two first exceeds 1
    out["d_arm"] = out["d"].abs() / COMBO["d"]
    out["gap_arm"] = out["gap_det"].abs() / COMBO["gap"]
    out["combo"] = np.maximum(out["d_arm"], out["gap_arm"])
    out["d_n_raw"] = raw["d_n"]
    return out


def floors(n_sim=2000, seed=0):
    """Under iid normal rollouts with no change: the sd of the raw gap z_U3 - d, and D_N's 50th/95th/99th percentiles."""
    rng = np.random.default_rng(seed)
    gaps, dns = [], []
    for _ in range(n_sim):
        b, c = rng.standard_normal(N), rng.standard_normal(N)
        Qb, Qc = np.quantile(b, np.linspace(0, 1, 101)), np.quantile(c, np.linspace(0, 1, 101))
        df = per_rollout(np.array([b.mean(), c.mean()]), np.array([b.std(), c.std()]), np.stack([Qb, Qc]))
        gaps.append(df["z_u3"].iloc[1] - df["d"].iloc[1])
        dns.append(df["d_n"].iloc[1])
    return float(np.std(gaps)), np.percentile(dns, [50, 95, 99])


data = {k: load(k) for k in runs}

if __name__ == "__main__":
    gap_sd, dn_pct = floors()
    print(f"iid-normal noise: raw gap sd {gap_sd:.3f} (trailing-5 mean of independent rollouts: "
          f"{gap_sd / np.sqrt(TRAIL):.3f}); D_N 50/95/99th pct {dn_pct.round(4)}")
    rows = []
    for k in drifting:
        r, o = runs[k], data[k]
        for at in ("onset", "confirmed"):
            i = r.attrs[at]
            rows.append(dict(run=f"{k[0].replace('AEGIS_C_rmt_', '')} s{k[1]}", at=at,
                             d=o["d"][i], z_u3=o["z_u3"][i], gap=o["gap"][i], spread=o["spread"][i],
                             shape=o["shape"][i], d_n_base=o["d_n_raw"][0], d_n=o["d_n"][i]))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    st = pd.DataFrame([dict(gap_end=data[k]["gap"].iloc[-1], gap_maxabs=data[k]["gap"].abs().max(),
                            shape_maxabs=data[k]["shape"].abs().max(), d_n_base=data[k]["d_n_raw"][0],
                            d_n_end=data[k]["d_n"].iloc[-1], d_n_max=data[k]["d_n"].max()) for k in stable])
    print("\nstable runs (31): median [min, max]")
    print(pd.DataFrame({"median": st.median(), "min": st.min(), "max": st.max()}).round(3).T.to_string())
    allbase = [data[k]["d_n_raw"][0] for k in runs]
    print(f"\nbaseline D_N over all 40 runs: median {np.median(allbase):.3f}, range {min(allbase):.3f}-{max(allbase):.3f}")
