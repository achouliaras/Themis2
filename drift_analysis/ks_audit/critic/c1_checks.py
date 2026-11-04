"""Critic checks of the two KS-threshold reports (read-only on the repo).
History: written for the KS-threshold audit of 2026-10-27 on the original 40 runs (9 drifting). It reads the
current goalpost.csv and runs, so its .out file (regenerated 2026-11-02) is not that audit's result: the numbers of
record are in DRIFT_DETECTION.md, section 5.6.
Run: OMP_NUM_THREADS=2 python3 -I <this file>"""
import os
import sys
import numpy as np, pandas as pd
from scipy import stats, optimize, integrate
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ks_audit"))
from common import ks_pct, load_run, all_runs, SHORT, qfun  # noqa: E402

print("1. KS vs total variation (TV = 1 - OVL) when densities cross more than once")
def ks_tv(f0, F0, f1, F1, lo=-30, hi=30, n=600001):
    x = np.linspace(lo, hi, n)
    ks = np.max(np.abs(F0(x) - F1(x)))
    tv = 0.5 * np.trapz(np.abs(f0(x) - f1(x)), x)
    return ks, tv
cases = {
    "normal shift d=0.8": (norm(0, 1), norm(0.8, 1)),
    "normal sd x1.5, same mean": (norm(0, 1), norm(0, 1.5)),
    "normal sd x2, same mean": (norm(0, 1), norm(0, 2)),
    "normal d=0.5 and sd x1.5": (norm(0, 1), norm(0.5, 1.5)),
    "bimodal mix vs shifted mix": (None, None),
}
for name, (a, b) in cases.items():
    if a is None:
        mix = lambda m: (lambda x: 0.5 * norm.pdf(x, -1.5 + m, .5) + 0.5 * norm.pdf(x, 1.5 + m, .5),
                         lambda x: 0.5 * norm.cdf(x, -1.5 + m, .5) + 0.5 * norm.cdf(x, 1.5 + m, .5))
        (f0, F0), (f1, F1) = mix(0), mix(0.8)
    else:
        f0, F0, f1, F1 = a.pdf, a.cdf, b.pdf, b.cdf
    ks, tv = ks_tv(f0, F0, f1, F1)
    print(f"  {name:30s} KS {ks:.4f}  TV {tv:.4f}  ratio {ks / tv:.3f}")

print("\n2. Pure spread change (equal means, so Cohen's/Glass's d = 0) that reaches each KS threshold")
for lv, d in (("small", .2), ("medium", .5), ("large", .8)):
    target = 2 * norm.cdf(d / 2) - 1
    def g(s):
        x = np.linspace(0, 20, 200001)
        return np.max(np.abs(norm.cdf(x) - norm.cdf(x / s))) - target
    s_up = optimize.brentq(g, 1.0001, 50)
    s_dn = optimize.brentq(g, 0.02, 0.9999)
    print(f"  {lv:6s} KS {target:.4f}: sd ratio {s_up:.3f} (wider) or {s_dn:.3f} (narrower), d = 0")

print("\n3. Densest-window mass of width 0.8 sd for gamma(2) (report: 0.395)")
k = 2.0; th = 1 / np.sqrt(k)
G = stats.gamma(k, scale=th)
res = optimize.minimize_scalar(lambda a: -(G.cdf(a + 0.8) - G.cdf(a)), bounds=(0, 5), method="bounded")
print(f"  gamma(2): {-res.fun:.4f} at window [{res.x:.3f}, {res.x + 0.8:.3f}]")

print("\n4. Cliff's delta under the equal-variance normal model vs the Romano cutoffs")
for d in (.2, .5, .8):
    delta_normal = 2 * norm.cdf(d / np.sqrt(2)) - 1
    u2 = norm.cdf(d / 2); u1 = (2 * u2 - 1) / u2
    print(f"  d={d}: Cliff's delta of the normal pair {delta_normal:.4f}; Cohen U1 {u1:.4f}")

print("\n5. Real runs: trailing-5 mean of D vs D of the pooled 5-rollout window (mean >= pooled by convexity)")
gp = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "goalpost.csv"))
drifting = {(r.group, int(r.seed)): bool(r.drifting) for r in gp.itertuples()}
gaps, ff = [], {}
for g, s in all_runs():
    Q, dr = load_run(g, s)
    D = np.array([ks_pct(Q[i], Q[0]) for i in range(len(Q))])
    sm = pd.Series(D).rolling(5, min_periods=1).mean().to_numpy()
    base_q = qfun(Q[0])
    for i in range(5, len(Q)):
        pooled = np.sort(np.concatenate([qfun(Q[j]) for j in range(i - 4, i + 1)]))
        # pooled 5x1001 equally weighted quantile points vs the baseline's 1001: KS of two empirical-like sets
        x = np.union1d(pooled, base_q)
        Fp = np.searchsorted(pooled, x, "right") / len(pooled)
        Fb = np.interp(x, base_q, np.linspace(0, 1, 1001), left=0, right=1)
        gaps.append(sm[i] - np.max(np.abs(Fp - Fb)))
    ff[(g, s)] = dict(sm=sm, ts=dr["time/total_timesteps"].to_numpy())
gaps = np.array(gaps)
print(f"  trailing mean - pooled D: median {np.median(gaps):+.4f}, 95% {np.quantile(gaps, .95):+.4f}, "
      f"min {gaps.min():+.4f}")

print("\n6. First firing of the trailing-5 KS at each normal-theory level, stable vs drifting runs")
n_drifting = sum(drifting[k] for k in ff)
n_stable = len(ff) - n_drifting
for lv, d in (("small", .2), ("medium", .5), ("large", .8)):
    thr = 2 * norm.cdf(d / 2) - 1
    st = [k for k in ff if not drifting[k] and np.any(ff[k]["sm"] > thr)]
    dr_ = [k for k in ff if drifting[k] and np.any(ff[k]["sm"] > thr)]
    print(f"  {lv:6s} {thr:.3f}: stable runs ever above {len(st)}/{n_stable}, drifting ever above {len(dr_)}/{n_drifting}")
    # sensitivity to a +-0.02 move of the threshold
for thr in (0.28, 0.29, 0.30, 0.311, 0.32, 0.33, 0.34):
    st = sum(np.any(ff[k]["sm"] > thr) for k in ff if not drifting[k])
    dr_ = sum(np.any(ff[k]["sm"] > thr) for k in ff if drifting[k])
    print(f"   thr {thr:.3f}: stable {st}/{n_stable}, drifting {dr_}/{n_drifting}")

print("\n7. Max of the trailing-5 KS per stable run (how close the 'large' line is to the stable envelope)")
mx = sorted((ff[k]["sm"].max(), SHORT[k[0]], k[1]) for k in ff if not drifting[k])
print("  top 5 stable:", [(round(a, 3), b, c) for a, b, c in mx[-5:]])

print("\n8. Ties in the logged percentiles")
nt, mxrun, base_ties = 0, 0, 0
for g, s in all_runs():
    Q, _ = load_run(g, s)
    for i, row in enumerate(Q):
        eq = np.diff(row) == 0
        if eq.any():
            # longest run of equal adjacent percentiles (number of equal values)
            best, cur = 0, 0
            for e in eq:
                cur = cur + 1 if e else 0
                best = max(best, cur)
            if i == 0:
                base_ties += 1
            else:
                nt += 1
            mxrun = max(mxrun, best + 1)
print(f"  baselines with ties {base_ties}/40; later rows with ties {nt}; longest run of equal percentiles {mxrun}")
