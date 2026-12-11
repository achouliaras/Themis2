"""4. KS values implied by other anchors (normal theory, equal sds), the balanced accuracy of the best single cutoff,
the KS test's critical values at n = m = 4096 (and with the 5-iteration trailing mean), what within-rollout
autocorrelation does to them (AR(1) simulation in the rollout's 8 x 512 layout), and an empirical noise floor from the
40 runs (KS between consecutive rollouts)."""
import os
import numpy as np, pandas as pd
from scipy.stats import norm, ks_2samp, kstwobign
from common import load_run, all_runs, ks_pct, SHORT

ks_of_d = lambda d: 2 * norm.cdf(d / 2) - 1
LEVELS = {"small": 0.2, "medium": 0.5, "large": 0.8}

print("Cohen d -> KS = 2Phi(d/2)-1, U3 = Phi(d), U3-0.5, U2 = Phi(d/2) = (1+KS)/2 (balanced accuracy of the best "
      "cutoff), OVL = 1-KS, A = Phi(d/sqrt2)")
for k, d in LEVELS.items():
    D = ks_of_d(d)
    print(f"  {k:6s} d={d}: KS {D:.4f}  U3 {norm.cdf(d):.4f}  U3-0.5 {norm.cdf(d) - .5:.4f}  U2 {norm.cdf(d / 2):.4f}  "
          f"bal.acc {(1 + D) / 2:.4f}  OVL {1 - D:.4f}  A {norm.cdf(d / np.sqrt(2)):.4f}")

print("\nVargha-Delaney A conventions -> d = sqrt2 * Phi^-1(A) -> KS")
for k, A in {"small": 0.56, "medium": 0.64, "large": 0.71}.items():
    d = np.sqrt(2) * norm.ppf(A)
    D = ks_of_d(d)
    print(f"  {k:6s} A={A}: d {d:.4f}  KS {D:.4f}  bal.acc {(1 + D) / 2:.4f}")

print("\nCohen U3 conventions (57.9 / 69.1 / 78.8 %) -> d = Phi^-1(U3) -> KS")
for k, u3 in {"small": .579, "medium": .691, "large": .788}.items():
    d = norm.ppf(u3)
    print(f"  {k:6s} U3={u3}: d {d:.4f}  KS {ks_of_d(d):.4f}")

# Numerical check that (1+D)/2 is the best single-cutoff balanced accuracy, on a normal pair
x = np.linspace(-6, 6, 120001)
for d in LEVELS.values():
    ba = 0.5 * (norm.cdf(x) + 1 - norm.cdf(x - d))   # predict "current" above the cutoff
    print(f"  best-cutoff balanced accuracy d={d}: {ba.max():.4f} at cutoff {x[ba.argmax()]:+.3f}; (1+D)/2 = {(1 + ks_of_d(d)) / 2:.4f}")

# ---- critical values at n = m = 4096 ----
n = 4096
print("\nKS two-sample critical values at n = m = 4096")
for a in (0.05, 0.01, 0.001):
    c = kstwobign.ppf(1 - a)
    print(f"  alpha {a}: asymptotic c = {c:.4f}, D_crit = c*sqrt(2/n) = {c * np.sqrt(2 / n):.5f}")
# exact: two samples whose ECDFs differ by exactly k/n (x = 0..n-1, y = x + k), scipy's exact p-value
for k in range(110, 135):
    p = ks_2samp(np.arange(n), np.arange(n) + k - 0.5, method="exact").pvalue
    if p < 0.05:
        print(f"  exact (scipy method='exact'): smallest D with p < 0.05 is {k}/{n} = {k / n:.5f} (p = {p:.4f})")
        break

rng = np.random.default_rng(11)


def null_draws(rho, reps=2000, envs=8, steps=512, trail=1):
    """Null 95th percentile of D-hat between a fixed baseline rollout and `trail` independent current rollouts
    (their D's averaged, as the trailing mean does), with AR(1) rewards in `envs` chains of `steps`."""
    def rollout():
        e = rng.standard_normal((envs, steps))
        if rho > 0:
            x = np.empty_like(e)
            x[:, 0] = e[:, 0]
            s = np.sqrt(1 - rho ** 2)
            for t in range(1, steps):
                x[:, t] = rho * x[:, t - 1] + s * e[:, t]
            e = x
        return e.ravel()
    out = []
    for _ in range(reps):
        b = rollout()
        out.append(np.mean([ks_2samp(rollout(), b).statistic for _ in range(trail)]))
    return np.array(out)


print("\nNull D-hat at n = m = 4096 by within-rollout AR(1) autocorrelation (8 chains x 512 steps)")
print("  rho    mean    95th    | n_eff = n(1-rho)/(1+rho)  -> 1.358*sqrt(2/n_eff) | 95th of 5-rollout trailing mean")
for rho in (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99):
    a = null_draws(rho, reps=600)
    t5 = null_draws(rho, reps=300, trail=5)
    ne = n * (1 - rho) / (1 + rho)
    print(f"  {rho:.2f}  {a.mean():.4f}  {np.quantile(a, .95):.4f}  | {ne:7.0f}  -> {1.3581 * np.sqrt(2 / ne):.4f}"
          f"              | {np.quantile(t5, .95):.4f}")

# ---- empirical noise floor from the runs: KS between consecutive rollouts, and rollout 2 vs the baseline ----
gp = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "goalpost.csv"))
drifting = {(r.group, int(r.seed)): bool(r.drifting) for r in gp.itertuples()}
consec, consec_stable, first, base_stable = [], [], [], []
for g, s in all_runs():
    Q, _ = load_run(g, s)
    c = [ks_pct(Q[i], Q[i - 1]) for i in range(1, len(Q))]
    consec += c
    first.append(c[0])
    if not drifting[(g, s)]:
        consec_stable += c
        base_stable += [ks_pct(Q[i], Q[0]) for i in range(1, len(Q))]
consec, consec_stable, first, base_stable = map(np.array, (consec, consec_stable, first, base_stable))
print(f"\nempirical, all 40 runs: KS(rollout t, rollout t-1): median {np.median(consec):.4f}, 5% {np.quantile(consec, .05):.4f}, "
      f"95% {np.quantile(consec, .95):.4f}; share > 0.030: {np.mean(consec > 0.030):.3f}")
print(f"  stable runs only ({sum(not v for v in drifting.values())}): median {np.median(consec_stable):.4f}, "
      f"95% {np.quantile(consec_stable, .95):.4f}")
print(f"  KS(rollout 2, baseline) over the 40 runs: median {np.median(first):.4f}, range {first.min():.4f}-{first.max():.4f}")
print(f"  stable runs, KS(rollout t, baseline), all t: median {np.median(base_stable):.4f}, 95% {np.quantile(base_stable, .95):.4f},"
      f" max {base_stable.max():.4f}; share > 0.0797 {np.mean(base_stable > .0797):.3f}, > 0.1974 {np.mean(base_stable > .1974):.3f},"
      f" > 0.3108 {np.mean(base_stable > .3108):.3f}")
# implied effective sample size if consecutive rollouts were iid draws of one distribution: E[D] ~ 0.8687*sqrt(2/n_eff)
# (two rollouts of n_eff each: D-hat ~ K * sqrt(2/n_eff), and K's median is kstwobign.ppf(0.5) = 0.8276)
ne = 2 * (kstwobign.ppf(0.5) / np.median(consec_stable)) ** 2
print(f"  if the consecutive-rollout KS were pure sampling noise, the implied n_eff would be ~{ne:.0f} of 4096 "
      f"(a lower bound on n_eff: the policy also changes between rollouts, so not all of it is noise)")
# the smoothed signal of the figure: trailing 5-rollout mean of KS vs the baseline, stable runs
sm = []
for g, s in all_runs():
    if drifting[(g, s)]:
        continue
    Q, _ = load_run(g, s)
    k = pd.Series([ks_pct(Q[i], Q[0]) for i in range(len(Q))]).rolling(5, min_periods=1).mean().to_numpy()
    sm.append(k)
allsm = np.concatenate(sm)
print(f"  stable runs, trailing-5 smoothed KS: share of points > 0.0797 {np.mean(allsm > .0797):.3f}, > 0.1974 "
      f"{np.mean(allsm > .1974):.3f}, > 0.3108 {np.mean(allsm > .3108):.3f}; runs ever > small/medium/large: "
      f"{sum(x.max() > .0797 for x in sm)}/{sum(x.max() > .1974 for x in sm)}/{sum(x.max() > .3108 for x in sm)} of {len(sm)}")
