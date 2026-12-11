"""1. KS distance of N(0,1) vs N(d,1): closed form, where the max gap is, numerical and Monte-Carlo checks, and the
sampling distribution of the estimated D at the rollout size n = m = 4096 (raw samples and 101-percentile reading)."""
import numpy as np
from scipy.stats import norm, ks_2samp
from scipy.optimize import minimize_scalar
from common import pct, ks_pct

rng = np.random.default_rng(20261027)
print("d    closed 2Phi(d/2)-1   grid max  argmax   optimizer argmax   MC n=m=2e6 (ks_2samp)")
for d in (0.2, 0.5, 0.8):
    closed = 2 * norm.cdf(d / 2) - 1
    x = np.linspace(-10, 10, 2_000_001)
    gap = norm.cdf(x) - norm.cdf(x - d)
    i = np.argmax(np.abs(gap))
    opt = minimize_scalar(lambda t: -(norm.cdf(t) - norm.cdf(t - d)), bounds=(-5, 5), method="bounded")
    a = rng.standard_normal(2_000_000)
    b = rng.standard_normal(2_000_000) + d
    r = ks_2samp(a, b)
    print(f"{d:.1f}  {closed:.6f}            {gap[i]:.6f}  {x[i]:+.4f}   {opt.x:+.5f}            "
          f"{r.statistic:.5f} (at x={r.statistic_location:+.3f})")

print("\nSampling distribution of D-hat at n = m = 4096 (2000 replicates, iid normal)")
print("d     true    raw: mean   sd     5%    95%  | 101-pct reading: mean  sd    | mean |pct - raw|  max")
for d in (0.0, 0.2, 0.5, 0.8):
    true = 2 * norm.cdf(d / 2) - 1
    raw, pc = [], []
    for _ in range(2000):
        a = rng.standard_normal(4096)
        b = rng.standard_normal(4096) + d
        raw.append(ks_2samp(a, b).statistic)
        pc.append(ks_pct(pct(b), pct(a)))
    raw, pc = np.array(raw), np.array(pc)
    print(f"{d:.1f}  {true:.4f}  {raw.mean():.4f}  {raw.std():.4f}  {np.quantile(raw, .05):.4f}  "
          f"{np.quantile(raw, .95):.4f} | {pc.mean():.4f}  {pc.std():.4f}       | {np.mean(np.abs(pc - raw)):.4f}  "
          f"{np.max(np.abs(pc - raw)):.4f}")
