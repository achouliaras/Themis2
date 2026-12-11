"""Shared helpers of the KS audit (independent re-implementation; nothing is imported from the scratch scripts).

ks_pct(cur_pct, base_pct): the KS D of two distributions given only their 0..100th percentiles, read the way the drift
figure reads them (each percentile vector linearly interpolated to a quantile function on 1001 levels; the CDF is the
inverse of that piecewise-linear quantile function, right-continuous at runs of equal percentiles, i.e. point masses).
It is written from the description of the method, then compared line-by-line with figure.py's ks() (see a2_impl.py).
"""
import numpy as np
import pandas as pd

REPO = "/home/achouliaras/experiments/Themis2"
B = f"{REPO}/logs/MiniGrid-BlockedUnlockPickup-v0/PPO"
LINES = ["AEGIS_C_rmt_final_pretrain", "AEGIS_C_rmt_final_real", "AEGIS_C_rmt_final_pretrain_all",
         "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01"]
SHORT = {LINES[0]: "pretrain", LINES[1]: "real", LINES[2]: "pretrain_all", LINES[3]: "real_all"}
P101 = np.linspace(0, 1, 101)
U1001 = np.linspace(0, 1, 1001)


def pct(x):
    """The 0..100th percentiles of a sample, as ppo_rollout.py logs them (np.quantile, linear)."""
    return np.quantile(x, P101)


def qfun(p, levels=U1001):
    return np.interp(levels, P101, p)


def cdf_of(q, x, levels=U1001):
    # np.interp on a non-decreasing xp with repeats returns the value at the LAST repeat: right-continuous F
    return np.interp(x, q, levels, left=0.0, right=1.0)


def ks_q(qa, qb, levels=U1001):
    """sup_x |F_a(x) - F_b(x)| for two piecewise-linear quantile functions on `levels`: F_a - F_b is linear between
    consecutive knots of either function, so the sup is at a knot, either at the value (right limit) or just left
    of it (left limit, which differs from the value only at a point mass)."""
    x = np.union1d(qa, qb)
    span = max(x[-1] - x[0], 1e-12)
    best = 0.0
    for xx in (x, x - 1e-9 * span):
        best = max(best, float(np.max(np.abs(cdf_of(qa, xx, levels) - cdf_of(qb, xx, levels)))))
    return best


def ks_pct(pa, pb):
    return ks_q(qfun(pa), qfun(pb))


def load_run(group, seed):
    d = f"{B}/{group}/RM_TEST/{seed}"
    q = pd.read_csv(f"{d}/drift_quantiles.csv")
    dr = pd.read_csv(f"{d}/drift.csv")
    assert list(q["time/total_timesteps"]) == list(dr["time/total_timesteps"])
    Q = q[[f"q{i:03d}" for i in range(101)]].to_numpy(float)
    return Q, dr


def all_runs():
    return [(g, s) for g in LINES for s in range(10)]
