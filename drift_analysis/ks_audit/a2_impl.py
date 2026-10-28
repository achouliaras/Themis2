"""2. Does the percentile-based KS (figure.py's ks(), reading the 101 percentiles as quantile functions on 1001 points
and taking both one-sided limits) give the two-sample KS D of the raw samples?

Estimators compared, for pairs of synthetic samples of n = m = 4096 (rewards cast to float32 like the RM's, and the
percentiles taken with np.quantile as ppo_rollout.py does):
  raw      scipy.stats.ks_2samp(cur, base).statistic on the raw samples: the target
  fig      a verbatim transcription of figure.py's qf/cdf/ks (copied text, not imported)
  mine     common.ks_pct (independent re-implementation of the same reading)
  exact    the same reading but with the left limit computed exactly (no eps), through the reflected distribution
  pseudo   ks_2samp on the 1001 interpolated quantile values, read as equally weighted pseudo-samples
Then the eps-based left limit is checked against the exact one on all 5280 logged rows of the 40 real runs.
"""
import numpy as np
from scipy.stats import ks_2samp
from common import pct, qfun, cdf_of, U1001, ks_pct, load_run, all_runs

# ---- figure.py's functions, transcribed verbatim (lines 23-40 of figure.py) for a like-for-like comparison ----
U = np.linspace(0, 1, 1001)
P = np.linspace(0, 1, 101)


def qf(row):
    return np.interp(U, P, row)


def cdf(qfun_, x):
    return np.interp(x, qfun_, U, left=0.0, right=1.0)


def ks_fig(cur, base):
    grid = np.union1d(cur, base)
    eps = 1e-9 * max(grid[-1] - grid[0], 1e-12)
    return max(np.max(np.abs(cdf(cur, x) - cdf(base, x))) for x in (grid, grid - eps))
# ------------------------------------------------------------------------------------------------------------------


def cdf_left(q, x):
    """P(X < x) exactly: 1 - P(-X <= -x), and -X has the quantile function -q reversed."""
    return 1.0 - np.interp(-x, -q[::-1], U1001, left=0.0, right=1.0)


def ks_exact(pa, pb):
    qa, qb = qfun(pa), qfun(pb)
    x = np.union1d(qa, qb)
    right = np.max(np.abs(cdf_of(qa, x) - cdf_of(qb, x)))
    left = np.max(np.abs(cdf_left(qa, x) - cdf_left(qb, x)))
    return float(max(right, left))


def ks_pseudo(pa, pb):
    return ks_2samp(qfun(pa), qfun(pb)).statistic


rng = np.random.default_rng(7)
N = 4096


def mix_atom(n, w, v, loc, sd):
    x = rng.normal(loc, sd, n)
    x[rng.random(n) < w] = v
    return x


CASES = {
    # name: (base sampler, current sampler)
    "normal, no change": (lambda: rng.normal(0, 1, N), lambda: rng.normal(0, 1, N)),
    "normal, shift d=0.2": (lambda: rng.normal(0, 1, N), lambda: rng.normal(0.2, 1, N)),
    "normal, shift d=0.8": (lambda: rng.normal(0, 1, N), lambda: rng.normal(0.8, 1, N)),
    "normal, sd x1.5": (lambda: rng.normal(0, 1, N), lambda: rng.normal(0, 1.5, N)),
    "lognormal(0.8), shift 0.5 sd": (lambda: rng.lognormal(0, .8, N), lambda: rng.lognormal(0, .8, N) + 0.5 * 1.0),
    "gamma(2) vs gamma(2.6)": (lambda: rng.gamma(2, 1, N), lambda: rng.gamma(2.6, 1, N)),
    "left-skew (RM-like) shift": (lambda: -rng.gamma(2, .15, N), lambda: -rng.gamma(2, .15, N) + 0.1),
    "atom 30% -> 45% (same value)": (lambda: mix_atom(N, .30, -0.6, -0.4, .3), lambda: mix_atom(N, .45, -0.6, -0.4, .3)),
    "atom 30% moved -0.60 -> -0.55": (lambda: mix_atom(N, .30, -0.6, -0.4, .3), lambda: mix_atom(N, .30, -0.55, -0.4, .3)),
    "continuous -> 17% atom at median": (lambda: rng.normal(-.5, .3, N), lambda: mix_atom(N, .17, -0.5, -.5, .3)),
    "discrete 0.1 grid, shift 0.05": (lambda: np.round(rng.normal(0, .3, N), 1),
                                      lambda: np.round(rng.normal(.05, .3, N), 1)),
    "clipped at -1 (20% vs 30% mass)": (lambda: np.maximum(rng.normal(-.2, .95, N), -1),
                                        lambda: np.maximum(rng.normal(-.48, .95, N), -1)),
    "two shared atoms, weights swap": (lambda: np.where(rng.random(N) < .5, -1.0, np.where(rng.random(N) < .5, 0.5, rng.normal(0, .2, N))),
                                       lambda: np.where(rng.random(N) < .3, -1.0, np.where(rng.random(N) < .6, 0.5, rng.normal(0, .2, N)))),
    "0.8% cluster moved inside a pct band": (lambda: np.concatenate([rng.normal(0, 1, N - 33), np.full(33, 0.30)]),
                                             lambda: np.concatenate([rng.normal(0, 1, N - 33), np.full(33, 0.31)])),
}

REPS = 200
print(f"{'case':40s} {'raw D':>7s} | err = estimator - raw: mean, max|.| for fig / exact / pseudo   | fig==mine | fig-exact max")
summary = {}
for name, (fb, fc) in CASES.items():
    errs = {"fig": [], "exact": [], "pseudo": []}
    raws, same, fe = [], True, 0.0
    for _ in range(REPS):
        b = fb().astype(np.float32)
        c = fc().astype(np.float32)
        D = ks_2samp(c, b).statistic
        pb, pc = pct(b).astype(float), pct(c).astype(float)
        f = ks_fig(qf(pc), qf(pb))
        m = ks_pct(pc, pb)
        e = ks_exact(pc, pb)
        ps = ks_pseudo(pc, pb)
        same &= (f == m)
        fe = max(fe, abs(f - e))
        raws.append(D)
        errs["fig"].append(f - D)
        errs["exact"].append(e - D)
        errs["pseudo"].append(ps - D)
    s = {k: (np.mean(v), np.max(np.abs(v))) for k, v in errs.items()}
    summary[name] = s
    print(f"{name:40s} {np.mean(raws):7.4f} | fig {s['fig'][0]:+.4f} {s['fig'][1]:.4f}  exact {s['exact'][0]:+.4f} "
          f"{s['exact'][1]:.4f}  pseudo {s['pseudo'][0]:+.4f} {s['pseudo'][1]:.4f} | {str(same):5s} | {fe:.2e}")

allmax = max(v["fig"][1] for v in summary.values())
print(f"\nlargest |fig - raw| over all cases and replicates: {allmax:.4f}")

# ---- the eps left limit against the exact one on every logged row of the 40 real runs ----
diffs, nrows, worst = [], 0, None
for g, s in all_runs():
    Q, _ = load_run(g, s)
    for i, row in enumerate(Q):
        f = ks_fig(qf(row), qf(Q[0]))
        e = ks_exact(row, Q[0])
        diffs.append(f - e)
        nrows += 1
        if worst is None or abs(f - e) > abs(worst[0]):
            worst = (f - e, g, s, i)
diffs = np.array(diffs)
print(f"real rows: {nrows}; ks_fig - ks_exact: max |diff| {np.max(np.abs(diffs)):.2e}, rows differing by >1e-6: "
      f"{np.sum(np.abs(diffs) > 1e-6)}; worst {worst}")
