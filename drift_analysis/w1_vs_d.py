"""Wasserstein-1 / sd against d. With Delta(u) = Q_cur(u) - Q_base(u), the shift of the u-th quantile:
  d       = mean_u Delta(u) / sd          the signed average quantile shift (the mean's shift)
  W1 / sd = mean_u |Delta(u)| / sd        the unsigned average quantile shift
so W1/sd >= |d|, with equality exactly when every quantile moves the same way (any distribution, not only normals).
Writing up = mean_u max(Delta, 0) and down = mean_u max(-Delta, 0): d = (up - down)/sd, W1/sd = (up + down)/sd and
  W1 gap  W1/sd - |d| = 2 min(up, down) / sd: twice the quantile movement against the main direction.
Smoothing keeps the order (trailing mean of W1/sd >= |trailing mean of d|), but d is the exact logged one while W1 is
from the percentiles, so the gap can dip a few thousandths below 0.
Two detectors, fixed before scoring:
  W1 large          W1/sd > 0.8 (= |d| + W1 gap > 0.8)
  W1 detector       |d| > 0.8 or W1 gap > 0.2, as one score firing above 1 (the same OR form as the others)
The same variation families as the earlier measures, for parity (all levels fixed before scoring; an OR fires at the
first firing of any of its arms):
  grid (as section 5.10)    reference arm d, W1 or both at medium/large, with no gap, W1 gap 0.2 or 0.5
  cross (as section 5.4)    reference arm d, robust d or W1, with the W1 gap or the tail gap (d - robust d) at 0.2
Noise floors: 2,000 simulated pairs of iid normal rollouts of 4,096 steps through the same percentile pipeline (lower
bounds, since steps are not iid here); W1 and its gap are unsigned, so their floors are a mean and a 95th percentile.
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>"""
import io, os, contextlib, runpy
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
runs, drifting, stable, TRAIL, P, COHEN, B, PRE, QCOLS = (fig[k] for k in (
    "runs", "drifting", "stable", "TRAIL", "P", "COHEN", "B", "PRE", "QCOLS"))
qf, first_fire, score = fig["qf"], fig["first_fire"], fig["score"]
WCOMBO = fig["WCOMBO"]
N = 4096


def readings(r):
    out = pd.DataFrame({"d": r["d"], "W1": r["W1"]})
    out["abs_d"] = out["d"].abs()
    out["W1_gap"] = out["W1"] - out["abs_d"]
    first_arm, gap_arm = out["abs_d"] / WCOMBO["d"], out["W1_gap"] / WCOMBO["W1_gap"]
    out["wcombo"], out["wcombo_by_first"] = np.maximum(first_arm, gap_arm), first_arm >= gap_arm
    return out


def check_identity(key):
    """Per rollout (unsmoothed): W1/sd - |mean shift|/sd = 2 min(up, down)/sd on the percentile grid."""
    g, s = key
    q = pd.read_csv(f"{B}/{g}/RM_TEST/{s}/drift_quantiles.csv")
    Q = [qf(row) for row in q[q["time/total_timesteps"] > PRE][QCOLS].to_numpy()]
    worst = 0.0
    for cur in Q:
        delta = cur - Q[0]
        up, down = np.mean(np.maximum(delta, 0)), np.mean(np.maximum(-delta, 0))
        worst = max(worst, abs((np.mean(np.abs(delta)) - abs(np.mean(delta))) - 2 * min(up, down)))
    return worst


def floors(n_sim=2000, seed=0):
    """No-change W1/sd and W1 gap for iid normal rollouts: raw mean, and the 95th percentile of the trailing-5 mean of
    independent rollouts (approximated by averaging 5 independent draws)."""
    rng = np.random.default_rng(seed)
    w, gap = [], []
    for _ in range(n_sim):
        b, c = rng.standard_normal(N), rng.standard_normal(N)
        base, cur = qf(np.quantile(b, P)), qf(np.quantile(c, P))
        w1 = np.mean(np.abs(cur - base)) / b.std()
        w.append(w1)
        gap.append(w1 - abs((c.mean() - b.mean()) / b.std()))
    w, gap = np.array(w), np.array(gap)
    sm = lambda x: np.percentile(x[: len(x) // TRAIL * TRAIL].reshape(-1, TRAIL).mean(axis=1), 95)
    return {"W1_mean": float(w.mean()), "W1_p95_smoothed": float(sm(w)),
            "gap_mean": float(gap.mean()), "gap_p95_smoothed": float(sm(gap))}


data = {k: readings(r) for k, r in runs.items()}
fires = {("W1", lv): {k: first_fire(o["W1"].to_numpy(), t) for k, o in data.items()} for lv, t in COHEN.items()}
fires["W1_gap"] = {k: first_fire(o["W1_gap"].to_numpy(), WCOMBO["W1_gap"]) for k, o in data.items()}
fires["wcombo"] = {k: first_fire(o["wcombo"].to_numpy(), 1.0) for k, o in data.items()}
fires["rcombo"] = {k: first_fire(r["rcombo"].to_numpy(), 1.0) for k, r in runs.items()}
fires[("d", "large")] = {k: r.attrs[("d", "large")] for k, r in runs.items()}



def any_fire(*arms):
    """OR of (series name, threshold) arms: the first point any arm is beyond its threshold, per run."""
    def one(k):
        hits = [first_fire(src(k, c).to_numpy(), t) for c, t in arms]
        hits = [h for h in hits if h is not None]
        return min(hits) if hits else None
    return {k: one(k) for k in runs}


def src(k, c):
    return runs[k]["d"] - runs[k]["robust_d"] if c == "tail_gap" else runs[k][c] if c == "robust_d" else data[k][c]


def variations():
    """name -> fires, for the grid and cross families in the docstring."""
    out = {}
    for lv in ("medium", "large"):
        t = COHEN[lv]
        for ref, arms in (("d", [("d", t)]), ("W1", [("W1", t)]), ("d or W1", [("d", t), ("W1", t)])):
            for g in (None, COHEN["small"], 0.5):
                out[("grid", lv, g, ref + (" or W1 gap" if g else ""))] = any_fire(*arms, *([("W1_gap", g)] if g else []))
    for g in (COHEN["small"], 0.5):
        out[("grid", "none", g, "W1 gap alone")] = any_fire(("W1_gap", g))
    L, S = COHEN["large"], COHEN["small"]
    for ref in ("d", "robust_d", "W1"):
        for gap in ("W1_gap", "tail_gap"):
            out[("cross", "large", S, f"{ref.replace('_', ' ')} or {gap.replace('_', ' ')}")] = any_fire((ref, L), (gap, S))
    out[("cross", "large", S, "d / robust d / W1 or W1 gap or tail gap")] = any_fire(
        ("d", L), ("robust_d", L), ("W1", L), ("W1_gap", S), ("tail_gap", S))
    return out


if __name__ == "__main__":
    print(f"identity W1 gap = 2 min(up, down), per rollout: worst error {max(check_identity(k) for k in runs):.1e}")
    print("iid-normal no-change floors:", {k: round(v, 4) for k, v in floors().items()})
    rows = []
    for name, key in (("d large", ("d", "large")), ("W1 medium", ("W1", "medium")), ("W1 large", ("W1", "large")),
                      ("W1 gap 0.2 alone", "W1_gap"), ("W1 detector: d large or W1 gap 0.2", "wcombo"),
                      ("kept detector: robust d large or tail gap 0.2", "rcombo")):
        c, w, fa = score(fires[key])
        rows.append(dict(detector=name, **c, stable=fa, warn_median=np.median(w) if w else np.nan))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    for k in drifting:
        r = runs[k]
        print(f"{k[0].replace('AEGIS_C_rmt_final_', '')} s{k[1]}: window {r.attrs['onset']}-{r.attrs['confirmed']}",
              {n: fires[n][k] for n in ("W1_gap", "wcombo", "rcombo")}, "W1 large", fires[("W1", "large")][k],
              "d large", fires[("d", "large")][k])
    rows = []
    for k in drifting:
        r, o = runs[k], data[k]
        for at in ("onset", "confirmed"):
            i = r.attrs[at]
            rows.append(dict(run=f"{k[0].replace('AEGIS_C_rmt_', '')} s{k[1]}", at=at, d=o["d"][i], W1=o["W1"][i],
                             W1_gap=o["W1_gap"][i]))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    rows = []
    for (fam, lv, g, name), fi in variations().items():
        c, w, fa = score(fi)
        rows.append(dict(family=fam, level=lv, gap=g, detector=name, **c, stable=fa,
                         warn_median=np.median(w) if w else np.nan, late_runs=[f"{k[0].replace('AEGIS_C_rmt_final_', '')} s{k[1]}" for k in drifting if fi[k] is None or fi[k] >= runs[k].attrs["confirmed"]]))
    print("\nvariations")
    print(pd.DataFrame(rows).to_string(index=False))
    st = pd.DataFrame([{c: data[k][c].max() for c in ("W1", "W1_gap")} for k in stable])
    print("\nstable runs (31), max value per run: median [min, max]")
    print(pd.DataFrame({"median": st.median(), "min": st.min(), "max": st.max()}).round(3).T.to_string())
