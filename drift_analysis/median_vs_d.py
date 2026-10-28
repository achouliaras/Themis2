"""Median shift / MAD against d and robust d, all on d's scale (median/MAD and robust d equal d for normal data that only
shifts, by the 1.4826 and 0.642 rescalings). The median version of the kept detector, fixed before scoring:
  median gap        d - median/MAD: how far the mean moved minus how far the median moved, plus a units term
                    (sd against 1.4826 MAD of the baseline)
  median detector   |median/MAD| > 0.8 (large) or |d - median/MAD| > 0.2 (small), as one score, firing above 1
Noise floors: 2,000 simulated pairs of iid normal rollouts of 4,096 steps through the same percentile pipeline (lower
bounds, since steps are not iid here).
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>"""
import io, os, contextlib, runpy
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
runs, drifting, stable, TRAIL, P, COHEN = (fig[k] for k in ("runs", "drifting", "stable", "TRAIL", "P", "COHEN"))
qf, signed_stats, first_fire, score = fig["qf"], fig["signed_stats"], fig["first_fire"], fig["score"]
MCOMBO = {"median_mad": COHEN["large"], "median_gap": COHEN["small"]}
N = 4096


def readings(r):
    """A run's smoothed readings on d's scale, the median gap and the median detector's score."""
    out = pd.DataFrame({"d": r["d"], "robust_d": r["robust_d"], "median_mad": r["median_mad"]})
    out["median_gap"] = out["d"] - out["median_mad"]
    first_arm = out["median_mad"].abs() / MCOMBO["median_mad"]
    gap_arm = out["median_gap"].abs() / MCOMBO["median_gap"]
    out["mcombo"], out["mcombo_by_first"] = np.maximum(first_arm, gap_arm), first_arm >= gap_arm
    out["rcombo"] = r["rcombo"]
    return out


def floors(n_sim=2000, seed=0):
    """sd of median/MAD and of the raw median gap for iid normal rollouts with no change."""
    rng = np.random.default_rng(seed)
    mm, gap = [], []
    for _ in range(n_sim):
        b, c = rng.standard_normal(N), rng.standard_normal(N)
        st = signed_stats(qf(np.quantile(c, P)), qf(np.quantile(b, P)), b.std())
        mm.append(st["median_mad"])
        gap.append((c.mean() - b.mean()) / b.std() - st["median_mad"])
    return {"median_mad": float(np.std(mm)), "median_gap": float(np.std(gap))}


data = {k: readings(r) for k, r in runs.items()}
# first firings: median/MAD alone at each Cohen level, the median gap alone, and the two combined detectors
fires = {("median_mad", lv): {k: first_fire(o["median_mad"].to_numpy(), t) for k, o in data.items()}
         for lv, t in COHEN.items()}
fires["median_gap"] = {k: first_fire(o["median_gap"].to_numpy(), MCOMBO["median_gap"]) for k, o in data.items()}
fires["mcombo"] = {k: first_fire(o["mcombo"].to_numpy(), 1.0) for k, o in data.items()}
fires["rcombo"] = {k: first_fire(o["rcombo"].to_numpy(), 1.0) for k, o in data.items()}

if __name__ == "__main__":
    fl = floors()
    print("iid-normal raw sd:", {k: round(v, 4) for k, v in fl.items()}, f"(trailing-{TRAIL} mean: /sqrt({TRAIL}))")
    rows = []
    for name, key in (("median/MAD medium", ("median_mad", "medium")), ("median/MAD large", ("median_mad", "large")),
                      ("median gap 0.2 alone", "median_gap"),
                      ("median detector: median/MAD large or median gap 0.2", "mcombo"),
                      ("kept detector: robust d large or tail gap 0.2", "rcombo")):
        c, w, fa = score(fires[key])
        rows.append(dict(detector=name, **c, stable=fa, warn_median=np.median(w) if w else np.nan))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    for k in drifting:
        r = runs[k]
        print(f"{k[0].replace('AEGIS_C_rmt_final_', '')} s{k[1]}: window {r.attrs['onset']}-{r.attrs['confirmed']}",
              {n: fires[n][k] for n in ("median_gap", "mcombo", "rcombo")},
              "median/MAD large", fires[("median_mad", "large")][k])
    rows = []
    for k in drifting:
        r, o = runs[k], data[k]
        for at in ("onset", "confirmed"):
            i = r.attrs[at]
            rows.append(dict(run=f"{k[0].replace('AEGIS_C_rmt_', '')} s{k[1]}", at=at, d=o["d"][i],
                             robust_d=o["robust_d"][i], median_mad=o["median_mad"][i], median_gap=o["median_gap"][i],
                             tail_gap=o["d"][i] - o["robust_d"][i]))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    st = pd.DataFrame([{c: data[k][c].abs().max() for c in ("median_mad", "median_gap")} for k in stable])
    print("\nstable runs (31), max |value| per run: median [min, max]")
    print(pd.DataFrame({"median": st.median(), "min": st.min(), "max": st.max()}).round(3).T.to_string())
