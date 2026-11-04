"""Vargha-Delaney A against d, on d's scale: for two normals of equal sd A = Phi(d / sqrt 2), so z_A = sqrt 2 * Phi^-1(A)
equals d. z_A is taken of the smoothed A, so it crosses a level exactly where the A detector does. A's published levels
are rounded (0.56 / 0.64 / 0.71), so on d's scale they sit at 0.214 / 0.507 / 0.783, not exactly at Cohen's.
  A gap         z_A - d
  A detector    |A - 0.5| > 0.21 (VD large) or |z_A - d| > 0.2 (Cohen small), fixed before scoring, as one score firing
                above 1
Noise floors: 2,000 simulated pairs of iid normal rollouts of 4,096 steps, A exact from the raw samples as at runtime
(lower bounds, since steps are not iid here).
A (drift.csv's rm_reward_vd_a) was removed on 2026-10-27, before the current runs, so this script (and a_vs_d_plot.py)
stops on them: its results are on the original 40 runs (DRIFT_DETECTION.md section 5.2, figures/old/).
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>"""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
runs, drifting, stable, TRAIL, COHEN, MEASURES = (fig[k] for k in ("runs", "drifting", "stable", "TRAIL", "COHEN",
                                                                   "MEASURES"))
first_fire, score = fig["first_fire"], fig["score"]
if not fig["logged"](["A"]):
    raise SystemExit("None of the runs logs A (drift/rm_reward_vd_a, removed on 2026-10-27): its review is on the "
                     "original 40 runs (DRIFT_DETECTION.md section 5.2, figures/old/reward_rm_test_a_vs_d.png)")
A_LEVELS = MEASURES["A"][2]
ACOMBO = {"A": A_LEVELS["large"], "A_gap": COHEN["small"]}
N = 4096


def z_a(a_centred):
    return np.sqrt(2) * norm.ppf(np.clip(np.asarray(a_centred) + 0.5, 1e-6, 1 - 1e-6))


def u3_z(u3_centred):
    return norm.ppf(np.clip(np.asarray(u3_centred) + 0.5, 1e-6, 1 - 1e-6))


def readings(r):
    out = pd.DataFrame({"d": r["d"], "robust_d": r["robust_d"], "A": r["A"], "z_a": z_a(r["A"])})
    out["A_gap"] = out["z_a"] - out["d"]
    out["U3_gap"] = u3_z(r["U3"]) - out["d"]   # section 5.10's gap, for comparison
    first_arm = out["A"].abs() / ACOMBO["A"]
    gap_arm = out["A_gap"].abs() / ACOMBO["A_gap"]
    out["acombo"], out["acombo_by_first"] = np.maximum(first_arm, gap_arm), first_arm >= gap_arm
    return out


def exact_a(cur, base):
    b = np.sort(base)
    lo, hi = np.searchsorted(b, cur, "left"), np.searchsorted(b, cur, "right")
    return float(np.mean(lo + 0.5 * (hi - lo)) / len(b))


def floors(n_sim=2000, seed=0):
    """sd of z_A and of the raw A gap for iid normal rollouts with no change."""
    rng = np.random.default_rng(seed)
    za, gap = [], []
    for _ in range(n_sim):
        b, c = rng.standard_normal(N), rng.standard_normal(N)
        z = float(z_a(exact_a(c, b) - 0.5))
        za.append(z)
        gap.append(z - (c.mean() - b.mean()) / b.std())
    return {"z_a": float(np.std(za)), "A_gap": float(np.std(gap))}


data = {k: readings(r) for k, r in runs.items()}
fires = {("A", lv): {k: r.attrs[("A", lv)] for k, r in runs.items()} for lv in A_LEVELS}
fires["A_gap"] = {k: first_fire(o["A_gap"].to_numpy(), ACOMBO["A_gap"]) for k, o in data.items()}
fires["acombo"] = {k: first_fire(o["acombo"].to_numpy(), 1.0) for k, o in data.items()}
fires["rcombo"] = {k: first_fire(r["rcombo"].to_numpy(), 1.0) for k, r in runs.items()}

if __name__ == "__main__":
    fl = floors()
    print("iid-normal raw sd:", {k: round(v, 4) for k, v in fl.items()}, f"(trailing-{TRAIL} mean: /sqrt({TRAIL}))")
    print("A's levels on d's scale:", {lv: round(float(z_a(t)), 3) for lv, t in A_LEVELS.items()})
    rows = []
    for name, key in (("A medium", ("A", "medium")), ("A large", ("A", "large")), ("A gap 0.2 alone", "A_gap"),
                      ("A detector: A large or A gap 0.2", "acombo"),
                      ("kept detector: robust d large or tail gap 0.2", "rcombo")):
        c, w, fa = score(fires[key])
        rows.append(dict(detector=name, **c, stable=fa, warn_median=np.median(w) if w else np.nan))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    for k in drifting:
        r = runs[k]
        print(f"{fig['run_name'](k)}: window {r.attrs['onset']}-{r.attrs['confirmed']}",
              {n: fires[n][k] for n in ("A_gap", "acombo", "rcombo")}, "A large", fires[("A", "large")][k])
    rows = []
    for k in drifting:
        r, o = runs[k], data[k]
        for at in ("onset", "confirmed"):
            i = r.attrs[at]
            rows.append(dict(run=f"{fig['run_name'](k)}", at=at, d=o["d"][i], z_a=o["z_a"][i],
                             A_gap=o["A_gap"][i], U3_gap=o["U3_gap"][i]))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    st = pd.DataFrame([{c: data[k][c].abs().max() for c in ("A_gap", "U3_gap")} for k in stable])
    print(f"\nstable runs ({len(stable)}), max |gap| per run: median [min, max]")
    print(pd.DataFrame({"median": st.median(), "min": st.min(), "max": st.max()}).round(3).T.to_string())
