"""Robust d against d and U3, all on d's scale: three readings that coincide for two normal distributions of equal sd
(robust d by AKP's 0.642 rescaling, U3 through Phi^-1). Their disagreements, from the smoothed values the detectors see:
  robust gap   Phi^-1(U3) - robust d   U3 against robust d (both ignore the tails)
  tail gap     d - robust d            the mean and sd against the 20% trimmed mean and winsorized sd: the tails' share
  gap          Phi^-1(U3) - d          the gap of section 5.10, which is exactly robust gap - tail gap
Noise floors: 2,000 simulated pairs of iid normal rollouts of 4,096 steps through the same percentile pipeline (lower
bounds, since steps are not iid here).
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>"""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
runs, drifting, stable, TRAIL, P = fig["runs"], fig["drifting"], fig["stable"], fig["TRAIL"], fig["P"]
qf, signed_stats = fig["qf"], fig["signed_stats"]
N = 4096


def z(u3_centred):
    return norm.ppf(np.clip(np.asarray(u3_centred) + 0.5, 1e-6, 1 - 1e-6))


def readings(r):
    """A run's three smoothed readings on d's scale and their gaps."""
    out = pd.DataFrame({"d": r["d"], "robust_d": r["robust_d"], "z_u3": z(r["U3"])})
    out["robust_gap"] = out["z_u3"] - out["robust_d"]
    out["tail_gap"] = out["d"] - out["robust_d"]
    out["gap"] = out["z_u3"] - out["d"]
    out["rcombo"], out["rcombo_by_first"] = r["rcombo"], r["rcombo_by_first"]   # the kept detector (figure.py)
    return out


def floors(n_sim=2000, seed=0):
    """sd of each raw gap for iid normal rollouts with no change."""
    rng = np.random.default_rng(seed)
    g = {"robust_gap": [], "tail_gap": [], "gap": []}
    for _ in range(n_sim):
        b, c = rng.standard_normal(N), rng.standard_normal(N)
        base, cur = qf(np.quantile(b, P)), qf(np.quantile(c, P))
        st = signed_stats(cur, base, b.std())
        d, rd, zu = (c.mean() - b.mean()) / b.std(), st["robust_d"], z(st["U3"])
        g["robust_gap"].append(zu - rd)
        g["tail_gap"].append(d - rd)
        g["gap"].append(zu - d)
    return {k: float(np.std(v)) for k, v in g.items()}


data = {k: readings(r) for k, r in runs.items()}
# where robust d alone first fires at each level (it has no panel of its own in figure.py)
rd_fires = {(k, lv): fig["first_fire"](r["robust_d"].to_numpy(), t) for k, r in runs.items() for lv, t in
            fig["COHEN"].items()}

if __name__ == "__main__":
    fl = floors()
    print("iid-normal raw gap sd:", {k: round(v, 4) for k, v in fl.items()},
          f"(trailing-{TRAIL} mean of independent rollouts: /sqrt({TRAIL}))")
    worst = max(np.max(np.abs(o["gap"] - (o["robust_gap"] - o["tail_gap"]))) for o in data.values())
    print(f"identity gap = robust gap - tail gap holds to {worst:.1e}")
    rows = []
    for k in drifting:
        r, o = runs[k], data[k]
        for at in ("onset", "confirmed"):
            i = r.attrs[at]
            rows.append(dict(run=f"{k[0].replace('AEGIS_C_rmt_', '')} s{k[1]}", at=at, d=o["d"][i],
                             robust_d=o["robust_d"][i], z_u3=o["z_u3"][i], robust_gap=o["robust_gap"][i],
                             tail_gap=o["tail_gap"][i], gap=o["gap"][i]))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    st = pd.DataFrame([{c: data[k][c].abs().max() for c in ("robust_gap", "tail_gap", "gap")} for k in stable])
    print("\nstable runs (31), max |gap| per run: median [min, max]")
    print(pd.DataFrame({"median": st.median(), "min": st.min(), "max": st.max()}).round(3).T.to_string())
