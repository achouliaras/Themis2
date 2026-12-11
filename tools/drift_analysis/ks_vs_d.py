"""KS distance D against d, on d's scale. For two normals of equal sd shifted by d, D = 2 Phi(d/2) - 1 (= 2 U2 - 1 with
Cohen's U2 = Phi(d/2)), so z_KS = 2 Phi^-1((1 + D) / 2) equals |d| (KS is unsigned). z_KS is taken of the smoothed D,
so it crosses a level exactly where KS at the translated level (0.080 / 0.197 / 0.311) does.
  KS gap        z_KS - |d|: 0 for a normal pure shift; signed, as z_KS can fall short of |d| (two-sided, as the U3 gap)
  KS detector   |d| > 0.8 (large) or |z_KS - |d|| > 0.2 (small), fixed before scoring, as one score firing above 1.
                Its arms are the two parts of z_KS = |d| + KS gap, as for the W1 detector (section 5.7).
Unlike the W1 gap, the KS gap is 0 for a pure shift only if the baseline is normal: a pure shift of a non-normal
baseline gives D = the mass of its densest interval of width |d| sd (ks_audit/a3_calibrated.py), so z_KS != |d|.
shift_bias() computes that bias from each run's own baseline (the audit's a3_calibrated.csv has only the 4 data
lines' 40 runs).
Noise floors: 2,000 simulated pairs of iid normal rollouts of 4,096 steps through the same percentile pipeline (lower
bounds, since steps are not iid here).
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>"""
import io, os, contextlib, runpy
import numpy as np, pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
runs, drifting, stable, TRAIL, P, COHEN = (fig[k] for k in ("runs", "drifting", "stable", "TRAIL", "P", "COHEN"))
qf, ks, first_fire, score, B, QCOLS = (fig[k] for k in ("qf", "ks", "first_fire", "score", "B", "QCOLS"))
KCOMBO = {"d": COHEN["large"], "KS_gap": COHEN["small"]}
KS_LEVELS = {lv: 2 * norm.cdf(v / 2) - 1 for lv, v in COHEN.items()}   # Cohen's U2 table through D = 2 U2 - 1
N = 4096


def z_ks(D):
    return 2 * norm.ppf(np.clip((1 + np.asarray(D)) / 2, 1e-6, 1 - 1e-6))


def readings(r):
    out = pd.DataFrame({"d": r["d"], "KS": r["KS"], "z_ks": z_ks(r["KS"])})
    out["abs_d"] = out["d"].abs()
    out["KS_gap"] = out["z_ks"] - out["abs_d"]
    first_arm, gap_arm = out["abs_d"] / KCOMBO["d"], out["KS_gap"].abs() / KCOMBO["KS_gap"]
    out["kcombo"], out["kcombo_by_first"] = np.maximum(first_arm, gap_arm), first_arm >= gap_arm
    return out


def floors(n_sim=2000, seed=0):
    """No-change z_KS and KS gap for iid normal rollouts: raw mean and sd, and the 95th percentile of |.| of the
    trailing-5 mean of independent rollouts (approximated by averaging 5 independent draws)."""
    rng = np.random.default_rng(seed)
    z, gap = [], []
    for _ in range(n_sim):
        b, c = rng.standard_normal(N), rng.standard_normal(N)
        zk = float(z_ks(ks(qf(np.quantile(c, P)), qf(np.quantile(b, P)))))
        z.append(zk)
        gap.append(zk - abs((c.mean() - b.mean()) / b.std()))
    z, gap = np.array(z), np.array(gap)
    sm = lambda x: np.percentile(np.abs(x[: len(x) // TRAIL * TRAIL].reshape(-1, TRAIL).mean(axis=1)), 95)
    return {"z_ks_mean": float(z.mean()), "z_ks_p95_smoothed": float(sm(z)),
            "gap_mean": float(gap.mean()), "gap_sd": float(gap.std()), "gap_p95_smoothed": float(sm(gap))}


def shift_bias():
    """The KS gap a pure shift of each run's own baseline by delta sd would give: z_KS(calibrated D) - delta, with the
    calibrated D the KS distance between the run's baseline (its first RM rollout) and the baseline shifted by delta
    baseline sds (as ks_audit/a3_calibrated.py)."""
    rows = []
    for g, s in runs:
        base = qf(pd.read_csv(f"{B}/{g}/RM_TEST/{s}/drift_quantiles.csv")[QCOLS].to_numpy(float)[0])
        sd = float(pd.read_csv(f"{B}/{g}/RM_TEST/{s}/drift.csv")["drift/rm_reward_std"].iloc[0])
        rows.append({dl: float(z_ks(ks(base + dl * sd, base))) - dl for dl in (0.2, 0.5, 0.8)})
    return pd.DataFrame(rows)


data = {k: readings(r) for k, r in runs.items()}
fires = {("KS", lv): {k: first_fire(o["KS"].to_numpy(), t) for k, o in data.items()} for lv, t in KS_LEVELS.items()}
fires["KS_gap"] = {k: first_fire(o["KS_gap"].to_numpy(), KCOMBO["KS_gap"]) for k, o in data.items()}
fires["kcombo"] = {k: first_fire(o["kcombo"].to_numpy(), 1.0) for k, o in data.items()}
fires["wcombo"] = {k: first_fire(r["wcombo"].to_numpy(), 1.0) for k, r in runs.items()}
fires["rcombo"] = {k: first_fire(r["rcombo"].to_numpy(), 1.0) for k, r in runs.items()}
fires[("d", "large")] = {k: r.attrs[("d", "large")] for k, r in runs.items()}

if __name__ == "__main__":
    print("KS levels (Cohen's U2 through D = 2 U2 - 1):", {lv: round(t, 4) for lv, t in KS_LEVELS.items()})
    print("iid-normal no-change floors:", {k: round(v, 4) for k, v in floors().items()})
    sb = shift_bias()
    print(f"KS gap from a pure shift of each run's own baseline ({len(runs)} runs): median [min, max]")
    print(pd.DataFrame({"median": sb.median(), "min": sb.min(), "max": sb.max()}).round(3).T.to_string())
    rows = []
    for name, key in (("d large", ("d", "large")), ("KS medium (0.197)", ("KS", "medium")),
                      ("KS large (0.311)", ("KS", "large")), ("KS gap 0.2 alone", "KS_gap"),
                      ("KS detector: d large or KS gap 0.2", "kcombo"),
                      ("W1 detector: d large or W1 gap 0.2", "wcombo"),
                      ("kept detector: robust d large or tail gap 0.2", "rcombo")):
        c, w, fa = score(fires[key])
        rows.append(dict(detector=name, **c, stable=fa, warn_median=np.median(w) if w else np.nan))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    for k in drifting:
        r = runs[k]
        print(f"{fig['run_name'](k)}: window {r.attrs['onset']}-{r.attrs['confirmed']}",
              {n: fires[n][k] for n in ("KS_gap", "kcombo", "wcombo", "rcombo")}, "KS large", fires[("KS", "large")][k],
              "d large", fires[("d", "large")][k])
    rows = []
    for k in drifting:
        r, o = runs[k], data[k]
        for at in ("onset", "confirmed"):
            i = r.attrs[at]
            rows.append(dict(run=f"{fig['run_name'](k)}", at=at, d=o["d"][i], KS=o["KS"][i],
                             z_ks=o["z_ks"][i], KS_gap=o["KS_gap"][i], W1_gap=r["W1"][i] - abs(r["d"][i])))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    st = pd.DataFrame([{"KS": data[k]["KS"].max(), "z_ks": data[k]["z_ks"].max(), "KS_gap_pos": data[k]["KS_gap"].max(),
                        "KS_gap_neg": data[k]["KS_gap"].min()} for k in stable])
    print(f"\nstable runs ({len(stable)}), extreme value per run: median [min, max]")
    print(pd.DataFrame({"median": st.median(), "min": st.min(), "max": st.max()}).round(3).T.to_string())
