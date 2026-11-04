"""Distribution-free drift detectors on the per-step RM reward, from drift_quantiles.csv (each rollout's 0-100th
percentiles), scored against the running-max goalpost of figure.py (a fall of 0.3). The measures, their smoothing and
their convention thresholds are figure.py's. Vargha and Delaney's A (exact, from drift.csv) is scored only in runs that
log it: it was removed on 2026-10-27, so the current runs have no A rows.

Every statistic compares a rollout with the first RM rollout of its run (the baseline). The signed statistic is
smoothed by the trailing 5-iteration mean, and the detector fires at the first point where its absolute value exceeds
the threshold (two-sided). Two kinds of thresholds, for a small (d = 0.2), medium (d = 0.5) and large (d = 0.8) effect:
  convention   Vargha and Delaney's own for A, otherwise the value a Cohen shift gives between two normal
               distributions of equal spread (normal theory)
  calibrated   per run: the value the statistic takes when the run's own baseline distribution is shifted by d
               baseline sds (no normality assumed; d and W1 are unchanged by it)
Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>"""
import io, os, contextlib, runpy
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    fig = runpy.run_path(f"{HERE}/figure.py")
runs, B, COHEN, MEASURES = fig["runs"], fig["B"], fig["COHEN"], fig["MEASURES"]
qf, signed_stats, a_from_q, first_fire, score = (fig[f] for f in ("qf", "signed_stats", "a_from_q", "first_fire",
                                                                  "score"))


def calibrated(key):
    """Per run and level: each statistic of the run's baseline shifted by that level's d baseline sds."""
    grp, s = key
    d = pd.read_csv(f"{B}/{grp}/RM_TEST/{s}/drift.csv")
    q = pd.read_csv(f"{B}/{grp}/RM_TEST/{s}/drift_quantiles.csv")
    base, base_sd = qf(q[fig["QCOLS"]].iloc[0].to_numpy()), d["drift/rm_reward_std"].iloc[0]
    out = {}
    for level, delta in COHEN.items():
        shifted = base + delta * base_sd
        th = {k: abs(v) for k, v in signed_stats(shifted, base, base_sd).items()}
        th.update(d=delta, A=abs(a_from_q(shifted, base) - 0.5))
        out[level] = th
    return out


if __name__ == "__main__":
    cal = {k: calibrated(k) for k in runs}
    rows = []
    for m in fig["logged"](m for m in fig["REVIEWED"] if m not in fig["DERIVED"]):
        _, _, thrs, how, _ = MEASURES[m]
        for level in COHEN:
            for kind in ("convention", "calibrated"):
                th = {k: thrs[level] if kind == "convention" else cal[k][level][m] for k in runs}
                c, warn, fa = score({k: first_fire(runs[k][m].to_numpy(), th[k]) for k in runs})
                thv = np.array(list(th.values()))
                rows.append(dict(measure=m, level=level, kind=kind,
                                 threshold=(f"{thv.min():.3f}" if np.ptp(thv) < 1e-9 else
                                            f"{np.median(thv):.3f} [{thv.min():.3f}-{thv.max():.3f}]"),
                                 source=how,
                                 flagged_before_confirmed=c["before"] + c["window"], before_onset=c["before"],
                                 window=c["window"], after=c["after"], never=c["never"], stable_flagged=fa,
                                 median_warning_k=float(np.median(warn)) if warn else np.nan, warnings_k=warn))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(df.drop(columns=["source"]).to_string(index=False))
    df.to_csv(f"{HERE}/dfree_results.csv", index=False)
