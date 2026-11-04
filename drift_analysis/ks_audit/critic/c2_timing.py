"""How the large KS threshold's warning (confirmed_ts - first-fire ts) on the drifting runs moves with the threshold.
History: written for the KS-threshold audit of 2026-10-27 on the original 40 runs (9 drifting). It reads the
current goalpost.csv and runs, so its .out file (regenerated 2026-11-02) is not that audit's result: the numbers of
record are in DRIFT_DETECTION.md, section 5.6.
Run: OMP_NUM_THREADS=2 python3 -I <this file>"""
import os
import sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ks_audit"))
from common import ks_pct, load_run, SHORT
gp = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "goalpost.csv"))
gp = gp[gp.drifting]
thrs = (0.28, 0.30, 0.311, 0.3316, 0.35)
print("run".ljust(18), "".join(f"{t:>9.3f}" for t in thrs), "  (warning in k steps before confirmation; negative = late)")
for r in gp.itertuples():
    Q, dr = load_run(r.group, int(r.seed))
    sm = pd.Series([ks_pct(Q[i], Q[0]) for i in range(len(Q))]).rolling(5, min_periods=1).mean().to_numpy()
    ts = dr["time/total_timesteps"].to_numpy()
    row = []
    for t in thrs:
        h = np.where(sm > t)[0]
        row.append(f"{(r.confirmed_ts - ts[h[0]]) / 1000:>9.0f}" if len(h) else f"{'never':>9}")
    print(f"{SHORT[r.group]} s{r.seed}".ljust(18), "".join(row))
