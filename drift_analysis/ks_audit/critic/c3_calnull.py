"""The per-run calibration procedure applied to iid normal samples of 4096 (report: 0.0852 / 0.2020 / 0.3146).
Run: OMP_NUM_THREADS=2 python3 -I <this file>"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ks_audit"))
from common import ks_pct, pct
rng = np.random.default_rng(7)
out = {d: [] for d in (.2, .5, .8)}
for _ in range(400):
    x = rng.standard_normal(4096).astype(np.float32)
    p, sd = pct(x), x.std()
    for d in out:
        out[d].append(ks_pct(p + d * sd, p))
for d, v in out.items():
    print(f"d={d}: mean {np.mean(v):.4f}  2.5-97.5% {np.quantile(v, .025):.4f}-{np.quantile(v, .975):.4f}")
