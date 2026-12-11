"""Robust d and the tail gap at other trims (5, 10, 20, 25%), each with its normal-theory constant (the trim's winsorized
sd of N(0, 1); 0.6419 at 20%), scored like the detector "robust d large or tail gap 0.2". A sensitivity check, not a
tuning: 20% is AKP's and Wilcox's standard. Run from the repo root: OMP_NUM_THREADS=2 python3 <this file>"""
import io, contextlib, runpy, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.integrate import quad
with contextlib.redirect_stdout(io.StringIO()):
    f=runpy.run_path("tools/drift_analysis/figure.py")
B,PRE,QC,qf,U,runs,score,drifting,stable=(f[k] for k in ("B","PRE","QCOLS","qf","U","runs","score","drifting","stable"))
def c_of(t):
    z=norm.ppf(1-t); return np.sqrt(quad(lambda x:x*x*norm.pdf(x),-z,z)[0]+2*t*z*z)
def tm(q,t): return q[(U>=t)&(U<=1-t)].mean()
def wsd(q,t):
    lo,hi=np.interp(t,U,q),np.interp(1-t,U,q); return np.clip(q,lo,hi).std()
raw={}
for k in runs:
    g,s=k; q=pd.read_csv(f"{B}/{g}/RM_TEST/{s}/drift_quantiles.csv"); q=q[q["time/total_timesteps"]>PRE].reset_index(drop=True)
    raw[k]=[qf(r) for r in q[QC].to_numpy()]
def ff(x,th):
    h=np.where(np.abs(np.asarray(x))>th)[0]; return int(h[0]) if len(h) else None
def first(*xs):
    c=[x for x in xs if x is not None]; return min(c) if c else None
rows=[]
for t in (0.05,0.10,0.20,0.25):
    c=c_of(t); rd={}; tg={}
    for k,Q in raw.items():
        base=Q[0]; w=wsd(base,t)
        rdk=pd.Series([c*(tm(cur,t)-tm(base,t))/w for cur in Q]).rolling(5,min_periods=1).mean().to_numpy()
        rd[k]=rdk; tg[k]=runs[k]["d"].to_numpy()-rdk
    fr={k:ff(rd[k],0.8) for k in runs}; ft={k:ff(tg[k],0.2) for k in runs}
    for name,fires in (("robust d large",fr),("tail gap 0.2",ft),("robust d or tail gap",{k:first(fr[k],ft[k]) for k in runs})):
        cc,w,fa=score(fires); rows.append(dict(trim=t,const=round(c,4),detector=name,**cc,stable=fa,warn_median=np.median(w) if w else np.nan))
    st=max(np.max(np.abs(tg[k])) for k in stable)
    rows.append(dict(trim=t,const=round(c,4),detector=f"(stable max |tail gap| {st:.3f})"))
pd.set_option("display.width",200); print(pd.DataFrame(rows).to_string(index=False))
