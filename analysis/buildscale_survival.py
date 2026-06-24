"""Survival-by-route as build_capacity_share varies across its GOVERNED range
(0.10-0.40; baseline 0.22; +/-50% = 0.11-0.33). Characterizes the survival
result as a contingency on the (evidence-grounded) internal-build scale primitive,
for honest presentation. No model change; parameter override only."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v,"1")
import sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import world
from src.params import make_params
ROUTES=["build","partner","acquire"]
def run_one(task):
    cell,seed,years=task
    res=world.run_simulation_with_metrics(years,seed=seed,params=make_params(**cell))
    oc=res["outcomes"]; rec=dict(cell); rec["seed"]=seed
    if len(oc):
        succ=oc["outcome"].isin(["leader","survivor"])
        for r in ROUTES:
            sub=oc["first_route"]==r; n=int(sub.sum())
            rec[f"surv_{r}"]=float(succ[sub].mean()) if n>0 else np.nan
    else:
        for r in ROUTES: rec[f"surv_{r}"]=np.nan
    return rec
def run_cells(cells,seeds,years):
    tasks=[(c,s,years) for c in cells for s in range(seeds)]
    w=max(1,min(os.cpu_count() or 1,len(tasks)))
    recs=[]
    with ProcessPoolExecutor(max_workers=w,mp_context=mp.get_context("fork")) as ex:
        for f in as_completed([ex.submit(run_one,t) for t in tasks]): recs.append(f.result())
    return pd.DataFrame.from_records(recs)
if __name__=="__main__":
    mp.freeze_support()
    print("survival-by-route vs build_capacity_share (governed 0.10-0.40; baseline 0.22; +/-50%=0.11-0.33), 80 seeds")
    for bcs in [0.11,0.22,0.33,0.40]:
        df=run_cells([{"build_capacity_share":float(bcs)}],80,50)
        m={r:float(np.nanmean(df[f"surv_{r}"])) for r in ROUTES}
        print(f"  build_capacity_share={bcs:.2f} -> "+"  ".join(f"{r}={m[r]:.3f}" for r in ROUTES)+f"   | best: {max(m,key=m.get)}")
