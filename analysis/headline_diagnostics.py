"""Substantive re-runs probing the headline question.
Test A: are the phase 'winning mode' (argmax leader_share) and the per-route
        survival ranking the SAME quantity double-counted?
Test B: is the acquire 0.66 area share an artifact of pinned-cheap acquisition?
        (re-run build x partner cost plane at several acquisition-friction levels)
Test C: value-symmetric stress -- does acquire still survive best if the build
        vehicle starts at a comparable position (sweep build_capacity_share)?
No model changes; parameter overrides only.
"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v,"1")
import sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import world
from src.params import make_params

ROUTES=["build","partner","acquire"]

def run_one(task):
    cell, seed, years = task
    params = make_params(**{k:v for k,v in cell.items() if not k.startswith("_")})
    res = world.run_simulation_with_metrics(years, seed=seed, params=params)
    m = res["metrics"]; oc = res["outcomes"]
    rec = {k:v for k,v in cell.items()}; rec["seed"]=seed
    for r in ROUTES:
        rec[f"leader_share_{r}"]=float(m.get(f"leader_share_{r}",0.0))
        rec[f"share_{r}"]=float(m.get(f"share_{r}",0.0))
    if len(oc):
        succ = oc["outcome"].isin(["leader","survivor"])
        for r in ROUTES:
            sub = oc["first_route"]==r
            n=int(sub.sum())
            rec[f"surv_{r}"]=float(succ[sub].mean()) if n>0 else np.nan
            rec[f"n_{r}"]=n
    else:
        for r in ROUTES: rec[f"surv_{r}"]=np.nan; rec[f"n_{r}"]=0
    return rec

def run_cells(cells, seeds, years):
    tasks=[(c,s,years) for c in cells for s in range(seeds)]
    w=max(1, min((os.cpu_count() or 1), len(tasks)))
    recs=[]
    with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("fork")) as ex:
        for fut in as_completed([ex.submit(run_one,t) for t in tasks]):
            recs.append(fut.result())
    return pd.DataFrame.from_records(recs)

def argmax_route(d):
    best,bv="none",0.0
    for r in ROUTES:
        v=d.get(r,np.nan)
        if v is not None and not (isinstance(v,float) and np.isnan(v)) and v>bv:
            bv,best=v,r
    return best

if __name__=="__main__":
    mp.freeze_support()
    YEARS=50; SEEDS=10
    bc=np.linspace(4,16,7); pc=np.linspace(2,13,7)
    frictions={
      "baseline   pm=2.5 pen=0.0": dict(acquisition_price_multiple=2.5, acquisition_concentration_penalty=0.0),
      "expensive  pm=4.5 pen=0.0": dict(acquisition_price_multiple=4.5, acquisition_concentration_penalty=0.0),
      "antitrust  pm=2.5 pen=3.0": dict(acquisition_price_multiple=2.5, acquisition_concentration_penalty=3.0),
      "both       pm=4.5 pen=3.0": dict(acquisition_price_multiple=4.5, acquisition_concentration_penalty=3.0),
    }
    print("="*78)
    print("TEST B  build x partner cost plane (7x7), winning-mode AREA SHARES vs acquisition friction")
    print("        (the paper's 0.66/0.18/0.16 is the baseline row; acquisition swept = the test)")
    print("="*78)
    base_grid=None
    for label,fric in frictions.items():
        cells=[{"build_fixed_cost":float(b),"partnership_fixed_cost":float(p),**fric} for b in bc for p in pc]
        df=run_cells(cells,SEEDS,YEARS)
        g=df.groupby(["build_fixed_cost","partnership_fixed_cost"],as_index=False).mean(numeric_only=True)
        g["win_ls"]=g.apply(lambda r: argmax_route({rr:r[f"leader_share_{rr}"] for rr in ROUTES}),axis=1)
        sh=g["win_ls"].value_counts(normalize=True)
        print(f"  {label} -> " + "  ".join(f"{rr}={sh.get(rr,0.0):.2f}" for rr in ROUTES+['none']))
        if base_grid is None: base_grid=g
    # ---- Test A on the baseline grid ----
    print("\n"+"="*78)
    print("TEST A  are the 'phase winning mode' and the 'per-route survival' the same quantity?")
    print("="*78)
    g=base_grid
    g["win_surv"]=g.apply(lambda r: argmax_route({rr:r[f"surv_{rr}"] for rr in ROUTES}),axis=1)
    agree=float((g["win_ls"]==g["win_surv"]).mean())
    from scipy.stats import spearmanr
    ls,sv=[],[]
    for _,r in g.iterrows():
        for rr in ROUTES:
            ls.append(r[f"leader_share_{rr}"]); sv.append(r[f"surv_{rr}"])
    rho=spearmanr(ls,sv,nan_policy="omit").correlation
    shls=g["win_ls"].value_counts(normalize=True); shsv=g["win_surv"].value_counts(normalize=True)
    print(f"  phase winning-mode (argmax leader_share) area shares : " + "  ".join(f"{rr}={shls.get(rr,0):.2f}" for rr in ROUTES))
    print(f"  per-route survival winner (argmax surv) area shares  : " + "  ".join(f"{rr}={shsv.get(rr,0):.2f}" for rr in ROUTES+['none']))
    print(f"  cell-by-cell agreement of the two winners            : {agree:.2f}")
    print(f"  Spearman rho(leader_share_r, survival_r) over cellsxroutes: {rho:.3f}")
    print("  (low agreement / low rho => the two axes are DISTINCT, supporting the paper;")
    print("   high agreement / rho~1   => they are one quantity double-counted, supporting the DA)")
    # ---- Test C value-symmetric ----
    print("\n"+"="*78)
    print("TEST C  value-symmetric stress: survival-by-route as the build vehicle's starting")
    print("        position is raised toward an acquired going concern (build_capacity_share, legitimacy)")
    print("="*78)
    confs={
      "baseline   build cap=0.22 leg=0.28": dict(),
      "build cap=0.50 leg=0.28          ": dict(build_capacity_share=0.50),
      "build cap=1.00 leg=0.28          ": dict(build_capacity_share=1.00),
      "build cap=1.00 leg=0.55 (symmetric)": dict(build_capacity_share=1.00, build_legitimacy_start=0.55),
    }
    for label,conf in confs.items():
        df=run_cells([conf],80,YEARS)
        means={r:float(np.nanmean(df[f"surv_{r}"])) for r in ROUTES}
        best=max(means,key=means.get)
        print(f"  {label} -> " + "  ".join(f"{r}={means[r]:.3f}" for r in ROUTES) + f"   | best survival: {best}")
