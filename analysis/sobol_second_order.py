"""Sobol WITH second-order indices + bootstrap CIs.
Reports S1/ST with CIs and the top second-order interactions, and checks whether
build's high ST is a wide-range artifact by also reporting standardized ranges.
"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v,"1")
import sys, dataclasses
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import runner
from src.params import ModelParams
from SALib.sample import sobol as sob_sample
from SALib.analyze import sobol as sob_analyze

PARAMS=["base_adoption_rate","tech_gap_adoption_weight","entry_poisson_base",
 "partnership_accept_threshold","acquisition_integration_loss","build_fixed_cost",
 "partnership_fixed_cost","acquisition_price_multiple","alliance_equity_stake",
 "init_emerging_frontier","opportunity_contractibility"]
OUT=["share_build","share_partner","share_acquire","leader_rate"]

def bounds(names):
    meta={f.name:f.metadata for f in dataclasses.fields(ModelParams)}
    return [list(meta[n]["sweep"]) for n in names]

if __name__=="__main__":
    import multiprocessing as mp; mp.freeze_support()
    N, reps, years = 128, 4, 40
    prob={"num_vars":len(PARAMS),"names":PARAMS,"bounds":bounds(PARAMS)}
    X=sob_sample.sample(prob, N, calc_second_order=True)
    print(f"PARAMS = {len(PARAMS)} (not 10); second_order=True; N={N} -> {len(X)} design pts x {reps} reps = {len(X)*reps} runs",flush=True)
    print("standardized sweep widths (max-min, to check the 'wide-range artifact'):")
    bnd=bounds(PARAMS)
    for nm,(lo,hi) in zip(PARAMS,bnd):
        print(f"  {nm:28s} [{lo},{hi}] width={hi-lo:.3f}")
    cells=[{**{PARAMS[i]:float(X[k,i]) for i in range(len(PARAMS))},"_label":{"point":k}} for k in range(len(X))]
    df=runner.run_experiment(cells, runs=reps, years=years, workers=0)
    Ym=df.groupby("point")[OUT].mean().reindex(range(len(X)))
    for out in OUT:
        Y=Ym[out].to_numpy(); Y=np.nan_to_num(Y,nan=float(np.nanmean(Y)))
        Si=sob_analyze.analyze(prob, Y, calc_second_order=True, print_to_console=False)
        order=np.argsort(-Si["ST"])
        print(f"\n=== {out} ===",flush=True)
        for i in order[:5]:
            print(f"  {PARAMS[i]:28s} S1={Si['S1'][i]:+.3f}±{Si['S1_conf'][i]:.3f}  ST={Si['ST'][i]:+.3f}±{Si['ST_conf'][i]:.3f}")
        S2=Si["S2"]; pairs=[]
        for i in range(len(PARAMS)):
            for j in range(i+1,len(PARAMS)):
                if np.isfinite(S2[i,j]): pairs.append((abs(S2[i,j]),PARAMS[i],PARAMS[j],float(S2[i,j])))
        pairs.sort(reverse=True)
        print("  top second-order interactions S2:")
        for _,a,b,v in pairs[:4]:
            print(f"    {a} x {b}: S2={v:+.3f}")
    print("\nDONE",flush=True)
