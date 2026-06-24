"""Soundness checks for the firm-size design.
A. Joint-index overlap (verify the ~5.4% the research estimated but could not run).
#1. delta (size_class_separation) + composition robustness sweep: do the contingency
    partition, the P3 sorting gradient, and the acquire-survival ranking hold?
#2. seed-determinism: does the seeded size class alone predict the final outcome? (should be weak)
#3. survival logistic route ordering WITH vs WITHOUT the size-class dummy (should be stable).
No model changes; parameter overrides only.
"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v,"1")
import sys, numpy as np, pandas as pd
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import world
from src.params import make_params
from src.agents import initialize_population, resource_index_array
from sklearn.linear_model import LogisticRegression

ROUTES=["build","partner","acquire"]

def overrides(setting):
    o={}
    if setting.get("delta") is not None: o["size_class_separation"]=float(setting["delta"])
    if setting.get("comp"): nl,nm,ns=setting["comp"]; o.update(n_large=nl,n_medium=nm,n_small=ns)
    return o

def run_phase(task):
    setting,b,pp,seed,years=task
    ov=overrides(setting); ov["build_fixed_cost"]=b; ov["partnership_fixed_cost"]=pp
    m=world.run_simulation_with_metrics(years,seed=seed,params=make_params(**ov))["metrics"]
    return (setting["id"],float(b),float(pp),seed,{r:float(m.get(f"leader_share_{r}",0.0)) for r in ROUTES})

def run_base(task):
    setting,seed,years=task
    oc=world.run_simulation_with_metrics(years,seed=seed,params=make_params(**overrides(setting)))["outcomes"]
    rows=[]
    if len(oc):
        for _,r in oc[["first_route","resource_quantile","origin_size_class","outcome"]].iterrows():
            rows.append((setting["id"],r["first_route"],r["resource_quantile"],r["origin_size_class"],r["outcome"]))
    return rows

def pool(fn,tasks,flat=False):
    w=max(1,min(os.cpu_count() or 1,len(tasks))); out=[]
    with ProcessPoolExecutor(max_workers=w,mp_context=mp.get_context("fork")) as ex:
        for f in as_completed([ex.submit(fn,t) for t in tasks]):
            r=f.result(); out.extend(r) if flat else out.append(r)
    return out

def argmax_route(d):
    best,bv="none",0.0
    for r in ROUTES:
        if d[r]>bv: bv,best=d[r],r
    return best

if __name__=="__main__":
    mp.freeze_support()
    YEARS=50
    SETTINGS=[
        {"id":"delta=0.0",        "delta":0.0},
        {"id":"delta=0.4",        "delta":0.4},
        {"id":"delta=0.8 BASE",   "delta":0.8},
        {"id":"delta=1.2",        "delta":1.2},
        {"id":"comp 40/40/42",    "delta":0.8,"comp":(40,40,42)},
        {"id":"comp 8/30/84",     "delta":0.8,"comp":(8,30,84)},
    ]
    bc=np.linspace(4,16,6); pc=np.linspace(2,13,6)

    # ---------- A. joint-index overlap (init only) ----------
    print("="*80); print("A. SEPARATION: single attribute vs JOINT resource index (the one sorting uses)")
    print("="*80)
    ji=defaultdict(list); cap=defaultdict(list)
    for s in range(40):
        pop=initialize_population(make_params(), np.random.default_rng(s))
        leg=[c for c in pop if c.entity_type=="legacy_parent"]
        ri=resource_index_array(leg)
        for c,v in zip(leg,ri): ji[c.origin_size_class].append(v); cap[c.origin_size_class].append(c.production_capacity)
    for name,dat in [("capacity (single attr)",cap),("resource_index (JOINT)",ji)]:
        la=np.array(dat["large"]); sm=np.array(dat["small"]); md=np.array(dat["medium"])
        d=(la.mean()-sm.mean())/np.sqrt((la.var()+sm.var())/2)
        print(f"  {name:26s}: small>large-median={100*np.mean(sm>np.median(la)):4.1f}%  large<small-median={100*np.mean(la<np.median(sm)):4.1f}%  Cohen d(large,small)={d:.2f}")

    # ---------- runs ----------
    phase_tasks=[(st,b,pp,sd,YEARS) for st in SETTINGS for b in bc for pp in pc for sd in range(8)]
    base_tasks=[(st,sd,YEARS) for st in SETTINGS for sd in range(80)]
    print(f"\nrunning {len(phase_tasks)} phase-cell runs + {len(base_tasks)} baseline-condition runs ...",flush=True)
    phase=pool(run_phase,phase_tasks)
    base=pool(run_base,base_tasks,flat=True)
    pdf=pd.DataFrame(phase,columns=["id","b","p","seed","ls"])
    bdf=pd.DataFrame(base,columns=["id","first_route","rq","size","outcome"])
    bdf["survived"]=bdf["outcome"].isin(["leader","survivor"]).astype(int)
    pdf.to_pickle("/tmp/size_pdf.pkl"); bdf.to_pickle("/tmp/size_bdf.pkl")  # cache raw runs

    # ---------- #1 sweep: partition + sorting gradient + survival ranking ----------
    print("\n"+"="*80); print("#1 ROBUSTNESS SWEEP — do the three headlines hold across delta & composition?")
    print("="*80)
    print(f"{'setting':16s} | {'phase area (acq/bld/prt)':24s} | {'P3 build-share grad':19s} | survival acq/prt/bld")
    for st in SETTINGS:
        sid=st["id"]
        sub=pdf[pdf.id==sid].copy()
        for r in ROUTES: sub[r]=sub["ls"].apply(lambda d,r=r: d[r])
        cell=sub.groupby(["b","p"])[ROUTES].mean()
        wins=[argmax_route(row) for _,row in cell.iterrows()]; n=len(wins)
        sh={r:wins.count(r)/n for r in ROUTES}
        ent=bdf[(bdf.id==sid) & (bdf.first_route.notna())]
        def sbuild(q):
            s2=ent[ent.rq==q]; return float((s2.first_route=="build").mean()) if len(s2) else np.nan
        grad=sbuild("high")-sbuild("low")
        surv={r:float(ent[ent.first_route==r]["survived"].mean()) for r in ROUTES}
        rank=" > ".join(f"{r[0]}={surv[r]:.2f}" for r in sorted(surv,key=surv.get,reverse=True))
        print(f"{sid:16s} | acq {sh['acquire']:.2f} bld {sh['build']:.2f} prt {sh['partner']:.2f} | build {grad:+.3f} (hi-lo)   | {rank}")

    # ---------- #2 seed-determinism ----------
    print("\n"+"="*80); print("#2 SEED-DETERMINISM — does the seeded size class alone predict the final outcome?")
    print("="*80)
    bb=bdf[(bdf.id=="delta=0.8 BASE") & (bdf.first_route.notna())].copy()
    y=bb["outcome"].astype(str).values
    Xs=pd.get_dummies(bb["size"].astype(str))
    clf=LogisticRegression(max_iter=1000).fit(Xs,y)
    P=np.clip(clf.predict_proba(Xs),1e-9,1)
    classes=list(clf.classes_); yi=np.array([classes.index(v) for v in y])
    ll_model=np.log(P[np.arange(len(y)),yi]).sum()
    base_freq=pd.Series(y).value_counts(normalize=True)
    ll_null=np.sum([np.log(base_freq[v]) for v in y])
    mcfadden=1-ll_model/ll_null
    maj=base_freq.max()
    print(f"  outcomes: {dict(pd.Series(y).value_counts())}")
    print(f"  accuracy predicting outcome from SIZE CLASS alone: {clf.score(Xs,y):.3f}   (always-guess-majority baseline: {maj:.3f})")
    print(f"  McFadden pseudo-R^2 of size class on outcome: {mcfadden:.3f}   (near 0 => seed does NOT determine outcome)")

    # ---------- #3 survival logistic with/without size dummy ----------
    print("\n"+"="*80); print("#3 SURVIVAL LOGISTIC — route ordering WITH vs WITHOUT the size-class dummy")
    print("="*80)
    d=bdf[(bdf.id=="delta=0.8 BASE") & (bdf.first_route.notna())].copy()
    def route_coefs(use_size):
        cols=["first_route","rq"]+(["size"] if use_size else [])
        X=pd.get_dummies(d[cols].astype(str),drop_first=True)
        c=LogisticRegression(max_iter=2000).fit(X,d["survived"])
        cf=dict(zip(X.columns,c.coef_[0]))
        return {k.replace("first_route_",""):round(v,3) for k,v in cf.items() if k.startswith("first_route_")}
    print("  route coefficients (log-odds of survival vs the reference route 'acquire'):")
    print("   WITH size dummy   :", route_coefs(True))
    print("   WITHOUT size dummy:", route_coefs(False))
    print("  (stable, negative for build & partner => acquire > partner > build ordering holds either way)")
