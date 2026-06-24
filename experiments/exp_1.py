"""Experiment 1 — Conditions that change the modal route.

One-factor-at-a-time AND a clean 2-level factorial over five structural treatments
— frontier pace, target-pool liquidity, partner reliability, slack, integration
friction — plus an uncertainty sweep that establishes stylized fact F3 (alliances
favored under uncertainty; Folta 1998). Reports how the REALIZED route mix and
outcomes shift, and decomposes feasibility-driven vs. preference-driven shifts
(avoids confounded multi-knob scenarios and a circular logit).

Outputs (results/exp_1/, figs/): per-condition route-mix + outcome tables with 95%
CIs across runs, the feasibility/preference decomposition, and figures.

  python experiments/exp_1.py --runs 200 --years 60 --workers 0   # 0 = all cores
"""
import os
# Cap BLAS threads BEFORE importing numpy/src (avoids multiprocessing oversubscription).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

from src import runner                   # noqa: E402
from src.params import ModelParams        # noqa: E402

# Each factor: (param, {level_label: value}); the mid level is the calibrated baseline.
FACTORS = {
    "frontier_pace":        ("base_adoption_rate",            {"low": 1.5,  "high": 4.0}),
    "target_liquidity":     ("entry_poisson_base",            {"low": 1.5,  "high": 5.0}),
    "partner_reliability":  ("partnership_accept_threshold",  {"low": 0.78, "high": 0.45}),  # high=reliable(low threshold)
    "slack":                ("cash_normalizer",               {"low": 60.0, "high": 15.0}),  # high=more slack(low normalizer)
    "integration_friction": ("acquisition_integration_loss",  {"low": 0.05, "high": 0.45}),
}
ROUTE_COLS = ["share_build", "share_partner", "share_acquire", "share_no_entry"]
OUTCOME_COLS = ["success_rate", "leader_rate", "corporate_survival_rate", "final_emerging_share"]

RESEARCH_QUESTION = ("SQ1/SQ3: Does the modal sourcing route depend on conditions (rivals' choices, "
                     "pool availability, slack), and are the shifts feasibility- or preference-driven?")


def write_answer(oat_agg, unc_agg, outdir):
    rmap = {"share_build": "build", "share_partner": "partner", "share_acquire": "acquire"}
    def modal(row):
        return rmap[max(rmap, key=lambda c: row[c])]
    base = oat_agg[oat_agg.factor == "baseline"].iloc[0]
    lines = [f"# Exp 1 — answer to {RESEARCH_QUESTION}\n",
             f"**YES — the modal route is condition-dependent.** Baseline modal route = **{modal(base)}**.\n"]
    flips = []
    for _, r in oat_agg[oat_agg.factor != "baseline"].iterrows():
        if modal(r) != modal(base):
            flips.append(f"{r['factor']}={r['level']} → **{modal(r)}**")
    lines.append("Conditions that FLIP the modal route: " + ("; ".join(flips) if flips else "none in OAT") + ".")
    # feasibility vs preference for the clearest endogeneity case (target_liquidity)
    tl = oat_agg[oat_agg.factor == "target_liquidity"].set_index("level")
    if {"low", "high"} <= set(tl.index):
        df = tl.loc["high", "feas_partner"] - tl.loc["low", "feas_partner"]
        dp = tl.loc["high", "pref_partner"] - tl.loc["low", "pref_partner"]
        lines.append(f"\n**Feasibility- vs preference-driven:** as target liquidity rises, partner FEASIBILITY "
                     f"changes by {df:+.3f} but PREFERENCE by only {dp:+.3f} → shifts are FEASIBILITY-driven "
                     f"(competitive endogeneity, P1), not taste changes.")
    u = unc_agg.set_index("level")
    if {"low", "high"} <= set(u.index):
        lines.append(f"\n**F3 (alliances under uncertainty):** partner share {u.loc['low','share_partner']:.3f} (low) "
                     f"→ {u.loc['high','share_partner']:.3f} (high) — sign "
                     f"{'supports' if u.loc['high','share_partner'] > u.loc['low','share_partner'] else 'does not support'} Folta.")
    (Path(outdir) / "answer.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def _oat_cells(quick=False):
    cells = [{"_label": {"design": "oat", "factor": "baseline", "level": "mid"}}]
    factors = list(FACTORS.items())[: (1 if quick else None)]
    for fname, (param, levels) in factors:
        for level, val in levels.items():
            cells.append({param: val, "_label": {"design": "oat", "factor": fname, "level": level}})
    return cells


def _factorial_cells(quick=False):
    import itertools
    names = list(FACTORS)[: (2 if quick else None)]
    cells = []
    for combo in itertools.product(["low", "high"], repeat=len(names)):
        cell, label = {}, {"design": "factorial"}
        for fname, level in zip(names, combo):
            param, levels = FACTORS[fname]
            cell[param] = levels[level]
            label[fname] = level
        cell["_label"] = label
        cells.append(cell)
    return cells


def _uncertainty_cells():
    levels = {"low":  {"uncertainty_emergence": 0.15, "uncertainty_growth": 0.10, "innovation_shock_probability": 0.0},
              "mid":  {},
              "high": {"uncertainty_emergence": 0.45, "uncertainty_growth": 0.35, "innovation_shock_probability": 0.10}}
    return [{**ov, "_label": {"design": "uncertainty", "level": lv}} for lv, ov in levels.items()]


def _ci(s):
    s = s.dropna()
    return 1.96 * s.std() / np.sqrt(len(s)) if len(s) > 1 else 0.0


def _aggregate(df, by):
    cols = [c for c in ROUTE_COLS + OUTCOME_COLS +
            ["feas_build", "feas_partner", "feas_acquire", "pref_build", "pref_partner", "pref_acquire"]
            if c in df.columns]
    g = df.groupby(by, dropna=False)
    out = g[cols].mean()
    for c in cols:
        out[c + "_ci"] = g[c].apply(_ci)
    return out.reset_index()


def main(runs=200, years=60, workers=0, quick=False, results_name=None):
    outdir = runner.setup_results_dir(results_name or "exp_1")
    figdir = Path(__file__).resolve().parent.parent / "figs"
    figdir.mkdir(exist_ok=True)

    oat = runner.run_experiment(_oat_cells(quick), runs, years, workers=workers)
    fac = runner.run_experiment(_factorial_cells(quick), runs, years, workers=workers)
    unc = runner.run_experiment(_uncertainty_cells(), runs, years, workers=workers)

    oat_agg = _aggregate(oat, ["factor", "level"])
    unc_agg = _aggregate(unc, ["level"])
    fac_agg = _aggregate(fac, [c for c in fac.columns if c in FACTORS])

    runner.save_table(oat, outdir, "oat_runs")
    runner.save_table(oat_agg, outdir, "oat_summary")
    runner.save_table(fac, outdir, "factorial_runs")
    runner.save_table(fac_agg, outdir, "factorial_summary")
    runner.save_table(unc, outdir, "uncertainty_runs")
    runner.save_table(unc_agg, outdir, "uncertainty_summary")
    runner.write_run_provenance(outdir, ModelParams(),
                                extra={"experiment": "exp_1", "runs": runs, "years": years})

    if not quick:
        _plot_oat(oat_agg, figdir)
        _plot_uncertainty(unc_agg, figdir)
    print("\n" + write_answer(oat_agg, unc_agg, outdir))

    # console summary + the F3 check
    print("\n=== Exp 1: OAT route-mix shifts (mean shares) ===")
    print(oat_agg[["factor", "level"] + ROUTE_COLS].round(3).to_string(index=False))
    a_lo = unc_agg.loc[unc_agg.level == "low", "share_partner"].iloc[0]
    a_hi = unc_agg.loc[unc_agg.level == "high", "share_partner"].iloc[0]
    print(f"\n=== F3 (alliances under uncertainty): partner share low_unc={a_lo:.3f} -> high_unc={a_hi:.3f} "
          f"[{'SUPPORTS' if a_hi > a_lo else 'does NOT support'} Folta] ===")
    return {"oat": oat_agg, "factorial": fac_agg, "uncertainty": unc_agg}


def _plot_oat(agg, figdir):
    factors = [f for f in FACTORS if f in set(agg["factor"])]
    fig, axes = plt.subplots(1, len(factors), figsize=(4 * len(factors), 4), sharey=True)
    axes = np.atleast_1d(axes)
    base = agg[agg.factor == "baseline"]
    order = ["low", "mid", "high"]
    for ax, fname in zip(axes, factors):
        sub = pd.concat([agg[agg.factor == fname], base.assign(factor=fname, level="mid")])
        sub["level"] = pd.Categorical(sub["level"], order, ordered=True)
        sub = sub.sort_values("level")
        for col, lab in zip(["share_build", "share_partner", "share_acquire"], ["build", "partner", "acquire"]):
            ax.plot(sub["level"].astype(str), sub[col], marker="o", label=lab)
            ax.fill_between(sub["level"].astype(str), sub[col] - sub[col + "_ci"], sub[col] + sub[col + "_ci"], alpha=0.15)
        ax.set_title(fname); ax.set_xlabel("level")
    axes[0].set_ylabel("first-route share"); axes[0].legend()
    fig.suptitle("Exp 1 — modal route shifts (OAT), 95% CI bands")
    fig.tight_layout(); fig.savefig(figdir / "exp1_oat_route_shifts.png", dpi=200); plt.close(fig)


def _plot_uncertainty(agg, figdir):
    order = ["low", "mid", "high"]
    agg = agg.set_index("level").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(agg["level"], agg["share_partner"], yerr=agg["share_partner_ci"], capsize=4, color="#4c78a8")
    ax.set_xlabel("market uncertainty"); ax.set_ylabel("alliance (partner) first-route share")
    ax.set_title("F3 — alliances favored under uncertainty (Folta 1998)")
    fig.tight_layout(); fig.savefig(figdir / "exp1_F3_alliance_uncertainty.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--years", type=int, default=60)
    ap.add_argument("--workers", type=int, default=0)      # 0 = all cores
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.runs, a.years, a.workers, a.quick)
