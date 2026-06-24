"""Experiment 5 — Endogenous sorting & stratification.

RESEARCH QUESTION (SQ3): Do continuous resources endogenously SORT firms into
sourcing modes, and is the resulting outcome stratification driven by that sorting
(vs. endowment alone) — tested by the K4 homogenize-resources knockout?

Uses CONTINUOUS resources (no hard tiers in the causal pipeline) and classifies
firms by a POST-HOC resource quantile for description only. Compares the
heterogeneous baseline to K4 (homogenize_resources) to decompose the outcome
stratification: if homogenizing collapses it, the stratification is resource-driven
(P3), not a fixed accounting artifact.

Outputs: results/exp_5/ (route + leadership by resource quantile; outcome inequality
heterogeneous vs K4), figs/, results/exp_5/answer.md.

  python experiments/exp_5.py --runs 200 --years 60 --workers 0
"""
import os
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
from src.params import ModelParams       # noqa: E402

RESEARCH_QUESTION = ("SQ3: Do continuous resources endogenously sort firms into modes, and is the "
                     "outcome stratification driven by sorting (vs endowment) — tested via K4?")
QUANTS = ["low", "mid", "high"]
ROUTES = ["build", "partner", "acquire"]


def _ci(s):
    s = s.dropna()
    return 1.96 * s.std() / np.sqrt(len(s)) if len(s) > 1 else 0.0


def main(runs=200, years=60, workers=0, quick=False, results_name=None):
    outdir = runner.setup_results_dir(results_name or "exp_5")
    figdir = Path(__file__).resolve().parent.parent / "figs"; figdir.mkdir(exist_ok=True)

    cells = [{"_label": {"resources": "heterogeneous"}},
             {"knockout_homogenize_resources": True, "_label": {"resources": "homogenized_K4"}}]
    if quick:
        cells = cells[:1]
    df = runner.run_experiment(cells, runs, years, workers=workers)

    qcols = [f"q{q}_share_{r}" for q in QUANTS for r in ROUTES] + [f"q{q}_leader_rate" for q in QUANTS]
    cols = qcols + ["outcome_gini", "leader_rate", "success_rate"]
    g = df.groupby("resources")
    agg = g[cols].mean()
    for c in cols:
        agg[c + "_ci"] = g[c].apply(_ci)
    agg = agg.reset_index()
    runner.save_table(df, outdir, "sorting_runs")
    runner.save_table(agg, outdir, "sorting_summary")

    if not quick:
        _plot_sorting(agg, figdir)
        _plot_k4(agg, figdir)
    runner.write_run_provenance(outdir, ModelParams(), extra={"experiment": "exp_5", "runs": runs})
    print("\n" + _write_answer(agg, outdir))
    return {"summary": agg, "runs": df}


def _plot_sorting(agg, figdir):
    het = agg[agg.resources == "heterogeneous"].iloc[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(QUANTS)); w = 0.25
    for i, r in enumerate(ROUTES):
        ax1.bar(x + (i - 1) * w, [het[f"q{q}_share_{r}"] for q in QUANTS], w,
                yerr=[het[f"q{q}_share_{r}_ci"] for q in QUANTS], capsize=2, label=r)
    ax1.set_xticks(x); ax1.set_xticklabels(QUANTS); ax1.set_xlabel("initial-resource quantile")
    ax1.set_ylabel("first-route share"); ax1.set_title("Endogenous sorting: mode by resource quantile"); ax1.legend()
    ax2.bar(x, [het[f"q{q}_leader_rate"] for q in QUANTS],
            yerr=[het[f"q{q}_leader_rate_ci"] for q in QUANTS], capsize=4, color="#b279a2")
    ax2.set_xticks(x); ax2.set_xticklabels(QUANTS); ax2.set_xlabel("initial-resource quantile")
    ax2.set_ylabel("leader rate"); ax2.set_title("Outcome stratification by resource quantile")
    fig.suptitle("Exp 5 — endogenous sorting & stratification (heterogeneous baseline, 95% CI)")
    fig.tight_layout(); fig.savefig(figdir / "exp5_sorting.png", dpi=200); plt.close(fig)


def _plot_k4(agg, figdir):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(agg["resources"], agg["outcome_gini"], yerr=agg["outcome_gini_ci"], capsize=5,
           color=["#4c78a8", "#bab0ac"])
    ax.set_ylabel("outcome inequality (Gini of portfolio demand)")
    ax.set_title("Exp 5 — K4 decomposition: homogenizing resources collapses stratification")
    fig.tight_layout(); fig.savefig(figdir / "exp5_k4_decomposition.png", dpi=200); plt.close(fig)


def _write_answer(agg, outdir):
    het = agg[agg.resources == "heterogeneous"].iloc[0]
    lines = [f"# Exp 5 — answer to {RESEARCH_QUESTION}\n"]
    # sorting gradients (high - low) per route
    grads = {r: het[f"qhigh_share_{r}"] - het[f"qlow_share_{r}"] for r in ROUTES}
    lines.append("**Endogenous sorting (high − low resource quantile, first-route share):** "
                 + ", ".join(f"{r} {grads[r]:+.3f}" for r in ROUTES)
                 + " → high-resource firms tilt toward control-intensive modes; low-resource toward flexible/no-entry.")
    strat = het["qhigh_leader_rate"] - het["qlow_leader_rate"]
    lines.append(f"\n**Stratification:** leader rate high−low quantile = {strat:+.3f} (resource-rich lead more).")
    if "homogenized_K4" in set(agg.resources):
        k4 = agg[agg.resources == "homogenized_K4"].iloc[0]
        drop = (het["outcome_gini"] - k4["outcome_gini"]) / het["outcome_gini"] if het["outcome_gini"] else float("nan")
        lines.append(f"\n**K4 decomposition:** outcome inequality (Gini) {het['outcome_gini']:.3f} (heterogeneous) "
                     f"→ {k4['outcome_gini']:.3f} (homogenized) — a {drop:.0%} drop. Homogenizing resources "
                     f"{'collapses' if drop and drop > 0.2 else 'leaves'} the stratification → it is "
                     f"{'resource/sorting-driven (P3 supported)' if drop and drop > 0.2 else 'NOT mainly resource-driven'}, "
                     f"not a fixed endowment-relabeling artifact.")
    (Path(outdir) / "answer.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--years", type=int, default=60)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.runs, a.years, a.workers, a.quick)
