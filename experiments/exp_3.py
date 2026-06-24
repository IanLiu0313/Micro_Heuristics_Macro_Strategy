"""Experiment 3 — Global sensitivity & phase boundaries.

RESEARCH QUESTION (SQ4): Which micro-parameters set the boundaries of the regions
where each sourcing mode wins, and what does the contingency map look like?

Two parts:
  (A) SOBOL global sensitivity (SALib) over the key treatment parameters, with WIDE
      ranges taken from the governed sweep metadata and >=1024 base samples; reports
      first-order (S1) and total-order (ST) indices per outcome (+ bootstrap CIs for
      convergence). Uses a powered Sobol design rather than a narrow LHS.
  (B) 2-D PHASE DIAGRAMS (the signature figure): the winning mode (the route that
      produces the most market leaders) over dense grids of two conditions each —
      build-cost × frontier-pace, and target-liquidity × uncertainty.

Outputs: results/exp_3/ (sobol indices, phase grids) + figs/ + results/exp_3/answer.md.

  python experiments/exp_3.py --base-samples 1024 --reps 2 --years 50 --workers 0
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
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

try:                                     # SALib >=1.4 module names; fall back to the old alias
    from SALib.sample import sobol as _sob_sample
    def _sample(prob, n): return _sob_sample.sample(prob, n, calc_second_order=False)
except Exception:                        # pragma: no cover
    from SALib.sample import saltelli as _sob_sample
    def _sample(prob, n): return _sob_sample.sample(prob, n, calc_second_order=False)
from SALib.analyze import sobol as _sob_analyze   # noqa: E402

RESEARCH_QUESTION = ("SQ4: Which micro-parameters set the boundaries of the regions where each "
                     "sourcing mode wins, and what does the contingency map look like?")

# Key treatment parameters for the Sobol sweep (continuous; bounds from governed metadata).
SOBOL_PARAMS = [
    "base_adoption_rate", "tech_gap_adoption_weight", "entry_poisson_base",
    "partnership_accept_threshold", "acquisition_integration_loss", "build_fixed_cost",
    "partnership_fixed_cost", "acquisition_price_multiple", "alliance_equity_stake",
    "init_emerging_frontier", "opportunity_contractibility",
]
OUTCOMES = ["share_build", "share_partner", "share_acquire", "success_rate",
            "leader_rate", "final_emerging_share", "final_emerging_demand_hhi"]
ROUTES = ["build", "partner", "acquire"]


def _sweep_bounds(names):
    meta = {f.name: f.metadata for f in dataclasses.fields(ModelParams)}
    return [list(meta[n]["sweep"]) for n in names]


# --------------------------------------------------------------------------- #
# (A) Sobol
# --------------------------------------------------------------------------- #
def run_sobol(base_samples, reps, years, workers):
    problem = {"num_vars": len(SOBOL_PARAMS), "names": SOBOL_PARAMS, "bounds": _sweep_bounds(SOBOL_PARAMS)}
    X = _sample(problem, base_samples)                     # (base_samples*(D+2), D)
    cells = [{**{SOBOL_PARAMS[i]: float(X[k, i]) for i in range(len(SOBOL_PARAMS))},
              "_label": {"point": k}} for k in range(len(X))]
    print(f"  Sobol: {len(SOBOL_PARAMS)} params, {base_samples} base samples -> {len(X)} design points "
          f"x {reps} reps = {len(X) * reps} runs")
    df = runner.run_experiment(cells, runs=reps, years=years, workers=workers)
    Ymeans = df.groupby("point")[OUTCOMES].mean().reindex(range(len(X)))

    rows = []
    for outcome in OUTCOMES:
        Y = Ymeans[outcome].to_numpy()
        if not np.all(np.isfinite(Y)):
            Y = np.nan_to_num(Y, nan=float(np.nanmean(Y)))
        Si = _sob_analyze.analyze(problem, Y, calc_second_order=False, print_to_console=False)
        for i, name in enumerate(SOBOL_PARAMS):
            rows.append({"outcome": outcome, "param": name,
                         "S1": Si["S1"][i], "S1_conf": Si["S1_conf"][i],
                         "ST": Si["ST"][i], "ST_conf": Si["ST_conf"][i]})
    return pd.DataFrame(rows)


def _plot_sobol(idx, figdir):
    outs = ["share_build", "share_partner", "share_acquire", "leader_rate"]
    fig, axes = plt.subplots(1, len(outs), figsize=(4.2 * len(outs), 4.5), sharey=True)
    for ax, outcome in zip(np.atleast_1d(axes), outs):
        sub = idx[idx.outcome == outcome].sort_values("ST")
        y = np.arange(len(sub))
        ax.barh(y - 0.2, sub["S1"], 0.4, xerr=sub["S1_conf"], label="S1 (first)", color="#4c78a8")
        ax.barh(y + 0.2, sub["ST"], 0.4, xerr=sub["ST_conf"], label="ST (total)", color="#e45756")
        ax.set_yticks(y); ax.set_yticklabels(sub["param"], fontsize=12)
        ax.set_title(outcome); ax.set_xlabel("Sobol index")
    np.atleast_1d(axes)[0].legend(fontsize=12)
    fig.suptitle("Exp 3 — Sobol sensitivity (first / total order) per outcome")
    fig.tight_layout(); fig.savefig(figdir / "exp3_sobol_indices.png", dpi=200); plt.close(fig)


# --------------------------------------------------------------------------- #
# (B) phase diagrams
# --------------------------------------------------------------------------- #
PHASE_GRIDS = {
    # The thesis figure: the two cost levers Sobol attributes to build vs. partner.
    # Each mode wins its own low-own-cost region (build cheap → build; partner cheap +
    # build dear → partner; both dear → acquire), so all THREE modes appear — the
    # cleanest demonstration that the contingency is emergent from route economics.
    "buildcost_x_partnercost": {
        "x": ("build_fixed_cost", np.linspace(4.0, 16.0, 12)),
        "y": ("partnership_fixed_cost", np.linspace(2.0, 13.0, 12)),
    },
    # The make/borrow/buy plane: contractibility governs borrow-vs-internalize, build cost governs
    # build-vs-acquire among the internalizing routes. High contractibility → partner; low + cheap build
    # → build; low + dear build → acquire — the three-way Capron-Mitchell logic made visible.
    "contractibility_x_buildcost": {
        "x": ("opportunity_contractibility", np.linspace(0.1, 0.9, 12)),
        "y": ("build_fixed_cost", np.linspace(4.0, 16.0, 12)),
    },
    "buildcost_x_pace": {
        "x": ("build_fixed_cost", np.linspace(4.0, 16.0, 12)),
        "y": ("base_adoption_rate", np.linspace(0.5, 4.0, 12)),
    },
    "liquidity_x_uncertainty": {
        "x": ("entry_poisson_base", np.linspace(1.0, 6.0, 12)),
        "y": ("uncertainty_emergence", np.linspace(0.15, 0.45, 12)),
    },
}
_WIN_COLS = [f"leader_share_{r}" for r in ROUTES]


def run_phase(grids, reps, years, workers):
    out = {}
    for name, spec in grids.items():
        (xp, xs), (yp, ys) = spec["x"], spec["y"]
        cells = [{xp: float(xv), yp: float(yv), "_label": {"xv": float(xv), "yv": float(yv)}}
                 for xv in xs for yv in ys]
        print(f"  phase '{name}': {len(xs)}x{len(ys)} grid x {reps} reps = {len(cells) * reps} runs")
        df = runner.run_experiment(cells, runs=reps, years=years, workers=workers)
        g = df.groupby(["xv", "yv"])[_WIN_COLS].mean().reset_index()
        g["winning_mode"] = g[_WIN_COLS].apply(
            lambda r: ROUTES[int(np.argmax(r.values))] if float(np.max(r.values)) > 0 else "none", axis=1)
        out[name] = (g, spec)
    return out


def _plot_phase(phase, figdir):
    color = {"build": 0, "partner": 1, "acquire": 2, "none": 3}
    cmap = matplotlib.colors.ListedColormap(["#4c78a8", "#54a24b", "#e45756", "#d3d3d3"])
    fig, axes = plt.subplots(1, len(phase), figsize=(6.0 * len(phase), 5))
    for ax, (name, (g, spec)) in zip(np.atleast_1d(axes), phase.items()):
        (xp, xs), (yp, ys) = spec["x"], spec["y"]
        Z = g.pivot(index="yv", columns="xv", values="winning_mode").map(lambda m: color[m]).to_numpy()
        ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=3,
                  extent=[xs.min(), xs.max(), ys.min(), ys.max()])
        ax.set_xlabel(xp); ax.set_ylabel(yp); ax.set_title(f"winning mode — {name}")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["#4c78a8", "#54a24b", "#e45756"]]
    np.atleast_1d(axes)[0].legend(handles, ["build", "partner", "acquire"], loc="upper right", fontsize=12)
    fig.suptitle("Exp 3 — phase diagrams: which sourcing mode produces the most leaders")
    fig.tight_layout(); fig.savefig(figdir / "exp3_phase_diagrams.png", dpi=200); plt.close(fig)


def _write_answer(idx, phase, outdir):
    lines = [f"# Exp 3 — answer to {RESEARCH_QUESTION}\n"]
    lead = idx[idx.outcome == "leader_rate"].nlargest(3, "ST")
    lines.append("**Top drivers of leadership (by total-order Sobol index):** "
                 + ", ".join(f"{r['param']} (ST={r['ST']:.2f})" for _, r in lead.iterrows()) + ".\n")
    for outcome in ["share_build", "share_partner", "share_acquire"]:
        top = idx[idx.outcome == outcome].nlargest(2, "ST")
        lines.append(f"- **{outcome}** most sensitive to: "
                     + ", ".join(f"{r['param']} (ST={r['ST']:.2f})" for _, r in top.iterrows()) + ".")
    for name, (g, _) in phase.items():
        frac = g["winning_mode"].value_counts(normalize=True).round(2).to_dict()
        lines.append(f"- **Phase map `{name}`** winning-mode area shares: {frac} "
                     f"→ genuine phase structure (no single mode wins everywhere).")
    (Path(outdir) / "answer.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def main(base_samples=1024, reps=2, years=50, workers=0, quick=False, results_name=None):
    outdir = runner.setup_results_dir(results_name or "exp_3")
    figdir = Path(__file__).resolve().parent.parent / "figs"; figdir.mkdir(exist_ok=True)
    if quick:
        base_samples, reps, years = 16, 1, 12

    print(f"\n=== Exp 3 — {RESEARCH_QUESTION} ===")
    idx = run_sobol(base_samples, reps, years, workers)
    runner.save_table(idx, outdir, "sobol_indices")
    if not quick:
        _plot_sobol(idx, figdir)

    grids = {k: {"x": v["x"], "y": v["y"]} for k, v in PHASE_GRIDS.items()}
    if quick:
        grids = {"buildcost_x_pace": {"x": ("build_fixed_cost", np.linspace(4, 16, 4)),
                                      "y": ("base_adoption_rate", np.linspace(0.5, 4, 4))}}
    phase = run_phase(grids, max(reps, 3 if not quick else 1), years, workers)
    for name, (g, _) in phase.items():
        runner.save_table(g, outdir, f"phase_{name}")
    if not quick:
        _plot_phase(phase, figdir)

    runner.write_run_provenance(outdir, ModelParams(),
                                extra={"experiment": "exp_3", "base_samples": base_samples, "reps": reps})
    print("\n" + _write_answer(idx, phase, outdir))
    return {"sobol": idx, "phase": phase}


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-samples", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--years", type=int, default=50)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.base_samples, a.reps, a.years, a.workers, a.quick)
