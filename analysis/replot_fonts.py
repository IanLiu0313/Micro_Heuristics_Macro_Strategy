"""Regenerate the manuscript figures with larger title / legend / label fonts,
without re-running any simulation.

A few figures were hard to read on the page. The data is deterministic and
already cached under ``results/`` as parquet, so we
reload each cached table and call the *existing* plot function from its
experiment module, after applying the shared font bump in ``analysis/_figstyle``.
Figure 2 (baseline dynamics) has no cached table — it is re-rendered from a
fresh 12-seed run to match the manuscript caption ("twelve seeds").

    python analysis/replot_fonts.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")

from analysis import _figstyle
_figstyle.apply()                       # enlarge fonts for every figure below

import analysis.figures as figures
import experiments.exp_2 as exp_2
import experiments.exp_3 as exp_3
import experiments.exp_4 as exp_4
import experiments.exp_5 as exp_5
import experiments.exp_6 as exp_6
import experiments.exp_knockouts as exp_knockouts
import analysis.reviewer_tests as reviewer_tests

RESULTS = ROOT / "results"
FIGDIR = ROOT / "figs"


def _load(rel):
    return pd.read_parquet(RESULTS / rel)


def main():
    FIGDIR.mkdir(exist_ok=True)

    # Fig 2 — no cached table; re-render from a 12-seed run (matches the caption).
    figures.fig2_baseline_dynamics(12, 60)

    # Exp 2 — first-mover contingency curve.
    exp_2._plot_curve(_load("exp_2/timing_pace_summary.parquet"), FIGDIR)

    # Exp 3 — Sobol indices and the four phase diagrams.
    exp_3._plot_sobol(_load("exp_3/sobol_indices.parquet"), FIGDIR)
    phase = {name: (_load(f"exp_3/phase_{name}.parquet"), spec)
             for name, spec in exp_3.PHASE_GRIDS.items()}
    exp_3._plot_phase(phase, FIGDIR)

    # Exp 4 — node composition.
    exp_4._plot_composition(_load("exp_4/architecture_summary.parquet"), FIGDIR)

    # Exp 5 — endogenous sorting and stratification.
    exp_5._plot_sorting(_load("exp_5/sorting_summary.parquet"), FIGDIR)

    # Exp 6 — survival heatmap.
    exp_6._plot_heatmap(_load("exp_6/survival_by_route_scenario.parquet"), FIGDIR)

    # Knockout panel.
    exp_knockouts._plot(_load("exp_knockouts/knockout_panel.parquet"), FIGDIR)

    # Reviewer robustness (cost-neutral + acquisition-friction).
    reviewer_tests._plot({"table": _load("reviewer_tests/cost_neutral.parquet")},
                         {"table": _load("reviewer_tests/acquisition_friction.parquet")},
                         FIGDIR)

    print("regenerated manuscript figures with enlarged fonts in", FIGDIR)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
