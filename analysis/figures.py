"""Phase 6 — the two figures not produced by the experiments (figs 1–2):
  fig 1: model architecture / annual loop (schematic)
  fig 2: baseline macro dynamics with 95% confidence bands across seeds

  python analysis/figures.py --seeds 40 --years 60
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
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

from src.world import run_simulation_with_metrics     # noqa: E402
from src.params import ModelParams                     # noqa: E402

FIGDIR = Path(__file__).resolve().parent.parent / "figs"


def fig1_architecture():
    steps = [
        ("ENVIRONMENT", "frontier ↑ · share via replicator\nΔm=r·m(1−m)·fitness_gap\nbarrier · dominant design"),
        ("SENSE", "attention-gated\nperception of the\nemerging frontier"),
        ("SCREEN", "feasible routes:\nbuild · partner ·\nacquire · wait"),
        ("SEIZE", "choose route by Vᵣ\n(real-options discount\non committed routes)"),
        ("EXECUTE + ENTER", "affiliates: build / acquire /\nalliance · de-novo entry\n(pool depletes)"),
        ("LEARN", "capability update ·\nimitation catch-up ·\npace obsolescence"),
        ("ALLOCATE + SELECT", "increasing-returns demand\nsharpening · sub-scale exit ·\noutcomes (leader/survivor/fail)"),
    ]
    n = len(steps)
    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    R = 3.4
    xs, ys = R * np.cos(ang), R * np.sin(ang)
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_xlim(-6, 6); ax.set_ylim(-5.6, 5.6); ax.axis("off")
    colors = ["#cfe3f3", "#d9ead3", "#fff2cc", "#fce5cd", "#f4cccc", "#e6dff5", "#d0e0e3"]
    boxes = []
    for i, ((title, body), x, y, col) in enumerate(zip(steps, xs, ys, colors)):
        box = FancyBboxPatch((x - 1.25, y - 0.7), 2.5, 1.4, boxstyle="round,pad=0.06",
                             linewidth=1.4, edgecolor="#444", facecolor=col, zorder=2)
        ax.add_patch(box)
        boxes.append(box)
        ax.text(x, y + 0.36, title, ha="center", va="center", fontsize=10, fontweight="bold", zorder=3)
        ax.text(x, y - 0.18, body, ha="center", va="center", fontsize=7.2, zorder=3)
    # Anchor each arrow at the two box centers and let FancyArrowPatch clip the
    # endpoints to the box boundaries (patchA/patchB) with a small shrink gap, so
    # no arrow starts inside a block or overlaps the one it points to.
    for i in range(n):
        a, b = boxes[i], boxes[(i + 1) % n]
        ax.add_patch(FancyArrowPatch((xs[i], ys[i]), (xs[(i + 1) % n], ys[(i + 1) % n]),
                                     patchA=a, patchB=b, shrinkA=6, shrinkB=6,
                                     arrowstyle="-|>", mutation_scale=16, linewidth=1.5,
                                     color="#666", connectionstyle="arc3,rad=-0.18", zorder=1))
    ax.text(0, 0, "ANNUAL\nSCHEDULE", ha="center", va="center", fontsize=13, fontweight="bold", color="#333")
    ax.set_title("Fig 1 — Model architecture: the annual decision–execution–selection loop "
                 "(legacy → emerging market)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIGDIR / "fig1_architecture.png", dpi=200); plt.close(fig)


def fig2_baseline_dynamics(seeds, years):
    """Baseline macro dynamics in BOTH markets (legacy and emerging) with 95% CI
    bands across seeds: the share crossover, the emerging shakeout against the legacy
    population decline, and concentration in each market."""
    p = ModelParams()
    hists = []
    for s in range(seeds):
        h = run_simulation_with_metrics(years, seed=s, params=p)["history"]
        h = h.copy(); h["seed"] = s
        h["legacy_share"] = 1.0 - h["emerging_share"]   # legacy share of category demand
        hists.append(h)
    df = pd.concat(hists, ignore_index=True)

    EM, LG = "#0077BB", "#EE7733"   # emerging (blue), legacy (orange) — colorblind-safe

    def band(ax, col, color, label):
        g = df.groupby("year")[col]
        m, sd, nn = g.mean(), g.std(), g.count()
        ci = 1.96 * sd / np.sqrt(nn.clip(lower=1))
        yr = m.index.values
        ax.plot(yr, m.values, color=color, lw=2, label=label)
        ax.fill_between(yr, (m - ci).values, (m + ci).values, color=color, alpha=0.20)

    panels = [
        ("share of category demand", "Market shares (S-curve crossover)",
         [("emerging_share", EM, "emerging"), ("legacy_share", LG, "legacy")]),
        ("active firms", "Active firms (emerging shakeout)",
         [("n_emerging_active", EM, "emerging"), ("n_legacy_active", LG, "legacy")]),
        ("demand HHI (concentration)", "Concentration in each market",
         [("emerging_demand_hhi", EM, "emerging"), ("legacy_demand_hhi", LG, "legacy")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (ylab, title, series) in zip(axes, panels):
        for col, color, lab in series:
            band(ax, col, color, lab)
        ax.set_xlabel("year"); ax.set_ylabel(ylab); ax.set_title(title, fontsize=14)
        ax.legend(frameon=False, fontsize=12)
    fig.suptitle(f"Fig 2 — Baseline macro dynamics in both markets, mean ± 95% CI across {seeds} seeds\n"
                 f"(emerging vs. legacy: share crossover, shakeout, concentration)", fontsize=14)
    fig.tight_layout(); fig.savefig(FIGDIR / "fig2_baseline_dynamics.png", dpi=200); plt.close(fig)


def main(seeds=40, years=60):
    FIGDIR.mkdir(exist_ok=True)
    fig1_architecture()
    fig2_baseline_dynamics(seeds, years)
    print(f"wrote {FIGDIR}/fig1_architecture.png and fig2_baseline_dynamics.png")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--years", type=int, default=60)
    a = ap.parse_args()
    main(a.seeds, a.years)
