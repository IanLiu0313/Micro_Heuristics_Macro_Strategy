"""Phase 3 — calibration search.

Grid-searches ONLY normalization/scale parameters to land the baseline in the
stylized-fact bands (never tuning toward a desired qualitative result). Scores each
config with the fast (baseline-only F1/F2/F4) scorecard, prints the configs that put
the most facts in band so the winner can be verified in full mode and locked into
config/baseline.yaml with recorded reasons.

  python analysis/calibrate.py [--seeds N] [--years T]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from validate_baseline import score          # noqa: E402

# Fixed (already-justified) calibration choices + the swept grid.
FIXED = {
    "init_emerging_frontier": 0.62,
    "init_legacy_frontier": 0.45,
    "partnership_option_value_weight": 0.30,
    "wait_option_value_weight": 0.15,
    "concentration_exponent_max": 6.0,
    "obsolescence_rate": 0.012,        # lowered so the frontier rise lands the transition in band
}
GRID = {
    "base_adoption_rate": [2.4, 3.0, 3.6],
    "concentration_gain": [5.0, 7.0],
    "scale_economy_exponent": [0.9],
    "exit_share_floor": [0.01, 0.03],
    "entry_poisson_base": [3.0],
}


def configs():
    keys = list(GRID)
    for combo in itertools.product(*[GRID[k] for k in keys]):
        cfg = dict(FIXED)
        cfg.update(dict(zip(keys, combo)))
        yield cfg


def main(seeds, years):
    seed_list = list(range(seeds))
    results = []
    grid = list(configs())
    print(f"evaluating {len(grid)} configs (fast scorecard, {seeds} seeds, {years} yrs)...")
    for i, cfg in enumerate(grid):
        rep = score(seed_list, years, cfg, mode="fast")
        f = rep["facts"]
        results.append((rep["n_pass"], cfg, f))
        print(f"  [{i+1}/{len(grid)}] n_pass={rep['n_pass']}  "
              f"F1(fired={f['F1_scurve_shakeout']['disruption_fired_frac']},"
              f"share={f['F1_scurve_shakeout']['final_emerging_share']},"
              f"shake={f['F1_scurve_shakeout']['shakeout_drop_frac']})  "
              f"F2(rise={f['F2_concentration']['hhi_rise']},hhi={f['F2_concentration']['final_hhi']})  "
              f"swept={ {k: cfg[k] for k in GRID} }")
    results.sort(key=lambda r: r[0], reverse=True)
    print("\n=== TOP CONFIGS ===")
    for n_pass, cfg, f in results[:6]:
        print(f"\nn_pass(fast)={n_pass}  swept={ {k: cfg[k] for k in GRID} }")
        for fk, fv in f.items():
            print(f"   {fk}: {'PASS' if fv['passed'] else 'FAIL'}  "
                  f"{ {k: v for k, v in fv.items() if k not in ('passed','band')} }")
    print("\nBEST_JSON:", json.dumps(results[0][1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--years", type=int, default=55)
    a = ap.parse_args()
    main(a.seeds, a.years)
