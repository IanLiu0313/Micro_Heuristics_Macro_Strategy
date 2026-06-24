"""Phase 4 — shared parallel experiment runner (ProcessPoolExecutor +
common-random-numbers pattern). Verifies CRN reproducibility,
serial/parallel agreement, and provenance."""
import pandas as pd

from src import params as P
from src import runner


def test_run_experiment_structure_and_crn():
    cells = [{"base_adoption_rate": 1.0}, {"base_adoption_rate": 2.0}]
    df = runner.run_experiment(cells, runs=3, years=5, workers=1)
    assert len(df) == 6
    assert "share_build" in df.columns and "base_adoption_rate" in df.columns
    # common random numbers: every cell uses the same seed set 0..runs-1
    for v in (1.0, 2.0):
        assert sorted(df[df.base_adoption_rate == v]["seed"]) == [0, 1, 2]


def test_reproducible_under_seed():
    a = runner.run_experiment([{}], runs=3, years=6, workers=1)
    b = runner.run_experiment([{}], runs=3, years=6, workers=1)
    assert a["final_emerging_share"].tolist() == b["final_emerging_share"].tolist()


def test_serial_and_parallel_agree():
    cells = [{"base_adoption_rate": 1.5}]
    a = runner.run_experiment(cells, runs=4, years=6, workers=1).sort_values("seed").reset_index(drop=True)
    b = runner.run_experiment(cells, runs=4, years=6, workers=2).sort_values("seed").reset_index(drop=True)
    pd.testing.assert_series_equal(a["final_emerging_share"], b["final_emerging_share"])


def test_base_overrides_apply_to_all_cells():
    cells = [{"concentration_gain": 5.0}, {"concentration_gain": 7.0}]
    df = runner.run_experiment(cells, runs=2, years=5, base_overrides={"n_large": 3, "n_medium": 5, "n_small": 6}, workers=1)
    assert df["n_parents"].nunique() == 1 and df["n_parents"].iloc[0] == 14


def test_results_dir_and_provenance():
    d = runner.setup_results_dir("_pytest_tmp")
    assert d.exists()
    rec = runner.write_run_provenance(d, P.ModelParams(), seed=0)
    assert (d / "provenance.json").exists()
    assert rec["params_sha"] == P.params_hash(P.ModelParams())
