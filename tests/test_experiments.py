"""Smoke tests for the experiment scripts — they run end-to-end at tiny scale and
produce non-empty result tables. (Full-scale runs are launched manually.)"""
def test_exp1_smoke(tmp_path):
    # Import as a package member (experiments.exp_1) so the package resolves
    # cleanly regardless of how pytest is invoked.
    from experiments import exp_1
    out = exp_1.main(runs=2, years=8, workers=1, quick=True, results_name="_smoke_exp1")
    # OAT must include the baseline + the (quick) single factor's two levels
    assert {"factor", "level"} <= set(out["oat"].columns)
    assert len(out["oat"]) >= 3
    # route shares present and finite
    for col in ("share_build", "share_partner", "share_acquire"):
        assert col in out["oat"].columns
        assert out["oat"][col].notna().all()
    # uncertainty sweep has the 3 levels
    assert set(out["uncertainty"]["level"]) == {"low", "mid", "high"}


def test_exp2_smoke(tmp_path):
    from experiments import exp_2
    out = exp_2.main(runs=2, years=10, workers=1, quick=True, results_name="_smoke_exp2")
    agg = out["summary"]
    assert {"pace", "randomized_timing", "pioneer_advantage"} <= set(agg.columns)
    assert set(agg["randomized_timing"]) == {False, True}      # K3 counterfactual present


def test_exp3_smoke(tmp_path):
    from experiments import exp_3
    out = exp_3.main(quick=True, workers=1, results_name="_smoke_exp3")
    idx = out["sobol"]
    assert {"outcome", "param", "S1", "ST"} <= set(idx.columns)
    assert set(idx["param"]) == set(exp_3.SOBOL_PARAMS)
    # phase grid produced a winning_mode label per cell
    g = list(out["phase"].values())[0][0]
    assert "winning_mode" in g.columns


def test_exp4_smoke(tmp_path):
    from experiments import exp_4
    out = exp_4.main(runs=2, years=10, workers=1, quick=True, results_name="_smoke_exp4")
    agg = out["summary"]
    assert "condition" in agg.columns
    for col in ("arch_build_survival", "arch_n_independent", "arch_density"):
        assert col in agg.columns


def test_exp5_smoke(tmp_path):
    from experiments import exp_5
    out = exp_5.main(runs=2, years=10, workers=1, quick=True, results_name="_smoke_exp5")
    agg = out["summary"]
    assert "resources" in agg.columns
    for col in ("outcome_gini", "qhigh_leader_rate", "qlow_share_build"):
        assert col in agg.columns


def test_exp6_smoke(tmp_path):
    from experiments import exp_6
    out = exp_6.main(seeds=6, years=12, workers=1, quick=True, results_name="_smoke_exp6")
    panel = out["panel"]
    assert {"first_route", "survived", "scenario", "resource_quantile"} <= set(panel.columns)
    assert {"scenario", "first_route", "survival"} <= set(out["survival"].columns)


def test_knockout_panel_smoke(tmp_path):
    from experiments import exp_knockouts
    out = exp_knockouts.main(runs=2, years=8, workers=1, quick=True, results_name="_smoke_knockouts")
    panel = out["panel"]
    # each row pairs a baseline metric with its knockout value + a type-aware verdict
    for col in ("headline", "ktype", "metric", "baseline", "knockout", "pct_change", "verdict", "passes"):
        assert col in panel.columns
    assert panel["baseline"].notna().all() and panel["knockout"].notna().all()
    assert set(panel["ktype"]) <= {"generative", "confound", "decomposition"}
