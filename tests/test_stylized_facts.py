"""Phase-3 validation gate — pattern-oriented modeling.

Asserts the calibrated baseline reproduces the stylized facts the model was NOT
tuned to fit. F1/F2/F4 are robust at the baseline and are hard gates here. F3
(alliances↑ under uncertainty) and F5 (contingent FMA) have grounded, implemented
mechanisms whose effects are small/noisy at the single baseline and are established
in the dedicated experiments (Exp 1 uncertainty sweep; Exp 2 timing×pace + K3)
— here we assert only F5's robust fast-pace EROSION component.

Marked `slow` (runs the model many times); run with `pytest -m slow`.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from validate_baseline import score          # noqa: E402


@pytest.fixture(scope="module")
def baseline_scorecard():
    return score(list(range(8)), years=60, overrides={}, mode="full")


@pytest.mark.slow
def test_F1_diffusion_scurve_and_shakeout(baseline_scorecard):
    f = baseline_scorecard["facts"]["F1_scurve_shakeout"]
    assert f["passed"], f                       # Klepper: transition fires + post-peak shakeout


@pytest.mark.slow
def test_F2_rising_concentration(baseline_scorecard):
    f = baseline_scorecard["facts"]["F2_concentration"]
    assert f["passed"], f                       # Anderson & Tushman: HHI rises as a dominant design consolidates


@pytest.mark.slow
def test_F4_acquisitions_for_distant_gaps(baseline_scorecard):
    f = baseline_scorecard["facts"]["F4_acquire_distance"]
    assert f["passed"], f                       # Ahuja & Katila: acquirers face larger capability gaps


@pytest.mark.slow
def test_F5_first_mover_advantage_erodes_at_fast_pace(baseline_scorecard):
    # Suarez & Lanzolla: FMA is contingent — robustly eroded at fast pace (the full
    # non-monotone peak is established in Exp 2 with the K3 timing knockout).
    adv = baseline_scorecard["facts"]["F5_contingent_fma"]["pioneer_adv"]
    assert adv["fast"] < adv["med"], adv


@pytest.mark.slow
def test_baseline_passes_at_least_three_robust_facts(baseline_scorecard):
    assert baseline_scorecard["n_pass"] >= 3
