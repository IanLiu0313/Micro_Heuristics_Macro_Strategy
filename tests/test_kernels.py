"""Module 1 — math kernels.

Pure, stateless functions, so the tests are exact. These kernels underpin every
later rule; the verification gates (`softmax` -> argmax as tau->0, bounds,
concentration measures) are seeded here at the leaf level.
"""
import numpy as np
import pytest

from src import kernels as k


# --------------------------------------------------------------------------- #
# clamp
# --------------------------------------------------------------------------- #
def test_clamp_scalar_bounds():
    assert k.clamp(-0.3) == 0.0
    assert k.clamp(1.7) == 1.0
    assert k.clamp(0.42) == pytest.approx(0.42)


def test_clamp_custom_bounds_and_arrays():
    assert k.clamp(5.0, lo=-2.0, hi=2.0) == 2.0
    out = k.clamp(np.array([-1.0, 0.5, 9.0]))
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0])


# --------------------------------------------------------------------------- #
# sigmoid (overflow-safe)
# --------------------------------------------------------------------------- #
def test_sigmoid_midpoint_and_limits():
    assert k.sigmoid(0.0) == pytest.approx(0.5)
    assert k.sigmoid(40.0) == pytest.approx(1.0, abs=1e-6)
    assert k.sigmoid(-40.0) == pytest.approx(0.0, abs=1e-6)


def test_sigmoid_no_overflow_at_extremes():
    # Must not raise/overflow for very large magnitudes.
    with np.errstate(over="raise"):
        assert k.sigmoid(1e6) == pytest.approx(1.0)
        assert k.sigmoid(-1e6) == pytest.approx(0.0)


def test_sigmoid_symmetry_and_monotonic():
    xs = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    ys = k.sigmoid(xs)
    assert np.all(np.diff(ys) > 0)                      # strictly increasing
    np.testing.assert_allclose(k.sigmoid(-xs), 1.0 - ys, atol=1e-12)


# --------------------------------------------------------------------------- #
# softmax  (the bounded-rationality choice kernel)
# --------------------------------------------------------------------------- #
def test_softmax_sums_to_one_and_uniform_input():
    p = k.softmax([2.0, 2.0, 2.0], temperature=0.33)
    assert p.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(p, [1 / 3, 1 / 3, 1 / 3])


def test_softmax_temperature_zero_is_argmax():
    # verification: tau -> 0  =>  choice = argmax (one-hot).
    p = k.softmax([0.1, 0.9, 0.4], temperature=0.0)
    np.testing.assert_allclose(p, [0.0, 1.0, 0.0])


def test_softmax_tiny_temperature_approaches_argmax():
    p = k.softmax([0.1, 0.9, 0.4], temperature=1e-6)
    assert p[1] == pytest.approx(1.0, abs=1e-6)


def test_softmax_higher_temperature_more_uniform():
    lo = k.softmax([3.0, 0.0, -1.0], temperature=0.2)
    hi = k.softmax([3.0, 0.0, -1.0], temperature=5.0)

    def entropy(p):
        p = p[p > 0]
        return -np.sum(p * np.log(p))

    assert entropy(hi) > entropy(lo)


def test_softmax_additive_shift_invariance():
    a = k.softmax([1.0, 2.0, 3.0], temperature=0.5)
    b = k.softmax([101.0, 102.0, 103.0], temperature=0.5)
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_softmax_infeasible_sentinel_gets_zero_mass():
    # Infeasible routes are flagged with a large-negative sentinel (-999);
    # they must receive ~0 probability, never structural lockout of
    # the *feasible* ones.
    p = k.softmax([0.5, -999.0, 0.4], temperature=0.33)
    assert p[1] == pytest.approx(0.0, abs=1e-9)
    assert p[0] + p[2] == pytest.approx(1.0)


def test_softmax_handles_neg_inf_and_all_infeasible():
    p = k.softmax([0.5, -np.inf, 0.4], temperature=0.33)
    assert p[1] == 0.0
    allbad = k.softmax([-np.inf, -np.inf], temperature=0.33)
    np.testing.assert_allclose(allbad, [0.5, 0.5])     # graceful uniform fallback


# --------------------------------------------------------------------------- #
# HHI / normalized HHI  (concentration, environment + outcomes)
# --------------------------------------------------------------------------- #
def test_hhi_known_values():
    assert k.hhi([1.0]) == pytest.approx(1.0)           # monopoly
    assert k.hhi([1.0, 1.0]) == pytest.approx(0.5)
    assert k.hhi([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.25)
    assert k.hhi([]) == 0.0
    assert k.hhi([0.0, 0.0]) == 0.0                     # no demand -> 0, no div0


def test_hhi_scale_invariant():
    assert k.hhi([2.0, 2.0]) == pytest.approx(k.hhi([5.0, 5.0]))


def test_normalized_hhi_bounds():
    assert k.normalized_hhi([1.0]) == pytest.approx(1.0)        # single firm
    assert k.normalized_hhi([1.0, 1.0]) == pytest.approx(0.0)   # perfectly even
    assert k.normalized_hhi([1.0, 1.0, 1.0]) == pytest.approx(0.0)
    near_mono = k.normalized_hhi([100.0, 1.0, 1.0])
    assert 0.0 < near_mono <= 1.0


# --------------------------------------------------------------------------- #
# gini  (stratification / inequality, Exp 5)
# --------------------------------------------------------------------------- #
def test_gini_equal_is_zero():
    assert k.gini([3.0, 3.0, 3.0, 3.0]) == pytest.approx(0.0, abs=1e-12)


def test_gini_max_concentration():
    # one unit holds everything among n -> (n-1)/n
    for n in (2, 5, 10):
        vals = [0.0] * (n - 1) + [1.0]
        assert k.gini(vals) == pytest.approx((n - 1) / n)


def test_gini_empty_and_zero_total():
    assert k.gini([]) == 0.0
    assert k.gini([0.0, 0.0]) == 0.0


# --------------------------------------------------------------------------- #
# choice_from_probs  (RNG-explicit sampling)
# --------------------------------------------------------------------------- #
def test_choice_degenerate_is_deterministic():
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert k.choice_from_probs([0.0, 1.0, 0.0], rng) == 1


def test_choice_distribution_matches_probs():
    rng = np.random.default_rng(123)
    probs = np.array([0.2, 0.5, 0.3])
    draws = np.array([k.choice_from_probs(probs, rng) for _ in range(20000)])
    freq = np.array([(draws == i).mean() for i in range(3)])
    np.testing.assert_allclose(freq, probs, atol=0.02)


def test_choice_is_reproducible_under_seed():
    seq1 = [k.choice_from_probs([0.3, 0.7], np.random.default_rng(7)) for _ in range(1)]
    seq2 = [k.choice_from_probs([0.3, 0.7], np.random.default_rng(7)) for _ in range(1)]
    assert seq1 == seq2


# --------------------------------------------------------------------------- #
# inverted_u  (slack -> search effectiveness; Bourgeois 1981)
# --------------------------------------------------------------------------- #
def test_inverted_u_peaks_at_peak():
    assert k.inverted_u(0.35, peak=0.35, width=0.35) == pytest.approx(1.0)


def test_inverted_u_zero_at_width_edges_and_symmetric():
    assert k.inverted_u(0.0, peak=0.35, width=0.35) == pytest.approx(0.0)
    assert k.inverted_u(0.70, peak=0.35, width=0.35) == pytest.approx(0.0)
    # symmetric around the peak
    assert k.inverted_u(0.25, peak=0.35, width=0.35) == pytest.approx(
        k.inverted_u(0.45, peak=0.35, width=0.35)
    )


def test_inverted_u_clipped_beyond_width():
    assert k.inverted_u(2.0, peak=0.35, width=0.35) == 0.0
    assert k.inverted_u(-2.0, peak=0.35, width=0.35) == 0.0


def test_inverted_u_is_a_genuine_inverted_u():
    xs = np.linspace(0.0, 0.7, 8)
    ys = [k.inverted_u(x, peak=0.35, width=0.35) for x in xs]
    assert ys[len(ys) // 2 - 1] == max(ys)             # interior maximum near peak


# --------------------------------------------------------------------------- #
# rolling_mean  (profit aspiration window)
# --------------------------------------------------------------------------- #
def test_rolling_mean_basic():
    assert k.rolling_mean([1.0, 2.0, 3.0, 4.0], 2) == pytest.approx(3.5)


def test_rolling_mean_window_exceeds_length():
    assert k.rolling_mean([2.0, 4.0], 10) == pytest.approx(3.0)


def test_rolling_mean_empty_is_zero():
    assert k.rolling_mean([], 3) == 0.0
