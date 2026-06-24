"""Module 3 (+8a) — Company agent, continuous correlated initialization, and
user-controllable size composition.

Firms are drawn from a CORRELATED joint distribution via a latent maturity/size
factor with SIGNED loadings (replacing hard tiers). The incumbent
COMPOSITION is user-controllable via n_large/n_medium/n_small, which shift firms
along the SAME continuous factor — the seeded class and the size classifiers are
description-only and never feed the causal pipeline.
"""
import numpy as np
import pytest

from src import agents
from src import params as P

CAP_ATTRS = ("knowledge", "technology", "adaptability", "legitimacy")
ALL_NUMERIC = ("age", "financial_resources", "knowledge", "technology",
               "adaptability", "legitimacy", "production_capacity")


def _legacy(pop):
    return [c for c in pop if c.entity_type == "legacy_parent"]


def _emerging(pop):
    return [c for c in pop if c.entity_type == "emerging_independent"]


def _col(companies, attr):
    return np.array([getattr(c, attr) for c in companies], dtype=float)


def one_class(n, **kw):
    """Helper: a single medium-class legacy population of size n (for large-N stats)."""
    return P.make_params(n_large=0, n_medium=n, n_small=0, **kw)


# --------------------------------------------------------------------------- #
# population structure
# --------------------------------------------------------------------------- #
def test_population_counts_and_types():
    p = P.ModelParams()
    pop = agents.initialize_population(p, np.random.default_rng(5))
    legacy, emerging = _legacy(pop), _emerging(pop)
    assert len(legacy) == p.n_large + p.n_medium + p.n_small == 122
    assert p.emerging_seed_count_low <= len(emerging) <= p.emerging_seed_count_high
    assert all(c.market == "Legacy" for c in legacy)
    assert all(c.market == "Emerging" for c in emerging)
    assert len({c.name for c in pop}) == len(pop)


def test_capabilities_within_bounds():
    p = one_class(2000, emerging_seed_count_low=2000, emerging_seed_count_high=2000)
    pop = agents.initialize_population(p, np.random.default_rng(6))
    for c in pop:
        for a in CAP_ATTRS:
            assert 0.0 <= getattr(c, a) <= 1.0, f"{a}={getattr(c, a)} out of [0,1]"
        assert c.financial_resources >= 0.0
        assert c.production_capacity >= p.minimum_capacity - 1e-9
        assert c.age >= 1


def test_reproducible_under_seed():
    p = P.ModelParams()
    a = agents.initialize_population(p, np.random.default_rng(42))
    b = agents.initialize_population(p, np.random.default_rng(42))
    assert [c.snapshot() for c in a] == [c.snapshot() for c in b]


def test_different_seeds_differ():
    p = P.ModelParams()
    a = agents.initialize_population(p, np.random.default_rng(1))
    b = agents.initialize_population(p, np.random.default_rng(2))
    assert _col(_legacy(a), "knowledge").tolist() != _col(_legacy(b), "knowledge").tolist()


# --------------------------------------------------------------------------- #
# correlation structure
# --------------------------------------------------------------------------- #
def test_signed_correlations_match_theory():
    p = P.make_params(n_large=2000, n_medium=2000, n_small=2000, resource_correlation_strength=0.8)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(0)))
    L, A = _col(legacy, "legitimacy"), _col(legacy, "adaptability")
    Cap, F, age = _col(legacy, "production_capacity"), _col(legacy, "financial_resources"), _col(legacy, "age")
    assert np.corrcoef(L, A)[0, 1] < -0.10      # legitimacy vs adaptability: negative
    assert np.corrcoef(L, Cap)[0, 1] > 0.10     # legitimacy vs capacity: positive
    assert np.corrcoef(age, F)[0, 1] > 0.10     # age vs cash (absolute): positive


def test_correlation_strength_zero_is_near_independent():
    # single class (no between-class shift) + strength 0 ⇒ truly independent marginals
    p = one_class(6000, resource_correlation_strength=0.0)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(1)))
    L, A = _col(legacy, "legitimacy"), _col(legacy, "adaptability")
    assert abs(np.corrcoef(L, A)[0, 1]) < 0.06


def test_correlation_preserves_marginal_variance():
    lo = _col(_legacy(agents.initialize_population(
        one_class(8000, resource_correlation_strength=0.0), np.random.default_rng(3))), "legitimacy")
    hi = _col(_legacy(agents.initialize_population(
        one_class(8000, resource_correlation_strength=0.9), np.random.default_rng(3))), "legitimacy")
    assert lo.std() == pytest.approx(hi.std(), rel=0.10)


# --------------------------------------------------------------------------- #
# size composition (the user-controllable feature, 8a)
# --------------------------------------------------------------------------- #
def test_size_composition_counts_are_honored():
    p = P.make_params(n_large=10, n_medium=20, n_small=30)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(0)))
    origin = [c.origin_size_class for c in legacy]
    assert origin.count("large") == 10
    assert origin.count("medium") == 20
    assert origin.count("small") == 30
    assert len(legacy) == 60


def test_size_classes_shift_resources_with_correct_signs():
    # large incumbents tend to have more cash/capacity/legitimacy and LESS adaptability
    p = P.make_params(n_large=3000, n_medium=0, n_small=3000, size_class_separation=0.8)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(0)))
    large = [c for c in legacy if c.origin_size_class == "large"]
    small = [c for c in legacy if c.origin_size_class == "small"]
    assert _col(large, "financial_resources").mean() > _col(small, "financial_resources").mean()
    assert _col(large, "production_capacity").mean() > _col(small, "production_capacity").mean()
    assert _col(large, "legitimacy").mean() > _col(small, "legitimacy").mean()
    assert _col(large, "adaptability").mean() < _col(small, "adaptability").mean()   # H&F: inertia


def test_separation_zero_neutralizes_composition():
    p = P.make_params(n_large=3000, n_medium=0, n_small=3000, size_class_separation=0.0)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(0)))
    large = _col([c for c in legacy if c.origin_size_class == "large"], "financial_resources")
    small = _col([c for c in legacy if c.origin_size_class == "small"], "financial_resources")
    assert large.mean() == pytest.approx(small.mean(), abs=0.6)   # statistically identical


def test_within_class_resources_remain_continuous():
    p = P.make_params(n_large=2000, n_medium=0, n_small=0)
    large = _legacy(agents.initialize_population(p, np.random.default_rng(0)))
    assert _col(large, "financial_resources").std() > 0.5        # not hard-identical within a class


# --------------------------------------------------------------------------- #
# K4 homogenize overrides everything (incl. size classes)
# --------------------------------------------------------------------------- #
def test_homogenize_collapses_variance_across_classes():
    p = P.make_params(n_large=100, n_medium=100, n_small=100, knockout_homogenize_resources=True)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(2)))
    for a in ALL_NUMERIC:
        assert _col(legacy, a).std() == pytest.approx(0.0, abs=1e-9)   # all identical regardless of class


def test_homogenize_values_equal_marginal_means():
    p = one_class(10, knockout_homogenize_resources=True)
    c = _legacy(agents.initialize_population(p, np.random.default_rng(2)))[0]
    specs = agents.legacy_specs(p)
    assert c.knowledge == pytest.approx(specs["knowledge"].mean)
    assert c.legitimacy == pytest.approx(specs["legitimacy"].mean)
    assert c.technology == pytest.approx(p.init_legacy_frontier)


# --------------------------------------------------------------------------- #
# size classifiers (description-only mechanisms)
# --------------------------------------------------------------------------- #
def test_classify_by_origin_returns_seed_labels():
    p = P.make_params(n_large=5, n_medium=5, n_small=5)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(0)))
    out = agents.classify_size(legacy, method="origin")
    assert set(out.values()) == {"large", "medium", "small"}


def test_classify_by_cash_orders_terciles():
    p = P.make_params(n_large=100, n_medium=100, n_small=100)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(0)))
    out = agents.classify_size(legacy, method="cash")
    assert set(out.values()) == {"large", "medium", "small"}
    richest = max(legacy, key=lambda c: c.financial_resources)
    poorest = min(legacy, key=lambda c: c.financial_resources)
    assert out[richest.name] == "large" and out[poorest.name] == "small"


def test_classify_methods_all_available():
    p = P.make_params(n_large=20, n_medium=20, n_small=20)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(0)))
    for m in ("origin", "cash", "capacity", "resource_index", "absolute"):
        out = agents.classify_size(legacy, method=m)
        assert len(out) == len(legacy)
    with pytest.raises(ValueError):
        agents.classify_size(legacy, method="not_a_method")


# --------------------------------------------------------------------------- #
# parameterized initial frontiers (transition NOT preordained)
# --------------------------------------------------------------------------- #
def test_technology_centered_on_init_frontiers():
    p = one_class(4000, emerging_seed_count_low=4000, emerging_seed_count_high=4000,
                  resource_correlation_strength=0.5)
    pop = agents.initialize_population(p, np.random.default_rng(3))
    assert _col(_legacy(pop), "technology").mean() == pytest.approx(p.init_legacy_frontier, abs=0.03)
    assert _col(_emerging(pop), "technology").mean() == pytest.approx(p.init_emerging_frontier, abs=0.03)


def test_legacy_competitive_regime_is_reachable():
    p = one_class(3000, emerging_seed_count_low=3000, emerging_seed_count_high=3000,
                  init_legacy_frontier=0.70, init_emerging_frontier=0.40)
    pop = agents.initialize_population(p, np.random.default_rng(4))
    assert _col(_legacy(pop), "technology").mean() > _col(_emerging(pop), "technology").mean()


# --------------------------------------------------------------------------- #
# post-hoc resource quantile — DESCRIPTION ONLY (never an input to decisions)
# --------------------------------------------------------------------------- #
def test_resource_quantiles_are_descriptive_terciles():
    p = one_class(300)
    legacy = _legacy(agents.initialize_population(p, np.random.default_rng(7)))
    assert {c.resource_quantile for c in legacy} == {"low", "mid", "high"}
    comp = agents.resource_index_array(legacy)
    assert legacy[int(np.argmax(comp))].resource_quantile == "high"
    assert legacy[int(np.argmin(comp))].resource_quantile == "low"


def test_quantile_assigned_after_sampling_only_to_decision_makers():
    p = P.ModelParams()
    pop = agents.initialize_population(p, np.random.default_rng(8))
    assert all(c.resource_quantile is not None for c in _legacy(pop))
    assert all(c.resource_quantile is None for c in _emerging(pop))


# --------------------------------------------------------------------------- #
# route tracking fields
# --------------------------------------------------------------------------- #
def test_route_tracking_fields_initial_state():
    c = agents.Company(name="x", market="Legacy", entity_type="legacy_parent")
    assert c.first_route is None
    assert c.route_sequence == []
    assert c.entry_year is None
    assert c.is_active is True
    d = agents.Company(name="y", market="Legacy", entity_type="legacy_parent")
    c.route_sequence.append("build")
    assert d.route_sequence == []
