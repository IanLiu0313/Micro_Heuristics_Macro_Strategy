"""Module 5 — operating block / vehicle economics.

Symmetric vehicle economics: demand allocated by quality·√capacity with
route-SYMMETRIC decaying frictions (no hidden permanent bonus); profit, cash,
capacity, and learning flow from the same primitives for every entity type. The
shared `expected_position` kernel defined here is the one requires the
decision rule (Module 6) to reuse, so the firm is boundedly rational about its OWN
modeled payoff environment.

Verification gates seeded here: demand conservation, the accounting identity
F_{t+1}=F+profit-RD-capex+ext, capability bounds, and route-symmetry.
"""
import math

import numpy as np
import pytest

from src import agents
from src import economics as ec
from src import environment as env
from src import params as P


def firm(market="Emerging", entity_type="emerging_independent", **kw):
    base = dict(name=kw.pop("name", "x"), market=market, entity_type=entity_type,
                knowledge=0.5, technology=0.5, adaptability=0.5, legitimacy=0.5,
                production_capacity=1.0, financial_resources=10.0)
    base.update(kw)
    return agents.Company(**base)


def market_state(p=None):
    p = p or P.ModelParams()
    pop = [firm(name=f"E{i}") for i in range(3)]
    return env.initial_market_state(p, pop)


# --------------------------------------------------------------------------- #
# quality + the shared expected_position kernel
# --------------------------------------------------------------------------- #
def test_quality_increases_with_capabilities():
    p = P.ModelParams()
    lo = ec.quality_of(firm(knowledge=0.2, technology=0.2, adaptability=0.2, legitimacy=0.2), p)
    hi = ec.quality_of(firm(knowledge=0.8, technology=0.8, adaptability=0.8, legitimacy=0.8), p)
    assert hi > lo > 0


def test_expected_position_is_quality_times_sqrt_capacity():
    p = P.ModelParams()
    q = ec.quality_score(0.5, 0.6, 0.4, 0.3, p)
    assert ec.expected_position(0.5, 0.6, 0.4, 0.3, 4.0, p) == pytest.approx(q * 2.0)


def test_expected_position_monotone_in_quality_and_capacity():
    p = P.ModelParams()
    assert ec.expected_position(0.6, 0.6, 0.6, 0.6, 1.0, p) > ec.expected_position(0.3, 0.3, 0.3, 0.3, 1.0, p)
    assert ec.expected_position(0.5, 0.5, 0.5, 0.5, 4.0, p) > ec.expected_position(0.5, 0.5, 0.5, 0.5, 1.0, p)


def test_demand_weight_equals_expected_position_without_frictions():
    p = P.ModelParams()
    c = firm()                       # no gestation timers active
    assert ec.demand_weight(c, p) == pytest.approx(ec.position_of(c, p))


def test_friction_reduces_demand_weight():
    p = P.ModelParams()
    clean = firm()
    new = firm(newness_years_remaining=2)
    ramping = firm(ramp_years_remaining=2)
    assert ec.demand_weight(new, p) < ec.demand_weight(clean, p)
    assert ec.demand_weight(ramping, p) < ec.demand_weight(clean, p)


# --------------------------------------------------------------------------- #
# ROUTE SYMMETRY — no route gets a hidden bonus
# --------------------------------------------------------------------------- #
def test_route_symmetric_gestation_friction():
    p = P.ModelParams()
    build = firm(entity_type="internal_build", ramp_years_remaining=2)
    acquire = firm(entity_type="acquired_unit", integration_years_remaining=2)
    # identical capabilities + equal-length gestation timer ⇒ identical demand weight
    assert ec.demand_weight(build, p) == pytest.approx(ec.demand_weight(acquire, p))


# --------------------------------------------------------------------------- #
# demand allocation — conservation & proportionality
# --------------------------------------------------------------------------- #
def test_demand_conservation_never_exceeds_available():
    p = P.ModelParams()
    pop = [firm(name=f"E{i}", production_capacity=0.5) for i in range(6)]
    ec.allocate_demand(pop, "Emerging", total_demand=20.0, p=p)
    assert sum(c.demand_captured for c in pop) <= 20.0 + 1e-6


def test_abundant_capacity_serves_all_demand():
    p = P.ModelParams()
    pop = [firm(name=f"E{i}", production_capacity=100.0) for i in range(4)]
    ec.allocate_demand(pop, "Emerging", total_demand=10.0, p=p)
    assert sum(c.demand_captured for c in pop) == pytest.approx(10.0, abs=1e-6)


def test_allocation_proportional_to_weight_when_uncapped():
    p = P.ModelParams()
    strong = firm(name="strong", knowledge=0.9, technology=0.9, adaptability=0.9,
                  legitimacy=0.9, production_capacity=100.0)
    weak = firm(name="weak", knowledge=0.2, technology=0.2, adaptability=0.2,
                legitimacy=0.2, production_capacity=100.0)
    pop = [strong, weak]
    ec.allocate_demand(pop, "Emerging", total_demand=10.0, p=p)
    assert strong.demand_captured > weak.demand_captured


def test_market_share_sums_to_one():
    p = P.ModelParams()
    pop = [firm(name=f"E{i}", production_capacity=100.0) for i in range(5)]
    ec.allocate_demand(pop, "Emerging", total_demand=10.0, p=p)
    assert sum(c.market_share for c in pop) == pytest.approx(1.0)


def test_dd_sharpening_concentrates_demand_on_leaders():
    # As the dominant design consolidates (dd_strength up), the allocation sharpens
    # (β>1) and a higher-quality firm captures disproportionately more share.
    p = P.ModelParams()
    strong = firm(name="s", knowledge=0.9, technology=0.9, adaptability=0.9, legitimacy=0.9, production_capacity=1.0)
    rest = [firm(name=f"m{i}", production_capacity=1.0) for i in range(5)]
    pop = [strong] + rest
    ec.allocate_demand(pop, "Emerging", 10.0, p, dd_strength=0.0)
    s_lo = strong.market_share
    ec.allocate_demand(pop, "Emerging", 10.0, p, dd_strength=0.9)
    s_hi = strong.market_share
    assert s_hi > s_lo                       # sharpening concentrates on the leader


def test_scale_economy_penalizes_subscale_as_design_consolidates():
    p = P.make_params(min_efficient_scale=1.0, scale_economy_exponent=1.0)
    sub_a = firm(name="a", production_capacity=0.3, demand_captured=2.0)
    sub_b = firm(name="b", production_capacity=0.3, demand_captured=2.0)
    s0 = env.initial_market_state(p, [sub_a]); s0.dominant_design_strength = 0.0
    s1 = env.initial_market_state(p, [sub_b]); s1.dominant_design_strength = 0.9
    p0 = ec.settle_operations([sub_a], s0, p, np.random.default_rng(0))[0]["profit"]
    p1 = ec.settle_operations([sub_b], s1, p, np.random.default_rng(0))[0]["profit"]
    assert p1 < p0                           # sub-scale firm squeezed harder once the design consolidates


def test_capacity_binding_leaves_demand_unserved():
    p = P.ModelParams()
    pop = [firm(name=f"E{i}", production_capacity=0.1) for i in range(3)]
    ec.allocate_demand(pop, "Emerging", total_demand=50.0, p=p)
    assert sum(c.demand_captured for c in pop) < 50.0     # backorder / unmet demand


def test_allocation_resets_and_skips_inactive():
    p = P.ModelParams()
    active = firm(name="a", production_capacity=100.0)
    dead = firm(name="d", production_capacity=100.0, is_active=False, demand_captured=99.0)
    ec.allocate_demand([active, dead], "Emerging", 10.0, p)
    assert dead.demand_captured == 0.0
    assert active.demand_captured == pytest.approx(10.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# settlement — accounting identity, bookkeeping, reproducibility
# --------------------------------------------------------------------------- #
def test_accounting_identity_reconciles():
    p = P.ModelParams()
    pop = [firm(name=f"E{i}", demand_captured=2.0) for i in range(5)]
    state = env.initial_market_state(p, pop)
    ledgers = ec.settle_operations(pop, state, p, np.random.default_rng(0))
    for L in ledgers:
        assert L["f_after"] == pytest.approx(
            L["f_before"] + L["profit"] - L["rd"] - L["capex"] + L["ext"])


def test_margin_within_bounds():
    p = P.ModelParams()
    for q in (0.0, 0.5, 1.0):
        c = firm(knowledge=q, technology=q, adaptability=q, legitimacy=q)
        m = ec.quality_margin(c, ref_quality=0.5, p=p)
        assert p.margin_floor <= m <= p.margin_cap


def test_settlement_is_reproducible_under_seed():
    p = P.ModelParams()
    def run(seed):
        pop = [firm(name=f"E{i}", demand_captured=2.0) for i in range(5)]
        st = env.initial_market_state(p, pop)
        return ec.settle_operations(pop, st, p, np.random.default_rng(seed))
    assert run(7) == run(7)


def test_bookkeeping_updates():
    p = P.ModelParams()
    c = firm(demand_captured=0.0, financial_resources=0.0, production_capacity=2.0)  # revenue 0 -> loss
    state = env.initial_market_state(p, [c])
    ec.settle_operations([c], state, p, np.random.default_rng(0))
    assert c.profit_last < 0                  # only fixed cost, no revenue
    assert c.loss_streak == 1
    assert len(c.profit_history) == 1


# --------------------------------------------------------------------------- #
# learning — bounds, growth, obsolescence
# --------------------------------------------------------------------------- #
def test_capabilities_stay_bounded_over_many_years():
    p = P.ModelParams()
    c = firm(knowledge=0.9, technology=0.95, adaptability=0.9, legitimacy=0.9,
             financial_resources=50.0, demand_captured=3.0)
    state = env.initial_market_state(p, [c])
    rng = np.random.default_rng(0)
    for _ in range(60):
        ec.allocate_demand([c], "Emerging", 3.0, p)
        ec.settle_operations([c], state, p, rng)
        for a in (c.knowledge, c.technology, c.adaptability, c.legitimacy):
            assert 0.0 <= a <= 1.0


def test_technology_grows_with_investment():
    p = P.ModelParams()
    c = firm(technology=0.3, knowledge=0.6, adaptability=0.6, legitimacy=0.6,
             financial_resources=40.0, demand_captured=3.0)
    state = env.initial_market_state(p, [c])
    t0 = c.technology
    ec.settle_operations([c], state, p, np.random.default_rng(0))
    assert c.technology > t0                  # R&D + absorptive capacity -> tech gain


def test_technology_decays_without_investment():
    # No cash -> no R&D -> obsolescence dominates; tech declines.
    p = P.make_params(external_finance_scale=0.0)   # block external rescue
    c = firm(technology=0.8, knowledge=0.5, adaptability=0.5, legitimacy=0.5,
             financial_resources=0.0, demand_captured=0.0)
    state = env.initial_market_state(p, [c])
    t0 = c.technology
    ec.settle_operations([c], state, p, np.random.default_rng(0))
    assert c.technology < t0
