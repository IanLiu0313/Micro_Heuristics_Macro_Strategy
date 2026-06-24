"""Module 4 — environment / market dynamics.

Implements the literal equations (demand envelope; emerging-share logistic
with frontier-gap and dominant-design terms; dominant-design strength S_t with ω
weights; entry barrier B_t with η weights; lifecycle stages; stage uncertainty;
composite disruption flag) plus the K2 (hold-barrier) knockout hook.

The headline redesign check lives here: transition is CONTINGENT on the
frontier, so a legacy-competitive / failed-transition regime is reachable (at
a≈0 with a legacy-favoring frontier) and disruption does NOT fire by construction.
"""
import numpy as np
import pytest

from src import agents
from src import environment as env
from src import params as P


def stub_pop(emerging_tech, legacy_tech, n_em=5, n_leg=5,
             emerging_demand=0.0, knowledge=0.5, legitimacy_em=0.3, legitimacy_leg=0.6):
    pop = []
    for i in range(n_leg):
        pop.append(agents.Company(
            name=f"L{i}", market="Legacy", entity_type="legacy_parent",
            technology=legacy_tech, knowledge=knowledge, legitimacy=legitimacy_leg))
    for i in range(n_em):
        pop.append(agents.Company(
            name=f"E{i}", market="Emerging", entity_type="emerging_independent",
            technology=emerging_tech, knowledge=knowledge, legitimacy=legitimacy_em,
            demand_captured=emerging_demand))
    return pop


def evolve(p, pop, years, seed=0):
    rng = np.random.default_rng(seed)
    s = env.initial_market_state(p, pop)
    hist = [s.emerging_share]
    for _ in range(years):
        env.update_market_state(s, pop, p, rng)
        hist.append(s.emerging_share)
    return s, hist


# --------------------------------------------------------------------------- #
# demand envelope & helper metrics
# --------------------------------------------------------------------------- #
def test_total_demand_growth():
    p = P.ModelParams()
    assert env.current_total_demand(p, 0) == pytest.approx(100.0)
    assert env.current_total_demand(p, 10) == pytest.approx(100.0 * 1.002 ** 10)
    assert env.current_total_demand(p, 20) > env.current_total_demand(p, 10)


def test_market_frontier_is_max_active_tech():
    pop = stub_pop(emerging_tech=0.7, legacy_tech=0.4)
    pop.append(agents.Company(name="Ehi", market="Emerging",
                              entity_type="emerging_independent", technology=0.95))
    assert env.market_frontier(pop, "Emerging") == pytest.approx(0.95)
    assert env.market_frontier(pop, "Legacy") == pytest.approx(0.4)
    assert env.market_frontier([], "Emerging") == 0.0


def test_stage_from_share_cutoffs():
    p = P.ModelParams()
    assert env.stage_from_share(0.10, p) == "emergence"
    assert env.stage_from_share(0.30, p) == "growth"
    assert env.stage_from_share(0.60, p) == "maturity"
    assert env.stage_from_share(0.90, p) == "late"


# --------------------------------------------------------------------------- #
# initial state
# --------------------------------------------------------------------------- #
def test_initial_state_is_valid():
    p = P.ModelParams()
    s = env.initial_market_state(p, stub_pop(0.55, 0.50))
    assert s.year == 0
    assert s.emerging_share == pytest.approx(p.initial_emerging_share)
    assert 0.0 <= s.emerging_barrier <= 1.0
    assert 0.0 <= s.dominant_design_strength <= 1.0
    assert s.disruption_active is False and s.disruption_year is None
    assert s.total_demand == pytest.approx(100.0)
    assert s.legacy_demand + s.emerging_demand == pytest.approx(s.total_demand)


# --------------------------------------------------------------------------- #
# emerging-share dynamics
# --------------------------------------------------------------------------- #
def test_emerging_share_stays_in_bounds():
    p = P.make_params(innovation_shock_probability=0.0)
    _, hist = evolve(p, stub_pop(0.9, 0.3), 60)
    assert all(0.0 <= m <= p.max_emerging_share + 1e-9 for m in hist)


def test_higher_pace_gives_faster_adoption():
    pop = stub_pop(0.6, 0.5)        # emerging leads by +0.1 => positive fitness gap
    slow = P.make_params(base_adoption_rate=0.3, innovation_shock_probability=0.0)
    fast = P.make_params(base_adoption_rate=1.5, innovation_shock_probability=0.0)
    s_slow, _ = evolve(slow, pop, 15)
    s_fast, _ = evolve(fast, pop, 15)
    assert s_fast.emerging_share > s_slow.emerging_share


def test_emerging_transitions_when_it_leads():
    p = P.make_params(innovation_shock_probability=0.0)
    s, hist = evolve(p, stub_pop(emerging_tech=0.6, legacy_tech=0.5), 60)
    assert hist[-1] > hist[0]
    assert s.emerging_share > 0.30          # a clear transition occurs


def test_frontier_gap_is_signed_negative_when_legacy_leads():
    p = P.ModelParams()
    s = env.initial_market_state(p, stub_pop(emerging_tech=0.3, legacy_tech=0.8))
    assert s.frontier_gap == pytest.approx(0.3 - 0.8)    # SIGNED, negative


# --------------------------------------------------------------------------- #
# disruption flag — the contingency that defines the regimes
# --------------------------------------------------------------------------- #
def test_disruption_fires_when_emerging_leads():
    p = P.make_params(innovation_shock_probability=0.0)
    s, _ = evolve(p, stub_pop(emerging_tech=0.9, legacy_tech=0.3), 60)
    assert s.disruption_active is True
    assert s.disruption_year is not None


def test_legacy_competitive_regime_declines_no_disruption():
    # redesign requirement, now mechanistically genuine: when the legacy frontier
    # leads, the SIGNED fitness gap is negative, so emerging share DECLINES (not merely
    # stalls) and disruption NEVER fires — transition is contingent, not preordained.
    p = P.make_params(innovation_shock_probability=0.0)
    s, hist = evolve(p, stub_pop(emerging_tech=0.35, legacy_tech=0.80), 60)
    assert s.disruption_active is False
    assert s.disruption_year is None
    assert s.emerging_share < p.initial_emerging_share    # declined from m_0 (a genuine failed transition)
    assert hist[-1] < hist[0]


# --------------------------------------------------------------------------- #
# K2 — hold-barrier knockout
# --------------------------------------------------------------------------- #
def test_hold_barrier_knockout_freezes_barrier():
    pop = stub_pop(0.9, 0.3)
    p_on = P.make_params(knockout_hold_barrier=True, innovation_shock_probability=0.0)
    b0 = env.initial_market_state(p_on, pop).emerging_barrier
    s_on, _ = evolve(p_on, pop, 30)
    assert s_on.emerging_barrier == pytest.approx(b0)        # frozen

    p_off = P.make_params(knockout_hold_barrier=False, innovation_shock_probability=0.0)
    s_off, _ = evolve(p_off, pop, 30)
    assert s_off.emerging_barrier != pytest.approx(b0)       # feedback active


# --------------------------------------------------------------------------- #
# innovation shocks
# --------------------------------------------------------------------------- #
def test_innovation_shock_reproducible_and_bounded():
    p = P.make_params(innovation_shock_probability=1.0, innovation_shock_size=0.06)
    pop = stub_pop(0.6, 0.5)
    s1, _ = evolve(p, pop, 5, seed=3)
    s2, _ = evolve(p, pop, 5, seed=3)
    assert s1.emerging_share == pytest.approx(s2.emerging_share)

    rng = np.random.default_rng(0)
    s = env.initial_market_state(p, pop)
    env.update_market_state(s, pop, p, rng)
    assert 0.06 * 0.7 <= s.innovation_shock <= 0.06 * 1.3
