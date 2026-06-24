"""Module 6 — decision pipeline: sense -> screen -> seize.

The central design upgrade and the highest-risk module. Tests enforce:
  - internal consistency: V_r is built from the SAME expected_position kernel
    that drives realized demand in the operating block (Module 5);
  - feasibility is SYMMETRIC — build is not uniquely
    always-open under feasibility_symmetry; the asymmetry is an explicit switch;
  - verification: τ->0 => argmax; search-pressure gating;
  - monotonicities: ↑build_fixed_cost => ↓build prob; ↑θ => ↑partner attractiveness;
  - softmax never produces an exact 0%/100% lockout among feasible routes.
"""
import math

import numpy as np
import pytest

from src import agents
from src import decision as dec
from src import economics as ec
from src import environment as env
from src import params as P

ROUTES = ("build", "partner", "acquire", "wait")


def parent(**kw):
    base = dict(name="P", market="Legacy", entity_type="legacy_parent",
                age=12.0, financial_resources=30.0, knowledge=0.6, technology=0.5,
                adaptability=0.6, legitimacy=0.6, production_capacity=2.0,
                market_share=0.2, profit_last=1.0)
    base.update(kw)
    return agents.Company(**base)


def emerging(name, **kw):
    base = dict(name=name, market="Emerging", entity_type="emerging_independent",
                age=3.0, financial_resources=6.0, knowledge=0.6, technology=0.7,
                adaptability=0.7, legitimacy=0.3, production_capacity=0.6,
                demand_captured=0.5)
    base.update(kw)
    return agents.Company(**base)


def world(p=None, n_emerging=6):
    p = p or P.ModelParams()
    pop = [parent()] + [emerging(f"E{i}", parent_name=None) for i in range(n_emerging)]
    state = env.initial_market_state(p, pop)
    return pop, state


# --------------------------------------------------------------------------- #
# Sense
# --------------------------------------------------------------------------- #
def test_sense_returns_bounded_signals():
    p = P.ModelParams()
    _, state = world(p)
    s = dec.sense(parent(), state, p)
    for v in (s.attention, s.slack, s.slack_effect, s.search_pressure, s.preemption_prob):
        assert 0.0 <= v <= 1.0


def test_frontier_gap_raises_attention():
    p = P.ModelParams()
    pop = [parent(technology=0.2)] + [emerging("E0", technology=0.95)]
    state = env.initial_market_state(p, pop)
    behind = dec.sense(parent(technology=0.2), state, p)   # far behind frontier
    ahead = dec.sense(parent(technology=0.95), state, p)   # at frontier
    assert behind.attention > ahead.attention


def test_low_adaptability_and_age_dampen_attention():
    p = P.ModelParams()
    _, state = world(p)
    nimble = dec.sense(parent(adaptability=0.9, age=5.0), state, p)
    inert = dec.sense(parent(adaptability=0.1, age=34.0), state, p)
    assert nimble.attention > inert.attention


# --------------------------------------------------------------------------- #
# Screen (symmetric)
# --------------------------------------------------------------------------- #
def test_screen_finds_partner_and_target():
    p = P.ModelParams()
    pop, state = world(p)
    sc = dec.screen_market(pop[0], pop, state, p)
    assert sc.partner is not None and sc.target is not None
    assert 0.0 <= sc.partner_fit <= 1.0 and 0.0 <= sc.target_fit <= 1.0
    assert 0.0 <= sc.partner_accept <= 1.0


def test_screen_no_targets_when_pool_empty():
    p = P.ModelParams()
    pop = [parent()]                                   # no emerging firms
    state = env.initial_market_state(p, pop)
    sc = dec.screen_market(pop[0], pop, state, p)
    assert sc.partner is None and sc.target is None


# --------------------------------------------------------------------------- #
# internal consistency — V_r uses the operating-block kernel
# --------------------------------------------------------------------------- #
def test_build_value_uses_expected_position_kernel():
    p = P.ModelParams()
    pr = parent()
    pop = [pr]
    state = env.initial_market_state(p, pop)
    sc = dec.screen_market(pr, pop, state, p)
    values, _ = dec.route_values(pr, sc, state, p)
    # reconstruct V_build from the shared kernel exactly (incl. the real-options
    # irreversibility discount applied to committed routes under uncertainty)
    from src.kernels import clamp
    pos = ec.expected_position(pr.knowledge, pr.technology, pr.adaptability,
                               p.build_legitimacy_start, p.build_capacity_share * pr.production_capacity, p)
    irr = clamp(1.0 - p.irreversibility_penalty * state.emerging_uncertainty, 0.2, 1.0)
    expected = pos * dec.realization(p.build_ramp_years, p) * irr
    assert values["build"] == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# feasibility symmetry
# --------------------------------------------------------------------------- #
def test_build_not_always_feasible_under_symmetry():
    # A low-readiness, well-funded parent: affordable, but build readiness is below
    # the opportunity threshold => build is NOT feasible. (It WOULD be under the
    # asymmetric switch.) This guards feasibility symmetry.
    p = P.ModelParams()
    weak = parent(knowledge=0.1, adaptability=0.1, financial_resources=100.0)
    pop = [weak]
    state = env.initial_market_state(p, pop)
    sc = dec.screen_market(weak, pop, state, p)
    assert dec.route_feasible("build", weak, sc, state, p) is False

    p_asym = P.make_params(feasibility_symmetry=False)
    assert dec.route_feasible("build", weak, sc, state, p_asym) is True


def test_wait_is_always_feasible():
    p = P.ModelParams()
    pop, state = world(p)
    assert dec.route_feasible("wait", pop[0], dec.screen_market(pop[0], pop, state, p), state, p) is True


def test_external_routes_need_a_counterpart():
    p = P.ModelParams()
    pop = [parent()]                                   # no partners/targets
    state = env.initial_market_state(p, pop)
    sc = dec.screen_market(pop[0], pop, state, p)
    assert dec.route_feasible("partner", pop[0], sc, state, p) is False
    assert dec.route_feasible("acquire", pop[0], sc, state, p) is False


# --------------------------------------------------------------------------- #
# Seize — softmax properties and no mechanical lockout
# --------------------------------------------------------------------------- #
def test_choice_probs_sum_to_one_and_no_lockout():
    p = P.ModelParams()
    pop, state = world(p)
    _, probs, _, _, _, _ = dec.choose_route(pop[0], dec.screen_market(pop[0], pop, state, p), state, p,
                                         np.random.default_rng(0))
    assert sum(probs.values()) == pytest.approx(1.0)
    # every FEASIBLE route gets strictly positive probability (no 0%/100% lockout)
    feas = [r for r in ROUTES if dec.route_feasible(r, pop[0], dec.screen_market(pop[0], pop, state, p), state, p)]
    assert len(feas) >= 2
    for r in feas:
        assert probs[r] > 0.0


def test_tau_to_zero_is_argmax():
    p = P.make_params(decision_temperature=1e-9)
    pop, state = world(p)
    sc = dec.screen_market(pop[0], pop, state, p)
    _, probs, V, costs, scores, _ = dec.choose_route(pop[0], sc, state, p, np.random.default_rng(0))
    best = max(scores, key=scores.get)
    assert probs[best] == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Monotonicities (verification gates)
# --------------------------------------------------------------------------- #
def test_higher_build_cost_weakly_lowers_build_probability():
    cheap = P.make_params(build_fixed_cost=4.0)
    dear = P.make_params(build_fixed_cost=16.0)
    # average over identical agents/markets; only build cost differs
    def build_prob(p):
        pop, state = world(p)
        sc = dec.screen_market(pop[0], pop, state, p)
        _, probs, *_ = dec.choose_route(pop[0], sc, state, p, np.random.default_rng(0))
        return probs["build"]
    assert build_prob(dear) < build_prob(cheap)


def test_higher_theta_raises_partner_value():
    pop_lo = P.make_params(alliance_equity_stake=0.3)
    pop_hi = P.make_params(alliance_equity_stake=1.0)
    def partner_value(p):
        pr = parent()
        pop = [pr, emerging("E0")]
        state = env.initial_market_state(p, pop)
        sc = dec.screen_market(pr, pop, state, p)
        V, _ = dec.route_values(pr, sc, state, p)
        return V["partner"]
    assert partner_value(pop_hi) > partner_value(pop_lo)


# --------------------------------------------------------------------------- #
# End-to-end entry decision
# --------------------------------------------------------------------------- #
def test_decide_entry_waits_below_search_threshold():
    # An inert, comfortable incumbent with no pressure should not evaluate entry.
    p = P.make_params(search_threshold=0.99)            # force the gate shut
    pop, state = world(p)
    res = dec.decide_entry(pop[0], pop, state, p, np.random.default_rng(0))
    assert res.evaluated is False
    assert res.route == "wait"


def test_decide_entry_returns_valid_route_when_evaluating():
    p = P.make_params(search_threshold=0.0)             # force evaluation
    pop, state = world(p)
    res = dec.decide_entry(pop[0], pop, state, p, np.random.default_rng(1))
    assert res.evaluated is True
    assert res.route in ROUTES


def test_cooldown_blocks_reevaluation():
    p = P.make_params(search_threshold=0.0, entry_decision_cooldown_years=3)
    pop, state = world(p)
    pop[0].last_entry_year = state.year                 # just acted this year
    res = dec.decide_entry(pop[0], pop, state, p, np.random.default_rng(0))
    assert res.evaluated is False and res.route == "wait"
