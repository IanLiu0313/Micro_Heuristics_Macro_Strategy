"""Module 7 — selection (exit) & symmetric portfolio accounting.

This is where two dangerous modeling pitfalls are addressed for good:
  -   legacy parents are KILLABLE — no "has-portfolio" exit escape hatch, and
      corporate survival is reported SEPARATELY from emerging-portfolio success;
  -   alliance contribution to portfolio value is the explicit equity stake θ
      (never a fixed 0.5 discount), and leader/survivor/failed thresholds are
      applied IDENTICALLY across routes — no structural alliance leadership lockout.
"""
import math

import numpy as np
import pytest

from src import agents
from src import environment as env
from src import params as P
from src import selection as sel


def parent(name="P", **kw):
    base = dict(name=name, market="Legacy", entity_type="legacy_parent",
                age=15.0, financial_resources=20.0, knowledge=0.6, technology=0.5,
                adaptability=0.5, legitimacy=0.6, production_capacity=2.0,
                market_share=0.2, profit_last=1.0, loss_streak=0)
    base.update(kw)
    return agents.Company(**base)


def vehicle(name, etype, parent_name=None, sponsors=(), **kw):
    base = dict(name=name, market="Emerging", entity_type=etype,
                parent_name=parent_name, sponsors=sponsors, age=10.0,
                financial_resources=5.0, demand_captured=1.0, market_share=0.1,
                loss_streak=0, production_capacity=0.5)
    base.update(kw)
    return agents.Company(**base)


# --------------------------------------------------------------------------- #
# Exit — KILLABLE parents
# --------------------------------------------------------------------------- #
def test_distressed_parent_exits_even_with_portfolio():
    p = P.ModelParams()
    pa = parent(loss_streak=p.exit_loss_streak_threshold, financial_resources=p.exit_finance_floor - 1.0)
    owned = vehicle("B", "internal_build", parent_name=pa.name, demand_captured=5.0)  # healthy portfolio
    companies = [pa, owned]
    # Holding a portfolio must NOT shield this parent from exit.
    assert sel.should_exit(pa, {c.name: c for c in companies}, p) is True


def test_healthy_parent_survives():
    p = P.ModelParams()
    pa = parent(loss_streak=0, financial_resources=20.0)
    assert sel.should_exit(pa, {pa.name: pa}, p) is False


def test_emerging_independent_exits_on_distress():
    p = P.ModelParams()
    ind = vehicle("I", "emerging_independent", loss_streak=p.exit_loss_streak_threshold,
                  financial_resources=p.exit_finance_floor - 1.0, market_share=0.0)
    assert sel.should_exit(ind, {ind.name: ind}, p) is True


# --------------------------------------------------------------------------- #
# Route-specific patience windows
# --------------------------------------------------------------------------- #
def test_young_vehicle_shielded_by_patience():
    p = P.ModelParams()
    pa = parent()
    young = vehicle("B", "internal_build", parent_name=pa.name, age=1.0,   # within venture patience
                    loss_streak=p.exit_loss_streak_threshold + 5,
                    financial_resources=p.exit_finance_floor - 5.0, market_share=0.0)
    assert sel.should_exit(young, {pa.name: pa, young.name: young}, p) is False


def test_old_vehicle_exits_on_distress():
    p = P.ModelParams()
    pa = parent()
    old = vehicle("B", "internal_build", parent_name=pa.name, age=p.venture_patience_years + 2,
                  loss_streak=p.exit_loss_streak_threshold,
                  financial_resources=p.exit_finance_floor - 1.0, market_share=0.0)
    assert sel.should_exit(old, {pa.name: pa, old.name: old}, p) is True


def test_vehicle_exits_within_patience_if_sponsor_dead_and_distressed():
    p = P.ModelParams()
    dead = parent(is_active=False)
    young = vehicle("B", "internal_build", parent_name=dead.name, age=1.0,
                    loss_streak=p.exit_loss_streak_threshold,
                    financial_resources=p.exit_finance_floor - 1.0, market_share=0.0)
    assert sel.should_exit(young, {dead.name: dead, young.name: young}, p) is True


def test_apply_selection_deactivates_and_zeros_demand():
    p = P.ModelParams()
    pa = parent(loss_streak=p.exit_loss_streak_threshold, financial_resources=p.exit_finance_floor - 1.0)
    exited = sel.apply_selection([pa], None, p)
    assert pa in exited and pa.is_active is False
    assert pa.demand_captured == 0.0 and pa.market_share == 0.0


# --------------------------------------------------------------------------- #
# θ-weighted portfolio value (no fixed 0.5 discount)
# --------------------------------------------------------------------------- #
def test_portfolio_value_weights_alliance_by_theta():
    p = P.make_params(alliance_equity_stake=0.6)
    pa = parent()
    owned = vehicle("B", "internal_build", parent_name=pa.name, demand_captured=4.0, cumulative_profit=2.0)
    ally = vehicle("A", "alliance_unit", sponsors=(pa.name, "Q"), demand_captured=10.0, cumulative_profit=5.0)
    m = sel.portfolio_metrics(pa, [pa, owned, ally], p)
    assert m["portfolio_demand"] == pytest.approx(4.0 + 0.6 * 10.0)
    assert m["portfolio_profit"] == pytest.approx(2.0 + 0.6 * 5.0)


def test_higher_theta_raises_alliance_portfolio_value():
    pa = parent()
    ally = vehicle("A", "alliance_unit", sponsors=(pa.name, "Q"), demand_captured=10.0)
    lo = sel.portfolio_metrics(pa, [pa, ally], P.make_params(alliance_equity_stake=0.3))
    hi = sel.portfolio_metrics(pa, [pa, ally], P.make_params(alliance_equity_stake=1.0))
    assert hi["portfolio_demand"] > lo["portfolio_demand"]


# --------------------------------------------------------------------------- #
# Outcome classification — identical thresholds, no alliance lockout
# --------------------------------------------------------------------------- #
def test_outcome_thresholds_identical_across_routes():
    p = P.make_params(alliance_equity_stake=1.0)        # θ=1 isolates the threshold (not the stake)
    builder = parent(name="BUILDER", first_route="build")
    allier = parent(name="ALLIER", first_route="partner")
    b_unit = vehicle("Bb", "internal_build", parent_name="BUILDER", demand_captured=8.0)
    a_unit = vehicle("Aa", "alliance_unit", sponsors=("ALLIER", "Q"), demand_captured=8.0)
    out = sel.classify_outcomes([builder, allier, b_unit, a_unit], p)
    # identical θ-weighted portfolio demand ⇒ identical outcome regardless of route
    assert out["BUILDER"]["outcome"] == out["ALLIER"]["outcome"]


def test_no_structural_alliance_leadership_lockout():
    p = P.make_params(alliance_equity_stake=1.0, leader_threshold_quantile=0.75)
    # an alliance-only parent with the largest portfolio must be eligible to LEAD
    allier = parent(name="ALLIER", first_route="partner")
    big_ally = vehicle("Aa", "alliance_unit", sponsors=("ALLIER", "Q"), demand_captured=20.0)
    others = []
    for i in range(5):
        pa = parent(name=f"S{i}", first_route="build")
        u = vehicle(f"u{i}", "internal_build", parent_name=f"S{i}", demand_captured=1.0)
        others += [pa, u]
    out = sel.classify_outcomes([allier, big_ally] + others, p)
    assert out["ALLIER"]["outcome"] == "leader"


def test_corporate_survival_reported_separately_from_portfolio():
    p = P.ModelParams()
    pa = parent(name="P", first_route="build", is_active=False)   # corporately dead
    unit = vehicle("u", "internal_build", parent_name="P", demand_captured=0.0)
    out = sel.classify_outcomes([pa, unit], p)
    assert out["P"]["corporate_alive"] is False
    assert "outcome" in out["P"]                       # portfolio outcome tracked independently


def test_no_entry_classification():
    p = P.ModelParams()
    pa = parent(name="P", first_route=None)
    out = sel.classify_outcomes([pa], p)
    assert out["P"]["outcome"] == "no_entry"


# --------------------------------------------------------------------------- #
# route-sequence tracking (sequences, not just first route)
# --------------------------------------------------------------------------- #
def test_record_entry_tracks_first_and_sequence():
    pa = parent(name="P", first_route=None)
    sel.record_entry(pa, "partner", year=3)
    sel.record_entry(pa, "build", year=8)
    assert pa.first_route == "partner"                  # first route is for description only
    assert pa.route_sequence == ["partner", "build"]
    assert pa.entry_year == 3 and pa.last_entry_year == 8
