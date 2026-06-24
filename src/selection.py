"""Selection (exit) & symmetric portfolio accounting.

Addresses two dangerous modeling pitfalls:
  -   Legacy parents are KILLABLE — exit is driven by their own (legacy) economic
      distress, with NO "has-portfolio" escape hatch. Corporate survival
      (`is_active`) is reported SEPARATELY from emerging-portfolio success.
  -   Alliance contribution to portfolio value is the explicit equity stake θ
      (`alliance_equity_stake`), never a fixed 0.5 discount; leader/survivor/failed
      thresholds are applied IDENTICALLY across routes, so an alliance-heavy parent
      can lead if its θ-weighted portfolio is large enough — no structural lockout.

Sponsored vehicles get route-specific patience windows (liability of newness):
within its window a unit is shielded from exit unless its sponsor has died.
"""
from __future__ import annotations

import numpy as np

from .params import ModelParams

_OWNED = ("internal_build", "acquired_unit")
_PATIENCE_FIELD = {
    "internal_build": "venture_patience_years",
    "acquired_unit": "acquire_patience_years",
    "alliance_unit": "partner_patience_years",
}


# --------------------------------------------------------------------------- #
# exit / selection
# --------------------------------------------------------------------------- #
def _distressed(c, p: ModelParams) -> bool:
    """Combined chronic loss + financial distress."""
    return c.loss_streak >= p.exit_loss_streak_threshold and c.financial_resources < p.exit_finance_floor


def _no_traction(c, p: ModelParams) -> bool:
    return c.market_share < p.exit_share_floor


def _sponsor_name(c):
    if c.entity_type == "alliance_unit":
        return c.sponsors[0] if c.sponsors else None
    return c.parent_name


def _sponsor_dead(c, by_name) -> bool:
    sponsor = by_name.get(_sponsor_name(c)) if _sponsor_name(c) else None
    return sponsor is not None and not sponsor.is_active


def should_exit(c, by_name: dict, p: ModelParams) -> bool:
    """Entity-specific exit."""
    if not c.is_active:
        return False

    if c.entity_type == "legacy_parent":
        # KILLABLE on core-business distress; NO portfolio escape hatch.
        return _distressed(c, p)

    if c.entity_type == "emerging_independent":
        return c.loss_streak >= p.exit_loss_streak_threshold and (_no_traction(c, p) or c.financial_resources < p.exit_finance_floor)

    # sponsored vehicles: route-specific patience window
    patience = getattr(p, _PATIENCE_FIELD.get(c.entity_type, "venture_patience_years"))
    if c.age < patience:
        # shielded during the patience window unless the sponsor itself has died
        return _sponsor_dead(c, by_name) and _distressed(c, p)
    return _distressed(c, p) or _no_traction(c, p)


def apply_selection(companies, state, p: ModelParams) -> list:
    """Mark exits in place (is_active=False, demand zeroed) and return the exited
    firms. `state` is accepted for interface symmetry; exit uses firm-level state."""
    by_name = {c.name: c for c in companies}
    exited = []
    for c in companies:
        if c.is_active and should_exit(c, by_name, p):
            c.is_active = False
            c.demand_captured = 0.0
            c.market_share = 0.0
            exited.append(c)
    return exited


# --------------------------------------------------------------------------- #
# symmetric portfolio accounting
# --------------------------------------------------------------------------- #
def _owned_units(parent, companies):
    return [c for c in companies if c.entity_type in _OWNED and c.parent_name == parent.name]


def _alliance_units(parent, companies):
    return [c for c in companies if c.entity_type == "alliance_unit"
            and c.sponsors and c.sponsors[0] == parent.name]


def portfolio_metrics(parent, companies, p: ModelParams) -> dict:
    """Emerging-portfolio value for one parent: owned units count fully, alliance
    units at the explicit equity stake θ. Demand, profit, and invested are
    all θ-weighted consistently so ROI is comparable across routes."""
    theta = p.alliance_equity_stake
    owned = _owned_units(parent, companies)
    alliance = _alliance_units(parent, companies)

    pdemand = sum(c.demand_captured for c in owned) + theta * sum(c.demand_captured for c in alliance)
    pprofit = sum(c.cumulative_profit for c in owned) + theta * sum(c.cumulative_profit for c in alliance)
    invested = sum(c.total_invested for c in owned) + theta * sum(c.total_invested for c in alliance)
    roi = pprofit / invested if invested > 0 else float("nan")
    n_active = sum(1 for c in owned + alliance if c.is_active)

    return {
        "portfolio_demand": float(pdemand),
        "portfolio_profit": float(pprofit),
        "invested": float(invested),
        "roi_proxy": float(roi),
        "n_owned": len(owned),
        "n_alliance": len(alliance),
        "n_active_units": int(n_active),
    }


def classify_outcomes(companies, p: ModelParams) -> dict:
    """Classify every legacy parent as no_entry / leader / survivor / failed using a
    SINGLE rule applied identically across routes: the leader cutoff is the
    `leader_threshold_quantile` of entered parents' θ-weighted portfolio demand.
    Corporate survival is reported separately from this portfolio outcome."""
    parents = [c for c in companies if c.entity_type == "legacy_parent"]
    metrics = {pa.name: portfolio_metrics(pa, companies, p) for pa in parents}

    entered = [pa for pa in parents if pa.first_route is not None]
    demands = [metrics[pa.name]["portfolio_demand"] for pa in entered]
    leader_cut = float(np.quantile(demands, p.leader_threshold_quantile)) if demands else 0.0

    out = {}
    for pa in parents:
        m = metrics[pa.name]
        pdem = m["portfolio_demand"]
        if pa.first_route is None:
            outcome = "no_entry"
        elif pdem >= leader_cut and pdem > 0.0:
            outcome = "leader"
        elif pdem >= p.strategic_survival_demand_floor:
            outcome = "survivor"
        else:
            outcome = "failed"
        out[pa.name] = {
            "outcome": outcome,
            "corporate_alive": bool(pa.is_active),     # reported SEPARATELY
            "first_route": pa.first_route,             # description only
            "entry_year": pa.entry_year,
            "route_sequence": list(pa.route_sequence),
            "resource_quantile": pa.resource_quantile,  # post-hoc descriptor (entry-strength control)
            "origin_size_class": pa.origin_size_class,   # initial size class (entry-strength control)
            "leader_cut": leader_cut,
            **m,
        }
    return out


# --------------------------------------------------------------------------- #
# route-sequence tracking (sequences, not just first route)
# --------------------------------------------------------------------------- #
def record_entry(parent, route: str, year: int) -> None:
    """Record an executed entry: set first_route once (for description), append to
    the full route sequence, and stamp entry/last-entry years."""
    if parent.first_route is None:
        parent.first_route = route
        parent.entry_year = year
    parent.route_sequence.append(route)
    parent.last_entry_year = year
