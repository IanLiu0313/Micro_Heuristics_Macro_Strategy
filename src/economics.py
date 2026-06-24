"""Operating block / vehicle economics.

Symmetric, evidence-based economics: demand is allocated by quality·√capacity with
route-SYMMETRIC frictions that decay over the relevant gestation window (no route
gets a hidden permanent bonus); profit, cash, capacity, and learning all flow from
the same primitives for every entity type (legacy parent, emerging independent, or
vehicle).

`expected_position` is the SHARED payoff kernel that internal consistency requires: the decision
rule (Module 6) scores routes with the SAME mapping that drives realized demand
here, so the firm is boundedly rational about its own modeled world rather than
following coefficients unrelated to its payoffs.

This module is deliberately free of any import of `environment`: it accesses the
market state (uncertainty, etc.) by duck typing, so the import DAG stays acyclic
(environment may import this module's `quality_score`).
"""
from __future__ import annotations

import math

import numpy as np

from .kernels import clamp, sigmoid
from .params import ModelParams


# --------------------------------------------------------------------------- #
# quality + the shared expected_position kernel
# --------------------------------------------------------------------------- #
def quality_score(knowledge: float, technology: float, adaptability: float,
                  legitimacy: float, p: ModelParams) -> float:
    """Competitive quality from capabilities (param-weighted; need not sum to 1).
    Distinct from environment.py's installed-base barrier quality proxy."""
    return (p.qw_technology * technology + p.qw_knowledge * knowledge
            + p.qw_adaptability * adaptability + p.qw_legitimacy * legitimacy)


def quality_of(c, p: ModelParams) -> float:
    return quality_score(c.knowledge, c.technology, c.adaptability, c.legitimacy, p)


def expected_position(knowledge: float, technology: float, adaptability: float,
                      legitimacy: float, capacity: float, p: ModelParams) -> float:
    """SHARED payoff kernel: the competitive demand-weight a capability bundle
    commands = quality · √capacity. Reused by the operating block (demand allocation)
    AND the route-scoring rule (Module 6), guaranteeing internal consistency."""
    q = quality_score(knowledge, technology, adaptability, legitimacy, p)
    return q * math.sqrt(max(capacity, p.minimum_capacity))


def position_of(c, p: ModelParams) -> float:
    return expected_position(c.knowledge, c.technology, c.adaptability,
                             c.legitimacy, c.production_capacity, p)


# --------------------------------------------------------------------------- #
# route-symmetric frictions + demand weight
# --------------------------------------------------------------------------- #
def friction_multiplier(c, p: ModelParams) -> float:
    """Temporary, route-symmetric gestation frictions: newness penalizes every
    new vehicle identically, and a single gestation penalty applies while a ramp
    (build) OR integration (acquire) timer is active. The only route asymmetry is the
    WINDOW length (build_ramp_years vs integration_years), which is a swept parameter
    — no route gets a hidden permanent bonus."""
    m = 1.0
    if c.newness_years_remaining > 0:
        m *= (1.0 - p.newness_penalty)
    # Route-symmetric gestation friction: build (ramp), acquire (integration), AND
    # alliance (coordination drag) each carry the SAME penalty during their early
    # window — only the window length differs by route (a swept param). Without the
    # alliance term, alliances would enjoy a hidden no-friction edge (audit finding).
    if (c.ramp_years_remaining > 0 or c.integration_years_remaining > 0
            or c.coordination_drag_years_remaining > 0):
        m *= (1.0 - p.gestation_friction_penalty)
    return m


def demand_weight(c, p: ModelParams) -> float:
    """Base competitive demand weight = quality · √capacity · friction (= the shared
    expected_position kernel × gestation friction). The dominant-design-gated
    increasing-returns SHARPENING is applied in allocate_demand, not here."""
    return position_of(c, p) * friction_multiplier(c, p)


# --------------------------------------------------------------------------- #
# capacity-constrained iterative demand allocation
# --------------------------------------------------------------------------- #
def allocate_demand(companies, market: str, total_demand: float, p: ModelParams,
                    dd_strength: float = 0.0) -> None:
    """Distribute `total_demand` among active firms in `market` proportionally to
    demand_weight (with dominant-design-gated increasing returns), respecting residual
    production_capacity over `allocation_rounds`, with a fractional backorder-overflow
    pass for unmet demand. Sets demand_captured and market_share in place. Conserves
    demand: total captured ≤ total_demand."""
    # Zero every firm in this market (incl. inactive/exited ones, so none carry
    # stale demand), then allocate only to the active competitors.
    in_market = [c for c in companies if c.market == market]
    for c in in_market:
        c.demand_captured = 0.0
        c.market_share = 0.0
    firms = [c for c in in_market if c.is_active]
    if not firms or total_demand <= 0:
        return

    # Dominant-design-gated increasing returns (Arthur 1989): sharpen the allocation
    # by raising weights to β = clamp(1 + concentration_gain·dd_strength, 1, max). β=1
    # is proportional (era of ferment); β>1 concentrates demand on the highest-weight
    # firms as the design consolidates, amplifying QUALITY/capacity dispersion so
    # symmetry breaks and HHI rises. Bounded (β cap) to avoid winner-take-all lock-in.
    beta = clamp(1.0 + p.concentration_gain * dd_strength, 1.0, p.concentration_exponent_max)
    base_w = np.array([demand_weight(c, p) for c in firms], dtype=float)
    weights = np.power(np.maximum(base_w, 0.0), beta)
    caps = np.array([c.production_capacity for c in firms], dtype=float)
    captured = np.zeros(len(firms))
    total = float(total_demand)
    remaining = total

    for _ in range(int(p.allocation_rounds)):
        if remaining <= 1e-12:
            break
        residual = caps - captured
        w = np.where(residual > 1e-12, weights, 0.0)
        wsum = w.sum()
        if wsum <= 0:
            break
        alloc = np.minimum(remaining * w / wsum, np.maximum(residual, 0.0))
        captured += alloc
        remaining = total - captured.sum()

    # backorder overflow: a fraction of still-unmet demand is served beyond capacity
    if remaining > 1e-12 and weights.sum() > 0:
        captured = captured + p.demand_overflow_fraction * remaining * weights / weights.sum()

    tot = captured.sum()
    for c, q in zip(firms, captured):
        c.demand_captured = float(q)
        c.market_share = float(q / tot) if tot > 0 else 0.0


# --------------------------------------------------------------------------- #
# margins, external finance
# --------------------------------------------------------------------------- #
def quality_margin(c, ref_quality: float, p: ModelParams) -> float:
    """Gross margin rises with quality relative to the market average, clamped."""
    rel = quality_of(c, p) - ref_quality
    return float(clamp(p.base_margin + p.margin_quality_weight * rel, p.margin_floor, p.margin_cap))


def external_finance(c, p: ModelParams, rng: np.random.Generator) -> float:
    """Probabilistic external capital: investors back higher-quality firms, more
    readily when internal cash is thin. Returns the (non-negative) injected amount."""
    attractiveness = clamp(quality_of(c, p), 0.0, 1.0)
    need = 1.0 if c.financial_resources < p.parent_support_buffer else 0.35
    prob = clamp(sigmoid(p.external_finance_probability_scale * (attractiveness - 0.5)) * need, 0.0, 1.0)
    if rng.random() < prob:
        return float(p.external_finance_scale * attractiveness * rng.uniform(0.3, 1.0))
    return 0.0


# --------------------------------------------------------------------------- #
# learning
# --------------------------------------------------------------------------- #
def update_learning(c, state, p: ModelParams, rd_spend: float) -> None:
    """Update K, T, A, L: investment × absorptive capacity (bounded growth toward 1),
    plus two contingent-FMA technology channels and minus newness drag; clamped to [0,1].

    Contingent first-mover advantage (Suarez & Lanzolla 2007): technology evolves by
      ΔT = invest + IMITATION_catchup + frontier_pull − PACE_obsolescence
    - IMITATION catch-up: laggards close the gap to the frontier at a rate that is HIGH
      when the frontier is static (slow pace) and LOW when it moves (a moving frontier is
      a moving target) → erodes the pioneer's relative lead at SLOW pace.
    - PACE obsolescence: technology decay rises with frontier pace → erodes the pioneer's
      early capability at FAST pace.
    Together these make pioneer advantage peak at INTERMEDIATE pace."""
    market_uncertainty = state.emerging_uncertainty if c.market == "Emerging" else state.legacy_uncertainty
    frontier = state.frontier_emerging if c.market == "Emerging" else state.frontier_legacy
    progress = state.frontier_progress

    absorptive = 0.45 * c.knowledge + 0.35 * c.adaptability + 0.20 * c.legitimacy
    newness = (1.0 - p.newness_penalty) if c.newness_years_remaining > 0 else 1.0
    d_know = p.knowledge_invest_efficiency * rd_spend * absorptive * (1.0 - c.knowledge) * newness
    d_tech = p.technology_invest_efficiency * rd_spend * absorptive * (1.0 - c.technology) * newness

    catchup = (p.imitation_rate * max(0.0, frontier - c.technology)
               * clamp(1.0 - p.imitation_pace_damping * progress, 0.0, 1.0))
    obs = p.obsolescence_rate * (1.0 + p.obsolescence_pace_gain * progress) * c.technology

    d_adapt = p.adaptability_learning_rate * (1.0 - c.adaptability) * absorptive
    presence = 0.5 + 0.5 * min(1.0, c.demand_captured)
    d_legit = p.legitimacy_growth_rate * (1.0 - c.legitimacy) * presence

    c.knowledge = float(clamp(c.knowledge + d_know))
    c.technology = float(clamp(c.technology + d_tech + catchup - obs))
    c.adaptability = float(clamp(c.adaptability + d_adapt))
    c.legitimacy = float(clamp(c.legitimacy + d_legit))


# --------------------------------------------------------------------------- #
# settlement
# --------------------------------------------------------------------------- #
def _market_mean_quality(companies, market: str, p: ModelParams) -> float:
    qs = [quality_of(c, p) for c in companies if c.is_active and c.market == market]
    return float(np.mean(qs)) if qs else 0.0


def settle_operations(companies, state, p: ModelParams, rng: np.random.Generator) -> list:
    """Run the operating block for one year — profit → cash/finance → capacity →
    learning, per active firm — and return a per-firm ledger so the accounting
    identity F_{t+1} = F + profit − RD − capex + external_finance is auditable.

    (Inter-firm transfers — route spillovers, dividends, parent support — are added
    with the vehicle-creation logic in a later module; this is the per-firm core.)
    """
    ref_q = {m: _market_mean_quality(companies, m, p) for m in ("Legacy", "Emerging")}
    ledgers = []
    for c in companies:
        if not c.is_active:
            continue
        revenue = c.demand_captured
        margin = quality_margin(c, ref_q.get(c.market, 0.0), p)
        fixed = p.fixed_cost_scale * math.sqrt(max(c.production_capacity, p.minimum_capacity))
        # Scale-economy unit cost (Klepper 1996 shakeout), gated on dominant-design
        # strength in the emerging market: as the design consolidates, sub-scale firms
        # (capacity < min_efficient_scale) pay more per unit and are squeezed out, while
        # large/early firms gain a compounding cost advantage. Neutral (=1) at dd=0.
        dd_eff = state.dominant_design_strength if c.market == "Emerging" else 0.0
        cap = max(c.production_capacity, p.minimum_capacity)
        scale_factor = clamp((cap / p.min_efficient_scale) ** (-p.scale_economy_exponent * dd_eff), 0.4, 2.5)
        variable = p.variable_cost_scale * revenue * scale_factor
        profit = revenue * margin - fixed - variable

        rd = p.base_rd_share * max(0.0, c.financial_resources)
        capex = p.base_capex_share * max(0.0, c.financial_resources)
        ext = external_finance(c, p, rng)

        f_before = c.financial_resources
        c.financial_resources = f_before + profit - rd - capex + ext

        # capacity partially adjusts toward the firm's demand
        target = max(p.minimum_capacity, c.demand_captured)
        c.production_capacity = max(
            p.minimum_capacity,
            c.production_capacity + p.capacity_adjust_rate * (target - c.production_capacity))

        update_learning(c, state, p, rd)

        c.profit_last = profit
        c.cumulative_profit += profit
        c.total_invested += rd + capex
        c.loss_streak = c.loss_streak + 1 if profit < 0 else 0

        c.demand_history.append(c.demand_captured)
        c.share_history.append(c.market_share)
        c.profit_history.append(profit)
        c.finance_history.append(c.financial_resources)
        c.technology_history.append(c.technology)
        c.knowledge_history.append(c.knowledge)

        ledgers.append({"name": c.name, "f_before": f_before, "profit": profit,
                        "rd": rd, "capex": capex, "ext": ext,
                        "f_after": c.financial_resources})
    return ledgers
