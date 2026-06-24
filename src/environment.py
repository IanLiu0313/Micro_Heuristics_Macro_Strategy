"""Environment / market dynamics.

Per-period engine for the two coupled markets. Implements the equations
verbatim:
  - total demand          D_t = D_0 (1+g_c)^t
  - emerging-share        Δm = a · m_t(1-m_t) · fitness_gap   (REPLICATOR / competitive
                          substitution — refactored from an autonomous logistic;
                          see below)
                          fitness_gap = b·(T^E-T^L) + c·max(0,S_t-S̄) + intrinsic + ε_t,
                          with the frontier gap T^E-T^L SIGNED so m can rise, plateau, OR decline.
  - dominant design       S_t = clip( ω1·m_t + ω2·T^E_frontier + ω3·HHI^E )
  - entry barrier         B_t = clip( η1·m_t + η2·Q̄^E + η3·HHI^E )
  - legacy share          (1-m_t)·(1-δ_L)^t
  - disruption flag        [m_t ≥ m_D] ∧ ( [T^E ≥ max(θ_F, T^L+Δ_F)] ∨ [S_t ≥ θ_S] )

CONTINGENCY (the redesign requirement): the emerging-share update is a
replicator/competitive-substitution dynamic whose net change depends on the SIGNED
relative fitness of emerging vs. legacy (frontier gap can be negative). When the
legacy frontier leads, fitness_gap < 0 and emerging share DECLINES toward a niche;
when emerging leads, it grows. So transition genuinely succeeds, stalls, or fails —
it is not structurally baked in (cf. Norton-Bass autonomous lineage, which cannot
represent failure). The autonomous logistic is the nested fixed-fitness special case
(Morris & Pratt 2003). Grounding: Bhargava 1989; Marasco et al. 2016; Adner 2002;
Christensen et al. 2018. The frontier itself is max(technology) over active firms,
so it is population-driven, not asserted.

K2 (hold-barrier knockout): when knockout_hold_barrier is set, B_t is frozen
at its initial value so the barrier-feedback channel is disabled for identification.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .kernels import clamp, hhi
from .params import ModelParams

_STAGES = ("emergence", "growth", "maturity", "late")


@dataclass
class MarketState:
    year: int = 0
    total_demand: float = 0.0
    emerging_share: float = 0.0            # m_t
    legacy_demand: float = 0.0
    emerging_demand: float = 0.0
    frontier_legacy: float = 0.0           # T^L_frontier
    frontier_emerging: float = 0.0         # T^E_frontier
    frontier_gap: float = 0.0              # G_t (signed)
    prev_frontier_emerging: float = 0.0    # last year's emerging frontier
    frontier_progress: float = 0.0         # max(0, ΔT^E_frontier) — drives FMA imitation/obsolescence
    emerging_hhi: float = 0.0              # HHI^E
    emerging_mean_quality: float = 0.0     # Q̄^E
    dominant_design_strength: float = 0.0  # S_t
    emerging_barrier: float = 0.0          # B_t
    market_stage: str = "emergence"
    emerging_uncertainty: float = 0.0
    legacy_uncertainty: float = 0.0
    innovation_shock: float = 0.0
    disruption_active: bool = False
    disruption_year: Optional[int] = None

    def to_row(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# population-derived market metrics
# --------------------------------------------------------------------------- #
def _active_in(companies, market):
    return [c for c in companies if c.is_active and c.market == market]


def current_total_demand(p: ModelParams, year: int) -> float:
    return p.total_category_demand * (1.0 + p.category_growth_rate) ** year


def market_frontier(companies, market: str) -> float:
    """Frontier = highest technology among active firms in `market` (0 if none)."""
    techs = [c.technology for c in _active_in(companies, market)]
    return float(max(techs)) if techs else 0.0


def market_mean_quality(companies, market: str) -> float:
    """Mean quality (0.4·tech + 0.35·knowledge + 0.25·legitimacy) of active firms."""
    qs = [0.4 * c.technology + 0.35 * c.knowledge + 0.25 * c.legitimacy
          for c in _active_in(companies, market)]
    return float(np.mean(qs)) if qs else 0.0


def market_hhi(companies, market: str) -> float:
    """Herfindahl concentration of demand among active firms in `market`."""
    return hhi([c.demand_captured for c in _active_in(companies, market)])


def stage_from_share(m: float, p: ModelParams) -> str:
    if m < p.stage_cut_emergence:
        return "emergence"
    if m < p.stage_cut_growth:
        return "growth"
    if m < p.stage_cut_maturity:
        return "maturity"
    return "late"


def stage_uncertainty(stage: str, p: ModelParams) -> float:
    return {
        "emergence": p.uncertainty_emergence,
        "growth": p.uncertainty_growth,
        "maturity": p.uncertainty_maturity,
        "late": p.uncertainty_late,
    }[stage]


# --------------------------------------------------------------------------- #
# shared sub-computations (so init and update agree exactly)
# --------------------------------------------------------------------------- #
def _dominant_design_strength(s: MarketState, p: ModelParams) -> float:
    return clamp(
        p.dominant_design_share_weight * s.emerging_share
        + p.dominant_design_frontier_weight * s.frontier_emerging
        + p.dominant_design_concentration_weight * s.emerging_hhi)


def _entry_barrier(s: MarketState, p: ModelParams) -> float:
    return clamp(
        p.barrier_installed_base_weight * s.emerging_share
        + p.barrier_quality_weight * s.emerging_mean_quality
        + p.barrier_concentration_weight * s.emerging_hhi)


def _refresh_population_metrics(s: MarketState, companies) -> None:
    s.frontier_emerging = market_frontier(companies, "Emerging")
    s.frontier_legacy = market_frontier(companies, "Legacy")
    s.frontier_gap = s.frontier_emerging - s.frontier_legacy   # SIGNED (replicator driver)
    s.emerging_hhi = market_hhi(companies, "Emerging")
    s.emerging_mean_quality = market_mean_quality(companies, "Emerging")


def _disruption_active(s: MarketState, p: ModelParams) -> bool:
    adoption_gate = s.emerging_share >= p.disruption_threshold_adoption
    frontier_gate = s.frontier_emerging >= max(
        p.disruption_threshold_frontier, s.frontier_legacy + p.disruption_frontier_margin)
    dd_gate = s.dominant_design_strength >= p.dominant_design_threshold
    return bool(adoption_gate and (frontier_gate or dd_gate))


def _split_demand(s: MarketState, p: ModelParams) -> None:
    s.total_demand = current_total_demand(p, s.year)
    legacy_share = clamp((1.0 - s.emerging_share) * (1.0 - p.legacy_exogenous_decline) ** s.year,
                         0.05, 0.98)
    s.legacy_demand = s.total_demand * legacy_share
    s.emerging_demand = s.total_demand - s.legacy_demand


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def initial_market_state(p: ModelParams, companies) -> MarketState:
    """Year-0 market state derived from the initial population."""
    s = MarketState(year=0, emerging_share=p.initial_emerging_share, innovation_shock=0.0)
    _refresh_population_metrics(s, companies)
    s.prev_frontier_emerging = s.frontier_emerging
    s.frontier_progress = 0.0
    s.dominant_design_strength = _dominant_design_strength(s, p)
    s.market_stage = stage_from_share(s.emerging_share, p)
    s.emerging_uncertainty = clamp(stage_uncertainty(s.market_stage, p), 0.05, 0.55)
    s.legacy_uncertainty = clamp(p.legacy_uncertainty_base, 0.04, 0.25)
    _split_demand(s, p)
    s.emerging_barrier = _entry_barrier(s, p)
    s.disruption_active = False
    s.disruption_year = None
    return s


def update_market_state(s: MarketState, companies, p: ModelParams,
                        rng: np.random.Generator) -> MarketState:
    """Advance the market one year (mutates and returns `s`)."""
    s.year += 1

    # innovation shock
    if rng.random() < p.innovation_shock_probability:
        s.innovation_shock = p.innovation_shock_size * rng.uniform(0.7, 1.3)
    else:
        s.innovation_shock = 0.0

    # frontiers / concentration from the current population, then dominant design
    _refresh_population_metrics(s, companies)
    # frontier progress (this year's advance of the emerging frontier) — drives the
    # contingent-FMA imitation/obsolescence channels (slow ⇒ catch-up; fast ⇒ obsolescence).
    s.frontier_progress = max(0.0, s.frontier_emerging - s.prev_frontier_emerging)
    s.prev_frontier_emerging = s.frontier_emerging
    s.dominant_design_strength = _dominant_design_strength(s, p)

    # emerging-share update: REPLICATOR / competitive substitution.
    # Net change depends on the SIGNED relative fitness of emerging vs. legacy, so
    # m can rise, plateau, OR decline (Fisher-Pry/Lotka-Volterra/replicator lineage:
    # Bhargava 1989; Morris & Pratt 2003; Marasco et al. 2016; Adner 2002). The
    # autonomous logistic is the nested special case (fitness_gap = positive const).
    dd_boost = max(0.0, s.dominant_design_strength - p.dominant_design_adoption_floor)
    fitness_gap = (
        p.tech_gap_adoption_weight * s.frontier_gap              # SIGNED frontier gap
        + p.dominant_design_adoption_weight * dd_boost           # consolidation increasing-returns
        + p.intrinsic_emerging_advantage                         # baseline (signed; default 0)
        + s.innovation_shock                                     # emerging-favoring shock
    )
    delta_m = (p.base_adoption_rate * s.emerging_share
               * (1.0 - s.emerging_share) * fitness_gap)
    s.emerging_share = float(clamp(s.emerging_share + delta_m, 0.0, p.max_emerging_share))

    # lifecycle stage & stage-dependent uncertainty
    s.market_stage = stage_from_share(s.emerging_share, p)
    s.emerging_uncertainty = clamp(stage_uncertainty(s.market_stage, p) + 0.3 * s.innovation_shock,
                                   0.05, 0.55)
    s.legacy_uncertainty = clamp(p.legacy_uncertainty_base + 0.12 * s.innovation_shock, 0.04, 0.25)

    # demand split across the two markets
    _split_demand(s, p)

    # entry barrier (K2 freezes it at the initial value for identification)
    if not p.knockout_hold_barrier:
        s.emerging_barrier = _entry_barrier(s, p)

    # composite disruption flag + first-hit year
    s.disruption_active = _disruption_active(s, p)
    if s.disruption_active and s.disruption_year is None:
        s.disruption_year = s.year

    return s
