"""Company agent + continuous correlated initialization.

This module replaces hard resource tiers with a
CONTINUOUS, CORRELATED initialization:
firms are drawn from a single latent "maturity/size" factor with SIGNED loadings
plus idiosyncratic noise. The correlation structure is a tested object, not an
arbitrary assumption (Rand & Rust 2011):

  standardized attribute   X_a = λ'_a · Z + sqrt(1 - λ'_a²) · ε_a
  effective loading        λ'_a = resource_correlation_strength · loading_a
  attribute value          value_a = mean_a + X_a · sd_a · resource_spread_scale

so Var(X_a)=1 for every strength (marginal spread is preserved) and
Corr(X_a, X_b) = λ'_a · λ'_b (signed loadings ⇒ signed correlations). Then:
  - resource_correlation_strength = 0  ⇒  independent marginals (decorrelation check);
  - knockout_homogenize_resources = True  ⇒  every firm gets the means (K4).

GROUNDING of the loading SIGNS (Appendix A):
  - knowledge/technology/capacity/cash load (+) on maturity: resources accumulate
    jointly along the firm's path  (Penrose/Pitelis 2007; Dierickx & Cool 1989).
  - legitimacy loads (+): reliability/accountability rise with age  (Hannan & Freeman 1984).
  - adaptability loads (−): structural inertia rises with age/size  (Hannan & Freeman 1984).
  - age loads (+) strongly and covaries moderately with size  (NBER WP 22612, r≈0.34).
  - `financial_resources` is ABSOLUTE cash (rises with size, +); the negative size
    relation in Opler et al. 1999 is for the cash-to-ASSETS ratio, a different measure.
Magnitudes are SWEPT via resource_correlation_strength / resource_spread_scale.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .params import ModelParams


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
@dataclass
class Company:
    """A single firm or vehicle, discriminated by `entity_type`
    (legacy_parent | emerging_independent | internal_build | acquired_unit | alliance_unit)."""
    name: str
    market: str                                   # "Legacy" | "Emerging"
    entity_type: str

    # core resource/capability state; K,T,A,L bounded [0,1]; F,C in R+
    age: float = 0.0
    financial_resources: float = 0.0
    knowledge: float = 0.0
    technology: float = 0.0
    adaptability: float = 0.0
    legitimacy: float = 0.0
    production_capacity: float = 0.0

    # market position
    demand_captured: float = 0.0
    market_share: float = 0.0

    # relationships
    parent_name: Optional[str] = None
    partner_name: Optional[str] = None
    sponsors: tuple = ()

    # lifecycle / status
    created_year: int = 0
    last_entry_year: int = -999
    is_active: bool = True

    # description-only labels & route tracking — NEVER inputs to decisions
    resource_quantile: Optional[str] = None
    origin_size_class: Optional[str] = None      # seeded large/medium/small (description only)
    first_route: Optional[str] = None
    route_sequence: list = field(default_factory=list)
    entry_year: Optional[int] = None

    # finance / performance
    profit_last: float = 0.0
    cumulative_profit: float = 0.0
    total_invested: float = 0.0
    loss_streak: int = 0

    # gestation timers
    ramp_years_remaining: int = 0
    integration_years_remaining: int = 0
    alliance_years_remaining: int = 0
    newness_years_remaining: int = 0
    coordination_drag_years_remaining: int = 0

    # route-experience counts
    build_experience: int = 0
    alliance_experience: int = 0
    acquisition_experience: int = 0

    # behavioral state
    attention_to_emerging: float = 0.0
    customer_dependence: float = 0.0

    # history series (populated by the operating block in later modules)
    demand_history: list = field(default_factory=list)
    share_history: list = field(default_factory=list)
    profit_history: list = field(default_factory=list)
    finance_history: list = field(default_factory=list)
    technology_history: list = field(default_factory=list)
    knowledge_history: list = field(default_factory=list)

    def snapshot(self) -> dict:
        """Flat dict of state with copies of history lists, for registry export."""
        out = {}
        for k, v in self.__dict__.items():
            out[k] = list(v) if isinstance(v, list) else v
        return out


# --------------------------------------------------------------------------- #
# Marginal specification (mean, sd, signed loading, bounds)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Marginal:
    mean: float
    sd: float
    loading: float                 # signed latent-factor loading in [-1, 1]
    lo: Optional[float] = None
    hi: Optional[float] = None


# Base marginal centers/spreads span a broad range (small through large firms),
# so the continuous distribution covers a realistic support without hard tiers.
# `technology` is centered on the parameterized initial frontier, injected below.
def legacy_specs(p: ModelParams) -> dict:
    return {
        "age": Marginal(14.0, 7.0, +0.85, lo=1.0),
        "financial_resources": Marginal(18.0, 11.0, +0.60, lo=1.0),
        "knowledge": Marginal(0.52, 0.15, +0.55, lo=0.0, hi=1.0),
        "technology": Marginal(p.init_legacy_frontier, p.init_frontier_sd, +0.35, lo=0.0, hi=1.0),
        "adaptability": Marginal(0.52, 0.16, -0.55, lo=0.0, hi=1.0),
        "legitimacy": Marginal(0.55, 0.18, +0.65, lo=0.0, hi=1.0),
        "production_capacity": Marginal(1.30, 0.80, +0.60, lo=p.minimum_capacity),
    }


def emerging_specs(p: ModelParams) -> dict:
    return {
        "age": Marginal(4.0, 2.0, +0.50, lo=1.0),
        "financial_resources": Marginal(7.0, 3.0, +0.50, lo=0.5),
        "knowledge": Marginal(0.60, 0.14, +0.40, lo=0.0, hi=1.0),
        "technology": Marginal(p.init_emerging_frontier, p.init_frontier_sd, +0.30, lo=0.0, hi=1.0),
        "adaptability": Marginal(0.72, 0.14, -0.30, lo=0.0, hi=1.0),
        "legitimacy": Marginal(0.30, 0.10, +0.40, lo=0.0, hi=1.0),
        "production_capacity": Marginal(0.55, 0.25, +0.50, lo=p.minimum_capacity),
    }


_ATTR_ORDER = ("age", "financial_resources", "knowledge", "technology",
               "adaptability", "legitimacy", "production_capacity")


def _sample_population(specs: dict, class_levels, class_labels, rng: np.random.Generator,
                       p: ModelParams, market: str, entity_type: str, name_prefix: str,
                       created_year: int = 0) -> list:
    """Draw `len(class_levels)` firms. Each firm i has a size-class level (+1 large /
    0 medium / -1 small) that DETERMINISTICALLY shifts its attribute means via the
    signed loadings (large ⇒ more cash/legitimacy/capacity, less adaptability), plus
    a continuous within-class correlated deviation:

        value_a = mean_a + sd_a·spread·[ separation·loading_a·level   (class mean shift)
                                         + λ'_a·ζ + √(1-λ'_a²)·ε ]     (within-class, λ'=strength·loading)

    The class shift moves means even when correlation strength=0, so composition and
    cross-attribute correlation are independent knobs. K4 (homogenize) zeros all of it.
    """
    n = len(class_levels)
    homogenize = bool(p.knockout_homogenize_resources)
    strength = 0.0 if homogenize else float(p.resource_correlation_strength)
    spread = 0.0 if homogenize else float(p.resource_spread_scale)
    sep = 0.0 if homogenize else float(p.size_class_separation)

    companies = []
    for i in range(n):
        level = float(class_levels[i])
        zeta = 0.0 if homogenize else rng.standard_normal()      # within-class latent factor
        attrs = {}
        for name in _ATTR_ORDER:
            spec = specs[name]
            lam = max(-0.999, min(0.999, strength * spec.loading))
            if homogenize:
                std_val = 0.0
            else:
                eps = rng.standard_normal()
                shift = sep * spec.loading * level               # deterministic class mean shift
                std_val = shift + lam * zeta + math.sqrt(1.0 - lam * lam) * eps
            raw = spec.mean + std_val * spec.sd * spread
            if spec.lo is not None:
                raw = max(raw, spec.lo)
            if spec.hi is not None:
                raw = min(raw, spec.hi)
            attrs[name] = raw
        attrs["age"] = float(round(attrs["age"]))                # integer years
        c = Company(name=f"{name_prefix}{i + 1:03d}", market=market,
                    entity_type=entity_type, created_year=created_year, **attrs)
        c.origin_size_class = class_labels[i]
        companies.append(c)
    return companies


# --------------------------------------------------------------------------- #
# Post-hoc resource quantile — DESCRIPTION ONLY (never an input to decisions)
# --------------------------------------------------------------------------- #
def resource_index_array(companies: list) -> np.ndarray:
    """Descriptive composite richness index: z-scored mean of (log-cash, knowledge,
    technology, legitimacy, log-capacity). Used ONLY to label firms for reporting;
    it is computed AFTER sampling and is never an input to any decision/payoff."""
    if not companies:
        return np.zeros(0)

    def z(x):
        x = np.asarray(x, dtype=float)
        sd = x.std()
        return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)

    F = np.log1p([c.financial_resources for c in companies])
    K = [c.knowledge for c in companies]
    T = [c.technology for c in companies]
    L = [c.legitimacy for c in companies]
    C = np.log1p([c.production_capacity for c in companies])
    return z(F) + z(K) + z(T) + z(L) + z(C)


def assign_resource_quantiles(companies: list, labels=("low", "mid", "high")) -> None:
    """Assign a tercile label by descriptive resource richness (in place)."""
    if not companies:
        return
    comp = resource_index_array(companies)
    n_q = len(labels)
    cuts = np.quantile(comp, [i / n_q for i in range(1, n_q)])
    for c, v in zip(companies, comp):
        c.resource_quantile = labels[int(sum(v > q for q in cuts))]


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def initialize_population(p: ModelParams, rng: np.random.Generator) -> list:
    """Create the initial population: n_large + n_medium + n_small legacy incumbents
    (continuous correlated draws, seeded at large/medium/small latent levels) plus a
    U[low, high] count of emerging seed firms. Legacy incumbents — the decision-makers
    — also receive a descriptive resource-quantile label."""
    levels = [1.0] * p.n_large + [0.0] * p.n_medium + [-1.0] * p.n_small
    labels = (["large"] * p.n_large) + (["medium"] * p.n_medium) + (["small"] * p.n_small)
    legacy = _sample_population(
        legacy_specs(p), levels, labels, rng, p,
        market="Legacy", entity_type="legacy_parent", name_prefix="L")
    n_seed = int(rng.integers(p.emerging_seed_count_low, p.emerging_seed_count_high + 1))
    emerging = _sample_population(
        emerging_specs(p), [0.0] * n_seed, [None] * n_seed, rng, p,
        market="Emerging", entity_type="emerging_independent", name_prefix="E")
    assign_resource_quantiles(legacy)
    return legacy + emerging


# --------------------------------------------------------------------------- #
# Size classification (DESCRIPTION ONLY — never read by decision/economics)
# --------------------------------------------------------------------------- #
def _terciles(values, labels=("small", "medium", "large")) -> list:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return []
    cuts = np.quantile(arr, [1.0 / 3.0, 2.0 / 3.0])
    return [labels[int(sum(v > c for c in cuts))] for v in arr]


def classify_by_origin(companies) -> dict:
    """How each firm was SEEDED (large/medium/small)."""
    return {c.name: c.origin_size_class for c in companies}


def classify_by_cash(companies, labels=("small", "medium", "large")) -> dict:
    labs = _terciles([c.financial_resources for c in companies], labels)
    return {c.name: l for c, l in zip(companies, labs)}


def classify_by_capacity(companies, labels=("small", "medium", "large")) -> dict:
    labs = _terciles([c.production_capacity for c in companies], labels)
    return {c.name: l for c, l in zip(companies, labs)}


def classify_by_resource_index(companies, labels=("small", "medium", "large")) -> dict:
    labs = _terciles(resource_index_array(companies), labels)
    return {c.name: l for c, l in zip(companies, labs)}


def classify_by_absolute(companies, cash_cuts=(12.0, 28.0),
                         labels=("small", "medium", "large")) -> dict:
    """Fixed cash thresholds (small < cash_cuts[0] ≤ medium < cash_cuts[1] ≤ large)."""
    lo, hi = cash_cuts
    out = {}
    for c in companies:
        out[c.name] = labels[0] if c.financial_resources < lo else (labels[2] if c.financial_resources >= hi else labels[1])
    return out


_SIZE_METHODS = {
    "origin": classify_by_origin,
    "cash": classify_by_cash,
    "capacity": classify_by_capacity,
    "resource_index": classify_by_resource_index,
    "absolute": classify_by_absolute,
}


def classify_size(companies, method: str = "origin", **kw) -> dict:
    """Dispatch to one of several size classifiers (description/reporting only):
    'origin' (seeded class), 'cash', 'capacity', 'resource_index', 'absolute'."""
    if method not in _SIZE_METHODS:
        raise ValueError(f"unknown size method {method!r}; choose from {sorted(_SIZE_METHODS)}")
    return _SIZE_METHODS[method](companies, **kw)
