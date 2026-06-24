"""ModelParams — the single source of truth for every parameter,
and the parameter-governance machinery built around it.

Each field carries governance metadata via `field(metadata=gov(...))`:
  - `cls`    governance class  (see CLASS_KEY below)
  - `sweep`  (lo, hi) sensitivity range, mandatory for B and E classes
  - `source` academic grounding / Appendix-A anchor, or rationale
  - `note`   short human note

Default values are evidence-based *starting* values (see each field's `source`).
**Every value is a hypothesis**: N is fixed, B/E are swept, A must be symmetric or explicitly justified.
`config/baseline.yaml` (auto-generated from these defaults) is the file the
experiments actually read; `config/parameters.md` (also auto-generated) is the
provenance table — neither is hand-edited, which removes the silent-drift /
phantom-parameter failure mode.

Run `python -m src.params` to regenerate both config artifacts from this file.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Optional, Tuple

import yaml

MODEL_VERSION = "0.1.0"

CLASS_KEY = {
    "N": "Normalization — free; fix to a convenient value, confirm scale-invariance.",
    "B": "Behavioral — ground in evidence; sweep ±50%; sign must match theory, magnitude must not drive a conclusion alone.",
    "E": "Environmental/structural treatment — sweep WIDE across regime boundaries; these are the phase-diagram axes.",
    "A": "Accounting — must be symmetric across routes or explicitly justified; sweep any asymmetry and report its effect.",
    "S": "Switch — knockout / identification toggle or design switch (off / symmetric by default); not a calibrated value.",
}
_VALID_CLASSES = set(CLASS_KEY)


def gov(cls: str, sweep: Optional[Tuple[float, float]] = None,
        source: str = "", note: str = "") -> dict:
    """Build a governance-metadata mapping for a dataclass field."""
    if cls not in _VALID_CLASSES:
        raise ValueError(f"governance class must be one of {_VALID_CLASSES}, got {cls!r}")
    if sweep is not None:
        if len(sweep) != 2 or sweep[0] > sweep[1]:
            raise ValueError(f"sweep must be (lo, hi) with lo<=hi, got {sweep!r}")
    return {"cls": cls, "sweep": sweep, "source": source, "note": note}


@dataclass(frozen=True)
class ModelParams:
    # ----------------------------------------------------------------- #
    # Aggregate demand envelope
    # ----------------------------------------------------------------- #
    total_category_demand: float = field(
        default=100.0, metadata=gov("N", note="base total demand at t=0"))
    category_growth_rate: float = field(
        default=0.002, metadata=gov("N", note="keep aggregate envelope simple"))
    legacy_exogenous_decline: float = field(
        default=0.004, metadata=gov("E", sweep=(0.0, 0.015),
        note="annual compounding decay of legacy share (1-δ_L)^t"))

    # ----------------------------------------------------------------- #
    # Frontier pace & emerging-share dynamics — PRIMARY TREATMENTS
    # ----------------------------------------------------------------- #
    # Emerging-share dynamic is a REPLICATOR / competitive-substitution update
    # (refactored from an autonomous logistic to a signed-fitness replicator):
    #   Δm = base_adoption_rate · m(1-m) · fitness_gap
    #   fitness_gap = tech_gap_adoption_weight·(T^E-T^L)            # SIGNED frontier gap
    #               + dominant_design_adoption_weight·max(0,S_t-S̄)  # consolidation boost
    #               + intrinsic_emerging_advantage + innovation_shock
    # The signed gap lets emerging share rise, plateau, OR decline, so failed /
    # legacy-competitive regimes are genuine (Norton-Bass autonomous lineage cannot do this).
    base_adoption_rate: float = field(
        default=3.4, metadata=gov("E", sweep=(0.0, 4.0),
        source="Replicator / Lotka-Volterra substitution (Bhargava 1989; Morris & Pratt 2003; Marasco et al. 2016)",
        note="substitution RATE in Δm = a·m(1-m)·fitness_gap — primary pace treatment. "
             "Refactored from an autonomous logistic a (0.09); autonomous logistic is the nested "
             "fixed-fitness special case. Provisional default; final calibration in Phase 3."))
    tech_gap_adoption_weight: float = field(
        default=1.0, metadata=gov("E", sweep=(0.0, 2.0),
        source="Fisher & Pry 1971; Adner 2002 (relative-merit substitution)",
        note="weight on the SIGNED frontier gap (T^E-T^L) in emerging fitness; negative gap ⇒ emerging declines when legacy leads"))
    dominant_design_adoption_weight: float = field(
        default=0.3, metadata=gov("E", sweep=(0.0, 1.0),
        source="Anderson & Tushman 1990; Arthur 1989 (increasing returns)",
        note="weight on the dominant-design consolidation boost max(0, S_t-S̄) in emerging fitness"))
    intrinsic_emerging_advantage: float = field(
        default=0.0, metadata=gov("E", sweep=(-0.10, 0.10),
        source="baseline relative attractiveness (replicator drift)",
        note="signed baseline fitness; 0 ⇒ emerging must earn growth via frontier/dominant-design, not a free autonomous push"))
    dominant_design_adoption_floor: float = field(
        default=0.40, metadata=gov("E", sweep=(0.20, 0.60),
        note="DD strength must exceed this before it accelerates adoption"))
    initial_emerging_share: float = field(
        default=0.06, metadata=gov("E", sweep=(0.02, 0.20), note="m_0"))
    max_emerging_share: float = field(
        default=0.92, metadata=gov("E", sweep=(0.80, 0.99),
        note="upper clamp on emerging share; <1 leaves a legacy floor"))

    # Initial technology frontiers — the redesign that makes transition CONTINGENT
    # (critical redesign): allow legacy-competitive regimes.
    init_emerging_frontier: float = field(
        default=0.62, metadata=gov("E", sweep=(0.30, 0.85),
        source="redesign requirement",
        note="central initial emerging tech level; vs init_legacy_frontier decides if transition is preordained"))
    init_legacy_frontier: float = field(
        default=0.45, metadata=gov("E", sweep=(0.30, 0.85),
        source="redesign requirement",
        note="central initial legacy tech level; set >= emerging for a no-transition regime"))
    init_frontier_sd: float = field(
        default=0.12, metadata=gov("E", sweep=(0.05, 0.25),
        note="dispersion of initial firm technology around the frontier means"))

    # Innovation shocks / stage uncertainty
    innovation_shock_probability: float = field(
        default=0.05, metadata=gov("E", sweep=(0.0, 0.12), note="annual shock probability"))
    innovation_shock_size: float = field(
        default=0.06, metadata=gov("E", sweep=(0.0, 0.15), note="base shock magnitude (×U(0.7,1.3))"))
    uncertainty_emergence: float = field(
        default=0.30, metadata=gov("E", sweep=(0.15, 0.45), note="stage uncertainty: emergence"))
    uncertainty_growth: float = field(
        default=0.22, metadata=gov("E", sweep=(0.10, 0.35), note="stage uncertainty: growth"))
    uncertainty_maturity: float = field(
        default=0.14, metadata=gov("E", sweep=(0.08, 0.25), note="stage uncertainty: maturity"))
    uncertainty_late: float = field(
        default=0.12, metadata=gov("E", sweep=(0.06, 0.20), note="stage uncertainty: late"))
    legacy_uncertainty_base: float = field(
        default=0.09, metadata=gov("E", sweep=(0.04, 0.18), note="baseline legacy-market uncertainty"))

    # Lifecycle stage cutoffs on m_t
    stage_cut_emergence: float = field(
        default=0.15, metadata=gov("E", sweep=(0.08, 0.25), note="m_t < this => emergence"))
    stage_cut_growth: float = field(
        default=0.45, metadata=gov("E", sweep=(0.30, 0.60), note="m_t < this => growth"))
    stage_cut_maturity: float = field(
        default=0.75, metadata=gov("E", sweep=(0.60, 0.90), note="m_t < this => maturity, else late"))

    # ----------------------------------------------------------------- #
    # Dominant-design strength S_t weights (ω)
    # ----------------------------------------------------------------- #
    dominant_design_share_weight: float = field(
        default=0.35, metadata=gov("E", sweep=(0.20, 0.50), note="ω1 on m_t"))
    dominant_design_frontier_weight: float = field(
        default=0.35, metadata=gov("E", sweep=(0.20, 0.50), note="ω2 on emerging frontier"))
    dominant_design_concentration_weight: float = field(
        default=0.30, metadata=gov("E", sweep=(0.15, 0.45), note="ω3 on emerging HHI"))

    # ----------------------------------------------------------------- #
    # Entry barrier B_t weights (η)
    # ----------------------------------------------------------------- #
    barrier_installed_base_weight: float = field(
        default=0.35, metadata=gov("E", sweep=(0.20, 0.50), note="η1 on m_t"))
    barrier_quality_weight: float = field(
        default=0.35, metadata=gov("E", sweep=(0.20, 0.50), note="η2 on mean emerging quality"))
    barrier_concentration_weight: float = field(
        default=0.30, metadata=gov("E", sweep=(0.15, 0.45), note="η3 on emerging HHI"))

    # ----------------------------------------------------------------- #
    # Disruption regime trigger
    # ----------------------------------------------------------------- #
    disruption_threshold_adoption: float = field(
        default=0.30, metadata=gov("E", sweep=(0.20, 0.50), note="m_D: emerging share gate"))
    disruption_threshold_frontier: float = field(
        default=0.65, metadata=gov("E", sweep=(0.50, 0.85), note="θ_F: emerging-frontier gate"))
    disruption_frontier_margin: float = field(
        default=0.08, metadata=gov("E", sweep=(0.0, 0.20), note="Δ_F: emerging must beat legacy frontier by this"))
    dominant_design_threshold: float = field(
        default=0.45, metadata=gov("E", sweep=(0.30, 0.65), note="θ_S: DD-strength gate"))

    # ----------------------------------------------------------------- #
    # Population & target-pool liquidity — continuous, NO tiers
    # ----------------------------------------------------------------- #
    # Incumbent population COMPOSITION (user-controllable): how many large / medium /
    # small incumbents. These are NOT hard tiers — each count seeds firms at a
    # different point on the CONTINUOUS latent maturity/size factor (large -> higher,
    # small -> lower), so attributes stay continuous & correlated with overlap. The
    # seeded class (origin_size_class) is DESCRIPTION-ONLY (never read by the causal
    # pipeline), so this does not recreate hard tiers. Defaults are
    # 14 large / 36 medium / 72 small = 122 incumbents.
    n_large: int = field(
        default=14, metadata=gov("E", sweep=(0, 40), note="number of LARGE incumbents (high latent size)"))
    n_medium: int = field(
        default=36, metadata=gov("E", sweep=(0, 80), note="number of MEDIUM incumbents (mid latent size)"))
    n_small: int = field(
        default=72, metadata=gov("E", sweep=(0, 140), note="number of SMALL incumbents (low latent size)"))
    size_class_separation: float = field(
        default=0.8, metadata=gov("E", sweep=(0.0, 1.5),
        source="continuous size composition (latent-factor mean shift)",
        note="δ: how far apart the large/medium/small latent means sit; 0 ⇒ composition-neutral "
             "(classes statistically identical). Shifts attribute means via the SIGNED loadings."))
    emerging_seed_count_low: int = field(
        default=6, metadata=gov("E", sweep=(3, 12), note="min initial emerging seeds"))
    emerging_seed_count_high: int = field(
        default=10, metadata=gov("E", sweep=(6, 20), note="max initial emerging seeds"))
    entry_poisson_base: float = field(
        default=3.0, metadata=gov("E", sweep=(1.0, 8.0),
        source="industry-evolution entry rates",
        note="de novo entry rate λ — TARGET-POOL LIQUIDITY treatment"))
    startup_entry_persistent_opportunity: float = field(
        default=0.08, metadata=gov("E", sweep=(0.0, 0.20), note="persistent floor on de novo entry opportunity"))

    # Continuous correlated resource initialization (replaces hard tiers).
    # Signs of the latent-factor loadings are grounded in evidence (see src/agents.py):
    # Penrose/Dierickx&Cool (joint accumulation), Hannan&Freeman 1984 (age↑legitimacy, age↓adaptability),
    # NBER age-size r≈0.34, Opler et al. 1999 (signed cash relation). Magnitude is SWEPT here.
    resource_correlation_strength: float = field(
        default=0.6, metadata=gov("B", sweep=(0.0, 1.0),
        source="Rand & Rust 2011 (sensitivity on initial conditions); Hannan & Freeman 1984",
        note="scales signed latent-factor loadings; 0 ⇒ independent marginals (decorrelation robustness check)"))
    resource_spread_scale: float = field(
        default=1.0, metadata=gov("B", sweep=(0.5, 1.5),
        note="scales all marginal SDs (heterogeneity magnitude); does not affect the K4 mean-collapse"))

    # ----------------------------------------------------------------- #
    # Sense: attention & search pressure
    # ----------------------------------------------------------------- #
    search_threshold: float = field(
        default=0.52, metadata=gov("B", sweep=(0.45, 0.62),
        source="Cyert & March 1963; Greve 2003", note="search pressure to trigger entry evaluation"))
    aspiration_window: int = field(
        default=3, metadata=gov("B", sweep=(2, 5), source="Greve 2003", note="rolling profit-aspiration window (yrs)"))
    attention_gain: float = field(
        default=2.2, metadata=gov("B", sweep=(1.0, 3.5), note="κ: attention sigmoid steepness"))
    attention_threshold: float = field(
        default=0.25, metadata=gov("B", sweep=(0.10, 0.40), note="θ_A: attention offset"))
    performance_gap_weight: float = field(
        default=1.10, metadata=gov("B", sweep=(0.55, 1.65), source="Cyert & March 1963", note="β1 perf-gap"))
    share_decline_weight: float = field(
        default=0.70, metadata=gov("B", sweep=(0.35, 1.05), note="β2 share-decline"))
    tech_gap_weight: float = field(
        default=0.95, metadata=gov("B", sweep=(0.48, 1.43), note="β3 frontier-gap"))
    disruption_weight: float = field(
        default=0.75, metadata=gov("B", sweep=(0.38, 1.13), note="β4 disruption flag"))
    prior_exposure_attention_bonus: float = field(
        default=0.20, metadata=gov("B", sweep=(0.10, 0.30), note="β5 prior-exposure bonus"))
    customer_power_weight: float = field(
        default=0.70, metadata=gov("B", sweep=(0.35, 1.05),
        source="Christensen & Bower 1996; Gilbert 2005", note="β6 customer-power trap (penalty)"))
    age_inertia_weight: float = field(
        default=0.18, metadata=gov("B", sweep=(0.09, 0.27),
        source="Hannan & Freeman 1984", note="β7 age penalty"))
    attention_inertia_weight: float = field(
        default=0.55, metadata=gov("B", sweep=(0.28, 0.83),
        source="Tripsas & Gavetti 2000", note="β8 (1-adaptability) penalty"))
    search_pressure_attention_weight: float = field(
        default=0.45, metadata=gov("B", sweep=(0.25, 0.65), note="w_a"))
    search_pressure_slack_weight: float = field(
        default=0.35, metadata=gov("B", sweep=(0.20, 0.50), note="w_s"))
    search_pressure_adaptability_weight: float = field(
        default=0.20, metadata=gov("B", sweep=(0.10, 0.30), note="w_A"))
    slack_peak: float = field(
        default=0.35, metadata=gov("B", sweep=(0.20, 0.50),
        source="Bourgeois 1981; Nohria & Gulati 1996", note="inverted-U slack peak"))
    slack_width: float = field(
        default=0.35, metadata=gov("B", sweep=(0.20, 0.50), note="inverted-U slack width"))
    cash_normalizer: float = field(
        default=30.0, metadata=gov("B", sweep=(15.0, 60.0), note="κ_F in slack = F/(F+κ_F)"))
    entry_decision_cooldown_years: int = field(
        default=3, metadata=gov("B", sweep=(1, 5), note="min yrs between a parent's entry decisions"))
    preemption_attention_coef: float = field(
        default=0.15, metadata=gov("B", sweep=(0.0, 0.30), note="sub-threshold preemption ∝ attention"))
    preemption_disruption_coef: float = field(
        default=0.05, metadata=gov("B", sweep=(0.0, 0.15), note="sub-threshold preemption ∝ disruption"))

    # ----------------------------------------------------------------- #
    # Seize: position-value decision rule
    # ----------------------------------------------------------------- #
    decision_temperature: float = field(
        default=0.33, metadata=gov("B", sweep=(0.20, 0.50),
        source="McFadden 1974 (random-utility / softmax)", note="τ bounded-rationality temperature"))
    planning_horizon: int = field(
        default=3, metadata=gov("B", sweep=(1, 6), note="short horizon for DiscountedGrowth in V_r"))
    decision_cost_weight: float = field(
        default=1.0, metadata=gov("B", sweep=(0.3, 2.0), note="λ on cost ratio in (V_r - λ·c_r)"))
    decision_cost_kappa: float = field(
        default=1.0, metadata=gov("B", sweep=(0.5, 3.0), note="κ in c_r = cost_r/(F_i+κ)"))
    no_action_utility_bias: float = field(
        default=0.30, metadata=gov("B", sweep=(0.0, 0.60), note="baseline value of the WAIT option"))
    route_opportunity_threshold: float = field(
        default=0.35, metadata=gov("B", sweep=(0.20, 0.50),
        source="symmetric feasibility",
        note="min opportunity score for a route to be feasible (build readiness / partner fit·accept / target fit); "
             "applied to ALL active routes under feasibility_symmetry so build is not uniquely always-open"))
    partnership_option_value_weight: float = field(
        default=0.45, metadata=gov("B", sweep=(0.10, 0.30),
        source="Kogut 1991; Folta 1998 (alliance as real option)",
        note="weight on alliance option value (rises with uncertainty, falls as the dominant design settles)"))
    wait_option_value_weight: float = field(
        default=0.05, metadata=gov("B", sweep=(0.15, 0.45),
        source="Kogut 1991 (option value of waiting)",
        note="weight on the option value of WAIT under uncertainty"))
    wait_slack_value: float = field(
        default=0.30, metadata=gov("B", sweep=(0.15, 0.45),
        note="value of slack retained by WAITing"))
    irreversibility_penalty: float = field(
        default=0.6, metadata=gov("B", sweep=(0.2, 0.8),
        source="Folta 1998; Dixit & Pindyck 1994; Kogut 1991 (real options under uncertainty)",
        note="uncertainty discounts the IRREVERSIBLE/committed routes: V_build, V_acquire ×= "
             "clamp(1 − irreversibility_penalty·uncertainty, 0.2, 1.0). Makes the flexible alliance the "
             "uncertainty-preferred mode (Folta stylized fact). Alliance/wait are NOT penalized."))

    # ----------------------------------------------------------------- #
    # Route costs & gestation — (sweep widely; build can be cheap or dear)
    # ----------------------------------------------------------------- #
    build_fixed_cost: float = field(
        default=9.5, metadata=gov("E", sweep=(4.0, 16.0),
        source="Burgelman 1983; Capron & Mitchell 2012", note="internal build base cost"))
    build_capacity_share: float = field(
        default=0.22, metadata=gov("E", sweep=(0.10, 0.40),
        source="Burgelman 1983 (internal venture seeding)",
        note="share of parent capacity seeded to a build unit"))
    build_legitimacy_start: float = field(
        default=0.28, metadata=gov("A", sweep=(0.15, 0.45),
        note="build unit's starting legitimacy (low — liability of newness)"))
    partnership_fixed_cost: float = field(
        default=7.0, metadata=gov("E", sweep=(3.0, 12.0),
        source="Gulati 1995", note="alliance base cost"))
    acquisition_price_multiple: float = field(
        default=2.5, metadata=gov("E", sweep=(1.0, 4.5),
        source="Haspeslagh & Jemison 1991", note="price multiple on target demand+0.5·capacity"))
    acquisition_fixed_cost: float = field(
        default=5.0, metadata=gov("E", sweep=(2.0, 9.0), note="acquisition base cost"))
    acquisition_concentration_penalty: float = field(
        default=0.0, metadata=gov("E", sweep=(0.0, 3.0),
        source="merger-review / target-scarcity friction (reviewer robustness; Haspeslagh & Jemison 1991)",
        note="acquisition cost inflates with market concentration as targets grow scarce and scrutiny rises: "
             "cost ×= (1 + this · dominant_design_strength). Default 0 leaves the baseline unchanged; turned on "
             "to test whether acquire-dominance survives an antitrust/scarcity friction (reviewer concern)."))
    acquisition_integration_loss: float = field(
        default=0.20, metadata=gov("A", sweep=(0.05, 0.45),
        source="Ahuja & Katila 2001; Puranam et al. 2006",
        note="fraction of a target's position lost to integration in V_acquire (scaled up by capability distance) "
             "— the INTEGRATION-FRICTION treatment (Exp 1/3 axis)"))
    build_ramp_years: int = field(
        default=3, metadata=gov("E", sweep=(1, 6), note="build ramp gestation"))
    partnership_years: int = field(
        default=3, metadata=gov("E", sweep=(2, 6), note="alliance term"))
    integration_years: int = field(
        default=3, metadata=gov("E", sweep=(1, 6), note="post-acquisition integration window"))
    partnership_accept_threshold: float = field(
        default=0.60, metadata=gov("E", sweep=(0.45, 0.80),
        source="Dyer & Singh 1998; Gulati 1995", note="bilateral acceptance center — PARTNER-RELIABILITY treatment"))
    leakage_risk_weight: float = field(
        default=0.30, metadata=gov("B", sweep=(0.15, 0.45),
        source="Dyer & Singh 1998 (appropriation/leakage hazard)",
        note="penalty on alliance acceptance from sponsor-partner size asymmetry"))

    # ----------------------------------------------------------------- #
    # Accounting (A) — symmetric or explicitly justified, all swept
    # ----------------------------------------------------------------- #
    alliance_equity_stake: float = field(
        default=0.5, metadata=gov("A", sweep=(0.3, 1.0),
        source="replaces the 0.5 discount",
        note="θ: alliance contribution to portfolio value = θ·(alliance-unit value); explicit & swept"))
    alliance_coordination_penalty: float = field(
        default=0.20, metadata=gov("A", sweep=(0.05, 0.45),
        source="Dyer & Singh 1998; Kale & Singh 2007 (shared-control coordination/leakage cost)",
        note="the combined alliance capability (best-of-both sponsors) is discounted by this coordination/"
             "leakage cost: combined ×= (1 − alliance_coordination_penalty). Keeps alliances complementary "
             "without making them structurally the strongest vehicle. Applied in both V_partner and the unit."))
    # --- Contractibility: the make/borrow/buy lever (Williamson 1985; Capron & Mitchell 2012;
    #     Mallapragada et al. 2025, JMR). High contractibility ⇒ the needed capability is codified/
    #     governable at arm's length ⇒ PARTNER (borrow) is attractive. Low contractibility ⇒ the
    #     capability is tacit/control-essential ⇒ INTERNALIZE via BUILD or ACQUIRE. The build-vs-acquire
    #     split among the internalizing routes stays governed by capability distance (Ahuja & Katila 2001).
    #     Centered at 0.5 so the calibrated baseline is unchanged; swept to trace the partner↔internalize boundary.
    opportunity_contractibility: float = field(
        default=0.5, metadata=gov("E", sweep=(0.1, 0.9),
        source="Williamson 1985 (asset specificity); Capron & Mitchell 2012; Mallapragada et al. 2025 (JMR 62:645)",
        note="degree to which the emerging-market capability is obtainable at arm's length (contract/partner) "
             "vs. requiring ownership. High → borrow (partner); low (tacit/control-essential) → make/buy."))
    contractibility_partner_gain: float = field(
        default=1.2, metadata=gov("B", sweep=(0.0, 2.0),
        source="Capron & Mitchell 2012; Mallapragada et al. 2025 (R&D contractible → ally; brand non-contractible → acquire)",
        note="strength with which contractibility above/below 0.5 raises/lowers bilateral partner ACCEPTANCE "
             "(borrow feasibility); 0 disables the partner channel of the mechanism (ablation)."))
    contractibility_internalize_gain: float = field(
        default=0.8, metadata=gov("B", sweep=(0.0, 2.0),
        source="Capron & Mitchell 2012 (internalize when non-contractible); Williamson 1985",
        note="strength with which LOW contractibility raises the internalizing routes (build, acquire); "
             "0 disables the internalize channel (ablation)."))
    leader_threshold_quantile: float = field(
        default=0.75, metadata=gov("A", sweep=(0.60, 0.90),
        note="top-quantile leader cutoff, applied IDENTICALLY across routes; report sensitivity"))
    alliance_dividend_share_to_legacy: float = field(
        default=0.30, metadata=gov("A", sweep=(0.15, 0.45), note="share of alliance profit to legacy sponsor"))
    alliance_dividend_share_to_partner: float = field(
        default=0.20, metadata=gov("A", sweep=(0.10, 0.35), note="share of alliance profit to partner"))
    acquisition_dividend_share_to_parent: float = field(
        default=0.50, metadata=gov("A", sweep=(0.30, 0.70), note="share of acquired-unit profit to parent"))
    parent_transfer_rate: float = field(
        default=0.18, metadata=gov("A", sweep=(0.09, 0.27),
        source="Karim 2006 (venture inherits parent K)", note="build forward transfer — asymmetry must be swept"))
    reverse_learning_rate: float = field(
        default=0.08, metadata=gov("A", sweep=(0.04, 0.12),
        source="Capron & Mitchell 2012", note="build-unit → parent reverse learning"))
    alliance_spillover_rate: float = field(
        default=0.10, metadata=gov("A", sweep=(0.05, 0.15), source="Lane & Lubatkin 1998", note="alliance ↔ sponsors spillover"))
    acquisition_spillover_rate: float = field(
        default=0.10, metadata=gov("A", sweep=(0.05, 0.15), source="Capron 1999", note="acquired ↔ parent spillover"))
    strategic_survival_demand_floor: float = field(
        default=0.35, metadata=gov("A", sweep=(0.20, 0.60), note="min portfolio demand to count as survivor"))

    # ----------------------------------------------------------------- #
    # Patience / liability of newness — differences must be justified + swept
    # ----------------------------------------------------------------- #
    venture_patience_years: int = field(
        default=6, metadata=gov("B", sweep=(3, 9), source="Stinchcombe 1965; Birkinshaw 2018", note="build patience window"))
    partner_patience_years: int = field(
        default=5, metadata=gov("B", sweep=(3, 8), note="alliance patience window"))
    acquire_patience_years: int = field(
        default=5, metadata=gov("B", sweep=(3, 8), note="acquisition patience window"))
    liability_of_newness_years: int = field(
        default=2, metadata=gov("B", sweep=(1, 4), source="Stinchcombe 1965", note="newness-penalty duration"))
    newness_penalty: float = field(
        default=0.12, metadata=gov("B", sweep=(0.06, 0.18), note="demand-weight penalty during newness"))

    # ----------------------------------------------------------------- #
    # Transform: learning
    # ----------------------------------------------------------------- #
    base_rd_share: float = field(
        default=0.08, metadata=gov("B", sweep=(0.04, 0.12), note="R&D propensity (fraction of cash)"))
    base_capex_share: float = field(
        default=0.05, metadata=gov("B", sweep=(0.025, 0.075), note="capex propensity"))
    knowledge_invest_efficiency: float = field(
        default=0.11, metadata=gov("B", sweep=(0.055, 0.165), note="knowledge gain per scaled R&D"))
    technology_invest_efficiency: float = field(
        default=0.09, metadata=gov("B", sweep=(0.045, 0.135), note="tech gain per scaled R&D"))
    adaptability_learning_rate: float = field(
        default=0.05, metadata=gov("B", sweep=(0.025, 0.075), note="adaptability accumulation"))
    legitimacy_growth_rate: float = field(
        default=0.04, metadata=gov("B", sweep=(0.02, 0.06), note="legitimacy accumulation"))
    obsolescence_rate: float = field(
        default=0.012, metadata=gov("B", sweep=(0.009, 0.027),
        note="base technology decay rate (× pace-obsolescence factor; see obsolescence_pace_gain)"))
    # Contingent first-mover-advantage mechanisms: two opposing forces
    # on frontier pace so pioneer advantage peaks at INTERMEDIATE pace (Suarez & Lanzolla
    # 2007; Lieberman & Montgomery 1988/1998). NOT a direct S&L proposition — a synthesis
    # of their obsolescence (fast-pace) and imitation (slow-pace) mechanisms.
    imitation_rate: float = field(
        default=0.0, metadata=gov("B", sweep=(0.0, 0.35),
        source="Suarez & Lanzolla 2007 (slow tech pace ⇒ followers catch up)",
        note="lagging firms gain technology toward the frontier (catch-up); ERODES the pioneer's relative lead. OFF (0) at baseline — it fights the transition; ACTIVATED in Exp 2 (pace contingency, with obsolescence_pace_gain)."))
    imitation_pace_damping: float = field(
        default=12.0, metadata=gov("B", sweep=(0.0, 25.0),
        note="how strongly a MOVING frontier protects the leader: catch-up ×= clamp(1 − imitation_pace_damping·frontier_progress, 0, 1). "
             "High at slow/static pace (easy imitation), low at fast pace (moving target)"))
    obsolescence_pace_gain: float = field(
        default=0.0, metadata=gov("B", sweep=(0.0, 30.0),
        source="Henderson & Clark 1990; Tushman & Anderson 1986 (fast pace ⇒ obsolescence)",
        note="tech obsolescence rises with frontier pace: obs = obsolescence_rate·(1 + obsolescence_pace_gain·frontier_progress)·tech. "
             "Erodes the pioneer's early capability at FAST pace"))

    # ----------------------------------------------------------------- #
    # Operating economics
    # ----------------------------------------------------------------- #
    # Quality weights for the shared competitive-quality / expected_position kernel
    # Same function for every entity & route (symmetric); need not sum to 1
    # (absolute scale cancels in demand/margin ratios). Distinct from the barrier's
    # installed-base quality proxy in environment.py (different construct).
    qw_technology: float = field(
        default=0.40, metadata=gov("A", sweep=(0.25, 0.55), note="quality weight on technology"))
    qw_knowledge: float = field(
        default=0.30, metadata=gov("A", sweep=(0.15, 0.45), note="quality weight on knowledge"))
    qw_adaptability: float = field(
        default=0.10, metadata=gov("A", sweep=(0.0, 0.25), note="quality weight on adaptability"))
    qw_legitimacy: float = field(
        default=0.20, metadata=gov("A", sweep=(0.10, 0.35), note="quality weight on legitimacy"))
    gestation_friction_penalty: float = field(
        default=0.15, metadata=gov("A", sweep=(0.05, 0.30),
        note="route-SYMMETRIC temporary demand penalty while a ramp (build) or integration "
             "(acquire) timer is active; only the WINDOW length differs by route"))

    # Dominant-design CONSOLIDATION: two complementary,
    # bounded, swept mechanisms gated on dominant_design_strength so concentration
    # RISES and firm count FALLS only as a dominant design forms — without baking in
    # a single winner (Arthur 1989; Klepper 1996; Klepper & Simons 1997; Anderson & Tushman 1990).
    concentration_gain: float = field(
        default=7.0, metadata=gov("E", sweep=(0.0, 8.0),
        source="Arthur 1989 (increasing returns to adoption); Katz & Shapiro 1985",
        note="slope of the allocation SHARPNESS β on dominant-design strength: "
             "β = clamp(1 + concentration_gain·dd_strength, 1, concentration_exponent_max); demand share ∝ weight^β. "
             "0 ⇒ proportional (egalitarian); higher ⇒ winner-take-more, amplifying quality/capacity dispersion"))
    concentration_exponent_max: float = field(
        default=6.0, metadata=gov("E", sweep=(1.0, 6.0),
        source="Arthur 1989 Thm II (BOUND to avoid winner-take-all lock-in)",
        note="upper cap on the allocation sharpness β; keeps concentration finite (oligopoly, not monopoly)"))
    min_efficient_scale: float = field(
        default=1.0, metadata=gov("E", sweep=(0.3, 2.5),
        source="Klepper 1996; Klepper & Simons 1997 (scale/R&D-cost shakeout)",
        note="reference capacity for scale economies; firms below it pay higher unit cost as the design consolidates"))
    scale_economy_exponent: float = field(
        default=0.9, metadata=gov("E", sweep=(0.0, 1.2),
        source="Klepper 1996 (firm-count shakeout via scale economies — NOT network effects)",
        note="strength of scale economies, gated by dd_strength: emerging unit-cost ×= "
             "clamp((capacity/min_efficient_scale)^(−scale_economy_exponent·dd_strength), 0.4, 2.5). "
             "0 ⇒ no scale economies (no shakeout); higher ⇒ sharper sub-scale exit"))

    fixed_cost_scale: float = field(
        default=0.18, metadata=gov("A", sweep=(0.09, 0.27), note="fixed cost coef (×√capacity)"))
    variable_cost_scale: float = field(
        default=0.12, metadata=gov("A", sweep=(0.06, 0.18), note="variable cost coef (×revenue)"))
    base_margin: float = field(
        default=0.28, metadata=gov("A", sweep=(0.14, 0.42), note="base gross margin"))
    margin_quality_weight: float = field(
        default=0.16, metadata=gov("A", sweep=(0.08, 0.24), note="margin sensitivity to relative quality"))
    margin_floor: float = field(
        default=0.08, metadata=gov("A", sweep=(0.04, 0.12), note="lower clamp on margin"))
    margin_cap: float = field(
        default=0.45, metadata=gov("A", sweep=(0.35, 0.60), note="upper clamp on margin"))
    external_finance_scale: float = field(
        default=4.5, metadata=gov("B", sweep=(2.0, 7.0), note="external financing amount scale"))
    external_finance_probability_scale: float = field(
        default=1.8, metadata=gov("B", sweep=(0.9, 2.7), note="financing-probability sigmoid steepness"))
    capacity_adjust_rate: float = field(
        default=0.28, metadata=gov("B", sweep=(0.14, 0.42), note="partial-adjustment speed toward target capacity"))
    minimum_capacity: float = field(
        default=0.12, metadata=gov("N", note="floor on production capacity"))
    allocation_rounds: int = field(
        default=6, metadata=gov("N", note="iterative demand-allocation rounds"))
    demand_overflow_fraction: float = field(
        default=0.25, metadata=gov("N", note="scaling of the final backorder overflow pass"))

    # Parent follow-on support
    parent_support_buffer: float = field(
        default=8.0, metadata=gov("B", sweep=(4.0, 12.0), note="cash a sponsor keeps before supporting a unit"))
    parent_support_target_cash: float = field(
        default=4.0, metadata=gov("B", sweep=(2.0, 6.0), note="cash level the sponsor tops a unit up to"))
    parent_support_share: float = field(
        default=0.35, metadata=gov("B", sweep=(0.15, 0.55), note="share of a unit's loss covered as support"))

    # ----------------------------------------------------------------- #
    # Select: exit thresholds — APPLY TO PARENTS TOO
    # ----------------------------------------------------------------- #
    exit_loss_streak_threshold: int = field(
        default=3, metadata=gov("B", sweep=(2, 5), source="Jovanovic 1982", note="consecutive loss yrs base threshold"))
    exit_share_floor: float = field(
        default=0.01, metadata=gov("B", sweep=(0.001, 0.010), note="no-traction market-share floor"))
    exit_finance_floor: float = field(
        default=-1.5, metadata=gov("B", sweep=(-3.0, -0.5), note="cash floor for finance-distress exit"))

    # ----------------------------------------------------------------- #
    # Switches (S): knockouts + design toggles — off / symmetric by default
    # ----------------------------------------------------------------- #
    feasibility_symmetry: bool = field(
        default=True, metadata=gov("S", source="design toggle (route feasibility symmetry)",
        note="True: routes feasibility-symmetric (no build privilege). Toggle off to price the asymmetry."))
    linear_decision_weights: bool = field(
        default=False, metadata=gov("S", source="design toggle (linear-weights robustness variant)",
        note="False: payoff-consistent V_r rule. True: free linear-weights variant (robustness check only)."))
    knockout_freeze_pool: bool = field(
        default=False, metadata=gov("S", source="K1", note="freeze target/partner pool (no depletion) AND freeze entry — couples both; use knockout_no_depletion for the clean isolation"))
    knockout_no_depletion: bool = field(
        default=False, metadata=gov("S", source="K1-clean",
        note="CLEAN P1 isolation: acquisitions copy (do not consume) the target — no pool depletion — while entry "
             "stays NORMAL. Separates 'depletion forces build' from the entry-freeze confound in knockout_freeze_pool."))
    knockout_hold_barrier: bool = field(
        default=False, metadata=gov("S", source="K2", note="hold entry barrier constant"))
    knockout_randomize_timing: bool = field(
        default=False, metadata=gov("S", source="K3", note="randomize/fix entry timing"))
    knockout_homogenize_resources: bool = field(
        default=False, metadata=gov("S", source="K4", note="homogenize resource endowments"))


# --------------------------------------------------------------------------- #
# Construction / validation
# --------------------------------------------------------------------------- #
def make_params(base: Optional[ModelParams] = None, **overrides) -> ModelParams:
    """Return a ModelParams with `overrides` applied to `base` (defaults if None).
    Rejects unknown keys, which prevents phantom or stale parameters."""
    base = base if base is not None else ModelParams()
    valid = {f.name for f in fields(ModelParams)}
    unknown = set(overrides) - valid
    if unknown:
        raise ValueError(f"Unknown parameter(s): {sorted(unknown)}")
    return replace(base, **overrides)


# --------------------------------------------------------------------------- #
# Hashing / serialization
# --------------------------------------------------------------------------- #
def params_hash(params: ModelParams) -> str:
    """Deterministic SHA-256 over the canonical (sorted) parameter dict."""
    payload = json.dumps(asdict(params), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def to_dict(params: ModelParams) -> dict:
    return asdict(params)


def dump_yaml(params: ModelParams, path) -> Path:
    """Write parameters to a YAML file in field-definition order."""
    path = Path(path)
    with path.open("w") as fh:
        yaml.safe_dump(asdict(params), fh, sort_keys=False)
    return path


def load_params(path) -> ModelParams:
    """Load a (possibly partial) YAML config into ModelParams; unknown keys raise."""
    with Path(path).open() as fh:
        data = yaml.safe_load(fh) or {}
    return make_params(**data)


# --------------------------------------------------------------------------- #
# Auto-generated provenance documentation — kills silent drift
# --------------------------------------------------------------------------- #
def parameters_markdown(params: Optional[ModelParams] = None) -> str:
    """Render config/parameters.md: one row per field with its governance class,
    start value, sweep range, and grounding. Generated from code, never edited."""
    params = params if params is not None else ModelParams()
    d = asdict(params)
    out = [
        "<!-- AUTO-GENERATED from src/params.py by `python -m src.params`. DO NOT EDIT BY HAND. -->",
        "# Parameter inventory & provenance",
        "",
        f"Model version `{MODEL_VERSION}`. Every value is a hypothesis.",
        "",
        "**Class key.**",
        "",
    ]
    for c, desc in CLASS_KEY.items():
        out.append(f"- **{c}** — {desc}")
    out += [
        "",
        "| Parameter | Start | Class | Sweep range | Grounding | Note |",
        "|---|---|---|---|---|---|",
    ]
    for f in fields(ModelParams):
        m = f.metadata
        sweep = m.get("sweep")
        sweep_str = f"{sweep[0]} – {sweep[1]}" if sweep else "—"
        out.append(
            f"| `{f.name}` | {d[f.name]} | {m.get('cls')} | {sweep_str} "
            f"| {m.get('source') or '—'} | {m.get('note') or ''} |"
        )
    return "\n".join(out) + "\n"


def _config_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "config"


def regenerate_config() -> Tuple[Path, Path]:
    """Write config/baseline.yaml and config/parameters.md from the defaults."""
    cfg = _config_dir()
    cfg.mkdir(exist_ok=True)
    yaml_path = dump_yaml(ModelParams(), cfg / "baseline.yaml")
    md_path = cfg / "parameters.md"
    md_path.write_text(parameters_markdown(ModelParams()))
    return yaml_path, md_path


if __name__ == "__main__":
    y, m = regenerate_config()
    print(f"wrote {y}\nwrote {m}")
    print(f"params_hash(default) = {params_hash(ModelParams())}")
    print(f"n_fields = {len(fields(ModelParams))}")
