<!-- AUTO-GENERATED from src/params.py by `python -m src.params`. DO NOT EDIT BY HAND. -->
# Parameter inventory & provenance

Model version `0.1.0`. Every value is a hypothesis.

**Class key.**

- **N** — Normalization — free; fix to a convenient value, confirm scale-invariance.
- **B** — Behavioral — ground in evidence; sweep ±50%; sign must match theory, magnitude must not drive a conclusion alone.
- **E** — Environmental/structural treatment — sweep WIDE across regime boundaries; these are the phase-diagram axes.
- **A** — Accounting — must be symmetric across routes or explicitly justified; sweep any asymmetry and report its effect.
- **S** — Switch — knockout / identification toggle or design switch (off / symmetric by default); not a calibrated value.

| Parameter | Start | Class | Sweep range | Grounding | Note |
|---|---|---|---|---|---|
| `total_category_demand` | 100.0 | N | — | — | base total demand at t=0 |
| `category_growth_rate` | 0.002 | N | — | — | keep aggregate envelope simple |
| `legacy_exogenous_decline` | 0.004 | E | 0.0 – 0.015 | — | annual compounding decay of legacy share (1-δ_L)^t |
| `base_adoption_rate` | 3.4 | E | 0.0 – 4.0 | Replicator / Lotka-Volterra substitution (Bhargava 1989; Morris & Pratt 2003; Marasco et al. 2016) | substitution RATE in Δm = a·m(1-m)·fitness_gap — primary pace treatment. Refactored from an autonomous logistic a (0.09); autonomous logistic is the nested fixed-fitness special case. Provisional default; final calibration in Phase 3. |
| `tech_gap_adoption_weight` | 1.0 | E | 0.0 – 2.0 | Fisher & Pry 1971; Adner 2002 (relative-merit substitution) | weight on the SIGNED frontier gap (T^E-T^L) in emerging fitness; negative gap ⇒ emerging declines when legacy leads |
| `dominant_design_adoption_weight` | 0.3 | E | 0.0 – 1.0 | Anderson & Tushman 1990; Arthur 1989 (increasing returns) | weight on the dominant-design consolidation boost max(0, S_t-S̄) in emerging fitness |
| `intrinsic_emerging_advantage` | 0.0 | E | -0.1 – 0.1 | baseline relative attractiveness (replicator drift) | signed baseline fitness; 0 ⇒ emerging must earn growth via frontier/dominant-design, not a free autonomous push |
| `dominant_design_adoption_floor` | 0.4 | E | 0.2 – 0.6 | — | DD strength must exceed this before it accelerates adoption |
| `initial_emerging_share` | 0.06 | E | 0.02 – 0.2 | — | m_0 |
| `max_emerging_share` | 0.92 | E | 0.8 – 0.99 | — | upper clamp on emerging share; <1 leaves a legacy floor |
| `init_emerging_frontier` | 0.62 | E | 0.3 – 0.85 | redesign requirement | central initial emerging tech level; vs init_legacy_frontier decides if transition is preordained |
| `init_legacy_frontier` | 0.45 | E | 0.3 – 0.85 | redesign requirement | central initial legacy tech level; set >= emerging for a no-transition regime |
| `init_frontier_sd` | 0.12 | E | 0.05 – 0.25 | — | dispersion of initial firm technology around the frontier means |
| `innovation_shock_probability` | 0.05 | E | 0.0 – 0.12 | — | annual shock probability |
| `innovation_shock_size` | 0.06 | E | 0.0 – 0.15 | — | base shock magnitude (×U(0.7,1.3)) |
| `uncertainty_emergence` | 0.3 | E | 0.15 – 0.45 | — | stage uncertainty: emergence |
| `uncertainty_growth` | 0.22 | E | 0.1 – 0.35 | — | stage uncertainty: growth |
| `uncertainty_maturity` | 0.14 | E | 0.08 – 0.25 | — | stage uncertainty: maturity |
| `uncertainty_late` | 0.12 | E | 0.06 – 0.2 | — | stage uncertainty: late |
| `legacy_uncertainty_base` | 0.09 | E | 0.04 – 0.18 | — | baseline legacy-market uncertainty |
| `stage_cut_emergence` | 0.15 | E | 0.08 – 0.25 | — | m_t < this => emergence |
| `stage_cut_growth` | 0.45 | E | 0.3 – 0.6 | — | m_t < this => growth |
| `stage_cut_maturity` | 0.75 | E | 0.6 – 0.9 | — | m_t < this => maturity, else late |
| `dominant_design_share_weight` | 0.35 | E | 0.2 – 0.5 | — | ω1 on m_t |
| `dominant_design_frontier_weight` | 0.35 | E | 0.2 – 0.5 | — | ω2 on emerging frontier |
| `dominant_design_concentration_weight` | 0.3 | E | 0.15 – 0.45 | — | ω3 on emerging HHI |
| `barrier_installed_base_weight` | 0.35 | E | 0.2 – 0.5 | — | η1 on m_t |
| `barrier_quality_weight` | 0.35 | E | 0.2 – 0.5 | — | η2 on mean emerging quality |
| `barrier_concentration_weight` | 0.3 | E | 0.15 – 0.45 | — | η3 on emerging HHI |
| `disruption_threshold_adoption` | 0.3 | E | 0.2 – 0.5 | — | m_D: emerging share gate |
| `disruption_threshold_frontier` | 0.65 | E | 0.5 – 0.85 | — | θ_F: emerging-frontier gate |
| `disruption_frontier_margin` | 0.08 | E | 0.0 – 0.2 | — | Δ_F: emerging must beat legacy frontier by this |
| `dominant_design_threshold` | 0.45 | E | 0.3 – 0.65 | — | θ_S: DD-strength gate |
| `n_large` | 14 | E | 0 – 40 | — | number of LARGE incumbents (high latent size) |
| `n_medium` | 36 | E | 0 – 80 | — | number of MEDIUM incumbents (mid latent size) |
| `n_small` | 72 | E | 0 – 140 | — | number of SMALL incumbents (low latent size) |
| `size_class_separation` | 0.8 | E | 0.0 – 1.5 | continuous size composition (latent-factor mean shift) | δ: how far apart the large/medium/small latent means sit; 0 ⇒ composition-neutral (classes statistically identical). Shifts attribute means via the SIGNED loadings. |
| `emerging_seed_count_low` | 6 | E | 3 – 12 | — | min initial emerging seeds |
| `emerging_seed_count_high` | 10 | E | 6 – 20 | — | max initial emerging seeds |
| `entry_poisson_base` | 3.0 | E | 1.0 – 8.0 | industry-evolution entry rates | de novo entry rate λ — TARGET-POOL LIQUIDITY treatment |
| `startup_entry_persistent_opportunity` | 0.08 | E | 0.0 – 0.2 | — | persistent floor on de novo entry opportunity |
| `resource_correlation_strength` | 0.6 | B | 0.0 – 1.0 | Rand & Rust 2011 (sensitivity on initial conditions); Hannan & Freeman 1984 | scales signed latent-factor loadings; 0 ⇒ independent marginals (decorrelation robustness check) |
| `resource_spread_scale` | 1.0 | B | 0.5 – 1.5 | — | scales all marginal SDs (heterogeneity magnitude); does not affect the K4 mean-collapse |
| `search_threshold` | 0.52 | B | 0.45 – 0.62 | Cyert & March 1963; Greve 2003 | search pressure to trigger entry evaluation |
| `aspiration_window` | 3 | B | 2 – 5 | Greve 2003 | rolling profit-aspiration window (yrs) |
| `attention_gain` | 2.2 | B | 1.0 – 3.5 | — | κ: attention sigmoid steepness |
| `attention_threshold` | 0.25 | B | 0.1 – 0.4 | — | θ_A: attention offset |
| `performance_gap_weight` | 1.1 | B | 0.55 – 1.65 | Cyert & March 1963 | β1 perf-gap |
| `share_decline_weight` | 0.7 | B | 0.35 – 1.05 | — | β2 share-decline |
| `tech_gap_weight` | 0.95 | B | 0.48 – 1.43 | — | β3 frontier-gap |
| `disruption_weight` | 0.75 | B | 0.38 – 1.13 | — | β4 disruption flag |
| `prior_exposure_attention_bonus` | 0.2 | B | 0.1 – 0.3 | — | β5 prior-exposure bonus |
| `customer_power_weight` | 0.7 | B | 0.35 – 1.05 | Christensen & Bower 1996; Gilbert 2005 | β6 customer-power trap (penalty) |
| `age_inertia_weight` | 0.18 | B | 0.09 – 0.27 | Hannan & Freeman 1984 | β7 age penalty |
| `attention_inertia_weight` | 0.55 | B | 0.28 – 0.83 | Tripsas & Gavetti 2000 | β8 (1-adaptability) penalty |
| `search_pressure_attention_weight` | 0.45 | B | 0.25 – 0.65 | — | w_a |
| `search_pressure_slack_weight` | 0.35 | B | 0.2 – 0.5 | — | w_s |
| `search_pressure_adaptability_weight` | 0.2 | B | 0.1 – 0.3 | — | w_A |
| `slack_peak` | 0.35 | B | 0.2 – 0.5 | Bourgeois 1981; Nohria & Gulati 1996 | inverted-U slack peak |
| `slack_width` | 0.35 | B | 0.2 – 0.5 | — | inverted-U slack width |
| `cash_normalizer` | 30.0 | B | 15.0 – 60.0 | — | κ_F in slack = F/(F+κ_F) |
| `entry_decision_cooldown_years` | 3 | B | 1 – 5 | — | min yrs between a parent's entry decisions |
| `preemption_attention_coef` | 0.15 | B | 0.0 – 0.3 | — | sub-threshold preemption ∝ attention |
| `preemption_disruption_coef` | 0.05 | B | 0.0 – 0.15 | — | sub-threshold preemption ∝ disruption |
| `decision_temperature` | 0.33 | B | 0.2 – 0.5 | McFadden 1974 (random-utility / softmax) | τ bounded-rationality temperature |
| `planning_horizon` | 3 | B | 1 – 6 | — | short horizon for DiscountedGrowth in V_r |
| `decision_cost_weight` | 1.0 | B | 0.3 – 2.0 | — | λ on cost ratio in (V_r - λ·c_r) |
| `decision_cost_kappa` | 1.0 | B | 0.5 – 3.0 | — | κ in c_r = cost_r/(F_i+κ) |
| `no_action_utility_bias` | 0.3 | B | 0.0 – 0.6 | — | baseline value of the WAIT option |
| `route_opportunity_threshold` | 0.35 | B | 0.2 – 0.5 | symmetric feasibility | min opportunity score for a route to be feasible (build readiness / partner fit·accept / target fit); applied to ALL active routes under feasibility_symmetry so build is not uniquely always-open |
| `partnership_option_value_weight` | 0.45 | B | 0.1 – 0.3 | Kogut 1991; Folta 1998 (alliance as real option) | weight on alliance option value (rises with uncertainty, falls as the dominant design settles) |
| `wait_option_value_weight` | 0.05 | B | 0.15 – 0.45 | Kogut 1991 (option value of waiting) | weight on the option value of WAIT under uncertainty |
| `wait_slack_value` | 0.3 | B | 0.15 – 0.45 | — | value of slack retained by WAITing |
| `irreversibility_penalty` | 0.6 | B | 0.2 – 0.8 | Folta 1998; Dixit & Pindyck 1994; Kogut 1991 (real options under uncertainty) | uncertainty discounts the IRREVERSIBLE/committed routes: V_build, V_acquire ×= clamp(1 − irreversibility_penalty·uncertainty, 0.2, 1.0). Makes the flexible alliance the uncertainty-preferred mode (Folta stylized fact). Alliance/wait are NOT penalized. |
| `build_fixed_cost` | 9.5 | E | 4.0 – 16.0 | Burgelman 1983; Capron & Mitchell 2012 | internal build base cost |
| `build_capacity_share` | 0.22 | E | 0.1 – 0.4 | Burgelman 1983 (internal venture seeding) | share of parent capacity seeded to a build unit |
| `build_legitimacy_start` | 0.28 | A | 0.15 – 0.45 | — | build unit's starting legitimacy (low — liability of newness) |
| `partnership_fixed_cost` | 7.0 | E | 3.0 – 12.0 | Gulati 1995 | alliance base cost |
| `acquisition_price_multiple` | 2.5 | E | 1.0 – 4.5 | Haspeslagh & Jemison 1991 | price multiple on target demand+0.5·capacity |
| `acquisition_fixed_cost` | 5.0 | E | 2.0 – 9.0 | — | acquisition base cost |
| `acquisition_concentration_penalty` | 0.0 | E | 0.0 – 3.0 | merger-review / target-scarcity friction (reviewer robustness; Haspeslagh & Jemison 1991) | acquisition cost inflates with market concentration as targets grow scarce and scrutiny rises: cost ×= (1 + this · dominant_design_strength). Default 0 leaves the baseline unchanged; turned on to test whether acquire-dominance survives an antitrust/scarcity friction (reviewer concern). |
| `acquisition_integration_loss` | 0.2 | A | 0.05 – 0.45 | Ahuja & Katila 2001; Puranam et al. 2006 | fraction of a target's position lost to integration in V_acquire (scaled up by capability distance) — the INTEGRATION-FRICTION treatment (Exp 1/3 axis) |
| `build_ramp_years` | 3 | E | 1 – 6 | — | build ramp gestation |
| `partnership_years` | 3 | E | 2 – 6 | — | alliance term |
| `integration_years` | 3 | E | 1 – 6 | — | post-acquisition integration window |
| `partnership_accept_threshold` | 0.6 | E | 0.45 – 0.8 | Dyer & Singh 1998; Gulati 1995 | bilateral acceptance center — PARTNER-RELIABILITY treatment |
| `leakage_risk_weight` | 0.3 | B | 0.15 – 0.45 | Dyer & Singh 1998 (appropriation/leakage hazard) | penalty on alliance acceptance from sponsor-partner size asymmetry |
| `alliance_equity_stake` | 0.5 | A | 0.3 – 1.0 | replaces the 0.5 discount | θ: alliance contribution to portfolio value = θ·(alliance-unit value); explicit & swept |
| `alliance_coordination_penalty` | 0.2 | A | 0.05 – 0.45 | Dyer & Singh 1998; Kale & Singh 2007 (shared-control coordination/leakage cost) | the combined alliance capability (best-of-both sponsors) is discounted by this coordination/leakage cost: combined ×= (1 − alliance_coordination_penalty). Keeps alliances complementary without making them structurally the strongest vehicle. Applied in both V_partner and the unit. |
| `opportunity_contractibility` | 0.5 | E | 0.1 – 0.9 | Williamson 1985 (asset specificity); Capron & Mitchell 2012; Mallapragada et al. 2025 (JMR 62:645) | degree to which the emerging-market capability is obtainable at arm's length (contract/partner) vs. requiring ownership. High → borrow (partner); low (tacit/control-essential) → make/buy. |
| `contractibility_partner_gain` | 1.2 | B | 0.0 – 2.0 | Capron & Mitchell 2012; Mallapragada et al. 2025 (R&D contractible → ally; brand non-contractible → acquire) | strength with which contractibility above/below 0.5 raises/lowers bilateral partner ACCEPTANCE (borrow feasibility); 0 disables the partner channel of the mechanism (ablation). |
| `contractibility_internalize_gain` | 0.8 | B | 0.0 – 2.0 | Capron & Mitchell 2012 (internalize when non-contractible); Williamson 1985 | strength with which LOW contractibility raises the internalizing routes (build, acquire); 0 disables the internalize channel (ablation). |
| `leader_threshold_quantile` | 0.75 | A | 0.6 – 0.9 | — | top-quantile leader cutoff, applied IDENTICALLY across routes; report sensitivity |
| `alliance_dividend_share_to_legacy` | 0.3 | A | 0.15 – 0.45 | — | share of alliance profit to legacy sponsor |
| `alliance_dividend_share_to_partner` | 0.2 | A | 0.1 – 0.35 | — | share of alliance profit to partner |
| `acquisition_dividend_share_to_parent` | 0.5 | A | 0.3 – 0.7 | — | share of acquired-unit profit to parent |
| `parent_transfer_rate` | 0.18 | A | 0.09 – 0.27 | Karim 2006 (venture inherits parent K) | build forward transfer — asymmetry must be swept |
| `reverse_learning_rate` | 0.08 | A | 0.04 – 0.12 | Capron & Mitchell 2012 | build-unit → parent reverse learning |
| `alliance_spillover_rate` | 0.1 | A | 0.05 – 0.15 | Lane & Lubatkin 1998 | alliance ↔ sponsors spillover |
| `acquisition_spillover_rate` | 0.1 | A | 0.05 – 0.15 | Capron 1999 | acquired ↔ parent spillover |
| `strategic_survival_demand_floor` | 0.35 | A | 0.2 – 0.6 | — | min portfolio demand to count as survivor |
| `venture_patience_years` | 6 | B | 3 – 9 | Stinchcombe 1965; Birkinshaw 2018 | build patience window |
| `partner_patience_years` | 5 | B | 3 – 8 | — | alliance patience window |
| `acquire_patience_years` | 5 | B | 3 – 8 | — | acquisition patience window |
| `liability_of_newness_years` | 2 | B | 1 – 4 | Stinchcombe 1965 | newness-penalty duration |
| `newness_penalty` | 0.12 | B | 0.06 – 0.18 | — | demand-weight penalty during newness |
| `base_rd_share` | 0.08 | B | 0.04 – 0.12 | — | R&D propensity (fraction of cash) |
| `base_capex_share` | 0.05 | B | 0.025 – 0.075 | — | capex propensity |
| `knowledge_invest_efficiency` | 0.11 | B | 0.055 – 0.165 | — | knowledge gain per scaled R&D |
| `technology_invest_efficiency` | 0.09 | B | 0.045 – 0.135 | — | tech gain per scaled R&D |
| `adaptability_learning_rate` | 0.05 | B | 0.025 – 0.075 | — | adaptability accumulation |
| `legitimacy_growth_rate` | 0.04 | B | 0.02 – 0.06 | — | legitimacy accumulation |
| `obsolescence_rate` | 0.012 | B | 0.009 – 0.027 | — | base technology decay rate (× pace-obsolescence factor; see obsolescence_pace_gain) |
| `imitation_rate` | 0.0 | B | 0.0 – 0.35 | Suarez & Lanzolla 2007 (slow tech pace ⇒ followers catch up) | lagging firms gain technology toward the frontier (catch-up); ERODES the pioneer's relative lead. OFF (0) at baseline — it fights the transition; ACTIVATED in Exp 2 (pace contingency, with obsolescence_pace_gain). |
| `imitation_pace_damping` | 12.0 | B | 0.0 – 25.0 | — | how strongly a MOVING frontier protects the leader: catch-up ×= clamp(1 − imitation_pace_damping·frontier_progress, 0, 1). High at slow/static pace (easy imitation), low at fast pace (moving target) |
| `obsolescence_pace_gain` | 0.0 | B | 0.0 – 30.0 | Henderson & Clark 1990; Tushman & Anderson 1986 (fast pace ⇒ obsolescence) | tech obsolescence rises with frontier pace: obs = obsolescence_rate·(1 + obsolescence_pace_gain·frontier_progress)·tech. Erodes the pioneer's early capability at FAST pace |
| `qw_technology` | 0.4 | A | 0.25 – 0.55 | — | quality weight on technology |
| `qw_knowledge` | 0.3 | A | 0.15 – 0.45 | — | quality weight on knowledge |
| `qw_adaptability` | 0.1 | A | 0.0 – 0.25 | — | quality weight on adaptability |
| `qw_legitimacy` | 0.2 | A | 0.1 – 0.35 | — | quality weight on legitimacy |
| `gestation_friction_penalty` | 0.15 | A | 0.05 – 0.3 | — | route-SYMMETRIC temporary demand penalty while a ramp (build) or integration (acquire) timer is active; only the WINDOW length differs by route |
| `concentration_gain` | 7.0 | E | 0.0 – 8.0 | Arthur 1989 (increasing returns to adoption); Katz & Shapiro 1985 | slope of the allocation SHARPNESS β on dominant-design strength: β = clamp(1 + concentration_gain·dd_strength, 1, concentration_exponent_max); demand share ∝ weight^β. 0 ⇒ proportional (egalitarian); higher ⇒ winner-take-more, amplifying quality/capacity dispersion |
| `concentration_exponent_max` | 6.0 | E | 1.0 – 6.0 | Arthur 1989 Thm II (BOUND to avoid winner-take-all lock-in) | upper cap on the allocation sharpness β; keeps concentration finite (oligopoly, not monopoly) |
| `min_efficient_scale` | 1.0 | E | 0.3 – 2.5 | Klepper 1996; Klepper & Simons 1997 (scale/R&D-cost shakeout) | reference capacity for scale economies; firms below it pay higher unit cost as the design consolidates |
| `scale_economy_exponent` | 0.9 | E | 0.0 – 1.2 | Klepper 1996 (firm-count shakeout via scale economies — NOT network effects) | strength of scale economies, gated by dd_strength: emerging unit-cost ×= clamp((capacity/min_efficient_scale)^(−scale_economy_exponent·dd_strength), 0.4, 2.5). 0 ⇒ no scale economies (no shakeout); higher ⇒ sharper sub-scale exit |
| `fixed_cost_scale` | 0.18 | A | 0.09 – 0.27 | — | fixed cost coef (×√capacity) |
| `variable_cost_scale` | 0.12 | A | 0.06 – 0.18 | — | variable cost coef (×revenue) |
| `base_margin` | 0.28 | A | 0.14 – 0.42 | — | base gross margin |
| `margin_quality_weight` | 0.16 | A | 0.08 – 0.24 | — | margin sensitivity to relative quality |
| `margin_floor` | 0.08 | A | 0.04 – 0.12 | — | lower clamp on margin |
| `margin_cap` | 0.45 | A | 0.35 – 0.6 | — | upper clamp on margin |
| `external_finance_scale` | 4.5 | B | 2.0 – 7.0 | — | external financing amount scale |
| `external_finance_probability_scale` | 1.8 | B | 0.9 – 2.7 | — | financing-probability sigmoid steepness |
| `capacity_adjust_rate` | 0.28 | B | 0.14 – 0.42 | — | partial-adjustment speed toward target capacity |
| `minimum_capacity` | 0.12 | N | — | — | floor on production capacity |
| `allocation_rounds` | 6 | N | — | — | iterative demand-allocation rounds |
| `demand_overflow_fraction` | 0.25 | N | — | — | scaling of the final backorder overflow pass |
| `parent_support_buffer` | 8.0 | B | 4.0 – 12.0 | — | cash a sponsor keeps before supporting a unit |
| `parent_support_target_cash` | 4.0 | B | 2.0 – 6.0 | — | cash level the sponsor tops a unit up to |
| `parent_support_share` | 0.35 | B | 0.15 – 0.55 | — | share of a unit's loss covered as support |
| `exit_loss_streak_threshold` | 3 | B | 2 – 5 | Jovanovic 1982 | consecutive loss yrs base threshold |
| `exit_share_floor` | 0.01 | B | 0.001 – 0.01 | — | no-traction market-share floor |
| `exit_finance_floor` | -1.5 | B | -3.0 – -0.5 | — | cash floor for finance-distress exit |
| `feasibility_symmetry` | True | S | — | design toggle (route feasibility symmetry) | True: routes feasibility-symmetric (no build privilege). Toggle off to price the asymmetry. |
| `linear_decision_weights` | False | S | — | design toggle (linear-weights robustness variant) | False: payoff-consistent V_r rule. True: free linear-weights variant (robustness check only). |
| `knockout_freeze_pool` | False | S | — | K1 | freeze target/partner pool (no depletion) AND freeze entry — couples both; use knockout_no_depletion for the clean isolation |
| `knockout_no_depletion` | False | S | — | K1-clean | CLEAN P1 isolation: acquisitions copy (do not consume) the target — no pool depletion — while entry stays NORMAL. Separates 'depletion forces build' from the entry-freeze confound in knockout_freeze_pool. |
| `knockout_hold_barrier` | False | S | — | K2 | hold entry barrier constant |
| `knockout_randomize_timing` | False | S | — | K3 | randomize/fix entry timing |
| `knockout_homogenize_resources` | False | S | — | K4 | homogenize resource endowments |
