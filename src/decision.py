"""Decision pipeline: sense -> screen -> seize.

The central design upgrade. Bounded rationality enters through (i) noisy/partial
perception, (ii) a short planning horizon, (iii) softmax choice — so any
"mode X dominates" result is a consequence of the modeled payoff landscape, not an
asserted coefficient.

INTERNAL CONSISTENCY: every route value V_r is built from the SAME
`expected_position` kernel that drives realized demand in the operating block
(Module 5). The four routes trade off the same things differently — none is
structurally privileged:
  build   : inherits parent capability, fully owned, but ramps slowly (realization discount);
  acquire : buys a target's existing position now, fully owned, minus integration loss;
  partner : combines both sponsors' capability at equity stake θ, plus option value, lower control;
  wait    : retains slack + the option to act later under (resolving) uncertainty.

SYMMETRIC FEASIBILITY: under feasibility_symmetry every
active route must clear `route_opportunity_threshold` (build readiness / partner
fit·accept / target fit) AND be affordable — build is NOT uniquely always-open.
Setting feasibility_symmetry=False restores an always-open build so
the contribution of the asymmetry can be measured.

NO circular logit: choice comes from the generative V_r softmax;
a multinomial logit is never used as "evidence" of the decision logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .economics import expected_position, quality_of
from .kernels import choice_from_probs, clamp, inverted_u, rolling_mean, sigmoid, softmax
from .params import ModelParams

ROUTES = ("build", "partner", "acquire", "wait")


# --------------------------------------------------------------------------- #
# result records (also feed the decision_panel log in Module 7)
# --------------------------------------------------------------------------- #
@dataclass
class SenseResult:
    attention: float
    slack: float
    slack_effect: float
    search_pressure: float
    preemption_prob: float
    perf_gap: float
    frontier_signal: float
    customer_trap: float


@dataclass
class ScreenResult:
    partner: Optional[object] = None
    partner_fit: float = 0.0
    partner_accept: float = 0.0
    target: Optional[object] = None
    target_fit: float = 0.0


@dataclass
class DecisionResult:
    route: str
    evaluated: bool
    sense: SenseResult
    screen: Optional[ScreenResult] = None
    probs: Optional[dict] = None
    values: Optional[dict] = None
    costs: Optional[dict] = None
    scores: Optional[dict] = None
    feasible: Optional[dict] = None


# --------------------------------------------------------------------------- #
# (a) SENSE — attention & search pressure
# --------------------------------------------------------------------------- #
def sense(parent, state, p: ModelParams) -> SenseResult:
    aspiration = rolling_mean(parent.profit_history, p.aspiration_window) if parent.profit_history else parent.profit_last
    perf_gap = clamp((aspiration - parent.profit_last) / (abs(aspiration) + 1.0))   # >0 below aspiration

    share_decline = 0.0
    if len(parent.share_history) >= 2:
        recent = parent.share_history[-(p.aspiration_window + 1):]
        share_decline = clamp(max(recent) - recent[-1])

    frontier_signal = clamp(max(0.0, state.frontier_emerging - parent.technology))
    disrupt = 1.0 if state.disruption_active else 0.0
    prior_exposure = 1.0 if parent.first_route else 0.0
    customer_trap = clamp(0.6 * parent.market_share + 0.4 * clamp(parent.profit_last / 12.0))
    age_penalty = clamp(parent.age / 35.0)
    inertia = 1.0 - parent.adaptability

    weighted = (
        p.performance_gap_weight * perf_gap
        + p.share_decline_weight * share_decline
        + p.tech_gap_weight * frontier_signal
        + p.disruption_weight * disrupt
        + p.prior_exposure_attention_bonus * prior_exposure
        - p.customer_power_weight * customer_trap
        - p.age_inertia_weight * age_penalty
        - p.attention_inertia_weight * inertia
    )
    attention = clamp(sigmoid(p.attention_gain * (weighted - p.attention_threshold)))

    slack = parent.financial_resources / (parent.financial_resources + p.cash_normalizer)
    slack_effect = inverted_u(slack, p.slack_peak, p.slack_width)
    search_pressure = clamp(
        p.search_pressure_attention_weight * attention
        + p.search_pressure_slack_weight * slack_effect
        + p.search_pressure_adaptability_weight * parent.adaptability)
    preemption_prob = clamp(p.preemption_attention_coef * attention + p.preemption_disruption_coef * disrupt)

    return SenseResult(attention, slack, slack_effect, search_pressure, preemption_prob,
                       perf_gap, frontier_signal, customer_trap)


# --------------------------------------------------------------------------- #
# (b) SCREEN — symmetric partner/target fit
# --------------------------------------------------------------------------- #
def _capability_distance(a, b) -> float:
    return (abs(a.knowledge - b.knowledge) + abs(a.technology - b.technology)
            + abs(a.adaptability - b.adaptability)) / 3.0


def _similarity(a, b) -> float:
    return clamp(1.0 - _capability_distance(a, b))


def _complementarity(parent, cand) -> float:
    return clamp(0.5 * max(0.0, cand.technology - parent.technology)
                 + 0.5 * max(0.0, cand.knowledge - parent.knowledge))


def partner_fit(parent, cand, p: ModelParams) -> float:
    return clamp((_similarity(parent, cand) + _complementarity(parent, cand) + quality_of(cand, p)) / 3.0)


def target_fit(parent, cand, p: ModelParams) -> float:
    return clamp((_similarity(parent, cand) + _complementarity(parent, cand) + quality_of(cand, p)) / 3.0)


def partner_accept(parent, cand, fit: float, p: ModelParams) -> float:
    """Bilateral acceptance: the candidate backs a capable sponsor, penalized by
    size asymmetry (leakage risk). Symmetric across routes (no hidden gate)."""
    sponsor_attractiveness = clamp(quality_of(parent, p))
    cap_sum = parent.production_capacity + cand.production_capacity + 1e-9
    size_asym = abs(parent.production_capacity - cand.production_capacity) / cap_sum
    # Contractibility raises bilateral acceptance: a codified/governable capability is one partners will
    # deal on; a tacit/control-essential one they will not (Williamson 1985; Capron & Mitchell 2012;
    # Mallapragada et al. 2025). Centered at 0.5 so the calibrated baseline acceptance is unchanged.
    accept_raw = (0.5 * fit + 0.5 * sponsor_attractiveness - p.leakage_risk_weight * size_asym
                  + p.contractibility_partner_gain * (p.opportunity_contractibility - 0.5))
    return clamp(sigmoid(2.5 * (accept_raw - p.partnership_accept_threshold)))


def _emerging_candidates(parent, companies):
    return [c for c in companies if c.is_active and c.market == "Emerging"
            and c.entity_type == "emerging_independent" and c is not parent]


def screen_market(parent, companies, state, p: ModelParams) -> ScreenResult:
    res = ScreenResult()
    candidates = _emerging_candidates(parent, companies)

    best_p, best_pscore = None, -1.0
    for c in candidates:
        fit = partner_fit(parent, c, p)
        acc = partner_accept(parent, c, fit, p)
        score = fit * acc
        if score > best_pscore:
            best_p, best_pscore, res.partner_fit, res.partner_accept = c, score, fit, acc
    res.partner = best_p

    best_t, best_tfit = None, -1.0
    for c in candidates:
        if c.parent_name is not None:           # already owned: not an acquisition target
            continue
        fit = target_fit(parent, c, p)
        if fit > best_tfit:
            best_t, best_tfit = c, fit
    res.target, res.target_fit = best_t, max(best_tfit, 0.0)
    return res


# --------------------------------------------------------------------------- #
# (c) SEIZE — payoff-consistent route values, costs, feasibility, softmax
# --------------------------------------------------------------------------- #
def realization(gestation_years: float, p: ModelParams) -> float:
    """Fraction of an expected position realized within the planning horizon given
    a gestation delay: horizon/(horizon+gestation). No delay -> 1; long ramp -> small."""
    h = float(p.planning_horizon)
    return h / (h + float(gestation_years))


def route_cost(route: str, parent, screen: ScreenResult, state, p: ModelParams) -> float:
    if route == "build":
        return p.build_fixed_cost * (0.8 + 0.4 * state.emerging_barrier)
    if route == "partner":
        return p.partnership_fixed_cost * (0.8 + 0.5 * state.emerging_uncertainty)
    if route == "acquire":
        if screen.target is None:
            return float("inf")
        t = screen.target
        base = p.acquisition_fixed_cost + p.acquisition_price_multiple * (t.demand_captured + 0.5 * t.production_capacity)
        # merger-review / target-scarcity friction: acquisitions inflate as the market concentrates
        # (off by default; reviewer-requested robustness against an acquisition-friendly artifact).
        return base * (1.0 + p.acquisition_concentration_penalty * state.dominant_design_strength)
    return 0.0


def route_values(parent, screen: ScreenResult, state, p: ModelParams):
    """Expected near-term emerging-market position value V_r for each route, built
    from the shared expected_position kernel. Unavailable external routes get
    -inf. Returns (values, costs) dicts keyed by route."""
    values, costs = {}, {}
    # Real-options irreversibility discount (Folta 1998; Dixit & Pindyck 1994): under
    # uncertainty the IRREVERSIBLE/committed routes (build, acquire) are penalized, so
    # the flexible alliance becomes the uncertainty-preferred mode. Alliance and wait
    # (the flexible routes) are NOT discounted.
    irreversibility = clamp(1.0 - p.irreversibility_penalty * state.emerging_uncertainty, 0.2, 1.0)

    # Contractibility — the make/borrow/buy lever (Williamson 1985 asset specificity; Capron & Mitchell
    # 2012; Mallapragada et al. 2025). High contractibility ⇒ the capability is codified/governable at
    # arm's length ⇒ PARTNER (borrow); low contractibility ⇒ tacit/control-essential ⇒ INTERNALIZE via
    # BUILD or ACQUIRE. Centered at 0.5 so the calibrated baseline is unchanged; the build-vs-acquire
    # split among the internalizing routes stays governed by capability distance.
    # The internalizing routes (build, acquire) get a premium ONLY when contractibility is LOW — a
    # tacit/control-essential capability must be owned. Contractibility's effect on the borrow route is
    # on partner FEASIBILITY (bilateral acceptance), applied in partner_accept(), not on the value here:
    # this lets a firm rationally internalize when partners will not deal, rather than choose partner and
    # fail. Centered at 0.5 so the calibrated baseline is unchanged.
    internalize_contract = clamp(1.0 + p.contractibility_internalize_gain
                                 * max(0.0, 0.5 - p.opportunity_contractibility), 1.0, 1.8)

    # BUILD — inherits parent capability, fully owned, ramps slowly
    build_cap = p.build_capacity_share * parent.production_capacity
    pos_build = expected_position(parent.knowledge, parent.technology, parent.adaptability,
                                  p.build_legitimacy_start, build_cap, p)
    values["build"] = pos_build * realization(p.build_ramp_years, p) * irreversibility * internalize_contract
    costs["build"] = route_cost("build", parent, screen, state, p)

    # ACQUIRE — buys the target's existing position now, fully owned, minus integration loss
    if screen.target is not None:
        t = screen.target
        pos_t = expected_position(t.knowledge, t.technology, t.adaptability, t.legitimacy, t.production_capacity, p)
        loss = clamp(p.acquisition_integration_loss * (1.0 + _capability_distance(parent, t)), 0.0, 0.9)
        values["acquire"] = pos_t * (1.0 - loss) * irreversibility * internalize_contract
        costs["acquire"] = route_cost("acquire", parent, screen, state, p)
    else:
        values["acquire"], costs["acquire"] = float("-inf"), 0.0

    # PARTNER — combines both sponsors' best capability at equity stake θ, plus option value
    if screen.partner is not None:
        q = screen.partner
        # best-of-both sponsors, discounted by the shared-control coordination/leakage cost
        coord = 1.0 - p.alliance_coordination_penalty
        ck, ct = coord * max(parent.knowledge, q.knowledge), coord * max(parent.technology, q.technology)
        ca, cl = coord * max(parent.adaptability, q.adaptability), coord * max(parent.legitimacy, q.legitimacy)
        ccap = coord * (p.build_capacity_share * parent.production_capacity + q.production_capacity)
        pos_comb = expected_position(ck, ct, ca, cl, ccap, p)
        option = p.partnership_option_value_weight * state.emerging_uncertainty * (1.0 - state.dominant_design_strength)
        values["partner"] = p.alliance_equity_stake * pos_comb + option
        costs["partner"] = route_cost("partner", parent, screen, state, p)
    else:
        values["partner"], costs["partner"] = float("-inf"), 0.0

    # WAIT — retains slack + option value of waiting under uncertainty
    slack = parent.financial_resources / (parent.financial_resources + p.cash_normalizer)
    values["wait"] = (p.no_action_utility_bias
                      + p.wait_option_value_weight * state.emerging_uncertainty
                      + p.wait_slack_value * slack)
    costs["wait"] = 0.0
    return values, costs


def _route_opportunity(route: str, parent, screen: ScreenResult, p: ModelParams) -> float:
    # All three opportunity scores are on the SAME [0,1] fit/readiness scale so the
    # single route_opportunity_threshold is symmetric across routes. Bilateral
    # alliance ACCEPTANCE is NOT folded in here — it is an execution-time draw
    # (Module 7), not a gate on the parent's preference (avoids a partner lockout
    # that would mirror build's always-open privilege).
    if route == "build":
        return 0.5 * parent.knowledge + 0.5 * parent.adaptability        # internal readiness
    if route == "partner":
        return screen.partner_fit if screen.partner is not None else 0.0
    if route == "acquire":
        return screen.target_fit if screen.target is not None else 0.0
    return 1.0


def route_feasible(route: str, parent, screen: ScreenResult, state, p: ModelParams) -> bool:
    if route == "wait":
        return True
    if route_cost(route, parent, screen, state, p) > parent.financial_resources:
        return False                                                     # all routes need affordability
    if route == "build" and not p.feasibility_symmetry:
        return True                                                      # asymmetric switch: build always-open if affordable
    if route in ("partner", "acquire"):
        counterpart = screen.partner if route == "partner" else screen.target
        if counterpart is None:
            return False
    return _route_opportunity(route, parent, screen, p) >= p.route_opportunity_threshold


def choose_route(parent, screen: ScreenResult, state, p: ModelParams, rng):
    """Score feasible routes by (V_r - λ·c_r), choose via softmax at temperature τ."""
    values, costs = route_values(parent, screen, state, p)
    scores = {}
    for r in ROUTES:
        if route_feasible(r, parent, screen, state, p) and values[r] != float("-inf"):
            c_r = costs[r] / (parent.financial_resources + p.decision_cost_kappa)
            scores[r] = values[r] - p.decision_cost_weight * c_r
        else:
            scores[r] = -1e9                                             # infeasibility sentinel
    feasible = {r: route_feasible(r, parent, screen, state, p) for r in ROUTES}
    score_vec = [scores[r] for r in ROUTES]
    prob_vec = softmax(score_vec, p.decision_temperature)
    probs = {r: float(prob_vec[i]) for i, r in enumerate(ROUTES)}
    chosen = ROUTES[choice_from_probs(prob_vec, rng)]
    return chosen, probs, values, costs, scores, feasible


# --------------------------------------------------------------------------- #
# end-to-end entry decision
# --------------------------------------------------------------------------- #
def decide_entry(parent, companies, state, p: ModelParams, rng, force_evaluate=None) -> DecisionResult:
    """Run sense -> (gate) -> screen -> seize for one legacy parent in one year.

    `force_evaluate` (used by the K3 randomized-timing knockout) overrides the
    attention/search-pressure gate so entry TIMING is decoupled from selection;
    the cooldown is still respected."""
    s = sense(parent, state, p)

    # cooldown: a parent that acted recently does not re-evaluate
    if state.year - parent.last_entry_year < p.entry_decision_cooldown_years:
        return DecisionResult(route="wait", evaluated=False, sense=s)

    if force_evaluate is None:
        evaluate = (s.search_pressure >= p.search_threshold) or (rng.random() < s.preemption_prob)
    else:
        evaluate = bool(force_evaluate)
    if not evaluate:
        return DecisionResult(route="wait", evaluated=False, sense=s)

    screen = screen_market(parent, companies, state, p)
    route, probs, values, costs, scores, feasible = choose_route(parent, screen, state, p, rng)
    return DecisionResult(route=route, evaluated=True, sense=s, screen=screen,
                          probs=probs, values=values, costs=costs, scores=scores, feasible=feasible)
