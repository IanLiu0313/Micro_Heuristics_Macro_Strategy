# Model Mechanisms

A plain-language guide to what the simulation does, as a companion to the paper.
This document uses everyday language; the **source of truth is the code** (`src/`).
Every threshold number below is the baseline value in `src/params.py`.

Each mechanism uses the same four-line template:
- **What it does** — one or two plain sentences.
- **When it fires** — the exact condition and the numbers.
- **Why this way** — the design reason (and the alternative we rejected).
- **Where it lives** — code file/function, and the matching paper section or equation.

---

## The model in one paragraph

A population of established "legacy" firms must decide, year by year, how to move into a new
("emerging") market that is growing while their old market shrinks. Each year a firm can **build** the
new capability in-house, **partner** for it (an alliance), **acquire** a young firm that already has
it, or **wait**. The new market's growth is not guaranteed: it spreads only if its technology is
genuinely pulling ahead of the legacy technology. Firms notice the opportunity (sense), pick the best
available partner or target (screen), score the four routes and choose one (seize), then build up
capability after entry (transform), and weak firms exit (select). Because one firm's acquisition
removes a target everyone else could have bought, and one firm's build raises entry barriers for the
rest, the menu of good options keeps changing as the population acts. The headline finding is that no
single route is best everywhere: build, partner, and acquire each win in a different region of the
conditions a firm faces. The model is run for 60 years, repeated across many random seeds, and every
headline is re-checked by switching off the mechanism that supposedly produces it (a "knockout").

---

## 1. Agent types and their roles

| Agent type (code label) | Plain description | Role in the model | Can it exit? |
|---|---|---|---|
| **Legacy parent** (`legacy_parent`) | An established incumbent in the declining market | The only decision-maker: it senses, screens, seizes, transforms | Yes — on its own core-business distress, with no "I have a portfolio" escape hatch |
| **Emerging independent** (`emerging_independent`) | A young firm native to the new market | Three jobs at once: a competitor, an acquisition **target**, and an alliance **partner** | Yes — on chronic loss plus no traction/insolvency |
| **Internal build** (`internal_build`) | A venture a parent builds in-house | A vehicle the parent owns fully; starts weak and ramps slowly | Yes — after a 6-year patience window |
| **Acquired unit** (`acquired_unit`) | A former independent a parent bought | A vehicle the parent owns fully; inherits the target's position minus integration loss | Yes — after a 5-year patience window |
| **Alliance unit** (`alliance_unit`) | A jointly sponsored venture | A vehicle counted at the parent's equity stake θ (0.5); combines both sponsors' strengths | Yes — after a 5-year patience window |

Every firm/vehicle carries four capability stocks on a 0–1 scale — **K**nowledge, **T**echnology,
**A**daptability, **L**egitimacy — plus cash, capacity, captured demand, market share, age, and history.
*Where it lives:* `src/agents.py` (`Company` dataclass); paper §3.2, Table 1.

---

## 2. Decision-making rules (the annual pipeline)

The legacy parent runs five stages in order each year: **sense → screen → seize → transform → select**.
*Where it lives:* `src/decision.py` (sense/screen/seize), `src/economics.py` (transform), `src/selection.py`
(select); paper §3.4.

### 2.1 Sense — should I even look at the new market this year?

- **What it does** — Computes the firm's "attention" to the emerging market from signals of trouble at
  home and opportunity ahead, then turns attention into a "search pressure" that gates whether the firm
  evaluates entry at all.
- **When it fires** — Attention is a logistic (sigmoid) of a weighted sum: it rises with the
  performance gap below aspiration, the firm's legacy-share decline, the technology frontier gap, and
  the disruption flag; it falls with customer-power lock-in, age, and low adaptability. The firm
  evaluates entry only if search pressure ≥ **0.52**, or by a small preemption draw; a firm that acted
  in the last **3 years** skips (cooldown).
- **Why this way** — Behavioral theory of the firm: organizations search harder after bad results, but
  incumbency (customers, age, rigidity) mutes that search. Making attention a *gate* (not a route
  preference) is what lets us separate "who enters" from "which route they pick."
- **Where it lives** — `src/decision.py::sense`, `decide_entry`; paper §3.4 "Sense", Appendix A.7.2.

### 2.2 Screen — who is the best partner and the best target?

- **What it does** — Scores every young independent as a potential partner and as a potential target,
  using one symmetric "fit" formula, and (for alliances) a separate bilateral "acceptance" probability.
- **When it fires** — Every time a firm decides to evaluate entry. Fit = average of *similarity*
  (how close the capability profiles are), *complementarity* (how much the candidate's tech/knowledge
  exceed the firm's), and the candidate's *quality*. Alliance acceptance rises with fit and the
  sponsor's attractiveness, falls with size asymmetry (a leakage-risk proxy), and rises with
  contractibility above the 0.5 center. The firm picks the partner with the highest fit×acceptance and
  the unowned target with the highest fit.
- **Why this way** — Using the *same* fit formula for partner and target means neither route gets a
  hidden screening advantage. Acceptance is bilateral so a partnership needs both sides to agree.
- **Where it lives** — `src/decision.py::partner_fit`, `target_fit`, `partner_accept`, `screen_market`;
  paper §3.4 "Screen", Appendix A.7.3.

### 2.3 Seize — score the four routes and choose one

- **What it does** — Gives each feasible route an expected "position value" `V_r`, subtracts a cost
  term, and picks a route by softmax (a noisy, boundedly rational choice that approaches the best
  option as noise → 0).
- **When it fires** — Whenever the firm evaluates entry. Choice probability ∝ `exp((V_r − λ·c_r)/τ)`,
  with cost ratio `c_r = cost_r / (F + κ)`, cost-weight **λ = 1**, cash regularizer **κ = 1**,
  temperature **τ = 0.33**. A route must be affordable and clear a single readiness threshold of
  **0.35** to be feasible.
- **Route values (all from the one shared `quality·√capacity` kernel):**
  - **Build** = parent's own K,T,A but low starting legitimacy (0.28), discounted by a slow ramp
    (horizon 3), the uncertainty/irreversibility discount, and the contractibility internalize premium.
  - **Acquire** = the target's current position now, minus an integration loss (0.20, scaled up by
    capability distance), times the same uncertainty and contractibility factors.
  - **Partner** = θ (0.5) × the best-of-both-sponsors bundle (each capability discounted 20% for
    coordination), plus an option value that rises with uncertainty and fades as the design settles. No
    irreversibility discount.
  - **Wait** = a fixed no-action value (0.30) + an option value of waiting + the value of kept slack.
- **Why this way** — Scoring every route from one common payoff kernel, and only adding *temporary*,
  equal-size route frictions, is what makes "mode X wins here" a finding about payoffs rather than an
  assumption baked into a coefficient. A multinomial logit of choices is never used as evidence,
  because it would just re-describe this rule.
- **Where it lives** — `src/decision.py::route_values`, `route_cost`, `route_feasible`, `choose_route`;
  paper §3.4 "Seize", Eq. (4) [softmax], Appendix A.7.4.

### 2.4 The contractibility lever (make / borrow / buy)

- **What it does** — One knob, *contractibility* (how codified vs. tacit the needed capability is),
  decides between borrowing (partner) and owning (build/acquire).
- **When it fires** — High contractibility raises bilateral partner **acceptance** (you can deal at
  arm's length); low contractibility raises the value of the **internalizing** routes by a premium
  (multiplier up to 1.8). Capability distance then splits build (near) from acquire (far). Centered at
  **0.5** so the baseline is unchanged; swept 0.1–0.9.
- **Why this way** — An earlier version added a partner *utility boost* and caused a no-entry
  bottleneck (firms chose partner then failed). Acting on *acceptance* instead gives a clean monotone
  partner-share gradient that flattens to zero when the lever is switched off.
- **Where it lives** — `src/decision.py::partner_accept` (borrow channel) and `route_values`
  (internalize channel); paper §3.4 "The contractibility lever", Appendix A.7.3–A.7.4.

### 2.5 Transform — build up capability after entry

- **What it does** — Each year, every active firm's K,T,A,L grow toward 1 in proportion to investment
  times absorptive capacity, minus obsolescence and newness drag; profit, cash, and capacity update.
- **When it fires** — Every settled year. Absorptive capacity = 0.45·K + 0.35·A + 0.20·L. Two optional
  first-mover channels — imitation catch-up (followers close the gap when the frontier is slow) and
  pace obsolescence (fast frontiers erode an early lead) — are **off at baseline** and turned on only
  for the timing experiment.
- **Why this way** — Most route-choice work assumes the post-entry phase away. Modeling it explicitly
  is what produces the survival-by-mode differences and the path-dependent inequality.
- **Where it lives** — `src/economics.py::update_learning`, `settle_operations`; paper §3.4 "Transform",
  Appendix A.7.5.

### 2.6 Select — who exits

- **What it does** — Removes firms that cannot sustain themselves, with grace periods for young vehicles.
- **When it fires** — A firm is *distressed* when its loss streak hits **3 years** and cash < **−1.5**,
  and shows *no traction* when share < **0.01**. Legacy parents exit on distress alone. Young vehicles
  are shielded within their patience window (build **6**, partner/acquire **5**) unless the sponsor
  dies; after the window they exit on distress or no traction.
- **Why this way** — Legacy parents are killable with no portfolio escape hatch (a common
  modeling pitfall), and corporate survival is reported separately from portfolio success, so "acquire
  survives best" is a real per-firm result, not an accounting artifact.
- **Where it lives** — `src/selection.py::should_exit`, `classify_outcomes`; paper §3.4 "Select",
  Appendix A.7.6.

---

## 3. Agent-to-agent interaction mechanisms

| Interaction | What happens | Where it lives |
|---|---|---|
| **Demand competition** | Firms in a market split its demand in proportion to `(quality·√capacity)^β`; as the dominant design forms, β rises (up to 6) and demand concentrates on the strongest, pushing weak firms below the exit floor | `economics.py::allocate_demand`; paper §3.3, Eq. (3) |
| **Target-pool depletion** | An acquisition *consumes* a target (it leaves the pool), so each acquisition removes an option for everyone else; this is what forces later movers to build instead | `world.py` (acquire execution); paper §4.2 (RQ1), knockout K1 |
| **Barrier accumulation** | Each entry raises the emerging-market entry barrier B (installed base, quality, concentration), which feeds back into later firms' costs | `environment.py::_entry_barrier`; paper §3.3, knockout K2 |
| **Bilateral alliance acceptance** | A partnership forms only if the chosen partner accepts (fit, attractiveness, leakage, contractibility) | `decision.py::partner_accept`; paper §3.4 |
| **Spillovers & dividends** | Alliance and acquisition vehicles share capability and profit with their sponsor(s); builds transfer capability forward and learn back to the parent | `world.py` transfers; `economics.py`; paper §3.4 "Transform" |
| **Parent follow-on support** | A sponsor tops up a young, loss-making unit's cash if the sponsor has buffer | `world.py`; paper §3.4 "Transform" |

---

## 4. Behavior-triggering conditions and thresholds

Master table of the numbers that switch behaviors on (all are `src/params.py` baselines).

| Trigger / threshold | Parameter | Value | What it gates |
|---|---|---|---|
| Search pressure to evaluate entry | `search_threshold` | 0.52 | Whether a firm considers entry this year |
| Attention sigmoid steepness / offset | `attention_gain` / `attention_threshold` | 2.2 / 0.25 | How sharply attention responds |
| Re-evaluation cooldown | `entry_decision_cooldown_years` | 3 yr | Years a firm waits between entry decisions |
| Route feasibility readiness | `route_opportunity_threshold` | 0.35 | Minimum readiness/fit for a route to be allowed |
| Decision temperature | `decision_temperature` (τ) | 0.33 | Noise in route choice (τ→0 = pick the best) |
| Cost weight / regularizer | `decision_cost_weight` (λ) / `decision_cost_kappa` (κ) | 1.0 / 1.0 | How much cost is weighed; cash-floor in cost ratio |
| Planning horizon | `planning_horizon` | 3 yr | Short horizon for route values |
| Contractibility center | `opportunity_contractibility` (χ) | 0.5 | Borrow-vs-own knob (swept 0.1–0.9) |
| Partner acceptance center | `partnership_accept_threshold` | 0.60 | "Partner reliability" treatment |
| Alliance equity stake | `alliance_equity_stake` (θ) | 0.5 | Weight of an alliance in the portfolio |
| Alliance coordination penalty | `alliance_coordination_penalty` | 0.20 | Discount on the best-of-both bundle |
| Integration loss | `acquisition_integration_loss` | 0.20 | Position lost when acquiring (scaled by distance) |
| Real-options discount | `irreversibility_penalty` | 0.6 | How much uncertainty penalizes build/acquire |
| Increasing-returns gain / cap | `concentration_gain` (γ) / `concentration_exponent_max` (β_max) | 7.0 / 6.0 | Sharpening of demand → concentration + shakeout |
| Sub-scale exit floor | `exit_share_floor` | 0.01 | Below this share, a firm has "no traction" |
| Loss streak to exit | `exit_loss_streak_threshold` | 3 yr | Consecutive losing years before distress |
| Cash floor to exit | `exit_finance_floor` | −1.5 | Cash level that counts as distress |
| Patience windows (build / partner / acquire) | `venture_/partner_/acquire_patience_years` | 6 / 5 / 5 | Grace period shielding young vehicles |
| Leader cutoff | `leader_threshold_quantile` | 0.75 | Top quantile of portfolio demand = "leader" |
| Disruption gates | `disruption_threshold_adoption` / `_frontier` / `dominant_design_threshold` | 0.30 / 0.65 / 0.45 | When the disruption flag fires |
| Emerging-share cap | `max_emerging_share` | 0.92 | Leaves a legacy floor |
| Route fixed costs (build / partner / acquire) | `build_/partnership_fixed_cost`, `acquisition_price_multiple` | 9.5 / 7.0 / ×2.5 | The phase-diagram axes |

Knockout switches (off by default): `knockout_no_depletion` (K1, clean), `knockout_hold_barrier`
(K2), `knockout_randomize_timing` (K3), `knockout_homogenize_resources` (K4),
`feasibility_symmetry` (set False to restore always-open build), `acquisition_concentration_penalty`
(reviewer antitrust robustness).

---

## 5. Heuristics

- **Aspiration as a rolling mean.** "Doing badly" means current profit below a 3-year rolling average
  of own profit, not below an absolute bar. (`decision.py::sense`)
- **Inverted-U slack.** Search effort peaks at *intermediate* cash slack: too little money and you
  cannot act, too much and you are complacent. Peak/width = 0.35/0.35. (`kernels.py::inverted_u`)
- **Best-of-both alliance bundle.** A partnership takes the element-wise maximum of the two sponsors'
  capabilities (then discounts 20%), capturing "you ally to get what you lack." (`decision.py::route_values`)
- **Realization discount for slow ramps.** A build's value is multiplied by horizon/(horizon+gestation),
  so a slow in-house ramp is worth less up front. (`decision.py::realization`)
- **Capacity chases demand.** Capacity partially adjusts (28%/yr) toward last year's captured demand,
  not instantly. (`economics.py::settle_operations`)
- **Backorder overflow.** If capacity-constrained allocation leaves demand unmet, a fraction (25%) is
  served beyond capacity so demand is not silently lost. (`economics.py::allocate_demand`)

---

## 6. Design choices and their rationale

| Choice | What we did | Why (and what we rejected) |
|---|---|---|
| **No resource tiers** | Firms drawn from one continuous latent factor with signed loadings | Hard Tier-1/2/3 buckets let outcomes just "relabel the tiers"; the continuous draw (Penrose; Dierickx-Cool) avoids that and lets us decompose sorting vs. endowment (K4) |
| **Replicator, not autonomous logistic** | Emerging share grows only if its fitness gap is positive | An autonomous logistic guaranteed disruption; the replicator lets a transition genuinely fail, so disruption is a *treatment* |
| **One increasing-returns primitive** | A single demand-sharpening exponent β drives both concentration (F2) and the shakeout (F1) | Parsimony: the knockout re-attributes both facts to this one primitive, and shows unit-cost scale economies are inert |
| **De-privileging by construction** | One shared payoff kernel, symmetric route frictions, θ-weighted accounting, identical exit thresholds, real-options discount only on committed routes | So any "mode X wins" is a property of payoffs, not a wired-in coefficient |
| **Contractibility via acceptance, not utility** | Contractibility moves partner *acceptance*, centered at 0.5 | A utility boost caused a no-entry bottleneck; acceptance gives a clean, switchable gradient and keeps the baseline unchanged |
| **Parents are killable** | Legacy parents exit on core distress, no portfolio escape; corporate survival reported separately | Prevents the "has-a-portfolio-so-immortal" pitfall and keeps survival-by-mode honest |
| **Knockout identification** | Every headline reported with and without its mechanism, three pass types (collapse / persist / decompose) | This is the evidence that a pattern is *grown*, not assumed; an adversarial audit fixed two fragile knockouts |
| **Distributions, not one seed** | Outcomes reported across many seeds with 95% CIs | Avoids reliance on a single representative seed |

---

## One simulation tick

```mermaid
flowchart TD
    A[Market engine updates: innovation shock, frontiers, dominant design S, emerging share m via replicator, barrier B, disruption flag] --> B[Legacy parents in random order]
    B --> C{Sense: search pressure >= 0.52?}
    C -- no --> H
    C -- yes --> D[Screen: best partner & target by fit, acceptance]
    D --> E[Seize: score build/partner/acquire/wait, choose by softmax]
    E --> F[Execute vehicle; acquisition consumes a target]
    F --> G[De-novo independents enter Poisson]
    G --> I[Allocate demand: legacy then emerging, sharpened by beta]
    I --> J[Settle: profit, finance, capacity, learning]
    J --> K[Inter-firm transfers: spillovers, dividends, parent support]
    K --> L[Select: exit distressed / no-traction firms]
    L --> H[Record per-year metrics]
    H --> A
```

*Schedule lives in* `src/world.py::SimulationWorld.run` / `step`; *the diagram matches paper Figure 1
and Appendix A.3.*

---

## Pointers

- Parameters & provenance (all 150): `src/params.py` (and auto-generated `config/parameters.md`); paper
  Appendix B, Table of the complete inventory.
- Full math: paper Appendix A (ODD+D protocol).
- Experiments and knockouts: `experiments/exp_1.py … exp_6.py`, `exp_knockouts.py`; paper §3.5, Table 2.
- Validation against six stylized facts: `analysis/validate_baseline.py`; paper §4.1.
