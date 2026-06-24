"""World assembly & annual schedule.

Wires Modules 3-7 into the per-period loop:
  update_market_state -> evaluate_entry_decisions(sense/screen/seize) -> execute
  vehicles -> de-novo entry -> allocate_demand(Legacy, Emerging) -> settle_operations
  -> inter-firm transfers (spillovers/dividends/parent-support) -> finalize(age,
  timers, exit) -> record.

Knockouts wired here: K1 (knockout_freeze_pool) — acquisitions do not deplete the
independent pool and entry is frozen; K3 (knockout_randomize_timing) — entry timing
is decoupled from attention/selection via a coin flip. (K2 lives in environment, K4
in agents.)
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from . import agents
from . import decision as dec
from . import economics as ec
from . import environment as env
from . import selection as sel
from .kernels import clamp, gini, hhi
from .params import MODEL_VERSION, ModelParams, params_hash
from .provenance import provenance

_VEHICLE_TYPES = ("internal_build", "acquired_unit", "alliance_unit")
_PATIENCE = {"internal_build": "venture_patience_years",
             "acquired_unit": "acquire_patience_years",
             "alliance_unit": "partner_patience_years"}
_TIMERS = ("ramp_years_remaining", "integration_years_remaining", "alliance_years_remaining",
           "newness_years_remaining", "coordination_drag_years_remaining")
_STAGE_ENTRY_MULT = {"emergence": 1.10, "growth": 0.95, "maturity": 0.55, "late": 0.18}


class SimulationWorld:
    def __init__(self, params: ModelParams, seed: int):
        self.p = params
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.companies = agents.initialize_population(self.p, self.rng)
        self.state = env.initial_market_state(self.p, self.companies)
        self.events, self.decision_rows, self.relationships, self.history_rows = [], [], [], []
        self._vehicle_counter = 0

    # ------------------------------------------------------------------ #
    def _active(self):
        return [c for c in self.companies if c.is_active]

    def _by_name(self):
        return {c.name: c for c in self.companies}

    def _new_name(self, prefix):
        self._vehicle_counter += 1
        return f"{prefix}{self._vehicle_counter:04d}"

    def _event(self, etype, firm=None, **kw):
        row = {"year": self.state.year, "event_type": etype, "firm": getattr(firm, "name", None)}
        row.update(kw)
        self.events.append(row)

    def _rel(self, rtype, source, target):
        self.relationships.append({"year": self.state.year, "type": rtype, "source": source, "target": target})

    # ------------------------------------------------------------------ #
    # decisions
    # ------------------------------------------------------------------ #
    def evaluate_entry_decisions(self):
        parents = [c for c in self._active() if c.entity_type == "legacy_parent"]
        order = np.arange(len(parents))
        self.rng.shuffle(order)
        for i in order:
            parent = parents[int(i)]
            force = None
            if self.p.knockout_randomize_timing:           # K3: timing decoupled from selection
                force = self.rng.random() < 0.5
            d = dec.decide_entry(parent, self.companies, self.state, self.p, self.rng, force_evaluate=force)
            self._log_decision(parent, d)
            if d.evaluated and d.route != "wait":
                self._execute(parent, d)

    def _log_decision(self, parent, d):
        row = {"year": self.state.year, "firm": parent.name, "evaluated": d.evaluated,
               "route": d.route, "attention": d.sense.attention, "search_pressure": d.sense.search_pressure,
               "frontier_gap": d.sense.frontier_signal,
               "origin_size_class": parent.origin_size_class, "resource_quantile": parent.resource_quantile}
        if d.probs:
            row.update({f"prob_{r}": d.probs[r] for r in d.probs})
        if d.feasible:
            row.update({f"feasible_{r}": bool(d.feasible[r]) for r in d.feasible})
        self.decision_rows.append(row)

    # ------------------------------------------------------------------ #
    # vehicle execution
    # ------------------------------------------------------------------ #
    def _execute(self, parent, d):
        {"build": self._execute_build, "acquire": self._execute_acquire,
         "partner": self._execute_partner}[d.route](parent, d)

    def _execute_build(self, parent, d):
        cost = dec.route_cost("build", parent, d.screen, self.state, self.p)
        if parent.financial_resources < cost:
            self._event("build_failed_finance", parent)
            return
        parent.financial_resources -= cost
        v = agents.Company(
            name=self._new_name("BLD"), market="Emerging", entity_type="internal_build",
            parent_name=parent.name, created_year=self.state.year, age=0.0,
            knowledge=parent.knowledge, technology=parent.technology, adaptability=parent.adaptability,
            legitimacy=self.p.build_legitimacy_start,
            production_capacity=max(self.p.minimum_capacity, self.p.build_capacity_share * parent.production_capacity),
            financial_resources=0.5 * cost,
            ramp_years_remaining=self.p.build_ramp_years,
            newness_years_remaining=self.p.liability_of_newness_years)
        self.companies.append(v)
        sel.record_entry(parent, "build", self.state.year)
        self._event("internal_build", parent, vehicle=v.name, cost=cost)
        self._rel("build", parent.name, v.name)

    def _execute_acquire(self, parent, d):
        target = d.screen.target
        if target is None or not target.is_active:
            self._event("acquire_failed_no_target", parent)
            return
        cost = dec.route_cost("acquire", parent, d.screen, self.state, self.p)
        if parent.financial_resources < cost:
            self._event("acquire_failed_finance", parent)
            return
        parent.financial_resources -= cost
        if self.p.knockout_freeze_pool or self.p.knockout_no_depletion:
            # no pool depletion — copy the target into an owned unit, leave the independent active.
            # knockout_freeze_pool ALSO freezes entry (confounded); knockout_no_depletion keeps entry NORMAL
            # so it cleanly isolates 'depletion forces build' (P1) from sheer pool-size effects.
            v = agents.Company(
                name=self._new_name("ACQ"), market="Emerging", entity_type="acquired_unit",
                parent_name=parent.name, created_year=self.state.year, age=0.0,
                knowledge=target.knowledge, technology=target.technology, adaptability=target.adaptability,
                legitimacy=target.legitimacy, production_capacity=target.production_capacity,
                financial_resources=0.5 * cost, demand_captured=target.demand_captured)
            self.companies.append(v)
        else:
            # convert the independent into the acquired unit (removes it from the pool)
            target.entity_type = "acquired_unit"
            target.parent_name = parent.name
            target.financial_resources += 0.5 * cost
            v = target
        v.integration_years_remaining = self.p.integration_years
        v.newness_years_remaining = self.p.liability_of_newness_years
        sel.record_entry(parent, "acquire", self.state.year)
        self._event("acquisition", parent, vehicle=v.name, target=target.name, cost=cost)
        self._rel("acquire", parent.name, v.name)

    def _execute_partner(self, parent, d):
        partner = d.screen.partner
        if partner is None or not partner.is_active:
            self._event("partner_failed_no_partner", parent)
            return
        cost = dec.route_cost("partner", parent, d.screen, self.state, self.p)
        if parent.financial_resources < cost:
            self._event("partner_failed_finance", parent)
            return
        if self.rng.random() >= d.screen.partner_accept:        # bilateral acceptance draw
            self._event("partner_rejected", parent, partner=partner.name)
            return
        parent.financial_resources -= cost
        # best-of-both sponsors, discounted by the shared-control coordination/leakage cost
        coord = 1.0 - self.p.alliance_coordination_penalty
        v = agents.Company(
            name=self._new_name("ALL"), market="Emerging", entity_type="alliance_unit",
            sponsors=(parent.name, partner.name), partner_name=partner.name,
            created_year=self.state.year, age=0.0,
            knowledge=coord * max(parent.knowledge, partner.knowledge),
            technology=coord * max(parent.technology, partner.technology),
            adaptability=coord * max(parent.adaptability, partner.adaptability),
            legitimacy=coord * max(parent.legitimacy, partner.legitimacy),
            production_capacity=max(self.p.minimum_capacity,
                                    coord * (self.p.build_capacity_share * parent.production_capacity + partner.production_capacity)),
            financial_resources=0.5 * cost,
            alliance_years_remaining=self.p.partnership_years,
            coordination_drag_years_remaining=self.p.partnership_years,
            newness_years_remaining=self.p.liability_of_newness_years)
        self.companies.append(v)
        sel.record_entry(parent, "partner", self.state.year)
        self._event("partnership", parent, vehicle=v.name, partner=partner.name, cost=cost)
        self._rel("partner", parent.name, partner.name)
        self._rel("alliance_vehicle", parent.name, v.name)
        # K1 note: the partner is never deactivated, so it is not "locked up" — pool not depleted.

    # ------------------------------------------------------------------ #
    # de-novo entry
    # ------------------------------------------------------------------ #
    def maybe_create_entrants(self):
        if self.p.knockout_freeze_pool:           # K1: pool frozen
            return
        mult = _STAGE_ENTRY_MULT[self.state.market_stage]
        # The entry "window of opportunity" opens with a dominant category and CLOSES
        # with the dominant DESIGN (Suarez et al. 2015; research finding): entry chokes
        # as dominant_design_strength rises, which (with sub-scale exit) yields the
        # Klepper shakeout — a post-peak fall in firm count.
        window = max(self.p.startup_entry_persistent_opportunity,
                     (1.0 - self.state.emerging_barrier) * (1.0 - self.state.dominant_design_strength))
        lam = max(0.0, self.p.entry_poisson_base * mult * window)
        k = int(self.rng.poisson(lam))
        if k <= 0:
            return
        entrants = agents._sample_population(
            agents.emerging_specs(self.p), [0.0] * k, [None] * k, self.rng, self.p,
            market="Emerging", entity_type="emerging_independent", name_prefix=f"N{self.state.year}_")
        for e in entrants:
            if ec.quality_of(e, self.p) >= 0.5 * self.state.emerging_barrier:   # must clear the barrier
                self.companies.append(e)
                self._event("independent_entry", e)

    # ------------------------------------------------------------------ #
    # inter-firm transfers: spillovers, dividends, parent support
    # ------------------------------------------------------------------ #
    def apply_transfers(self):
        p, by = self.p, self._by_name()

        def _toward(x, target, rate):
            return clamp(x + rate * max(0.0, target - x))

        for c in self._active():
            if c.entity_type == "internal_build":
                parent = by.get(c.parent_name)
                if parent and parent.is_active:
                    c.knowledge = _toward(c.knowledge, parent.knowledge, p.parent_transfer_rate)
                    c.technology = _toward(c.technology, parent.technology, p.parent_transfer_rate)
                    parent.knowledge = _toward(parent.knowledge, c.knowledge, p.reverse_learning_rate)
                    parent.technology = _toward(parent.technology, c.technology, p.reverse_learning_rate)
            elif c.entity_type == "acquired_unit":
                parent = by.get(c.parent_name)
                if parent and parent.is_active:
                    pk, ck = parent.knowledge, c.knowledge
                    parent.knowledge = _toward(parent.knowledge, ck, p.acquisition_spillover_rate)
                    c.knowledge = _toward(c.knowledge, pk, p.acquisition_spillover_rate)
                    if c.profit_last > 0:
                        div = p.acquisition_dividend_share_to_parent * c.profit_last
                        c.financial_resources -= div
                        parent.financial_resources += div
            elif c.entity_type == "alliance_unit" and c.sponsors:
                legacy = by.get(c.sponsors[0])
                partner = by.get(c.sponsors[1]) if len(c.sponsors) > 1 else None
                for sp in (legacy, partner):
                    if sp and sp.is_active:
                        sp.knowledge = _toward(sp.knowledge, c.knowledge, p.alliance_spillover_rate)
                        sp.technology = _toward(sp.technology, c.technology, p.alliance_spillover_rate)
                if c.profit_last > 0:
                    if legacy and legacy.is_active:
                        d1 = p.alliance_dividend_share_to_legacy * c.profit_last
                        c.financial_resources -= d1
                        legacy.financial_resources += d1
                    if partner and partner.is_active:
                        d2 = p.alliance_dividend_share_to_partner * c.profit_last
                        c.financial_resources -= d2
                        partner.financial_resources += d2

        # parent support: top up distressed young sponsored units
        for c in self._active():
            if c.entity_type not in _VEHICLE_TYPES:
                continue
            sponsor = by.get(c.sponsors[0]) if (c.entity_type == "alliance_unit" and c.sponsors) else by.get(c.parent_name)
            if not (sponsor and sponsor.is_active):
                continue
            patience = getattr(p, _PATIENCE[c.entity_type])
            if (c.age < patience and c.financial_resources < p.parent_support_target_cash
                    and sponsor.financial_resources > p.parent_support_buffer):
                need = (p.parent_support_target_cash - c.financial_resources) + p.parent_support_share * max(0.0, -c.profit_last)
                topup = max(0.0, min(need, sponsor.financial_resources - p.parent_support_buffer))
                c.financial_resources += topup
                sponsor.financial_resources -= topup

    # ------------------------------------------------------------------ #
    def finalize_year(self):
        for c in self._active():
            c.age += 1.0
            for t in _TIMERS:
                setattr(c, t, max(0, getattr(c, t) - 1))
        sel.apply_selection(self.companies, self.state, self.p)

    def record_history(self):
        row = self.state.to_row()
        active = self._active()
        emerging = [c for c in active if c.market == "Emerging"]
        legacy = [c for c in active if c.market == "Legacy"]
        yr_events = [e for e in self.events if e["year"] == self.state.year]

        def _count(et):
            return sum(1 for e in yr_events if e["event_type"] == et)

        row.update({
            "n_active": len(active),
            "n_legacy_active": sum(1 for c in active if c.entity_type == "legacy_parent"),
            "n_emerging_active": len(emerging),
            "n_independents": sum(1 for c in emerging if c.entity_type == "emerging_independent"),
            "n_builds": sum(1 for c in active if c.entity_type == "internal_build"),
            "n_acquired": sum(1 for c in active if c.entity_type == "acquired_unit"),
            "n_alliances": sum(1 for c in active if c.entity_type == "alliance_unit"),
            "emerging_demand_hhi": hhi([c.demand_captured for c in emerging]),
            "legacy_demand_hhi": hhi([c.demand_captured for c in legacy]),
            "build_events": _count("internal_build"),
            "partnership_events": _count("partnership"),
            "acquisition_events": _count("acquisition"),
            "independent_entries": _count("independent_entry"),
        })
        self.history_rows.append(row)

    # ------------------------------------------------------------------ #
    def run(self, num_years: int):
        ec.allocate_demand(self.companies, "Legacy", self.state.legacy_demand, self.p)
        ec.allocate_demand(self.companies, "Emerging", self.state.emerging_demand, self.p,
                           dd_strength=self.state.dominant_design_strength)
        self.record_history()
        for _ in range(int(num_years)):
            env.update_market_state(self.state, self.companies, self.p, self.rng)
            self.evaluate_entry_decisions()
            self.maybe_create_entrants()
            ec.allocate_demand(self.companies, "Legacy", self.state.legacy_demand, self.p)
            ec.allocate_demand(self.companies, "Emerging", self.state.emerging_demand, self.p,
                               dd_strength=self.state.dominant_design_strength)
            ec.settle_operations(self.companies, self.state, self.p, self.rng)
            self.apply_transfers()
            self.finalize_year()
            self.record_history()
        return self

    # ------------------------------------------------------------------ #
    def compile_results(self) -> dict:
        outcomes = sel.classify_outcomes(self.companies, self.p)
        outcomes_df = pd.DataFrame.from_dict(outcomes, orient="index")
        n_parents = len(outcomes) or 1
        oc = outcomes_df["outcome"] if len(outcomes_df) else pd.Series(dtype=object)
        routes = outcomes_df["first_route"] if len(outcomes_df) else pd.Series(dtype=object)

        def share(series, val):
            return float((series == val).mean()) if len(series) else 0.0

        # Klepper shakeout: peak-to-final drop in the active emerging-firm count
        _n = [h["n_emerging_active"] for h in self.history_rows]
        if len(_n) >= 5 and max(_n) > 0:
            _pk = int(np.argmax(_n))
            _shakeout = (_n[_pk] - _n[-1]) / _n[_pk] if (_pk < len(_n) - 1 and _n[_pk] > 0) else 0.0
        else:
            _shakeout = 0.0

        metrics = {
            "final_emerging_share": self.state.emerging_share,
            "disruption_year": self.state.disruption_year,
            "final_emerging_demand_hhi": self.history_rows[-1]["emerging_demand_hhi"] if self.history_rows else 0.0,
            "shakeout_drop_frac": float(_shakeout),
            "n_emerging_peak": float(max(_n)) if _n else 0.0,
            "share_build": share(routes, "build"),
            "share_partner": share(routes, "partner"),
            "share_acquire": share(routes, "acquire"),
            "share_no_entry": float(routes.isna().mean()) if len(routes) else 0.0,
            "leader_rate": share(oc, "leader"),
            "survivor_rate": share(oc, "survivor"),
            "failed_rate": share(oc, "failed"),
            "success_rate": float(oc.isin(["leader", "survivor"]).mean()) if len(oc) else 0.0,
            "corporate_survival_rate": float(outcomes_df["corporate_alive"].mean()) if len(outcomes_df) else 0.0,
            "n_parents": n_parents,
        }
        # leaders by route (Exp 3 phase diagrams: the "winning mode" is argmax of these)
        for r in ("build", "partner", "acquire"):
            if len(outcomes_df):
                metrics[f"leader_share_{r}"] = float(
                    ((outcomes_df["outcome"] == "leader") & (outcomes_df["first_route"] == r)).mean())
            else:
                metrics[f"leader_share_{r}"] = 0.0

        # endogenous sorting & stratification (Exp 5 / P3): outcome inequality (Gini of
        # θ-weighted portfolio demand) and route/leadership by resource quantile. K4
        # (homogenize_resources) collapses the resource heterogeneity, so comparing
        # heterogeneous vs K4 decomposes stratification into sorting vs endowment.
        if len(outcomes_df):
            entered = outcomes_df[outcomes_df["first_route"].notna()]
            metrics["outcome_gini"] = gini(list(entered["portfolio_demand"])) if len(entered) else 0.0
            for q in ("low", "mid", "high"):
                sub = outcomes_df[outcomes_df["resource_quantile"] == q]
                n = len(sub)
                for r in ("build", "partner", "acquire"):
                    metrics[f"q{q}_share_{r}"] = float((sub["first_route"] == r).mean()) if n else float("nan")
                metrics[f"q{q}_leader_rate"] = float((sub["outcome"] == "leader").mean()) if n else float("nan")
        else:
            metrics["outcome_gini"] = 0.0

        # emergent market architecture (Exp 4) — cheap per-run stats (no networkx in
        # the hot path); structure distributions are aggregated across runs downstream.
        from collections import Counter
        active = [c for c in self.companies if c.is_active]
        ac = Counter(c.entity_type for c in active)
        created = Counter(e["event_type"] for e in self.events)
        metrics["arch_n_legacy"] = ac.get("legacy_parent", 0)
        metrics["arch_n_independent"] = ac.get("emerging_independent", 0)
        metrics["arch_n_build"] = ac.get("internal_build", 0)
        metrics["arch_n_acquired"] = ac.get("acquired_unit", 0)
        metrics["arch_n_alliance"] = ac.get("alliance_unit", 0)

        def _surv(active_n, created_n):
            return active_n / created_n if created_n > 0 else float("nan")
        metrics["arch_build_survival"] = _surv(ac.get("internal_build", 0), created.get("internal_build", 0))
        metrics["arch_acquire_survival"] = _surv(ac.get("acquired_unit", 0), created.get("acquisition", 0))
        metrics["arch_alliance_survival"] = _surv(ac.get("alliance_unit", 0), created.get("partnership", 0))
        for et in ("build", "partner", "acquire", "alliance_vehicle"):
            metrics[f"arch_edges_{et}"] = sum(1 for r in self.relationships if r["type"] == et)
        if self.relationships:
            nodes = {r["source"] for r in self.relationships} | {r["target"] for r in self.relationships}
            n = len(nodes)
            metrics["arch_nodes"] = n
            metrics["arch_edges"] = len(self.relationships)
            metrics["arch_density"] = len(self.relationships) / (n * (n - 1)) if n > 1 else 0.0
        else:
            metrics["arch_nodes"] = metrics["arch_edges"] = 0
            metrics["arch_density"] = 0.0

        # pioneer advantage (Exp 2 / F5): leader-rate of EARLY vs LATE entrants, by
        # entry timing relative to the median entry year (holding the run's regime fixed).
        if len(outcomes_df) and {"first_route", "entry_year", "outcome"} <= set(outcomes_df.columns):
            ent = outcomes_df[outcomes_df["first_route"].notna() & outcomes_df["entry_year"].notna()]
        else:
            ent = outcomes_df.iloc[0:0]
        if len(ent) >= 4:
            med = ent["entry_year"].median()
            is_leader = (ent["outcome"] == "leader").astype(float)
            early = is_leader[ent["entry_year"] <= med]
            late = is_leader[ent["entry_year"] > med]
            metrics["pioneer_leader_rate"] = float(early.mean()) if len(early) else float("nan")
            metrics["laggard_leader_rate"] = float(late.mean()) if len(late) else float("nan")
            metrics["pioneer_advantage"] = metrics["pioneer_leader_rate"] - metrics["laggard_leader_rate"]
        else:
            metrics["pioneer_leader_rate"] = metrics["laggard_leader_rate"] = metrics["pioneer_advantage"] = float("nan")
        # feasibility- vs preference-driven decomposition (Exp 1): among evaluated
        # entry decisions, the rate each route was FEASIBLE and the mean softmax
        # PREFERENCE (prob) when it was feasible.
        dp = pd.DataFrame(self.decision_rows)
        ev = dp[dp["evaluated"]] if (len(dp) and "evaluated" in dp.columns) else dp.iloc[0:0]
        for r in ("build", "partner", "acquire", "wait"):
            fc, pc = f"feasible_{r}", f"prob_{r}"
            metrics[f"feas_{r}"] = float(ev[fc].mean()) if (len(ev) and fc in ev.columns) else 0.0
            if len(ev) and fc in ev.columns and pc in ev.columns:
                feas_rows = ev[ev[fc]]
                metrics[f"pref_{r}"] = float(feas_rows[pc].mean()) if len(feas_rows) else 0.0
            else:
                metrics[f"pref_{r}"] = 0.0
        firms_final = pd.DataFrame([
            {"name": c.name, "entity_type": c.entity_type, "market": c.market,
             "is_active": c.is_active, "demand_captured": c.demand_captured,
             "parent_name": c.parent_name, "first_route": c.first_route}
            for c in self.companies])
        return {
            "history": pd.DataFrame(self.history_rows),
            "events": pd.DataFrame(self.events),
            "decision_panel": pd.DataFrame(self.decision_rows),
            "relationships": pd.DataFrame(self.relationships),
            "firms_final": firms_final,
            "outcomes": outcomes_df,
            "metrics": metrics,
            "provenance": provenance(self.p, self.seed),
            "params_sha": params_hash(self.p),
            "seed": self.seed,
        }


# --------------------------------------------------------------------------- #
# public API (stable surface for experiments)
# --------------------------------------------------------------------------- #
def run_simulation_with_metrics(num_years: int = 60, seed: int = 0, params: ModelParams = None) -> dict:
    world = SimulationWorld(params or ModelParams(), seed)
    world.run(num_years)
    return world.compile_results()


def run_batch(n_runs: int, num_years: int = 60, seeds=None, params: ModelParams = None) -> list:
    seeds = list(range(n_runs)) if seeds is None else list(seeds)
    return [run_simulation_with_metrics(num_years, s, params) for s in seeds]
