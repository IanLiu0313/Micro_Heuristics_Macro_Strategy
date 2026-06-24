"""Module 2 — parameter container, config I/O, governance metadata.

These tests enforce the parameter-governance protocol and guard against
known pitfalls at the *parameter level*:
  - every value carries a governance class (N/B/E/A/S) — no untagged numbers;
  - behavioral (B) and environmental (E) values declare a sweep range;
  - unknown override/config keys are rejected (kills phantom/stale
    parameters);
  - there is an explicit `alliance_equity_stake` and NO fixed alliance-discount
    field;
  - the population is sized by continuous-latent size counts (n_large/medium/small),
    NOT hard tiers;
  - the four knockout switches and the feasibility-symmetry switch exist.
"""
import dataclasses

import pytest

from src import params as P

VALID_CLASSES = {"N", "B", "E", "A", "S"}


# --------------------------------------------------------------------------- #
# construction / override / immutability
# --------------------------------------------------------------------------- #
def test_default_params_construct():
    p = P.ModelParams()
    assert dataclasses.is_dataclass(p)
    assert len(dataclasses.fields(p)) > 40          # comprehensive contract


def test_make_params_override_changes_only_target():
    base = P.ModelParams()
    p = P.make_params(base_adoption_rate=0.16)
    assert p.base_adoption_rate == 0.16
    assert p.search_threshold == base.search_threshold      # untouched


def test_make_params_rejects_unknown_key():
    with pytest.raises((ValueError, TypeError)):
        P.make_params(not_a_real_parameter=1.0)


def test_make_params_is_order_independent():
    a = P.make_params(base_adoption_rate=0.1, build_fixed_cost=8.0)
    b = P.make_params(build_fixed_cost=8.0, base_adoption_rate=0.1)
    assert a == b


def test_params_are_frozen():
    p = P.ModelParams()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.base_adoption_rate = 0.5     # type: ignore[misc]


# --------------------------------------------------------------------------- #
# hashing (provenance backbone)
# --------------------------------------------------------------------------- #
def test_params_hash_is_deterministic_and_hex():
    p = P.ModelParams()
    h1, h2 = P.params_hash(p), P.params_hash(p)
    assert h1 == h2
    assert len(h1) == 64 and all(c in "0123456789abcdef" for c in h1)


def test_params_hash_changes_with_value():
    base = P.params_hash(P.ModelParams())
    changed = P.params_hash(P.make_params(decision_temperature=0.49))
    assert base != changed


def test_params_hash_independent_of_override_order():
    a = P.params_hash(P.make_params(base_adoption_rate=0.1, build_fixed_cost=8.0))
    b = P.params_hash(P.make_params(build_fixed_cost=8.0, base_adoption_rate=0.1))
    assert a == b


# --------------------------------------------------------------------------- #
# YAML config round-trip  (config/baseline.yaml is the single source of truth)
# --------------------------------------------------------------------------- #
def test_yaml_round_trip(tmp_path):
    p = P.ModelParams()
    path = tmp_path / "baseline.yaml"
    P.dump_yaml(p, path)
    assert P.load_params(path) == p


def test_yaml_round_trip_with_overrides(tmp_path):
    p = P.make_params(base_adoption_rate=0.12, alliance_equity_stake=0.7)
    path = tmp_path / "cfg.yaml"
    P.dump_yaml(p, path)
    loaded = P.load_params(path)
    assert loaded.base_adoption_rate == 0.12
    assert loaded.alliance_equity_stake == 0.7


def test_load_params_partial_uses_defaults(tmp_path):
    path = tmp_path / "partial.yaml"
    path.write_text("base_adoption_rate: 0.05\n")
    loaded = P.load_params(path)
    assert loaded.base_adoption_rate == 0.05
    assert loaded.search_threshold == P.ModelParams().search_threshold


def test_load_params_rejects_unknown_key(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("phantom_parameter: 42\n")
    with pytest.raises((ValueError, TypeError)):
        P.load_params(path)


# --------------------------------------------------------------------------- #
# governance metadata — the discipline that makes results defensible
# --------------------------------------------------------------------------- #
def test_every_field_has_valid_governance_class():
    for f in dataclasses.fields(P.ModelParams):
        cls = f.metadata.get("cls")
        assert cls in VALID_CLASSES, f"{f.name} has no/invalid governance class: {cls!r}"


def test_behavioral_and_environmental_fields_declare_sweep():
    # (B: sweep ±50%) and (E: sweep wide). N/A/S need not.
    for f in dataclasses.fields(P.ModelParams):
        if f.metadata.get("cls") in {"B", "E"}:
            sweep = f.metadata.get("sweep")
            assert sweep is not None and len(sweep) == 2 and sweep[0] <= sweep[1], (
                f"{f.name} ({f.metadata.get('cls')}) must declare a (lo, hi) sweep range"
            )


def test_governance_spotchecks_match_outline():
    cls = {f.name: f.metadata.get("cls") for f in dataclasses.fields(P.ModelParams)}
    assert cls["base_adoption_rate"] == "E"      # frontier pace — primary treatment
    assert cls["tech_gap_adoption_weight"] == "E"
    assert cls["search_threshold"] == "B"        # Cyert & March / Greve
    assert cls["decision_temperature"] == "B"
    assert cls["alliance_equity_stake"] == "A"   # accounting, replaces 0.5 discount
    assert cls["category_growth_rate"] == "N"    # normalization
    assert cls["knockout_freeze_pool"] == "S"    # identification switch


# --------------------------------------------------------------------------- #
# redesign invariants
# --------------------------------------------------------------------------- #
def test_alliance_equity_stake_replaces_fixed_discount():
    names = {f.name for f in dataclasses.fields(P.ModelParams)}
    assert "alliance_equity_stake" in names
    # No field encodes a fixed alliance "discount".
    assert not any("discount" in n for n in names)
    theta = P.ModelParams().alliance_equity_stake
    assert 0.0 < theta <= 1.0
    sweep = {f.name: f.metadata.get("sweep") for f in dataclasses.fields(P.ModelParams)}
    assert sweep["alliance_equity_stake"] == (0.3, 1.0)


def test_population_is_continuous_not_tiered():
    names = {f.name for f in dataclasses.fields(P.ModelParams)}
    # Composition is set by continuous-latent size counts, not hard tiers.
    assert {"n_large", "n_medium", "n_small", "size_class_separation"} <= names
    # No hard tier-count fields. Guard against the substring
    # "tier" but exclude the legitimate "frontier" fields that contain it.
    tier_like = [n for n in names if "tier" in n and "frontier" not in n]
    assert tier_like == []


def test_parameterized_initial_frontiers_exist():
    # redesign requirement: transition must NOT be preordained.
    names = {f.name for f in dataclasses.fields(P.ModelParams)}
    assert {"init_emerging_frontier", "init_legacy_frontier"} <= names


def test_knockout_and_feasibility_switches_default_off_or_symmetric():
    p = P.ModelParams()
    assert p.knockout_freeze_pool is False
    assert p.knockout_hold_barrier is False
    assert p.knockout_randomize_timing is False
    assert p.knockout_homogenize_resources is False
    assert p.feasibility_symmetry is True        # principled default = symmetric
    assert p.linear_decision_weights is False     # V_r rule by default; linear is robustness-only


# --------------------------------------------------------------------------- #
# parameters.md generator (auto-doc kills silent drift)
# --------------------------------------------------------------------------- #
def test_parameters_markdown_has_row_per_field():
    md = P.parameters_markdown(P.ModelParams())
    assert "Class key" in md or "class key" in md.lower()
    n_fields = len(dataclasses.fields(P.ModelParams))
    # one table row per field (rows start with "| `")
    rows = [ln for ln in md.splitlines() if ln.startswith("| `")]
    assert len(rows) == n_fields
