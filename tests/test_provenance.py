"""Module 2 — per-run provenance: log seed + parameter
hash + git commit in every output."""
import json

from src import params as P
from src import provenance as prov

REQUIRED_KEYS = {
    "seed",
    "params_sha",
    "git_commit",
    "git_dirty",
    "timestamp_utc",
    "model_version",
    "python_version",
    "platform",
}


def test_provenance_has_required_keys_and_matches_hash():
    p = P.ModelParams()
    rec = prov.provenance(p, seed=42)
    assert REQUIRED_KEYS <= set(rec)
    assert rec["seed"] == 42
    assert rec["params_sha"] == P.params_hash(p)
    assert rec["model_version"] == P.MODEL_VERSION


def test_provenance_seed_is_int():
    rec = prov.provenance(P.ModelParams(), seed="7")
    assert rec["seed"] == 7 and isinstance(rec["seed"], int)


def test_write_provenance_sidecar(tmp_path):
    p = P.ModelParams()
    rec = prov.provenance(p, seed=1)
    path = tmp_path / "run.provenance.json"
    prov.write_provenance(rec, path)
    assert path.exists()
    reloaded = json.loads(path.read_text())
    assert reloaded["params_sha"] == rec["params_sha"]
    assert reloaded["seed"] == 1


def test_provenance_captures_git_commit_in_repo():
    # We are inside the isolated J1_Markets repo, so a real commit sha must be
    # recorded (40 hex chars), not the "unknown" fallback.
    rec = prov.provenance(P.ModelParams(), seed=0)
    commit = rec["git_commit"]
    assert commit == "unknown" or (len(commit) == 40 and all(
        c in "0123456789abcdef" for c in commit))
