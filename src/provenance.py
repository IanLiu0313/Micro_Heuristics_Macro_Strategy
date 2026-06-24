"""Per-run provenance: log seed + parameter hash + git
commit in every output. Stamped onto every output so any
result can be traced back to the exact code + parameters that produced it.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .params import MODEL_VERSION, ModelParams, params_hash


def _git(cwd: str, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def git_commit(cwd: str = ".") -> str:
    return _git(cwd, "rev-parse", "HEAD")


def git_dirty(cwd: str = "."):
    """True if the working tree has uncommitted changes, None if git unavailable."""
    status = _git(cwd, "status", "--porcelain")
    return None if status == "unknown" else bool(status)


def provenance(params: ModelParams, seed, cwd: str = ".") -> dict:
    """Build the provenance record for one run."""
    return {
        "seed": int(seed),
        "params_sha": params_hash(params),
        "git_commit": git_commit(cwd),
        "git_dirty": git_dirty(cwd),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }


def write_provenance(record: dict, path) -> Path:
    path = Path(path)
    with path.open("w") as fh:
        json.dump(record, fh, indent=2, default=str)
    return path
