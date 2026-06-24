"""Shared parallel experiment runner + provenance.

A ProcessPoolExecutor fan-out with a serial
fallback, common random numbers (the SAME seed set across every condition/cell so
comparisons share noise), and per-run provenance. Experiments define a list of
parameter-override "cells"; this runs `runs` seeded replicates per cell and returns
a tidy DataFrame of per-run outcome metrics.

NOTE: to avoid BLAS thread oversubscription under multiprocessing, call
`cap_blas_threads()` at the VERY TOP of an experiment script (before importing numpy
or src). On POSIX we use a 'fork' context (fast, no re-import); BLAS threads are
capped so fork is safe.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import world as _world
from .params import make_params, params_hash
from .provenance import provenance, write_provenance

_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def cap_blas_threads() -> None:
    """Pin BLAS/OpenMP to one thread per process (call before importing numpy)."""
    for v in _BLAS_VARS:
        os.environ.setdefault(v, "1")


def _resolve_workers(requested: int, n_tasks: int) -> int:
    avail = os.cpu_count() or 1
    w = avail if (not requested or requested <= 0) else int(requested)
    return max(1, min(w, avail, n_tasks))


def _mp_context():
    # spawn on Windows; fork elsewhere (faster, no re-import) — safe since BLAS is capped
    return mp.get_context("spawn") if os.name == "nt" else mp.get_context("fork")


def _run_one(task):
    """Top-level (picklable) worker: build params for a cell, run one seeded sim,
    return a flat record of the outcome metrics tagged with the cell + seed."""
    cell, seed, years, base = task
    cell = dict(cell)
    label = cell.pop("_label", {})           # non-parameter columns (design/factor/level tags)
    params = make_params(**{**(base or {}), **cell})
    res = _world.run_simulation_with_metrics(years, seed=seed, params=params)
    rec = {**label, **cell}
    rec["seed"] = seed
    rec.update(res["metrics"])
    return rec


def run_experiment(cells, runs: int, years: int = 60, base_overrides: dict = None,
                   workers: int = 0) -> pd.DataFrame:
    """Run every (cell × seed) replicate and return a tidy DataFrame.

    `cells`: list of parameter-override dicts defining the conditions/design points.
    `runs`:  replicates per cell; seeds = 0..runs-1 are reused across ALL cells (CRN).
    `workers`: 0/None ⇒ use all cores; 1 ⇒ serial.
    """
    base = base_overrides or {}
    seeds = list(range(int(runs)))
    tasks = [(dict(cell), s, int(years), base) for cell in cells for s in seeds]
    w = _resolve_workers(workers, len(tasks))

    if w == 1:
        records = [_run_one(t) for t in tasks]
    else:
        records = []
        with ProcessPoolExecutor(max_workers=w, mp_context=_mp_context()) as ex:
            for fut in as_completed([ex.submit(_run_one, t) for t in tasks]):
                records.append(fut.result())
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------- #
# results folder + provenance
# --------------------------------------------------------------------------- #
def setup_results_dir(name: str) -> Path:
    d = Path(__file__).resolve().parent.parent / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_run_provenance(directory, params, seed: int = 0, extra: dict = None) -> dict:
    rec = provenance(params, seed)
    if extra:
        rec.update(extra)
    write_provenance(rec, Path(directory) / "provenance.json")
    return rec


def save_table(df: pd.DataFrame, directory, name: str) -> Path:
    """Write a results table as parquet if available, else CSV."""
    directory = Path(directory)
    try:
        path = directory / f"{name}.parquet"
        df.to_parquet(path, index=False)
    except Exception:
        path = directory / f"{name}.csv"
        df.to_csv(path, index=False)
    return path
