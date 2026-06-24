"""Pure, stateless math kernels for the ABM.

These functions are side-effect-free and RNG-explicit, so every rule built on
top of them is trivially unit-testable and the verification gates can be
checked at the leaf level (e.g. softmax -> argmax as the decision temperature
tau -> 0). No model state lives here.

Deliberately NOT here: the shared `expected_position` payoff kernel that internal
consistency requires to be common to the operating block and the route-scoring
rule. It depends on market state and is introduced with the economics module
so its two callers literally share one implementation rather than re-deriving it.
"""
from __future__ import annotations

import numpy as np

# exp() overflows float64 above ~709.78; clip the logistic argument just under.
_EXP_CLIP = 709.0


def clamp(x, lo: float = 0.0, hi: float = 1.0):
    """Clamp to [lo, hi]. Works on scalars and arrays. Default range is the
    [0, 1] capability box used for K, T, A, L throughout the model."""
    return np.clip(x, lo, hi)


def sigmoid(x):
    """Overflow-safe logistic sigmoid. Scalar in -> float out; array in -> array
    out. Used to squash attention and acceptance scores."""
    arr = np.asarray(x, dtype=float)
    z = np.clip(arr, -_EXP_CLIP, _EXP_CLIP)
    res = 1.0 / (1.0 + np.exp(-z))
    return float(res) if arr.ndim == 0 else res


def softmax(values, temperature: float = 1.0):
    """Boltzmann/softmax over route values.

    - Numerically stable (shift by the max before exponentiating).
    - `temperature <= 0` returns the argmax limit (one-hot; ties split equally),
      satisfying the gate `tau -> 0  =>  choice = argmax`.
    - Non-finite entries (the `-inf` / large-negative `-999` infeasibility
      sentinel used for closed routes) receive ~zero probability without
      starving the feasible routes. If *every* entry is infeasible, falls back
      to a uniform distribution rather than returning NaNs.
    """
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    if not finite.any():
        return np.full(v.shape, 1.0 / v.size)
    if temperature <= 0.0:
        masked = np.where(finite, v, -np.inf)
        onehot = masked == np.max(masked)
        return onehot / onehot.sum()
    z = np.where(finite, v / temperature, -np.inf)
    z = z - np.max(z[finite])
    e = np.where(finite, np.exp(z), 0.0)
    s = e.sum()
    if s <= 0.0:
        return finite / finite.sum()
    return e / s


def hhi(values) -> float:
    """Raw Herfindahl index = sum of squared market shares. Scale-invariant
    (inputs are normalized to shares first). Monopoly -> 1, n equal firms ->
    1/n, empty / zero-demand -> 0 (concentration; Exp 4 architecture)."""
    v = np.asarray(values, dtype=float)
    total = v.sum()
    if v.size == 0 or total <= 0.0:
        return 0.0
    shares = v / total
    return float(np.sum(shares * shares))


def normalized_hhi(values) -> float:
    """HHI rescaled to [0, 1]: (H - 1/n) / (1 - 1/n). 0 when perfectly even,
    -> 1 as one firm dominates. Single firm defined as 1.0."""
    v = np.asarray(values, dtype=float)
    n = v.size
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    return float(clamp((hhi(v) - 1.0 / n) / (1.0 - 1.0 / n), 0.0, 1.0))


def gini(values) -> float:
    """Gini coefficient of a non-negative quantity. 0 = perfect equality,
    (n-1)/n = one holder. Used for outcome stratification (Exp 5)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return 0.0
    v = np.sort(np.clip(v, 0.0, None))
    total = v.sum()
    if total <= 0.0:
        return 0.0
    n = v.size
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * v)) / (n * total) - (n + 1.0) / n)


def choice_from_probs(probs, rng: np.random.Generator) -> int:
    """Sample an index from a probability vector using an explicit Generator,
    so all stochastic choice is reproducible from the run seed."""
    p = np.asarray(probs, dtype=float)
    p = p / p.sum()
    return int(rng.choice(p.size, p=p))


def inverted_u(x: float, peak: float = 0.35, width: float = 0.35) -> float:
    """Inverted-U effectiveness: 1 at `peak`, 0 at `peak ± width`, clipped to
    [0, 1] beyond. Encodes the mid-slack-maximizes-search relationship
    (Bourgeois 1981; Nohria & Gulati 1996)."""
    return float(clamp(1.0 - ((x - peak) / width) ** 2, 0.0, 1.0))


def rolling_mean(values, window: int) -> float:
    """Mean of the last `window` observations (all of them if fewer exist).
    Empty -> 0.0. Backs the profit-aspiration window."""
    v = list(values)
    if not v:
        return 0.0
    w = min(int(window), len(v))
    return float(np.mean(v[-w:]))
