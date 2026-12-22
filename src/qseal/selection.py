from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import count
import math
from operator import index

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class SelectionResult:
    winner: int | None
    queries: int
    rounds: int
    survivors: tuple[int, ...]
    stop_reason: str


def _survivors(estimates, b, width):
    best_certified = max((f for f, g in estimates.values() if g - b <= -width),
                         default=-math.inf)
    return tuple(i for i, (f, g) in estimates.items()
                 if g - b <= width and best_certified - f < width)


def _select(alternatives, estimate, *, b, delta, max_rounds):
    active = tuple(alternatives)
    k = len(active)
    if not active or len(set(active)) != k:
        raise ValueError("Supply a nonempty set of distinct alternative IDs.")
    if not 0 < b < 1 or not 0 < delta < 0.5:
        raise ValueError("Use 0 < b < 1 and 0 < delta < 0.5.")
    if max_rounds is not None and index(max_rounds) < 1:
        raise ValueError("max_rounds must be a positive integer.")
    if k == 1:
        return SelectionResult(active[0], 0, 0, active, "selected")
    queries = 0
    for r in count(1):
        width = 2.0 ** -r
        delta_r = delta / (2 * r**2)
        alpha = delta_r / (4 * k**2)
        if width == 0 or alpha == 0:
            raise ArithmeticError("The accuracy or failure parameter underflowed.")
        estimates = {}
        for i in active:
            f, g, cost = estimate(i, width, alpha)
            cost = index(cost)
            if not math.isfinite(f) or not math.isfinite(g) or cost < 0:
                raise ValueError("Expected finite estimates and a nonnegative query count.")
            estimates[i] = f, g
            queries += cost
        active = _survivors(estimates, b, width)
        if not active:
            return SelectionResult(None, queries, r, active, "empty")
        if len(active) == 1:
            return SelectionResult(active[0], queries, r, active, "selected")
        if r == max_rounds:
            return SelectionResult(None, queries, r, active, "round_limit")


def seal(
    alternatives: Iterable[int],
    sample_pairs: Callable[[int, int], ArrayLike],
    *,
    b: float,
    delta: float,
    max_rounds: int | None = None,
) -> SelectionResult:
    def estimate(i, width, alpha):
        n = math.ceil(-math.log(alpha) / (width * width))
        observations = np.asarray(sample_pairs(i, n), dtype=float)
        if observations.shape != (n, 2):
            raise ValueError(f"Expected {n} rows of (objective, constraint) for {i}.")
        if not np.all((0 <= observations) & (observations <= 1)):
            raise ValueError("SEAL observations must be finite and lie in [0, 1].")
        f, g = observations.mean(axis=0)
        return f, g, n

    return _select(alternatives, estimate, b=b, delta=delta, max_rounds=max_rounds)


def qseal(
    alternatives: Iterable[int],
    estimate_pair: Callable[[int, float, float], tuple[float, float, int]],
    *,
    b: float,
    delta: float,
    max_rounds: int | None = None,
) -> SelectionResult:
    def estimate(i, width, alpha):
        return estimate_pair(i, width / 2, alpha)

    return _select(alternatives, estimate, b=b, delta=delta, max_rounds=max_rounds)
