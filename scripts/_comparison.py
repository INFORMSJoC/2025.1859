from collections import defaultdict
import csv
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from src.qseal import qseal, seal
from src.qseal.quantum import bernoulli_problem, estimate_mean


THRESHOLD = 0.5
DELTA = 0.1
REPLICATIONS = 30
SHOTS = 100
METHODS = ("QSEAL", "SEAL")


def round_seeds(rep_seed):
    rounds = defaultdict(int)

    def next_seed(i):
        rounds[i] += 1
        return rep_seed + 1000 * rounds[i] + 10 * i

    return next_seed


def run_replications(alternatives, seeds, make_sampler, *, transpiler=None):
    best = max((i for i, (_, g) in alternatives.items() if g <= THRESHOLD),
               key=lambda i: alternatives[i][0])
    oracles = {i: (bernoulli_problem(f), bernoulli_problem(g))
               for i, (f, g) in alternatives.items()}

    for rep, seed in enumerate(seeds):
        classical_seed = round_seeds(seed)
        quantum_seed = round_seeds(seed)

        def sample_pairs(i, n):
            f, g = alternatives[i]
            base = classical_seed(i)
            f_samples = np.random.default_rng(base).binomial(1, f, size=n)
            g_samples = np.random.default_rng(base + 1).binomial(1, g, size=n)
            return np.column_stack((f_samples, g_samples))

        def estimate_pair(i, epsilon, alpha):
            base = quantum_seed(i)
            estimates = []
            costs = []
            for offset, oracle in enumerate(oracles[i]):
                estimate, cost = estimate_mean(oracle, epsilon, alpha, make_sampler(base + offset),
                                               transpiler=transpiler)
                estimates.append(estimate)
                costs.append(cost)
            return estimates[0], estimates[1], max(costs)

        options = dict(b=THRESHOLD, delta=DELTA, max_rounds=21)
        classical = seal(alternatives, sample_pairs, **options)
        quantum = qseal(alternatives, estimate_pair, **options)
        for method, result in zip(METHODS, (quantum, classical)):
            if result.stop_reason == "round_limit":
                raise RuntimeError(f"{method} reached the round limit in replication {rep}.")
            yield dict(method=method, rep=rep, seed=seed, winner=result.winner,
                       correct=int(result.winner == best), queries=result.queries)


def summarize(rows):
    result = {}
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        queries = [row["queries"] for row in group]
        n = len(group)
        half_width = float(t.ppf(0.95, n - 1)) * stdev(queries) / np.sqrt(n)
        result[method] = (mean(queries), half_width, mean(row["correct"] for row in group))
    return result


def write_replications(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
