import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from qiskit.primitives import StatevectorSampler
from qiskit_aer.primitives import SamplerV2

from . import _comparison
from .bernoulli import AerTranspiler


CASES = (
    ("delta", 0.1, 100), ("delta", 0.05, 100), ("delta", 0.01, 100),
    ("delta", 0.005, 100), ("delta", 0.001, 100),
    ("kappa", 0.40, 60), ("kappa", 0.35, 110), ("kappa", 0.28, 110),
    ("kappa", 0.18, 80), ("kappa", 0.15, 110),
)


def risk_instance():
    means = [(0.90, 0.20)]
    for i in range(1, 20):
        noise = (i % 3) * 0.01
        means.append((0.70 - noise, 0.25 + noise) if i < 10 else (0.95 - noise, 0.80 - noise))
    return dict(enumerate(means))


def gap_instance(gap):
    means = [(0.60, 0.50 - gap)]
    means += [(0.60 - gap, 0.50 - gap)] * 6
    means += [(0.60 + gap, 0.50 + gap)] * 6
    means += [(0.60 - gap, 0.50 + gap)] * 7
    return dict(enumerate(means))


def run_case(case):
    parameter, value, shots = case
    if parameter == "delta":
        alternatives = risk_instance()
        delta = value
        first_seed = -10000 * np.log10(value) + 300000
    else:
        alternatives = gap_instance(value)
        delta = 0.1
        first_seed = value * 100000 + 400000
    seeds = [int(first_seed + rep * 100) for rep in range(_comparison.REPLICATIONS)]
    statevector = parameter == "kappa" and value == 0.40

    def make_sampler(seed):
        if statevector:
            return StatevectorSampler(default_shots=shots, seed=np.random.default_rng(seed))
        return SamplerV2(default_shots=shots, seed=seed,
                         options={"backend_options": {"max_parallel_threads": 1}})

    transpiler = None if statevector else AerTranspiler()
    previous_delta = _comparison.DELTA
    try:
        _comparison.DELTA = delta
        rows = list(_comparison.run_replications(alternatives, seeds, make_sampler,
                                                 transpiler=transpiler))
    finally:
        _comparison.DELTA = previous_delta
    details = [dict(parameter=parameter, value=value, delta=delta, shots=shots,
                    sampler="statevector" if statevector else "aer", **r) for r in rows]
    summary = []
    for method, (average, half_width, pcs) in _comparison.summarize(rows).items():
        summary.append(dict(parameter=parameter, value=value, method=method,
                            mean_queries=average, ci90_half_width=half_width, pcs=pcs))
        print(f"{parameter}={value} {method} {average:.1f} +/- {half_width:.1f} PCS {pcs:.3f}",
              flush=True)
    return details, summary


def plot_panels(out):
    import matplotlib as mpl
    from matplotlib.figure import Figure

    with (out / "summary.csv").open(encoding="utf-8", newline="") as stream:
        summary = {(row["parameter"], float(row["value"]), row["method"]):
                   (float(row["mean_queries"]), float(row["ci90_half_width"]))
                   for row in csv.DictReader(stream)}

    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        for parameter, name in (("delta", "figure3a_delta"), ("kappa", "figure3b_gap")):
            vals = np.array([v for p, v, _ in CASES if parameter == p])
            x = np.log10(1.0 / vals) if parameter == "delta" else 1.0 / vals
            fig = Figure(figsize=(8, 6))
            ax = fig.subplots()
            for method, color, marker in (("QSEAL", "#8856a7", "o"), ("SEAL", "#43a2ca", "s")):
                avg, half = np.array([summary[parameter, val, method] for val in vals]).T
                ax.plot(x, avg, color=color, marker=marker, markersize=8, linewidth=2,
                        label=method)
                ax.fill_between(x, avg - half, avg + half, color=color, alpha=0.2)
            if parameter == "delta":
                ax.set_xlabel(r"$\log(1/\delta)$", fontsize=16)
                ticks = [f"{v:.1f}" for v in x]
            else:
                ax.set_xlabel(r"Inverse of Optimality/Feasibility Gap ($1/\kappa$)", fontsize=16)
                ticks = [f"{x[0]:.1f}", *(f"{v:.2f}" for v in x[1:])]
            ax.set_xticks(x, labels=ticks)
            ax.set_ylabel("Empirical Query Complexity", fontsize=16)
            ax.tick_params(axis="both", labelsize=16)
            ax.legend(fontsize=14, loc="upper left")
            ax.grid(True, linestyle="--", alpha=0.5)
            fig.tight_layout()
            fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
            fig.savefig(out / f"{name}.png", dpi=180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("rerun"))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_case, CASES))
        for idx, filename in enumerate(("replications.csv", "summary.csv")):
            values = [r for pair in results for r in pair[idx]]
            _comparison.write_replications(args.output / filename, values)
    plot_panels(args.output)


if __name__ == "__main__":
    main()
