import argparse
from pathlib import Path

from qiskit import transpile
from qiskit_aer.primitives import SamplerV2

from ._comparison import (
    DELTA, REPLICATIONS, SHOTS, THRESHOLD, run_replications, summarize, write_replications,
)


MEANS = (
    (0.90, 0.10),
    (0.85, 0.40),
    (0.80, 0.45),
    (0.75, 0.35),
    (0.70, 0.40),
    (0.65, 0.45),
    (0.60, 0.40),
    (0.55, 0.35),
    (0.50, 0.35),
    (0.88, 0.48),
    (0.98, 0.60),
    (0.95, 0.80),
    (0.93, 0.65),
    (0.92, 0.70),
    (0.91, 0.90),
    (0.80, 0.60),
    (0.70, 0.75),
    (0.60, 0.85),
    (0.50, 0.70),
    (0.60, 0.60),
)
FIRST_SEED = 200000


class AerTranspiler:
    def run(self, circuit):
        return transpile(circuit.decompose(reps=10), basis_gates=["u", "cx"],
                         optimization_level=0, seed_transpiler=0, num_processes=1)


def make_sampler(seed):
    return SamplerV2(default_shots=SHOTS, seed=seed,
                     options={"backend_options": {"max_parallel_threads": 1}})


def run_comparison():
    alternatives = dict(enumerate(MEANS, start=1))
    seeds = range(FIRST_SEED, FIRST_SEED + REPLICATIONS)
    return run_replications(alternatives, seeds, make_sampler, transpiler=AerTranspiler())


def plot_comparison(summary, path):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator

    methods = ("QSEAL", "SEAL")
    means = [summary[method][0] for method in methods]
    half_widths = [summary[method][1] for method in methods]
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 10,
                         "pdf.fonttype": 42, "axes.linewidth": 0.8}):
        fig = Figure(figsize=(4.1, 3.7), layout="constrained")
        ax = fig.subplots()
        ax.bar(methods, means, yerr=half_widths, capsize=4, width=0.55,
               color=["#2b6cb0", "#dc2626"], edgecolor="black", linewidth=0.8,
               error_kw={"elinewidth": 1, "capthick": 1})
        ax.set_title("Bernoulli", fontsize=13, fontweight="bold")
        ax.set_ylabel("Query Complexity", fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(270_000, 1.06 * max(m + h for m, h in zip(means, half_widths))))
        ax.yaxis.set_major_locator(MultipleLocator(50_000))
        for label in ax.get_xticklabels():
            label.set_fontweight("bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.savefig(path, format="pdf", metadata={"CreationDate": None})


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the Bernoulli comparison in Figure 1 with simulated observations."
    )
    parser.add_argument("--csv", type=Path, metavar="PATH",
                        help="Write query counts and selected alternatives from this run.")
    args = parser.parse_args()
    rows = list(run_comparison())
    summary = summarize(rows)

    print(f"Bernoulli comparison | K={len(MEANS)} | b={THRESHOLD:g}"
          f" | delta={DELTA:g} | {REPLICATIONS} replications per method")
    print(f"{'Method':<8} {'Mean queries':>14} {'90% CI half-width':>18} {'PCS':>6}")
    for method, (avg, half_width, pcs) in summary.items():
        print(f"{method:<8} {avg:>14.1f} {half_width:>18.1f} {pcs:>6.3f}")
    ratio = summary["SEAL"][0] / summary["QSEAL"][0]
    print(f"SEAL / QSEAL mean query count = {ratio:.1f}")

    figure = Path("figure1_bernoulli.pdf")
    plot_comparison(summary, figure)
    print(f"Saved {figure}")

    if args.csv is not None:
        write_replications(args.csv, rows)


if __name__ == "__main__":
    main()
