import math

from qiskit import QuantumCircuit
from qiskit.primitives import BaseSamplerV2
from qiskit_algorithms import EstimationProblem, IterativeAmplitudeEstimation


def bernoulli_problem(probability: float) -> EstimationProblem:
    if not 0 <= probability <= 1:
        raise ValueError("A Bernoulli probability must lie in [0, 1].")
    circuit = QuantumCircuit(1)
    circuit.ry(2 * math.asin(math.sqrt(probability)), 0)
    return EstimationProblem(state_preparation=circuit, objective_qubits=[0])


def estimate_mean(
    problem: EstimationProblem,
    epsilon: float,
    alpha: float,
    sampler: BaseSamplerV2,
    *,
    transpiler=None,
) -> tuple[float, int]:
    iae = IterativeAmplitudeEstimation(epsilon_target=epsilon, alpha=alpha, sampler=sampler,
                                       transpiler=transpiler)
    result = iae.estimate(problem)
    return float(result.estimation_processed), result.num_oracle_queries
