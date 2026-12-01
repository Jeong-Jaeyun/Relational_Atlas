"""E3 feasibility on this machine (2026-12-01). Not a preregistered experiment.

E3 asks how the cutoff-two code-preserving circuit (12 system + 4 clock
qubits) behaves under noise.  Stage 28 answered the same question for the
cutoff-one circuit with exact density-matrix probabilities.  This script
records whether the 16-qubit density matrix fits here and what the
trajectory alternative would cost, so the decision to defer E3 can be checked.

  1. memory needed for an n-qubit density matrix in double and single precision;
  2. what Aer accepts: small density-matrix probes and the 16-qubit refusals;
  3. the per-shot time of noisy statevector trajectories on one real
     stage-29 circuit, and what the 29b budget would take that way.

Usage:  python scripts/feasibility_e3_density_matrix.py
Writes results/feasibility_e3_density_matrix_2026-12-01.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import sys
import time

import psutil
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, amplitude_damping_error, depolarizing_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from relational_atlas_i01.holdout import qiskit_rank_holdout24_charge_graph as graph  # noqa: E402
from relational_atlas_i01.holdout import qiskit_rank_holdout25_invalid_extension as extension  # noqa: E402
from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as design  # noqa: E402
from relational_atlas_i01.holdout import qiskit_rank_holdout29b_code_preserving_twirl_shots as b29  # noqa: E402

OUTPUT = PROJECT_ROOT / "results" / "feasibility_e3_density_matrix_2026-12-01.json"
QUBITS = design.SYSTEM + design.CLOCK
TRAJECTORY_SHOTS = 64
TRAJECTORY_SEED = 2026120900
PHYSICAL_CORES = psutil.cpu_count(logical=False)


def density_bytes(qubits: int, precision: str) -> int:
    return (4 ** qubits) * (16 if precision == "double" else 8)


def probe(qubits: int, precision: str) -> dict:
    circuit = QuantumCircuit(qubits)
    circuit.h(0)
    for bit in range(1, qubits):
        circuit.cx(bit - 1, bit)
    circuit.measure_all()
    simulator = AerSimulator(method="density_matrix", precision=precision)
    start = time.perf_counter()
    try:
        result = simulator.run(circuit, shots=1, seed_simulator=1).result()
        success, status = bool(result.success), str(result.status)
        if not success:
            status = str(result.results[0].status)
        metadata = result.metadata
    except Exception as error:  # Aer may raise instead of returning a failed result
        success, status, metadata = False, f"{type(error).__name__}: {error}", {}
    return {"qubits": qubits, "precision": precision, "success": success,
            "status": status, "seconds": round(time.perf_counter() - start, 3),
            "required_MiB": density_bytes(qubits, precision) // (1 << 20),
            "aer_max_memory_mb": metadata.get("max_memory_mb")}


def trajectory_cost() -> dict:
    """Per-shot time of noisy statevector trajectories on one 29b circuit."""
    joint, reference = extension.joint_preparation(design.N, design.CUTOFF)
    readout = design.inverse_readout(reference)
    _, source, return_ = design.CLASSES[0][1:]
    angles = next(iter(graph.settings(design.N)))[3]
    circuit = design.readout_circuit(joint, readout, source, return_, angles, 1, b29.ANGLE)
    circuit.measure_all()
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(
        amplitude_damping_error(0.01).compose(depolarizing_error(0.01, 1)), ["x", "h"])
    rows = {}
    for label, model in (("noiseless_sampling", None), ("noisy_trajectories", noise)):
        simulator = AerSimulator(method="statevector", noise_model=model,
                                 max_parallel_threads=1, max_parallel_experiments=1,
                                 max_parallel_shots=1)
        simulator.run(circuit, shots=1, seed_simulator=TRAJECTORY_SEED).result()  # warm up
        shots = TRAJECTORY_SHOTS if model is not None else 1 << 16
        start = time.perf_counter()
        result = simulator.run(circuit, shots=shots, seed_simulator=TRAJECTORY_SEED).result()
        seconds = time.perf_counter() - start
        if not result.success:
            raise RuntimeError(result.status)
        rows[label] = {"shots": shots, "seconds": round(seconds, 3),
                       "microseconds_per_shot": round(1e6 * seconds / shots, 2),
                       "measure_sampling": bool(result.results[0].metadata.get(
                           "measure_sampling", False))}
    per_shot = rows["noisy_trajectories"]["microseconds_per_shot"] * 1e-6
    total = b29.TOTAL_PREPARATIONS * per_shot
    return {"circuit": {"qubits": circuit.num_qubits, "class": design.CLASSES[0][0],
                        "sign": 1, "angle": b29.ANGLE, "operations": dict(circuit.count_ops())},
            "noise_for_timing_only": "amplitude damping 0.01 then depolarizing 0.01 after every x and h",
            "single_thread": rows,
            "budget_29b_preparations": b29.TOTAL_PREPARATIONS,
            "noisy_budget_days_single_core": round(total / 86400, 1),
            "noisy_budget_days_all_physical_cores": round(total / 86400 / PHYSICAL_CORES, 1)}


def main() -> None:
    memory = psutil.virtual_memory()
    requirement = {str(q): {"double_GiB": round(density_bytes(q, "double") / 2 ** 30, 2),
                            "single_GiB": round(density_bytes(q, "single") / 2 ** 30, 2)}
                   for q in range(12, QUBITS + 1)}
    probes = [probe(13, "double"), probe(14, "double"),
              probe(QUBITS, "double"), probe(QUBITS, "single")]
    for row in probes:
        print(json.dumps(row), flush=True)
    trajectories = trajectory_cost()
    print(json.dumps(trajectories["single_thread"]), flush=True)
    full_fits = any(row["success"] for row in probes if row["qubits"] == QUBITS)
    output = {
        "note": "Feasibility check, not a preregistered experiment.",
        "machine": {"processor": platform.processor(), "physical_cores": PHYSICAL_CORES,
                    "logical_cores": os.cpu_count(),
                    "total_memory_GiB": round(memory.total / 2 ** 30, 2),
                    "available_memory_GiB_at_run": round(memory.available / 2 ** 30, 2)},
        "circuit_qubits": QUBITS,
        "density_matrix_memory": requirement,
        "aer_probes": probes,
        "trajectory_alternative": trajectories,
        "full_density_matrix_feasible": full_fits,
        "decision": "proceed" if full_fits else "defer E3 until a machine can hold the 16-qubit density matrix",
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("machine", "full_density_matrix_feasible", "decision")},
                     indent=2))


if __name__ == "__main__":
    main()
