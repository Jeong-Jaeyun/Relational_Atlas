"""Stage 31a: detector dependence of readout leakage and of the twirl law (exact).

Frozen in notes/research_protocol31a_detector_parity_2026-12-01.md, committed
before this module.  The stage-27b cutoff-one circuit is evolved exactly in
numpy up to the system readout.  Two readout unitaries are compared: D0, the
stage-27b ``StatePreparation(reference).inverse()``, and D1, a product of
two-level rotations that fixes every word outside the reference support.
Classical readout confusion acts on the 256-outcome distribution.  Synthetic
rank-one effects test the general parity and sector rules.  Aer statevector
runs of the D1 circuits check the numpy model.  Criteria are recorded with
observed values; failures are reported, not raised.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Operator
from qiskit_aer import AerSimulator
from qiskit_aer.library import SetStatevector

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design
from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as stage27b
from relational_atlas_i01.holdout import qiskit_rank_holdout28a_noisy_twirl as stage28a
from relational_atlas_i01.holdout.qiskit_rank_holdout29a_code_preserving_design import (
    inverse_readout)
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol31a_detector_parity_2026-12-01.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout31a_detector_parity.json"
N, LABELS = design.N, design.LABELS
SYSTEM = 2 * N
CLOCK = design.model15.clock_qubits(N)
TOTAL = SYSTEM + CLOCK
ANGLE = stage27b.ANGLE
SIGN_PAIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
CONDITIONS = ("plus", "minus", "twirl", "twirl_both")
CLASSES = design.CLASSES
SYNTHETIC_KINDS = ("E_sector", "E_parity", "E_generic")
SYNTHETIC_SEED = 2026123100
DRAWS = 5
IMPLEMENTATION_TOLERANCE = 1e-12
ZERO = 1e-14
BREAK_MIN = 1e-8
LAMBDA_TARGET = 20.0
BUDGET_EXPONENTS = tuple(range(20, 31))
SELECTED_CHANNEL = "RO_0.03"

# Per-bit probability of reading 0, given the true bit (0, 1).
_IDEAL_BIT = (1.0, 0.0)


def _symmetric(p: float) -> tuple[float, float]:
    return (1 - p, p)


CHANNELS = {
    "ideal": (_IDEAL_BIT,) * TOTAL,
    "RO_0.01": (_symmetric(0.01),) * TOTAL,
    "RO_0.03": (_symmetric(0.03),) * TOTAL,
    "RO_0.10": (_symmetric(0.10),) * TOTAL,
    "RO_asym": ((0.98, 0.05),) * TOTAL,
    "RO_system": (_symmetric(0.03),) * SYSTEM + (_IDEAL_BIT,) * CLOCK,
    "RO_clock": (_IDEAL_BIT,) * SYSTEM + (_symmetric(0.03),) * CLOCK,
}
PARITY_CHANNELS_D1 = ("RO_0.01", "RO_0.03", "RO_0.10", "RO_asym")


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def readouts() -> tuple[np.ndarray, np.ndarray, dict[str, QuantumCircuit]]:
    """Joint state, reference, and the D0 and D1 system readout circuits."""
    joint, reference = design.cutoff_one_joint()
    d0 = QuantumCircuit(SYSTEM)
    d0.append(StatePreparation(reference).inverse(), range(SYSTEM))
    d1 = inverse_readout(reference, system=SYSTEM)
    return joint, reference, {"D0": d0, "D1": d1}


def accept_weights(channel: tuple, bits: range | None = None) -> np.ndarray:
    """Probability that outcome word x is read as zero on the given bits."""
    bits = range(TOTAL) if bits is None else bits
    words = np.arange(1 << TOTAL)
    weights = np.ones(len(words))
    for bit in bits:
        zero_given = np.asarray(channel[bit])
        weights *= zero_given[(words >> bit) & 1]
    return weights


def pre_readout_states(joint: np.ndarray) -> np.ndarray:
    """States after the return pulse and clock Hadamards.

    Shape (classes, sign pairs, block, axis, label, clock word, system word).
    """
    hadamard = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    clock_h = hadamard
    for _ in range(CLOCK - 1):
        clock_h = np.kron(clock_h, hadamard)
    states = np.zeros((len(CLASSES), len(SIGN_PAIRS), 2, N, LABELS,
                       1 << CLOCK, 1 << SYSTEM), dtype=complex)
    tiles = 1 << CLOCK
    for class_index, (_, source, return_) in enumerate(CLASSES):
        for pair_index, (sign_a, sign_b) in enumerate(SIGN_PAIRS):
            for block, axis, label, angles in design.cutoff_one_settings():
                phases = np.tile(design.sector.phase_diagonal(N, angles), tiles)
                state = design.rx_state(joint, source, sign_a * ANGLE)
                state = design.rx_state(phases * state, return_, -sign_b * ANGLE)
                states[class_index, pair_index, block, axis, label] = (
                    clock_h @ state.reshape(tiles, 1 << SYSTEM))
    return states


def outcome_distributions(states: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """Exact 256-outcome probabilities after the system readout unitary."""
    final = states @ unitary.T
    return (np.abs(final) ** 2).reshape(*states.shape[:-2], 1 << TOTAL)


def joint_probability(distributions: np.ndarray, channel: tuple) -> np.ndarray:
    return distributions @ accept_weights(channel)


def clock_probability(distributions: np.ndarray, channel: tuple) -> np.ndarray:
    return distributions @ accept_weights(channel, range(SYSTEM, TOTAL))


def conditions(by_pair: np.ndarray) -> dict:
    """by_pair: (sign pairs, block, axis, label) for one class."""
    plus, minus = by_pair[0], by_pair[1]
    return {"plus": plus, "minus": minus, "twirl": (plus + minus) / 2,
            "twirl_both": by_pair.mean(axis=0)}


def contrasts(probabilities: np.ndarray) -> dict:
    """probabilities: (classes, sign pairs, block, axis, label)."""
    return {name: {condition: family.exact_contrast(values)[0]
                   for condition, values in conditions(probabilities[index]).items()}
            for index, (name, _, _) in enumerate(CLASSES)}


def sign_odd(probabilities: np.ndarray) -> float:
    """max |p(sa, sb) - p(-sa, -sb)| over the grid and classes."""
    return float(max(np.max(np.abs(probabilities[:, 0] - probabilities[:, 3])),
                     np.max(np.abs(probabilities[:, 1] - probabilities[:, 2]))))


def twirl_gap(table: dict) -> float:
    return float(max(np.max(np.abs(table[name]["twirl"] - table[name]["twirl_both"]))
                     for name, _, _ in CLASSES))


def conjugate_max(table: dict) -> float:
    return float(max(np.max(np.abs(table["conjugate_partner"][condition]))
                     for condition in CONDITIONS))


def synthetic_vector(kind: str, draw: int) -> np.ndarray:
    rng = np.random.default_rng(SYNTHETIC_SEED + 100 * SYNTHETIC_KINDS.index(kind) + draw)
    words = np.arange(1 << SYSTEM)
    if kind == "E_sector":
        _, reference = design.cutoff_one_joint()
        allowed = np.abs(reference) > 0
    elif kind == "E_parity":
        allowed = np.array([int(w).bit_count() % 2 == 0 for w in words])
    elif kind == "E_generic":
        allowed = np.ones(len(words), dtype=bool)
    else:
        raise ValueError(kind)
    mask = np.broadcast_to(allowed, (1 << CLOCK, 1 << SYSTEM))
    vector = (rng.standard_normal(mask.shape) + 1j * rng.standard_normal(mask.shape)) * mask
    return vector / np.linalg.norm(vector)


def synthetic_probability(states: np.ndarray, vector: np.ndarray) -> np.ndarray:
    overlap = np.einsum("cs,...cs->...", vector.conj(), states)
    return np.abs(overlap) ** 2


def single_lambda(probability: np.ndarray, shots_per_label: int) -> float:
    delta, variance = family.exact_contrast(probability, shots_per_label)
    return float(np.sum(delta ** 2 / variance))


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def parity_operator() -> np.ndarray:
    words = np.arange(1 << SYSTEM)
    return np.diag([(-1.0) ** int(w).bit_count() for w in words])


def aer_d1(joint: np.ndarray, readout: QuantumCircuit, workers: int) -> np.ndarray:
    simulator = AerSimulator(method="statevector", max_parallel_threads=workers,
                             max_parallel_experiments=workers)
    circuits = []
    for _, source, return_ in CLASSES:
        for sign_a, sign_b in SIGN_PAIRS:
            for _, _, _, angles in design.cutoff_one_settings():
                circuit = QuantumCircuit(TOTAL)
                circuit.append(SetStatevector(joint), circuit.qubits)
                circuit.rx(sign_a * ANGLE, source)
                for axis in range(N):
                    circuit.rz(float(angles[axis]), 2 * axis)
                    circuit.rz(-float(angles[axis]), 2 * axis + 1)
                circuit.rx(-sign_b * ANGLE, return_)
                for bit in range(CLOCK):
                    circuit.h(SYSTEM + bit)
                circuit.compose(readout, qubits=range(SYSTEM), inplace=True)
                circuit.save_probabilities()
                circuits.append(circuit)
    result = simulator.run(circuits, shots=1).result()
    if not result.success:
        raise RuntimeError(result.status)
    values = np.array([result.data(i)["probabilities"] for i in range(len(circuits))])
    return values.reshape(len(CLASSES), len(SIGN_PAIRS), 2, N, LABELS, 1 << TOTAL)


def _criterion(rule: str, observed, threshold: float, passed: bool) -> dict:
    return {"rule": rule, "observed": observed, "threshold": threshold, "passed": bool(passed)}


def _max_difference(first: dict, second: dict) -> float:
    return float(max(np.max(np.abs(np.asarray(first[name][condition]) -
                                   np.asarray(second[name][condition])))
                     for name, _, _ in CLASSES for condition in CONDITIONS))


def study(workers: int) -> dict:
    joint, reference, circuits = readouts()
    unitaries = {name: Operator(circuit).data for name, circuit in circuits.items()}
    states = pre_readout_states(joint)
    distributions = {name: outcome_distributions(states, unitary)
                     for name, unitary in unitaries.items()}
    joint_tables = {detector: {channel: joint_probability(distributions[detector], weights)
                               for channel, weights in CHANNELS.items()}
                    for detector in unitaries}
    tables = {detector: {channel: contrasts(values) for channel, values in rows.items()}
              for detector, rows in joint_tables.items()}

    # P1: the numpy D0 pipeline reproduces stage 28a.
    stored = json.loads(stage28a.RESULT.read_text(encoding="utf-8"))["rows"]
    p1 = max(_max_difference(tables["D0"]["ideal"], stored["ideal"]["contrasts"]),
             _max_difference(tables["D0"]["RO_0.03"], stored["RO_0.030"]["contrasts"]))

    # P2: D1 maps the reference to zero, commutes with parity and matches Aer.
    parity = parity_operator()
    target = np.zeros(1 << SYSTEM)
    target[0] = 1.0
    mapped = unitaries["D1"] @ reference
    mapped = mapped * np.exp(-1j * np.angle(mapped[0]))
    d1_reference_error = float(np.linalg.norm(mapped - target))
    commutators = {name: float(np.linalg.norm(u @ parity - parity @ u, 2))
                   for name, u in unitaries.items()}
    aer = aer_d1(joint, circuits["D1"], workers)
    d1_aer_error = float(np.max(np.abs(aer - distributions["D1"])))
    p2 = max(d1_reference_error, commutators["D1"], d1_aer_error)

    # P3: identical zero-error detectors.
    p3 = float(np.max(np.abs(joint_tables["D0"]["ideal"] - joint_tables["D1"]["ideal"])))

    # Synthetic detectors.
    synthetic = {}
    for kind in SYNTHETIC_KINDS:
        rows = []
        for draw in range(DRAWS):
            probability = synthetic_probability(states, synthetic_vector(kind, draw))
            table = contrasts(probability)
            rows.append({"sign_odd": sign_odd(probability), "twirl_gap": twirl_gap(table),
                         "conjugate_max": conjugate_max(table)})
        synthetic[kind] = rows

    detector_rows = {f"{detector}/{channel}": {
        "sign_odd": sign_odd(joint_tables[detector][channel]),
        "twirl_gap": twirl_gap(tables[detector][channel]),
        "conjugate_max": conjugate_max(tables[detector][channel])}
        for detector in unitaries for channel in CHANNELS}

    parity_detectors = ([(f"{k}[{d}]", synthetic[k][d]) for k in ("E_sector", "E_parity")
                         for d in range(DRAWS)] +
                        [(f"D1/{c}", detector_rows[f"D1/{c}"]) for c in PARITY_CHANNELS_D1] +
                        [("D0/RO_clock", detector_rows["D0/RO_clock"])])
    p4 = {name: max(row["sign_odd"], row["twirl_gap"]) for name, row in parity_detectors}
    sector_detectors = ([(f"E_sector[{d}]", synthetic["E_sector"][d]) for d in range(DRAWS)] +
                        [(f"D1/{c}", detector_rows[f"D1/{c}"]) for c in PARITY_CHANNELS_D1] +
                        [("D0/RO_clock", detector_rows["D0/RO_clock"])])
    p5 = {name: row["conjugate_max"] for name, row in sector_detectors}
    breaking = ([(f"E_generic[{d}]", synthetic["E_generic"][d]) for d in range(DRAWS)] +
                [("D0/RO_system", detector_rows["D0/RO_system"])])
    p6 = {name: row["sign_odd"] for name, row in breaking}

    criteria = {
        "P1": _criterion("numpy D0 vs stored 28a contrasts (ideal, RO_0.030), max abs",
                         p1, IMPLEMENTATION_TOLERANCE, p1 <= IMPLEMENTATION_TOLERANCE),
        "P2": _criterion("D1: |V1 ref - 0|, ||[V1, parity]||, Aer vs numpy; max",
                         {"reference": d1_reference_error, "commutator": commutators["D1"],
                          "aer": d1_aer_error}, IMPLEMENTATION_TOLERANCE,
                         p2 <= IMPLEMENTATION_TOLERANCE),
        "P3": _criterion("ideal joint probability D0 vs D1, max abs", p3,
                         IMPLEMENTATION_TOLERANCE, p3 <= IMPLEMENTATION_TOLERANCE),
        "P4": _criterion("parity-commuting detectors: max(sign-odd, twirl gap)", p4, ZERO,
                         max(p4.values()) <= ZERO),
        "P5": _criterion("sector detectors: conjugate max |Delta|", p5, ZERO,
                         max(p5.values()) <= ZERO),
        "P6": _criterion("parity-breaking detectors: sign-odd >= threshold", p6, BREAK_MIN,
                         min(p6.values()) >= BREAK_MIN),
    }
    passed = all(row["passed"] for row in criteria.values())

    # Exploratory.
    conjugate_index = [name for name, _, _ in CLASSES].index("conjugate_partner")
    leak = {}
    for detector in unitaries:
        for channel in ("RO_0.01", "RO_0.03", "RO_0.10", "RO_system", "RO_asym"):
            table = tables[detector][channel]["conjugate_partner"]
            twirl = conditions(joint_tables[detector][channel][conjugate_index])["twirl"]
            leak[f"{detector}/{channel}"] = {
                "conjugate_twirl_max": float(np.max(np.abs(table["twirl"]))),
                "conjugate_twirl_both_max": float(np.max(np.abs(table["twirl_both"]))),
                "conjugate_twirl_lambda_2^20": single_lambda(twirl, 1 << 20)}
    words = np.arange(1 << TOTAL)
    weight_split = {}
    for weight in range(1, TOTAL + 1):
        mask = np.array([int(w).bit_count() == weight for w in words])
        part = distributions["D0"] @ (accept_weights(CHANNELS["RO_0.03"]) * mask)
        table = contrasts(part)
        weight_split[str(weight)] = float(np.max(np.abs(
            table["conjugate_partner"]["twirl"] - table["conjugate_partner"]["twirl_both"])))

    budget = []
    selected = None
    for detector in unitaries:
        twirl = conditions(joint_tables[detector][SELECTED_CHANNEL][conjugate_index])["twirl"]
        for exponent in BUDGET_EXPONENTS:
            value = single_lambda(twirl, 1 << exponent)
            budget.append({"detector": detector, "shots_per_label_exponent": exponent,
                           "conjugate_twirl_lambda": value})
            if detector == "D0" and selected is None and value >= LAMBDA_TARGET:
                selected = exponent
    stage31b = {"runs": bool(passed and selected is not None),
                "channel": SELECTED_CHANNEL,
                "shots_per_label_exponent": selected if passed else None}

    exact = {detector: {channel: {
        "joint": joint_tables[detector][channel].tolist(),
        "clock": clock_probability(distributions[detector], CHANNELS[channel]).tolist()}
        for channel in ("ideal", SELECTED_CHANNEL)} for detector in unitaries}
    return {
        "criteria": criteria,
        "all_preregistered_checks_passed": passed,
        "stage31b": stage31b,
        "exploratory": {
            "parity_commutator_norm": commutators,
            "detector_rows": detector_rows,
            "synthetic": synthetic,
            "leak": leak,
            "D0_RO_0.03_conjugate_twirl_gap_by_flip_weight": weight_split,
            "budget_scan": budget,
        },
        "contrasts": {detector: {channel: {name: {c: v.tolist() for c, v in rows.items()}
                                           for name, rows in table.items()}
                                 for channel, table in by_channel.items()}
                      for detector, by_channel in tables.items()},
        "exact_probabilities": exact,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = study(args.workers)
    output = {"protocol": PROTOCOL,
              "parameters": {"n": N, "labels": LABELS, "angle": ANGLE,
                             "sign_pairs": SIGN_PAIRS, "classes": CLASSES,
                             "channels": {k: [list(b) for b in v] for k, v in CHANNELS.items()},
                             "synthetic_seed": SYNTHETIC_SEED, "draws": DRAWS,
                             "sign_pair_order": "(sa, sb) as listed; probabilities index "
                                                "[class, pair, block, axis, label]"},
              **output}
    RESULT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": {k: {"observed": v["observed"], "passed": v["passed"]}
                                   for k, v in output["criteria"].items()},
                      "all_preregistered_checks_passed": output["all_preregistered_checks_passed"],
                      "stage31b": output["stage31b"]}, indent=2))


if __name__ == "__main__":
    main()
