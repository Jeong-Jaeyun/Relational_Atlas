"""Stage 34 (E5): the code-preserving circuit at n = 4 and at cutoff 3 (exact).

Frozen in notes/research_protocol34_code_preserving_extension_2026-12-01.md,
committed before this module.  Configurations A (n=4, cutoff 2, 21 qubits)
and B (n=3, cutoff 3, 23 qubits), with the stage-29 circuit (n=3, cutoff 2)
as control.  Checks path counts, agreement of the stage-32 partial-flip
amplitude with the stage-26 sparse terms, Aer statevector spot checks and
the stage-32 consequences; records Lambda scouting without criteria.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit_aer import AerSimulator
from qiskit_aer.library import SetStatevector

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout15_dimension_transfer as model15
from relational_atlas_i01.holdout import qiskit_rank_holdout24_charge_graph as graph
from relational_atlas_i01.holdout import qiskit_rank_holdout25_invalid_extension as extension
from relational_atlas_i01.holdout import qiskit_rank_holdout26_physical_access as physical
from relational_atlas_i01.holdout import qiskit_rank_holdout32_unified_amplitude as unified
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol34_code_preserving_extension_2026-12-01.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout34_code_preserving_extension.json"
CONFIGURATIONS = {"A": (4, 2), "B": (3, 3), "control": (3, 2)}
PREREGISTERED = ("A", "B")
EXPECTED_PATHS = {"A": (37, 0, 8, 10), "B": (13, 0, 2, 2)}
CHECK_ANGLES = (0.83, 2.0)
AER_ANGLE = 2.0
SCOUT_ANGLES = (1.2, math.pi / 2, 2.0, 2.4)
SCOUT_BUDGET = 1 << 20
SIGN_PAIRS = unified.SIGN_PAIRS
POSITIVE = (("S1", 0, "minus"), ("S2", 2, "minus"), ("S3", 3, "minus"),
            ("W1", 0, "twirl"), ("W2", 2, "twirl"), ("W3", 3, "twirl"))
TOLERANCES = {"E2": 1e-15, "E3": 1e-12, "E3_invalid": 1e-12, "E4_odd": 1e-15,
              "E4_sign": 1e-16, "E4_contrast": 1e-17}


def encoding(n: int, cutoff: int, angle: float) -> unified.Encoding:
    prepared, reference, _, _ = graph.weights_and_vectors(n, cutoff)
    settings = tuple((b, a, l, extension.phase_diagonal(n, cutoff, angles, "additive"))
                     for b, a, l, angles in graph.settings(n))
    return unified.Encoding(f"n{n}_c{cutoff}", prepared, reference, graph.clock_bits(n, cutoff),
                            settings, tuple(extension.classes(cutoff)),
                            unified.code_active(cutoff), angle, SCOUT_BUDGET)


def contrast(probability: np.ndarray, shots_per_label: int = SCOUT_BUDGET
             ) -> tuple[np.ndarray, np.ndarray]:
    """Label-pooled contrast and variance with skewed weights for L labels."""
    labels = probability.shape[-1]
    weights = model15.frozen_label_weights(labels)
    shots = shots_per_label * labels * weights
    delta = (probability[1] - probability[0]) @ weights
    variance = ((probability[1] * (1 - probability[1]) +
                 probability[0] * (1 - probability[0])) / shots) @ (weights * weights)
    return delta, variance


def sparse_grid(enc: unified.Encoding, n: int, cutoff: int, angle: float, sign: int) -> np.ndarray:
    s2 = math.sin(angle / 2) ** 2
    values = np.zeros((len(enc.classes), *unified.grid_shape(enc)))
    for k, (_, source, return_) in enumerate(enc.classes):
        for block, axis, label, phases in enc.settings:
            _, terms = physical.analytic_probability(enc.prepared, enc.reference, phases, source,
                                                     return_, cutoff, enc.clock, angle)
            values[k, block, axis, label] = abs(terms["diagonal"] + sign * s2 *
                                                terms["transfer"]) ** 2
    return values / (1 << enc.clock)


def aer_spot_check(n: int, cutoff: int, enc: unified.Encoding, workers: int) -> dict:
    joint, reference = extension.joint_preparation(n, cutoff)
    system = 2 * cutoff * n
    clock = graph.clock_bits(n, cutoff)
    valid = physical.valid_code_indices(n, cutoff)
    simulator = AerSimulator(method="statevector", max_parallel_threads=workers)
    settings = [row for row in graph.settings(n) if row[1] == 0 and row[2] == 0]
    joint_error = invalid = 0.0
    started = time.time()
    for k, (_, source, return_) in enumerate(enc.classes):
        for sign in (1, -1):
            expected = unified.direct_grid(enc, AER_ANGLE, 1, sign)[k]
            for block, axis, label, angles in settings:
                circuit = QuantumCircuit(system + clock)
                circuit.append(SetStatevector(joint), circuit.qubits)
                physical.code_preserving_rx(circuit, source, cutoff, AER_ANGLE)
                circuit.save_statevector(label="after_source")
                levels = np.arange(1 << clock)
                circuit.append(DiagonalGate(np.exp(1j * graph.TAU * (
                    levels + 0.37 * levels * levels / n))), range(system, system + clock))
                circuit.append(DiagonalGate(extension.phase_diagonal(
                    n, cutoff, angles, "additive")), range(system))
                physical.code_preserving_rx(circuit, return_, cutoff, -sign * AER_ANGLE)
                for bit in range(clock):
                    circuit.h(system + bit)
                circuit.save_statevector(label="final")
                result = simulator.run(circuit, shots=1).result()
                if not result.success:
                    raise RuntimeError(result.status)
                data = result.data(0)
                final = np.asarray(data["final"]).reshape(1 << clock, 1 << system)
                probability = abs(np.vdot(reference, final[0])) ** 2
                joint_error = max(joint_error,
                                  abs(probability - expected[block, axis, label]))
                invalid = max(invalid, physical.invalid_mass(
                    np.asarray(data["after_source"]), valid, system))
    return {"circuits": 2 * len(enc.classes) * len(settings), "max_abs_joint_error": joint_error,
            "max_invalid_mass_after_source": invalid, "seconds": round(time.time() - started, 1),
            "statevector_MiB": (1 << (system + clock)) * 16 / 2 ** 20}


def consequence_checks(enc: unified.Encoding, angle: float) -> dict:
    s = math.sin(angle / 2)
    c = math.cos(angle / 2)
    pieces = unified.terms(enc, angle)
    grids = {pair: unified.direct_grid(enc, angle, *pair) for pair in SIGN_PAIRS}
    odd = max(float(np.max(np.abs(pieces[key]))) for key in ("odd_source", "odd_return"))
    sign = float(max(np.max(np.abs(grids[(1, 1)] - grids[(-1, -1)])),
                     np.max(np.abs(grids[(1, -1)] - grids[(-1, 1)]))))
    a_d = pieces["C0"] + (c - 1) * pieces["C1"] + (c - 1) ** 2 * pieces["C2"]
    clock = 1 << enc.clock
    diagonal = max(float(np.max(np.abs(contrast(np.abs(a_d[k]) ** 2 / clock)[0])))
                   for k in range(len(enc.classes)))
    conjugate = max(float(np.max(np.abs(contrast(grids[pair][1])[0]))) for pair in SIGN_PAIRS)
    twirl = (grids[(1, 1)] + grids[(1, -1)]) / 2
    twirl_law = max(float(np.max(np.abs(
        contrast(twirl[k])[0] - contrast(s ** 4 * np.abs(pieces["AG"][k]) ** 2 / clock)[0])))
        for k in range(len(enc.classes)))
    return {"odd_terms": odd, "sign_dependence": sign, "diagonal_contrast": diagonal,
            "conjugate_contrast": conjugate, "twirl_law": twirl_law}


def scout(enc: unified.Encoding) -> dict:
    rows = []
    for angle in SCOUT_ANGLES:
        plus = unified.direct_grid(enc, angle, 1, 1)
        minus = unified.direct_grid(enc, angle, 1, -1)
        conditions = {"plus": plus, "minus": minus, "twirl": (plus + minus) / 2}
        moments = {(k, name): contrast(values[k])
                   for name, values in conditions.items() for k in range(len(enc.classes))}
        lambdas = {}
        for test, k, other in POSITIVE:
            delta_p, var_p = moments[(k, "plus")]
            delta_o, var_o = moments[(k, other)]
            lambdas[test] = float(np.sum((delta_p - delta_o) ** 2 / (var_p + var_o)))
        weakest = min(lambdas.values())
        exponent = 20 + max(0, math.ceil(math.log2(20 / weakest))) if weakest > 0 else None
        rows.append({
            "angle": angle, "positive_lambda_at_2^20": lambdas,
            "min_W_lambda_at_2^20": min(lambdas[t] for t in ("W1", "W2", "W3")),
            "smallest_exponent_all_positive_ge_20": exponent if exponent and exponent <= 30 else None,
            "max_abs_contrast": {
                name: {cls: float(np.max(np.abs(moments[(k, name)][0])))
                       for k, (cls, _, _) in enumerate(enc.classes)}
                for name in conditions}})
    return {"rows": rows, "acceptance": 1 / (1 << enc.clock),
            "joint_probability_range": [float(plus.min()), float(plus.max())]}


def study(workers: int) -> dict:
    output = {"configurations": {}, "criteria": {}}
    for name, (n, cutoff) in CONFIGURATIONS.items():
        started = time.time()
        enc = encoding(n, cutoff, AER_ANGLE)
        size = len(enc.prepared)
        indices, _ = graph.support(n, cutoff)
        paths = unified.path_counts(indices, indices, size, enc.classes,
                                    unified.code_active(cutoff))
        enumerated, _ = physical.enumerate_counts(n, cutoff)
        row = {"n": n, "cutoff": cutoff, "qubits": 2 * cutoff * n + enc.clock,
               "support": int(len(indices)),
               "paths": {"partial_flip": paths,
                         "formula": list(physical.predicted_counts(n, cutoff)),
                         "enumeration": [enumerated[c] for c, _, _ in enc.classes]}}
        if name in PREREGISTERED:
            sparse_error = 0.0
            for angle in CHECK_ANGLES:
                for sign in (1, -1):
                    sparse_error = max(sparse_error, float(np.max(np.abs(
                        unified.direct_grid(enc, angle, 1, sign) -
                        sparse_grid(enc, n, cutoff, angle, sign)))))
            row["sparse_vs_partial_flip"] = sparse_error
            row["aer"] = aer_spot_check(n, cutoff, enc, workers)
            row["consequences"] = {f"{angle:.2f}": consequence_checks(enc, angle)
                                   for angle in CHECK_ANGLES}
        row["scouting"] = scout(enc)
        row["seconds"] = round(time.time() - started, 1)
        output["configurations"][name] = row
        print(f"completed {name} ({row['seconds']} s)", flush=True)

    rows = output["configurations"]
    e1 = {name: rows[name]["paths"] for name in PREREGISTERED}
    e1_pass = all(rows[name]["paths"]["partial_flip"] == list(EXPECTED_PATHS[name]) ==
                  rows[name]["paths"]["formula"] == rows[name]["paths"]["enumeration"]
                  for name in PREREGISTERED)
    e2 = {name: rows[name]["sparse_vs_partial_flip"] for name in PREREGISTERED}
    e3 = {name: {k: rows[name]["aer"][k] for k in ("max_abs_joint_error",
                                                   "max_invalid_mass_after_source")}
          for name in PREREGISTERED}
    e4 = {name: rows[name]["consequences"] for name in PREREGISTERED}

    def e4_ok(values: dict) -> bool:
        return (values["odd_terms"] <= TOLERANCES["E4_odd"] and
                values["sign_dependence"] <= TOLERANCES["E4_sign"] and
                max(values["diagonal_contrast"], values["conjugate_contrast"],
                    values["twirl_law"]) <= TOLERANCES["E4_contrast"])

    output["criteria"] = {
        "E1": {"observed": e1, "passed": bool(e1_pass)},
        "E2": {"observed": e2, "threshold": TOLERANCES["E2"],
               "passed": bool(max(e2.values()) <= TOLERANCES["E2"])},
        "E3": {"observed": e3, "threshold": TOLERANCES["E3"],
               "passed": bool(all(v["max_abs_joint_error"] <= TOLERANCES["E3"] and
                                  v["max_invalid_mass_after_source"] <= TOLERANCES["E3_invalid"]
                                  for v in e3.values()))},
        "E4": {"observed": e4, "passed": bool(all(e4_ok(v) for by_angle in e4.values()
                                                  for v in by_angle.values()))},
    }
    output["all_preregistered_checks_passed"] = all(c["passed"]
                                                    for c in output["criteria"].values())
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = {"protocol": PROTOCOL, "tolerances": TOLERANCES, **study(args.workers)}
    RESULT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": {k: {"passed": v["passed"]} for k, v in
                                   output["criteria"].items()},
                      "all_preregistered_checks_passed": output["all_preregistered_checks_passed"]},
                     indent=2))
    for name, row in output["configurations"].items():
        print(name, [(round(r["angle"], 3), round(r["min_W_lambda_at_2^20"], 3),
                      r["smallest_exponent_all_positive_ge_20"])
                     for r in row["scouting"]["rows"]])


if __name__ == "__main__":
    main()
