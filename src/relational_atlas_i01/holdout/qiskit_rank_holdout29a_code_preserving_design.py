"""Stage 29a: freeze the cutoff-two design and audit its multinomial sampler."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import RYGate
from qiskit_aer import AerSimulator
from scipy.stats import chi2

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout24_charge_graph as graph
from relational_atlas_i01.holdout import qiskit_rank_holdout25_invalid_extension as extension
from relational_atlas_i01.holdout import qiskit_rank_holdout26_physical_access as physical
from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design
from relational_atlas_i01.holdout._parallel_shots import run_jobs
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol29a_code_preserving_design_2026-11-30.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout29a_code_preserving_design.json"
N, CUTOFF = graph.N, graph.CUTOFF
SYSTEM = 2 * CUTOFF * N
CLOCK = graph.clock_bits(N, CUTOFF)
CLOCK_ACCEPTANCE = 1 / (1 << CLOCK)
SHAPE = (2, N, 2 * N + 1)
CLASSES = tuple((name, physical_name, source, return_)
                for (name, _, _), (physical_name, source, return_)
                in zip(family.CLASSES, extension.classes(CUTOFF), strict=True))
SIGNS = (1, -1)
ANGLES = (1.2, math.pi / 2, 2.0, 2.4)
BUDGETS = tuple(1 << exponent for exponent in range(20, 25))
TOLERANCE = 1e-11
NULL_LAMBDA_LIMIT = 1e-4
MIN_POSITIVE_LAMBDA = 20
PILOT_SHOTS = 1 << 16
PILOT_AER_SEED = 202612010
PILOT_MULTINOMIAL_SEED = 202612100
PILOT_LEVEL = 0.01
EVENTS = ("joint", "clock_without_joint", "clock_rejected")


def sparse_model(angle: float) -> tuple[dict, dict]:
    prepared, reference, _, _ = graph.weights_and_vectors(N, CUTOFF)
    phase_grid = [(block, axis, label, extension.phase_diagonal(N, CUTOFF, angles, "additive"))
                  for block, axis, label, angles in graph.settings(N)]
    s2 = math.sin(angle / 2) ** 2
    signed, law = {}, {}
    for name, _, source, return_ in CLASSES:
        values = np.zeros((len(SIGNS), *SHAPE))
        interference, transfer_squared = np.zeros(SHAPE), np.zeros(SHAPE)
        for block, axis, label, phases in phase_grid:
            _, terms = physical.analytic_probability(
                prepared, reference, phases, source, return_, CUTOFF, CLOCK, angle)
            direct, transfer = terms["diagonal"], s2 * terms["transfer"]
            cell = block, axis, label
            for index, sign in enumerate(SIGNS):
                values[index][cell] = abs(direct + sign * transfer) ** 2 * CLOCK_ACCEPTANCE
            interference[cell] = 2 * (direct.conjugate() * transfer).real * CLOCK_ACCEPTANCE
            transfer_squared[cell] = abs(transfer) ** 2 * CLOCK_ACCEPTANCE
        signed[name] = values
        law[name] = {"interference": interference, "transfer_squared": transfer_squared}
    return signed, law


def condition_probabilities(signed: dict) -> dict:
    return {name: {"plus": table[0], "minus": table[1], "twirl": table.mean(axis=0)}
            for name, table in signed.items()}


def noncentralities(probabilities: dict, shots_per_label: int) -> dict:
    moments = {name: {condition: family.exact_contrast(prob, shots_per_label)
                      for condition, prob in table.items()}
               for name, table in probabilities.items()}
    positive, null = {}, {}
    for test, name, first, second in family.POSITIVE:
        first_delta, first_var = moments[name][first]
        second_delta, second_var = moments[name][second]
        positive[test] = float(np.sum((first_delta - second_delta) ** 2 /
                                      (first_var + second_var)))
    for test, name, condition in family.NULLS:
        delta, variance = moments[name][condition]
        null[test] = float(np.sum(delta ** 2 / variance))
    return {"positive": positive, "null": null}


def choose_design() -> tuple[dict, dict, dict]:
    models = {angle: sparse_model(angle) for angle in ANGLES}
    scan = []
    for angle, (signed, _) in models.items():
        lambdas = noncentralities(condition_probabilities(signed), BUDGETS[0])["positive"]
        scan.append({"angle": angle, "positive_lambda": lambdas,
                     "min_W_lambda": min(lambdas[test] for test in ("W1", "W2", "W3"))})
    angle = max(scan, key=lambda row: row["min_W_lambda"])["angle"]
    signed, law = models[angle]
    probabilities = condition_probabilities(signed)
    budgets = [{"shots_per_label": budget, **noncentralities(probabilities, budget)}
               for budget in BUDGETS]
    selected = next((row for row in budgets
                     if min(row["positive"].values()) >= MIN_POSITIVE_LAMBDA), None)
    return {"angle_scan_at_2^20": scan, "angle": angle,
            "budget_scan": budgets, "selected_budget": selected}, signed, law


class AerMultiControlledRY(Gate):
    """Multi-controlled RY that Aer executes natively under the name ``mcry``.

    Aer reads the last qubit as the target and all others as controls on |1>.
    Qiskit's own ``RYGate(theta).control(k)`` (name ``c{k}ry``) is not an Aer
    instruction, and its generic decomposition is what made the original
    readout too slow.  Unlike a bare ``Gate("mcry", ...)`` this class carries
    the standard decomposition as its definition, so the transpiler and other
    simulators can expand it; a test checks that Aer's native ``mcry`` and
    this definition agree.  Aer receives exactly the instruction used for the
    recorded stage-29a run.
    """

    def __init__(self, num_qubits: int, theta: float):
        super().__init__("mcry", num_qubits, [theta])

    def _define(self) -> None:
        definition = QuantumCircuit(self.num_qubits)
        definition.append(RYGate(self.params[0]).control(self.num_qubits - 1),
                          range(self.num_qubits))
        self.definition = definition


def inverse_readout(reference: np.ndarray, system: int = SYSTEM) -> QuantumCircuit:
    """Eliminate the real reference's nonzero words by two-level rotations.

    Each step is an exact two-level rotation between the all-zero word and one
    reference word, so every other computational word is left fixed.  Stage
    31a reuses it on the six-qubit cutoff-one register (``system=6``).
    """
    circuit = QuantumCircuit(system)
    zero_amplitude = float(reference[0].real)
    for index in np.flatnonzero(reference[1:]) + 1:
        occupied = [bit for bit in range(system) if int(index) & (1 << bit)]
        pivot, *others = occupied
        controls = [bit for bit in range(system) if bit != pivot]
        amplitude = float(reference[index].real)
        theta = -2 * math.atan2(amplitude, zero_amplitude)
        # The CNOTs map index to the pivot word and leave zero fixed. The
        # controlled rotation then acts on just this pair of words.
        for bit in others:
            circuit.cx(pivot, bit)
        circuit.x(controls)
        circuit.append(AerMultiControlledRY(system, theta), [*controls, pivot])
        circuit.x(controls)
        for bit in reversed(others):
            circuit.cx(pivot, bit)
        zero_amplitude = math.hypot(zero_amplitude, amplitude)
    return circuit


def readout_circuit(joint, readout, source, return_, angles, sign, angle):
    circuit = design.physical_evolution(joint, source, return_, angles, sign, angle)
    circuit.compose(readout, qubits=range(SYSTEM), inplace=True)
    return circuit


def event_probabilities(joint: np.ndarray, clock: np.ndarray) -> np.ndarray:
    return np.stack((joint, clock - joint, 1 - clock), axis=-1)


def aer_probabilities(angle: float, workers: int, joint, readout) -> dict:
    simulator = AerSimulator(method="statevector", max_parallel_threads=workers,
                             max_parallel_experiments=workers)
    settings = list(graph.settings(N))
    probabilities = {}
    for name, _, source, return_ in CLASSES:
        categories = np.zeros((len(SIGNS), *SHAPE, len(EVENTS)))
        for sign_index, sign in enumerate(SIGNS):
            for start in range(0, len(settings), workers):
                batch = settings[start:start + workers]
                circuits = []
                for _, _, _, angles in batch:
                    circuit = readout_circuit(joint, readout, source, return_, angles, sign, angle)
                    circuit.save_amplitudes_squared(range(1 << SYSTEM), label="clock_zero")
                    circuits.append(circuit)
                result = simulator.run(circuits, shots=1).result()
                if not result.success:
                    raise RuntimeError(result.status)
                for index, (block, axis, label, _) in enumerate(batch):
                    clock_zero = np.asarray(result.data(index)["clock_zero"])
                    categories[sign_index, block, axis, label] = event_probabilities(
                        clock_zero[0], clock_zero.sum())
        probabilities[name] = categories
        print(f"exact Aer completed {name}", flush=True)
    return probabilities


def exact_checks(sparse: dict, law: dict, aer: dict, budget: int) -> tuple[dict, dict]:
    signed = {name: table[..., 0] for name, table in aer.items()}
    probabilities = condition_probabilities(signed)
    weights = family.design_weights(budget)
    contrasts = {name: {condition: design.pooled_contrast(table, weights)
                       for condition, table in conditions.items()}
                 for name, conditions in probabilities.items()}
    ranges = np.asarray(list(aer.values())).reshape(-1, len(EVENTS))
    law_errors, twirl_errors = [], []
    for name in contrasts:
        interference = design.pooled_contrast(law[name]["interference"], weights)
        transfer = design.pooled_contrast(law[name]["transfer_squared"], weights)
        for sign, condition in zip(SIGNS, ("plus", "minus"), strict=True):
            law_errors.append(np.max(abs(contrasts[name][condition] - sign * interference - transfer)))
        twirl_errors.append(np.max(abs(contrasts[name]["twirl"] - transfer)))
    lambdas = noncentralities(probabilities, budget)
    checks = {
        "sparse_aer_max_error": design._criterion(
            "max joint probability error", max(np.max(abs(signed[name] - sparse[name]))
                                               for name in signed), TOLERANCE),
        "clock_max_error": design._criterion(
            "max clock probability error", np.max(abs(ranges[:, :2].sum(axis=1) -
                                                       CLOCK_ACCEPTANCE)), TOLERANCE),
        "strictly_positive_categories": design._criterion(
            "minimum Aer category probability > 0", ranges.min(), 0.0, above=True),
        "signed_law_max_error": design._criterion("max signed contrast error", max(law_errors), TOLERANCE),
        "twirl_law_max_error": design._criterion("max twirl contrast error", max(twirl_errors), TOLERANCE),
        "conjugate_max_contrast": design._criterion(
            "max absolute conjugate contrast", max(np.max(abs(row)) for row in
                                                  contrasts["conjugate_partner"].values()), TOLERANCE),
        "null_lambda_max": design._criterion(
            "max exact null noncentrality", max(lambdas["null"].values()), NULL_LAMBDA_LIMIT),
        "positive_lambda_min": {
            "rule": "min exact positive noncentrality >= 20",
            "observed": min(lambdas["positive"].values()), "threshold": MIN_POSITIVE_LAMBDA,
            "passed": min(lambdas["positive"].values()) >= MIN_POSITIVE_LAMBDA,
        },
    }
    details = {
        "event_ranges": {event: [float(column.min()), float(column.max())]
                         for event, column in zip(EVENTS, ranges.T, strict=True)},
        "joint_probability_ranges": {
            condition: [float(min(table[condition].min() for table in probabilities.values())),
                        float(max(table[condition].max() for table in probabilities.values()))]
            for condition in family.CONDITIONS},
        "noncentralities": lambdas,
        "contrasts": {name: {condition: delta.tolist() for condition, delta in table.items()}
                      for name, table in contrasts.items()},
        "signed_event_probabilities": {name: table.tolist() for name, table in aer.items()},
        "criteria": checks,
    }
    return details, checks


def multinomial_events(shots: int, probabilities: np.ndarray, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(shots, probabilities)


def pilot_statistics(raw: dict, aer: dict, shots_per_cell: int = PILOT_SHOTS) -> dict:
    expected = shots_per_cell * np.concatenate([table.reshape(-1, len(EVENTS))
                                                for table in aer.values()])
    observed = {method: np.concatenate([np.asarray(tables[name]).reshape(-1, len(EVENTS))
                                        for name in aer]) for method, tables in raw.items()}
    pooled_expected = (observed["aer"] + observed["multinomial"]) / 2
    df = expected.shape[0] * (len(EVENTS) - 1)

    def pearson(counts, means) -> float:
        return float(np.sum((counts - means) ** 2 / means, where=means > 0))

    def check(statistic, minimum) -> dict:
        pvalue = float(chi2.sf(statistic, df))
        return {"statistic": statistic, "df": df, "pvalue": pvalue,
                "minimum_expected_count": float(minimum),
                "passed": bool(minimum >= 5 and pvalue > PILOT_LEVEL)}

    with np.errstate(invalid="ignore", divide="ignore"):
        return {"aer_vs_exact": check(pearson(observed["aer"], expected), expected.min()),
                "multinomial_vs_exact": check(pearson(observed["multinomial"], expected), expected.min()),
                "aer_vs_multinomial": check(sum(pearson(o, pooled_expected) for o in observed.values()),
                                            pooled_expected.min())}


def sampler_pilot(angle: float, workers: int, joint, readout, aer: dict, *,
                  shots_per_cell: int = PILOT_SHOTS, aer_seed: int = PILOT_AER_SEED,
                  multinomial_seed: int = PILOT_MULTINOMIAL_SEED) -> dict:
    raw = {"aer": {}, "multinomial": {}}
    settings = list(graph.settings(N))
    for class_index, (name, _, source, return_) in enumerate(CLASSES):
        trials = np.zeros_like(aer[name], dtype=np.int64)
        sampled = np.zeros_like(trials)
        jobs, cells = [], []
        for sign_index, sign in enumerate(SIGNS):
            for block, axis, label, angles in settings:
                cell = sign_index, block, axis, label
                seed_args = (class_index, 0, label, block, axis, sign_index)
                circuit = readout_circuit(joint, readout, source, return_, angles, sign, angle)
                circuit.measure_all()
                jobs.append((circuit, shots_per_cell, family.seed_for(aer_seed, *seed_args),
                             "statevector", None))
                cells.append(cell)
                sampled[cell] = multinomial_events(
                    shots_per_cell, aer[name][cell], family.seed_for(multinomial_seed, *seed_args))
        for cell, (zero, clock) in zip(cells, run_jobs(jobs, workers, clock_bits=CLOCK), strict=True):
            trials[cell] = zero, clock - zero, shots_per_cell - clock
        raw["aer"][name], raw["multinomial"][name] = trials.tolist(), sampled.tolist()
        print(f"sampler pilot completed {name}", flush=True)
    checks = pilot_statistics(raw, aer, shots_per_cell)
    return {"shots_per_signed_cell_per_method": shots_per_cell,
            "simulated_shots_per_method": shots_per_cell * len(CLASSES) * len(SIGNS) * math.prod(SHAPE),
            "aer_seed_base": aer_seed, "multinomial_seed_base": multinomial_seed,
            "pvalue_threshold": PILOT_LEVEL, "raw_category_counts": raw, "criteria": checks,
            "passed": all(check["passed"] for check in checks.values())}


def study(workers: int) -> dict:
    selection, signed, law = choose_design()
    output = {"protocol": PROTOCOL, "selection": selection,
              "parameters": {"n": N, "cutoff": CUTOFF, "system_bits": SYSTEM, "clock_bits": CLOCK,
                             "tau": graph.TAU, "shifts": graph.SHIFTS, "bias": graph.BIAS,
                             "phase_extension": "additive", "classes": CLASSES,
                             "sign_order": SIGNS, "event_order": EVENTS, "workers": workers},
              "exact": None, "pilot": None, "ready_for_29b": False}
    selected = selection["selected_budget"]
    if selected is not None:
        angle, budget = selection["angle"], selected["shots_per_label"]
        output["selection"]["allocation"] = family.allocation(budget).tolist()
        output["selection"]["total_preparations"] = int(len(CLASSES) * len(family.CONDITIONS) *
                                                        family.cell_shots(budget).sum())
        joint, reference = extension.joint_preparation(N, CUTOFF)
        readout = inverse_readout(reference)
        print(f"selected angle {angle:.6g} and {budget:,} shots per label", flush=True)
        aer = aer_probabilities(angle, workers, joint, readout)
        output["exact"], checks = exact_checks(signed, law, aer, budget)
        if all(check["passed"] for check in checks.values()):
            output["pilot"] = sampler_pilot(angle, workers, joint, readout, aer)
            output["ready_for_29b"] = output["pilot"]["passed"]
    RESULT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = study(args.workers)
    print(json.dumps({"ready_for_29b": output["ready_for_29b"], "result": str(RESULT)}))


if __name__ == "__main__":
    main()
