"""Stage 28b: finite-shot twirl on/off under combined noise (COMB_0.030).

Frozen in notes/research_protocol28b_noisy_twirl_shots_2026-11-30.md,
committed before the original module.  Repeats the stage-27b family on an
Aer density-matrix simulator with amplitude damping (barrier 1, 8 qubits),
phase damping (barrier 2, 6 system qubits) and symmetric readout error, all
at 0.03.  This module defines the noisy circuit, seeds, exact noisy model and
implementation gate; the statistics, calibration, acquisition and analysis
are shared with stage 27b through ``_twirl_family``.  Failures are reported,
never raised.
"""

from __future__ import annotations

import argparse
from functools import cache
import json
import math

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError

from relational_atlas_i01.paths import PROJECT_ROOT
from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as stage27b
from relational_atlas_i01.holdout import qiskit_rank_holdout28a_noisy_twirl as stage28a


RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout28b_noisy_twirl_shots.json"
CHECKPOINT = PROJECT_ROOT / "results" / "qiskit_rank_holdout28b_noisy_twirl_shots_checkpoint.json"
PROTOCOL = "notes/research_protocol28b_noisy_twirl_shots_2026-11-30.md"
design = stage28a.design
N, LABELS = family.N, family.LABELS
CLASSES = family.CLASSES
LEVEL = 0.03
SCENARIO = "COMB_0.030"
AER_SEED = 20261201
SPLIT_SEED = 20261202
BOOTSTRAP_SEED = 20261203
CALIBRATION_SEED = 20261204
GATE_SEED = AER_SEED + 9_000_000  # outside the per-circuit seed range
GATE_SHOTS = 8_388_608
FROZEN_LAMBDA = {"S1": 468.3, "S2": 105.4, "S3": 322.0,
                 "W1": 106.2, "W2": 25.3, "W3": 75.8,
                 "Z1": 0.0, "Z2": 0.026, "Z3": 0.0,
                 "N1": 0.028, "N2": 0.087, "N3": 0.047}
SIGNS = {"plus": 1, "minus": -1}


def noise_model() -> NoiseModel:
    model = NoiseModel()
    model.add_all_qubit_readout_error(
        ReadoutError([[1 - LEVEL, LEVEL], [LEVEL, 1 - LEVEL]]))
    return model


def channel_slots() -> tuple[dict, float]:
    return stage28a.error_slots("COMB", LEVEL)


@cache
def _template():
    return design.model15.template(N)


def circuit_for(angles, source: int, return_: int, sign: int):
    """Noisy circuit without measurement: channels precede each slot's pulse."""
    base, theta, _ = _template()
    errors, _ = channel_slots()
    circuit = base.assign_parameters({theta[i]: float(angles[i]) for i in range(N)})
    return design.insert_at_barriers(circuit, design.merge_slots(
        errors, stage28a.signed_pulses(source, return_, 1, sign)))


def build_circuit(source: int, return_: int, angles: np.ndarray, sign: int):
    circuit = circuit_for(angles, source, return_, sign)
    circuit.measure_all()
    return circuit


def exact_probabilities(workers: int) -> dict:
    """Batched exact density-matrix probabilities with the readout map."""
    simulator = AerSimulator(method="density_matrix", max_parallel_threads=workers,
                             max_parallel_experiments=workers)
    _, readout = channel_slots()
    settings = list(design.cutoff_one_settings())
    output = {}
    for name, source, return_ in CLASSES:
        output[name] = {}
        for condition, sign in SIGNS.items():
            circuits = []
            for _, _, _, angles in settings:
                circuit = circuit_for(angles, source, return_, sign)
                circuit.save_probabilities()
                circuits.append(circuit)
            result = simulator.run(circuits, shots=1).result()
            if not result.success:
                raise RuntimeError(result.status)
            values = np.zeros((2, N, LABELS))
            for index, (block, axis, label, _) in enumerate(settings):
                probabilities = np.asarray(result.data(index)["probabilities"])
                values[block, axis, label] = stage28a.noise.readout_events(
                    probabilities, readout)[0]
            output[name][condition] = values
        output[name]["twirl"] = (output[name]["plus"] + output[name]["minus"]) / 2
    return output


def exact_lambda(exact: dict) -> dict:
    values = {test: stage28a.pair_lambda(exact[name][first], exact[name][second])
              for test, name, first, second in family.POSITIVE}
    values.update({test: stage28a.single_lambda(exact[name][condition])
                   for test, name, condition in family.NULLS})
    return values


def checks(exact: dict) -> dict:
    lambdas = exact_lambda(exact)
    mismatch = {test: (lambdas[test], frozen) for test, frozen in FROZEN_LAMBDA.items()
                if abs(lambdas[test] - frozen) > 0.06}
    if mismatch:
        raise AssertionError(f"exact noisy Lambda differs from 28a: {mismatch}")
    return {"exact_lambda": lambdas}


def implementation_gate(exact: dict, workers: int) -> dict:
    simulator = AerSimulator(method="density_matrix", noise_model=noise_model(),
                             max_parallel_threads=workers)
    block, axis, label, angles = next(design.cutoff_one_settings())
    name, source, return_ = CLASSES[0]
    circuit = build_circuit(source, return_, angles, 1)
    result = simulator.run(circuit, shots=GATE_SHOTS, seed_simulator=GATE_SEED).result()
    frequency = result.get_counts().get("00000000", 0) / GATE_SHOTS
    probability = float(exact[name]["plus"][block, axis, label])
    z = (frequency - probability) / math.sqrt(probability * (1 - probability) / GATE_SHOTS)
    return {"class": name, "setting": [block, axis, label], "shots": GATE_SHOTS,
            "frequency": frequency, "exact": probability, "z": float(z),
            "passed": bool(abs(z) < 5)}


def calibration(exact: dict) -> dict:
    return family.calibration(exact, CALIBRATION_SEED)


def split_table() -> dict:
    return family.split_table(SPLIT_SEED)


def seed_for(class_index: int, condition_index: int, label: int,
             block: int, axis: int, sign_index: int) -> int:
    return family.seed_for(AER_SEED, class_index, condition_index, label,
                           block, axis, sign_index)


def checkpoint_header() -> dict:
    return {"scenario": SCENARIO, "shots_per_label": family.SHOTS_PER_LABEL,
            "aer_seed": AER_SEED, "split_seed": SPLIT_SEED}


def acquire(processes: int = 1) -> dict:
    return family.acquire(build=build_circuit, method="density_matrix",
                          noise_model=noise_model(), aer_seed=AER_SEED,
                          split_seed=SPLIT_SEED, checkpoint=CHECKPOINT,
                          header=checkpoint_header(), processes=processes)


def analyze(tables: dict, exact: dict, calibrated: dict) -> dict:
    direction = {name: (family.exact_contrast(exact[name]["plus"])[0] -
                        family.exact_contrast(exact[name]["minus"])[0])
                 for name in family.ALLOWED}
    reference = None
    if stage27b.RESULT.exists():
        reference = json.loads(stage27b.RESULT.read_text(encoding="utf-8"))["analysis"]
    return family.analyze(
        tables, exact, calibrated, bootstrap_seed=BOOTSTRAP_SEED,
        direction_reference=direction,
        residual_key="standardized_residuals_vs_exact_noisy_model",
        reference_analysis=reference,
        reference_key="observed_difference_norm_ratio_vs_27b")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6,
                        help="processes for the per-circuit Aer runs")
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    exact = exact_probabilities(args.workers)
    design_checks = checks(exact)
    if args.checks_only:
        print(json.dumps(design_checks, indent=2))
        return
    gate = implementation_gate(exact, args.workers)
    print(json.dumps({"implementation_gate": gate}, indent=2), flush=True)
    if not gate["passed"]:
        raise SystemExit("implementation gate failed; fix the code before acquisition")
    calibrated = calibration(exact)
    print(json.dumps({"calibration": calibrated}, indent=2), flush=True)
    tables = acquire(args.workers)
    analysis = analyze(tables, exact, calibrated)
    output = {
        "protocol": PROTOCOL,
        "parameters": {
            "scenario": SCENARIO, "level": LEVEL, "angle": stage27b.ANGLE,
            "shots_per_label": family.SHOTS_PER_LABEL,
            "allocation": family.allocation().tolist(),
            "aer_seed": AER_SEED, "split_seed": SPLIT_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED, "calibration_seed": CALIBRATION_SEED,
            "gate_seed": GATE_SEED, "bootstraps": family.BOOTSTRAPS,
            "workers": args.workers,
        },
        "design_checks": design_checks,
        "implementation_gate": gate,
        "calibration": calibrated,
        "twirl_splits": {name: t.tolist() for name, t in split_table().items()},
        "tables": tables,
        "analysis": analysis,
    }
    RESULT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "positive": {k: (float(f"{v['pvalue']:.3e}"), v["passed"])
                     for k, v in analysis["positive_family"].items()},
        "null": {k: (round(v["weak_null_bootstrap_pvalue"], 5), v["passed"])
                 for k, v in analysis["null_predictions"].items()},
        "secondary": {k: v["passed"] for k, v in analysis["secondary_direction"].items()},
        "withheld": analysis["withheld_by_calibration"],
        "total_preparations": analysis["total_preparations"],
    }, indent=2))


if __name__ == "__main__":
    main()
