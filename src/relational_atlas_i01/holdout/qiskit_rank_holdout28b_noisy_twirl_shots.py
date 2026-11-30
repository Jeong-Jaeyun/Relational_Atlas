"""Stage 28b: finite-shot twirl on/off under combined noise (COMB_0.030).

Frozen in notes/research_protocol28b_noisy_twirl_shots_2026-11-30.md,
committed before this module.  Repeats the stage-27b family on an Aer
density-matrix simulator with amplitude damping (barrier 1, 8 qubits), phase
damping (barrier 2, 6 system qubits) and symmetric readout error, all at 0.03.
Statistics are imported from stage 27b; seeds and the noisy exact model are
local.  Failures are reported, never raised.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError

from relational_atlas_i01.paths import PROJECT_ROOT
from relational_atlas_i01.holdout import qiskit_rank_holdout4b_weaknull as weak
from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as stage27b
from relational_atlas_i01.holdout import qiskit_rank_holdout28a_noisy_twirl as stage28a


RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout28b_noisy_twirl_shots.json"
CHECKPOINT = PROJECT_ROOT / "results" / "qiskit_rank_holdout28b_noisy_twirl_shots_checkpoint.json"
PROTOCOL = "notes/research_protocol28b_noisy_twirl_shots_2026-11-30.md"
design = stage28a.design
N, LABELS = design.N, design.LABELS
LEVEL = 0.03
SCENARIO = "COMB_0.030"
CLASSES = design.CLASSES
CONDITIONS = stage27b.CONDITIONS
ALLOWED = stage27b.ALLOWED
AER_SEED = 20261201
SPLIT_SEED = 20261202
BOOTSTRAP_SEED = 20261203
CALIBRATION_SEED = 20261204
GATE_SEED = AER_SEED + 9_000_000  # outside the per-circuit seed range
GATE_SHOTS = 8_388_608
BOOTSTRAPS = 10000
FAMILY_THRESHOLD = 0.05 / 6
NULL_LEVEL = 0.05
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


def circuit_for(template, angles, source: int, return_: int, sign: int):
    base, theta, _ = template
    errors, _ = channel_slots()
    circuit = base.assign_parameters({theta[i]: float(angles[i]) for i in range(N)})
    return design.insert_at_barriers(circuit, design.merge_slots(
        errors, stage28a.signed_pulses(source, return_, 1, sign)))


def exact_probabilities(workers: int) -> dict:
    """Batched exact density-matrix probabilities with the readout map."""
    simulator = AerSimulator(method="density_matrix", max_parallel_threads=workers,
                             max_parallel_experiments=workers)
    template = design.model15.template(N)
    _, readout = channel_slots()
    settings = list(design.cutoff_one_settings())
    output = {}
    for name, source, return_ in CLASSES:
        output[name] = {}
        for condition, sign in SIGNS.items():
            circuits = []
            for _, _, _, angles in settings:
                circuit = circuit_for(template, angles, source, return_, sign)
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
              for test, name, first, second in stage27b.POSITIVE}
    values.update({test: stage28a.single_lambda(exact[name][condition])
                   for test, name, condition in stage27b.NULLS})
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
    template = design.model15.template(N)
    block, axis, label, angles = next(design.cutoff_one_settings())
    name, source, return_ = CLASSES[0]
    circuit = circuit_for(template, angles, source, return_, 1)
    circuit.measure_all()
    result = simulator.run(circuit, shots=GATE_SHOTS, seed_simulator=GATE_SEED).result()
    frequency = result.get_counts().get("00000000", 0) / GATE_SHOTS
    probability = float(exact[name]["plus"][block, axis, label])
    z = (frequency - probability) / math.sqrt(probability * (1 - probability) / GATE_SHOTS)
    return {"class": name, "setting": [block, axis, label], "shots": GATE_SHOTS,
            "frequency": frequency, "exact": probability, "z": float(z),
            "passed": bool(abs(z) < 5)}


def calibration(exact: dict) -> dict:
    """Stage-27b calibration audit with the noisy exact model and 28b seed."""
    rng = np.random.default_rng(CALIBRATION_SEED)
    shots, weights, alloc = (stage27b.cell_shots(), stage27b.design_weights(),
                             stage27b.allocation())
    comparison = {}
    for name in ALLOWED:
        probability = exact[name]["plus"]
        size = (stage27b.CALIBRATION_PANELS, 2, N, LABELS)
        first = rng.binomial(shots, probability, size=size)
        second = rng.binomial(shots, probability, size=size)
        _, pvalues = stage27b.wald(*stage27b.contrast(first, shots, weights),
                                   *stage27b.contrast(second, shots, weights))
        rate = float(np.mean(pvalues <= 0.05))
        comparison[name] = {
            "false_positive_rate_at_0.05": rate,
            "false_positive_rate_at_family_threshold": float(
                np.mean(pvalues <= FAMILY_THRESHOLD)),
            "passed": bool(0.035 <= rate <= 0.065)}
    weak_rows = {}
    for label, name, condition in (("conjugate_plus", "conjugate_partner", "plus"),
                                   ("same_support_twirl", "same_support", "twirl")):
        probability = exact[name][condition]
        pvalues = [weak.weak_null_test(
            rng.binomial(alloc, probability[0]), rng.binomial(alloc, probability[1]),
            alloc, stage27b.CALIBRATION_WEAK_BOOTSTRAPS, rng)["weak_null_bootstrap_pvalue"]
            for _ in range(stage27b.CALIBRATION_WEAK_PANELS)]
        rate = float(np.mean(np.asarray(pvalues) <= 0.05))
        weak_rows[label] = {"false_positive_rate_at_0.05": rate,
                            "passed": bool(0.02 <= rate <= 0.09)}
    return {"comparison_test": comparison, "weak_null_test": weak_rows,
            "comparison_passed": all(r["passed"] for r in comparison.values()),
            "weak_null_passed": all(r["passed"] for r in weak_rows.values())}


def split_table() -> dict:
    rng = np.random.default_rng(SPLIT_SEED)
    shots = stage27b.cell_shots()
    return {name: rng.binomial(shots, 0.5) for name, _, _ in CLASSES}


def seed_for(class_index: int, condition_index: int, label: int,
             block: int, axis: int, sign_index: int) -> int:
    return (AER_SEED + 1_000_000 * class_index + 100_000 * condition_index +
            1_000 * label + 10 * (3 * block + axis) + sign_index)


def _header() -> dict:
    return {"scenario": SCENARIO, "shots_per_label": stage27b.SHOTS_PER_LABEL,
            "aer_seed": AER_SEED, "split_seed": SPLIT_SEED}


def _load() -> dict:
    if not CHECKPOINT.exists():
        return {}
    saved = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    return saved.get("tables", {}) if saved.get("header") == _header() else {}


def _save(tables: dict) -> None:
    CHECKPOINT.write_text(json.dumps({"header": _header(), "tables": tables}),
                          encoding="utf-8")


def acquire(workers: int) -> dict:
    simulator = AerSimulator(method="density_matrix", noise_model=noise_model(),
                             max_parallel_threads=workers)
    template = design.model15.template(N)
    shots = stage27b.cell_shots()
    splits = split_table()
    tables = _load()
    started = time.time()
    for class_index, (name, source, return_) in enumerate(CLASSES):
        for condition_index, condition in enumerate(CONDITIONS):
            key = f"{name}/{condition}"
            if key in tables:
                print(f"resumed {key}", flush=True)
                continue
            if condition == "twirl":
                by_sign = {1: splits[name], -1: shots - splits[name]}
            else:
                by_sign = {SIGNS[condition]: shots}
            joint = {s: np.zeros((2, N, LABELS), dtype=np.int64) for s in by_sign}
            clock = {s: np.zeros((2, N, LABELS), dtype=np.int64) for s in by_sign}
            for block, axis, label, angles in design.cutoff_one_settings():
                for sign_index, (sign, table) in enumerate(by_sign.items()):
                    count = int(table[block, axis, label])
                    if count == 0:
                        continue
                    circuit = circuit_for(template, angles, source, return_, sign)
                    circuit.measure_all()
                    result = simulator.run(
                        circuit, shots=count,
                        seed_simulator=seed_for(class_index, condition_index, label,
                                                block, axis, sign_index)).result()
                    if not result.success:
                        raise RuntimeError(result.status)
                    counts = result.get_counts()
                    joint[sign][block, axis, label] = counts.get("00000000", 0)
                    clock[sign][block, axis, label] = sum(
                        value for bits, value in counts.items() if bits[:2] == "00")
            tables[key] = {
                "shots_by_sign": {str(s): t.tolist() for s, t in by_sign.items()},
                "joint_by_sign": {str(s): t.tolist() for s, t in joint.items()},
                "clock_by_sign": {str(s): t.tolist() for s, t in clock.items()},
            }
            _save(tables)
            print(f"completed {key} ({time.time() - started:.0f} s)", flush=True)
    return tables


def analyze(tables: dict, exact: dict, calibrated: dict) -> dict:
    weights, alloc = stage27b.design_weights(), stage27b.allocation()
    estimates, exact_contrasts = {}, {}
    for name, _, _ in CLASSES:
        for condition in CONDITIONS:
            joint, clock, shots = stage27b.pooled(tables[f"{name}/{condition}"])
            if np.any(joint > clock):
                raise AssertionError("joint count exceeds clock acceptance")
            estimates[(name, condition)] = stage27b.contrast(joint, shots, weights)
            exact_contrasts[(name, condition)] = stage27b.exact_contrast(
                exact[name][condition])[0]

    positive = {}
    for test, name, first, second in stage27b.POSITIVE:
        statistic, pvalue = stage27b.wald(*estimates[(name, first)],
                                          *estimates[(name, second)])
        positive[test] = {
            "class": name, "comparison": f"{first} vs {second}",
            "wald_chi_square_df3": float(statistic), "pvalue": float(pvalue),
            "observed_difference": (estimates[(name, first)][0] -
                                    estimates[(name, second)][0]).tolist(),
            "exact_difference": (exact_contrasts[(name, first)] -
                                 exact_contrasts[(name, second)]).tolist(),
            "passed": bool(pvalue <= FAMILY_THRESHOLD)}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    null = {}
    for test, name, condition in stage27b.NULLS:
        joint, _, shots = stage27b.pooled(tables[f"{name}/{condition}"])
        if np.any(shots != alloc):
            raise AssertionError("pooled shots differ from the design allocation")
        result = weak.weak_null_test(joint[0], joint[1], alloc, BOOTSTRAPS, rng)
        null[test] = {
            "class": name, "condition": condition,
            "weak_null_bootstrap_pvalue": result["weak_null_bootstrap_pvalue"],
            "chi_square_df3_pvalue_crosscheck":
                result["chi_square_df3_pvalue_crosscheck"],
            "observed_contrast": result["axis_differences"],
            "exact_contrast": exact_contrasts[(name, condition)].tolist(),
            "passed": bool(result["weak_null_bootstrap_pvalue"] > NULL_LEVEL)}

    direction = {}
    for index, name in enumerate(ALLOWED, start=1):
        observed = estimates[(name, "plus")][0] - estimates[(name, "minus")][0]
        expected = exact_contrasts[(name, "plus")] - exact_contrasts[(name, "minus")]
        product = float(observed @ expected)
        direction[f"D{index}"] = {"class": name, "inner_product": product,
                                  "passed": bool(product > 0)}

    kept = {}
    for name in ALLOWED:
        table = tables[f"{name}/twirl"]
        by_sign = {sign: stage27b.contrast(
            np.asarray(table["joint_by_sign"][sign], dtype=np.int64),
            np.asarray(table["shots_by_sign"][sign], dtype=np.int64), weights)
            for sign in ("1", "-1")}
        statistic, pvalue = stage27b.wald(*by_sign["1"], *by_sign["-1"])
        kept[name] = {"wald_chi_square_df3": float(statistic), "pvalue": float(pvalue)}

    residuals = {f"{n}/{c}": ((d - exact_contrasts[(n, c)]) / np.sqrt(v)).tolist()
                 for (n, c), (d, v) in estimates.items()}
    attenuation = None
    if stage27b.RESULT.exists():
        ideal = json.loads(stage27b.RESULT.read_text(encoding="utf-8"))["analysis"]
        attenuation = {
            test: float(np.linalg.norm(positive[test]["observed_difference"]) /
                        np.linalg.norm(ideal["positive_family"][test]["observed_difference"]))
            for test in positive}
    withheld = []
    if not calibrated["comparison_passed"]:
        withheld += list(positive)
    if not calibrated["weak_null_passed"]:
        withheld += list(null)
    return {
        "positive_family": positive, "null_predictions": null,
        "secondary_direction": direction,
        "family_threshold": FAMILY_THRESHOLD, "null_level": NULL_LEVEL,
        "all_positive_passed": all(r["passed"] for r in positive.values()),
        "all_null_passed": all(r["passed"] for r in null.values()),
        "all_secondary_passed": all(r["passed"] for r in direction.values()),
        "withheld_by_calibration": withheld,
        "exploratory": {
            "twirl_with_record_kept_plus_vs_minus": kept,
            "standardized_residuals_vs_exact_noisy_model": residuals,
            "observed_difference_norm_ratio_vs_27b": attenuation,
        },
        "total_preparations": stage27b.total_preparations(tables),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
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
            "shots_per_label": stage27b.SHOTS_PER_LABEL,
            "allocation": stage27b.allocation().tolist(),
            "aer_seed": AER_SEED, "split_seed": SPLIT_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED, "calibration_seed": CALIBRATION_SEED,
            "gate_seed": GATE_SEED, "bootstraps": BOOTSTRAPS, "workers": args.workers,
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
