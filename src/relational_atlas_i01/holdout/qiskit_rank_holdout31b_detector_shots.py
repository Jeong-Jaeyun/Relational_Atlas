"""Stage 31b: finite-shot detector comparison under readout error.

Frozen in notes/research_protocol31b_detector_shots_2026-12-01.md, committed
before this module.  Conjugate class of the stage-27b circuit, symmetric
readout flips p = 0.03, 2^29 shots per label.  D0 (stage-27b readout) under
the return-sign twirl must show the readout leak; D0 under the two-pulse
twirl and D1 (two-level-rotation readout) under every sign condition form a
five-test null family.  An Aer ReadoutError sampler pilot and a weak-null
calibration gate the run; acquisition uses the multinomial sampler on the
31a exact probabilities.  Failures are recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from statistics import NormalDist

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer.library import SetStatevector
from qiskit_aer.noise import NoiseModel, ReadoutError
from scipy.stats import chi2, ncx2

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout4b_weaknull as weak
from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design
from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as design29a
from relational_atlas_i01.holdout import qiskit_rank_holdout31a_detector_parity as stage31a
from relational_atlas_i01.holdout._parallel_shots import run_jobs
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol31b_detector_shots_2026-12-01.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout31b_detector_shots.json"
EXACT_SHA256 = "718acd13758b5ec948eebb4b207cd4d147e636be6976ccb4f4d3838c260deaf3"
CHANNEL = "RO_0.03"
READOUT_FLIP = 0.03
SHOTS_PER_LABEL = 1 << 29
ALLOCATION = [724775731, 654027651, 495058156, 367574520, 367574520, 495058156, 654027650]
TOTAL_PREPARATIONS = 135_291_469_824
MULTINOMIAL_SEED = 2031000000
PILOT_AER_SEED = 2032000000
PILOT_MULTINOMIAL_SEED = 2033000000
SPLIT_SEED = 2034000001
BOOTSTRAP_SEED = 2034000002
CALIBRATION_SEED = 2034000003
PILOT_SHOTS = 1 << 16
WEAK_PANELS = 1000
CALIBRATION_BOOTSTRAPS = 999
CALIBRATION_ALPHA = 0.01
BOOTSTRAPS = family.BOOTSTRAPS
ALPHA = 0.05
BOUND_MARGIN = 0.5
DETECTORS = ("D0", "D1")
CONDITIONS = stage31a.CONDITIONS
CLASS_NAME = "conjugate_partner"
CLASS_INDEX = [name for name, _, _ in stage31a.CLASSES].index(CLASS_NAME)
TABLES = (("D0", "twirl"), ("D0", "twirl_both"), ("D1", "plus"), ("D1", "minus"),
          ("D1", "twirl"), ("D1", "twirl_both"))
POSITIVE = ("L1", "D0", "twirl")
NULLS = (("N1", "D0", "twirl_both"), ("N2", "D1", "plus"), ("N3", "D1", "minus"),
         ("N4", "D1", "twirl"), ("N5", "D1", "twirl_both"))
BOUNDS = (("B1", "D0", "twirl_both"), ("B2", "D1", "twirl"))
CALIBRATION_CONDITIONS = (("D1", "twirl"), ("D0", "twirl_both"))
EVENTS = design29a.EVENTS


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def exact_inputs() -> dict:
    """Re-check the 31a gate and return per-detector category probabilities.

    Each value has shape (sign pairs, block, axis, label, 3 events).
    """
    saved = json.loads(stage31a.RESULT.read_text(encoding="utf-8"))
    selection = saved["stage31b"]
    if (saved["protocol"] != stage31a.PROTOCOL or not saved["all_preregistered_checks_passed"]
            or not selection["runs"] or selection["channel"] != CHANNEL
            or selection["shots_per_label_exponent"] != 29
            or family.allocation(SHOTS_PER_LABEL).tolist() != ALLOCATION):
        raise ValueError("the stage 31a gate does not select this design")
    canonical = json.dumps(saved["exact_probabilities"], sort_keys=True)
    if hashlib.sha256(canonical.encode()).hexdigest() != EXACT_SHA256:
        raise ValueError("31a exact probabilities differ from the pinned hash")
    output = {}
    for detector in DETECTORS:
        rows = saved["exact_probabilities"][detector][CHANNEL]
        joint = np.asarray(rows["joint"])[CLASS_INDEX]
        clock = np.asarray(rows["clock"])[CLASS_INDEX]
        output[detector] = design29a.event_probabilities(joint, clock)
    return output


def condition_probability(categories: np.ndarray, condition: str) -> np.ndarray:
    """Joint probability of one condition from the per-pair categories."""
    joint = categories[..., 0]
    return {"plus": joint[0], "minus": joint[1], "twirl": (joint[0] + joint[1]) / 2,
            "twirl_both": joint.mean(axis=0)}[condition]


def design_numbers(probabilities: dict) -> dict:
    def single(detector, condition):
        delta, variance = family.exact_contrast(
            condition_probability(probabilities[detector], condition), SHOTS_PER_LABEL)
        return float(np.sum(delta ** 2 / variance))

    leak = single(*POSITIVE[1:])
    reference = family.exact_contrast(
        condition_probability(probabilities["D0"], "twirl"), SHOTS_PER_LABEL)[0]
    z = NormalDist().inv_cdf(1 - ALPHA / len(BOUNDS))
    bounds = {}
    for test, detector, condition in BOUNDS:
        delta, variance = family.exact_contrast(
            condition_probability(probabilities[detector], condition), SHOTS_PER_LABEL)
        ratio, error = family._retention_terms(delta, variance, reference)
        bounds[test] = {"expected_ratio": ratio, "standard_error": error,
                        "power": NormalDist().cdf((BOUND_MARGIN - ratio) / error - z)}
    return {"L1_lambda": leak,
            "L1_power": float(ncx2.sf(chi2.isf(ALPHA, 3), 3, leak)),
            "null_lambda": {test: single(d, c) for test, d, c in NULLS},
            "bounds": bounds}


# --------------------------------------------------------------------------
# Pilot
# --------------------------------------------------------------------------

def pilot_circuits() -> list[tuple[int, int, tuple, QuantumCircuit]]:
    joint, _, readouts = stage31a.readouts()
    readouts = {"D0": transpile(readouts["D0"], basis_gates=["u3", "cx"], optimization_level=1),
                "D1": readouts["D1"]}
    _, source, return_ = stage31a.CLASSES[CLASS_INDEX]
    output = []
    for detector_index, detector in enumerate(DETECTORS):
        for pair_index, (sign_a, sign_b) in enumerate(stage31a.SIGN_PAIRS):
            for block, axis, label, angles in design.cutoff_one_settings():
                circuit = QuantumCircuit(stage31a.TOTAL)
                circuit.append(SetStatevector(joint), circuit.qubits)
                circuit.rx(sign_a * stage31a.ANGLE, source)
                for index in range(stage31a.N):
                    circuit.rz(float(angles[index]), 2 * index)
                    circuit.rz(-float(angles[index]), 2 * index + 1)
                circuit.rx(-sign_b * stage31a.ANGLE, return_)
                for bit in range(stage31a.CLOCK):
                    circuit.h(stage31a.SYSTEM + bit)
                circuit.compose(readouts[detector], qubits=range(stage31a.SYSTEM), inplace=True)
                circuit.measure_all()
                output.append((detector_index, pair_index, (block, axis, label), circuit))
    return output


def readout_noise() -> NoiseModel:
    noise = NoiseModel()
    noise.add_all_qubit_readout_error(ReadoutError(
        [[1 - READOUT_FLIP, READOUT_FLIP], [READOUT_FLIP, 1 - READOUT_FLIP]]))
    return noise


def sampler_pilot(probabilities: dict, workers: int) -> dict:
    noise = readout_noise()
    jobs, cells = [], []
    raw = {"aer": {d: np.zeros((len(stage31a.SIGN_PAIRS), 2, stage31a.N, stage31a.LABELS,
                                len(EVENTS)), dtype=np.int64) for d in DETECTORS},
           "multinomial": {d: np.zeros((len(stage31a.SIGN_PAIRS), 2, stage31a.N,
                                        stage31a.LABELS, len(EVENTS)), dtype=np.int64)
                           for d in DETECTORS}}
    for detector_index, pair_index, (block, axis, label), circuit in pilot_circuits():
        detector = DETECTORS[detector_index]
        seed_args = (detector_index, 0, label, block, axis, pair_index)
        cell = (pair_index, block, axis, label)
        jobs.append((circuit, PILOT_SHOTS, family.seed_for(PILOT_AER_SEED, *seed_args),
                     "statevector", noise))
        cells.append((detector, cell))
        raw["multinomial"][detector][cell] = design29a.multinomial_events(
            PILOT_SHOTS, probabilities[detector][cell],
            family.seed_for(PILOT_MULTINOMIAL_SEED, *seed_args))
    for (detector, cell), (zero, clock) in zip(
            cells, run_jobs(jobs, workers, clock_bits=stage31a.CLOCK), strict=True):
        raw["aer"][detector][cell] = zero, clock - zero, PILOT_SHOTS - clock
    checks = design29a.pilot_statistics(raw, probabilities, PILOT_SHOTS)
    return {"shots_per_cell": PILOT_SHOTS, "readout_flip": READOUT_FLIP,
            "aer_seed_base": PILOT_AER_SEED, "multinomial_seed_base": PILOT_MULTINOMIAL_SEED,
            "raw_category_counts": {method: {d: v.tolist() for d, v in rows.items()}
                                    for method, rows in raw.items()},
            "criteria": checks, "passed": all(c["passed"] for c in checks.values())}


# --------------------------------------------------------------------------
# Calibration, acquisition, analysis
# --------------------------------------------------------------------------

def calibration(probabilities: dict) -> dict:
    rng = np.random.default_rng(CALIBRATION_SEED)
    alloc = family.allocation(SHOTS_PER_LABEL)
    rows = {}
    for detector, condition in CALIBRATION_CONDITIONS:
        probability = condition_probability(probabilities[detector], condition)
        rejections = 0
        for _ in range(WEAK_PANELS):
            first = rng.binomial(alloc, probability[0])
            second = rng.binomial(alloc, probability[1])
            test = weak.weak_null_test(first, second, alloc, CALIBRATION_BOOTSTRAPS, rng)
            rejections += test["weak_null_bootstrap_pvalue"] <= 0.05
        rows[f"{detector}/{condition}"] = family.binomial_calibration_check(
            int(rejections), WEAK_PANELS, alpha=CALIBRATION_ALPHA)
    return {"weak_null": rows, "passed": all(row["passed"] for row in rows.values())}


def split_tables(seed: int = SPLIT_SEED) -> dict:
    rng = np.random.default_rng(seed)
    shots = family.cell_shots(SHOTS_PER_LABEL)
    output = {}
    for detector in DETECTORS:
        output[f"{detector}/twirl"] = rng.binomial(shots, 0.5)
        output[f"{detector}/twirl_both"] = np.stack(
            [rng.multinomial(int(n), [0.25] * 4) for n in shots.ravel()]).reshape(*shots.shape, 4)
    return output


def pair_shots(detector: str, condition: str, splits: dict) -> dict[int, np.ndarray]:
    shots = family.cell_shots(SHOTS_PER_LABEL)
    if condition == "plus":
        return {0: shots}
    if condition == "minus":
        return {1: shots}
    if condition == "twirl":
        split = splits[f"{detector}/twirl"]
        return {0: split, 1: shots - split}
    split = splits[f"{detector}/twirl_both"]
    return {pair: split[..., pair] for pair in range(4)}


def acquire(probabilities: dict, splits: dict, seed_base: int = MULTINOMIAL_SEED) -> dict:
    tables = {}
    for detector, condition in TABLES:
        detector_index, condition_index = DETECTORS.index(detector), CONDITIONS.index(condition)
        table = {"shots_by_sign": {}, "joint_by_sign": {}, "clock_by_sign": {}}
        for pair, shots in pair_shots(detector, condition, splits).items():
            counts = np.empty((*shots.shape, len(EVENTS)), dtype=np.int64)
            for block, axis, label in np.ndindex(shots.shape):
                seed = family.seed_for(seed_base, detector_index, condition_index, label,
                                       block, axis, pair)
                counts[block, axis, label] = design29a.multinomial_events(
                    int(shots[block, axis, label]),
                    probabilities[detector][pair, block, axis, label], seed)
            table["shots_by_sign"][str(pair)] = shots.tolist()
            table["joint_by_sign"][str(pair)] = counts[..., 0].tolist()
            table["clock_by_sign"][str(pair)] = counts[..., :2].sum(axis=-1).tolist()
        tables[f"{detector}/{condition}"] = table
        print(f"completed {detector}/{condition}", flush=True)
    return tables


def analyze(tables: dict, probabilities: dict, calibrated: dict) -> dict:
    weights, alloc = family.design_weights(SHOTS_PER_LABEL), family.allocation(SHOTS_PER_LABEL)
    estimates, acceptance, residuals = {}, {}, []
    for detector, condition in TABLES:
        key = f"{detector}/{condition}"
        joint, clock, shots = family.pooled(tables[key])
        if np.any(joint > clock):
            raise AssertionError("joint count exceeds clock acceptance")
        estimates[key] = family.contrast(joint, shots, weights)
        acceptance[key] = float(clock.sum() / shots.sum())
        expected = condition_probability(probabilities[detector], condition)
        residuals.append((joint - shots * expected) / np.sqrt(shots * expected * (1 - expected)))
    residuals = np.concatenate([r.ravel() for r in residuals])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    tests = {}
    for test, detector, condition in (POSITIVE, *NULLS):
        key = f"{detector}/{condition}"
        joint, _, _ = family.pooled(tables[key])
        result = weak.weak_null_test(joint[0], joint[1], alloc, BOOTSTRAPS, rng)
        exact = family.exact_contrast(condition_probability(probabilities[detector], condition),
                                      SHOTS_PER_LABEL)[0]
        tests[test] = {"table": key,
                       "observed_contrast": estimates[key][0].tolist(),
                       "exact_contrast": exact.tolist(),
                       "wald_chi_square_df3": result["wald_chi_square_df3"],
                       "chi_square_df3_pvalue_crosscheck": result["chi_square_df3_pvalue_crosscheck"],
                       "weak_null_bootstrap_pvalue": result["weak_null_bootstrap_pvalue"]}
    leak_passed = tests["L1"]["weak_null_bootstrap_pvalue"] <= ALPHA
    null_family = family.null_family_decision({t: tests[t] for t, _, _ in NULLS}, ALPHA)
    withheld = not calibrated["passed"]
    criteria = {"L1_leak_detected": bool(leak_passed),
                "null_family": bool(null_family["passed"]),
                "calibration_not_withholding": bool(not withheld)}

    reference = family.exact_contrast(condition_probability(probabilities["D0"], "twirl"),
                                      SHOTS_PER_LABEL)[0]
    z = NormalDist().inv_cdf(1 - ALPHA / len(BOUNDS))
    bounds = {}
    for test, detector, condition in BOUNDS:
        ratio, error = family._retention_terms(*estimates[f"{detector}/{condition}"], reference)
        bounds[test] = {"table": f"{detector}/{condition}", "ratio": ratio,
                        "standard_error": error, "upper_bound": ratio + z * error,
                        "passed": bool(ratio + z * error < BOUND_MARGIN)}
    exploratory_ratios = {
        key: family._retention_terms(*estimates[key], reference)[0]
        for key in ("D1/plus", "D1/minus", "D0/twirl")}
    comparisons = {}
    for first, second in (("D0/twirl", "D0/twirl_both"), ("D0/twirl", "D1/twirl")):
        statistic, pvalue = family.wald(*estimates[first], *estimates[second])
        comparisons[f"{first} vs {second}"] = {"wald_chi_square_df3": float(statistic),
                                               "pvalue": float(pvalue)}
    return {
        "tests": tests,
        "null_family": null_family,
        "criteria": criteria,
        "confirmatory_passed": all(criteria.values()),
        "secondary_removal_bounds": {"alpha": ALPHA, "margin": BOUND_MARGIN, "z": z,
                                     "tests": bounds,
                                     "both_passed": all(b["passed"] for b in bounds.values())},
        "exploratory": {
            "nominal_null_pvalues_at_0.05": {t: tests[t]["weak_null_bootstrap_pvalue"] > 0.05
                                             for t, _, _ in NULLS},
            "retention_ratios_vs_D0_twirl": exploratory_ratios,
            "wald_comparisons": comparisons,
            "clock_acceptance": acceptance,
            "cell_residuals": {"count": int(residuals.size), "mean": float(residuals.mean()),
                               "sd": float(residuals.std()),
                               "max_abs": float(np.max(np.abs(residuals)))},
        },
        "total_preparations": int(sum(family.pooled(t)[2].sum() for t in tables.values())),
    }


def write_record(data: dict) -> None:
    staging = RESULT.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(RESULT)


def study(workers: int) -> dict:
    probabilities = exact_inputs()
    numbers = design_numbers(probabilities)
    output = {"protocol": PROTOCOL,
              "parameters": {"channel": CHANNEL, "readout_flip": READOUT_FLIP,
                             "class": CLASS_NAME, "shots_per_label": SHOTS_PER_LABEL,
                             "allocation": ALLOCATION, "tables": TABLES,
                             "acquisition": "multinomial_from_31a_exact",
                             "multinomial_seed_base": MULTINOMIAL_SEED,
                             "split_seed": SPLIT_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
                             "calibration_seed": CALIBRATION_SEED,
                             "weak_panels": WEAK_PANELS, "bootstraps": BOOTSTRAPS,
                             "exact_sha256": EXACT_SHA256, "workers": workers},
              "design": numbers}
    pilot = sampler_pilot(probabilities, workers)
    output["pilot"] = pilot
    print(json.dumps({"pilot": {k: v["pvalue"] for k, v in pilot["criteria"].items()},
                      "passed": pilot["passed"]}), flush=True)
    if not pilot["passed"]:
        output["confirmatory_passed"] = False
        output["stopped"] = "sampler pilot failed; no acquisition"
        write_record(output)
        return output
    calibrated = calibration(probabilities)
    output["calibration"] = calibrated
    print(json.dumps(calibrated), flush=True)
    splits = split_tables()
    tables = acquire(probabilities, splits)
    judged = analyze(tables, probabilities, calibrated)
    if judged["total_preparations"] != TOTAL_PREPARATIONS:
        raise ValueError("actual preparations differ from the registered budget")
    output.update({"twirl_splits": {k: v.tolist() for k, v in splits.items()},
                   "tables": tables, **judged})
    write_record(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    if args.checks_only:
        print(json.dumps(design_numbers(exact_inputs()), indent=2))
        return
    output = study(args.workers)
    print(json.dumps({key: output.get(key) for key in
                      ("criteria", "confirmatory_passed", "null_family", "stopped")}, indent=2))
    if "secondary_removal_bounds" in output:
        print(json.dumps({t: round(b["upper_bound"], 4) for t, b in
                          output["secondary_removal_bounds"]["tests"].items()}))


if __name__ == "__main__":
    main()
