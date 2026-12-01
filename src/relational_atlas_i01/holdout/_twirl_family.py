"""Shared machinery for the finite-shot twirl on/off family.

A stage module supplies the circuit builder, simulator method and noise model,
seeds, checkpoint and exact model.  This module holds what the stages share:
the frozen test family, budget and statistics, the pre-acquisition
calibration audit, resumable acquisition and the analysis.

The functions reproduce the recorded 27b and 28b runs exactly: the tests
re-derive the stored analyses from the stored raw tables, and the per-circuit
seeded acquisition matches stored counts bit for bit whether it runs
sequentially or in a process pool.
"""

from __future__ import annotations

import json
import math
from statistics import NormalDist
import time
from typing import Callable

import numpy as np
from scipy.stats import binomtest

from relational_atlas_i01.holdout import qiskit_rank_holdout3_audit as audit3
from relational_atlas_i01.holdout import qiskit_rank_holdout3_shots as shots3
from relational_atlas_i01.holdout import qiskit_rank_holdout4b_weaknull as weak
from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design
from relational_atlas_i01.holdout._parallel_shots import run_jobs


N, LABELS = design.N, design.LABELS
CLASSES = design.CLASSES
CONDITIONS = ("plus", "minus", "twirl")
SHOTS_PER_LABEL = 1 << 20
BOOTSTRAPS = 10000
FAMILY_THRESHOLD = 0.05 / 6
NULL_LEVEL = 0.05
CALIBRATION_PANELS = 2000
CALIBRATION_WEAK_PANELS = 200
CALIBRATION_WEAK_BOOTSTRAPS = 999
POSITIVE = (
    ("S1", "same_support", "plus", "minus"),
    ("S2", "different_pair_same_sign", "plus", "minus"),
    ("S3", "different_pair_opposite_sign", "plus", "minus"),
    ("W1", "same_support", "plus", "twirl"),
    ("W2", "different_pair_same_sign", "plus", "twirl"),
    ("W3", "different_pair_opposite_sign", "plus", "twirl"),
)
NULLS = (
    ("Z1", "same_support", "twirl"),
    ("Z2", "different_pair_same_sign", "twirl"),
    ("Z3", "different_pair_opposite_sign", "twirl"),
    ("N1", "conjugate_partner", "plus"),
    ("N2", "conjugate_partner", "minus"),
    ("N3", "conjugate_partner", "twirl"),
)
ALLOWED = ("same_support", "different_pair_same_sign",
           "different_pair_opposite_sign")


# --------------------------------------------------------------------------
# Budget and statistics
# --------------------------------------------------------------------------

def allocation(shots_per_label: int = SHOTS_PER_LABEL) -> np.ndarray:
    return shots3.shot_allocation(shots_per_label, "skewed")


def cell_shots(shots_per_label: int = SHOTS_PER_LABEL) -> np.ndarray:
    return np.broadcast_to(allocation(shots_per_label), (2, N, LABELS)).astype(np.int64)


def design_weights(shots_per_label: int = SHOTS_PER_LABEL) -> np.ndarray:
    alloc = allocation(shots_per_label)
    return alloc / alloc.sum()


def contrast(counts: np.ndarray, shots: np.ndarray,
             weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label-pooled block contrast and variance from *counts*; leading axes broadcast."""
    rates = counts / shots
    delta = np.sum(weights * (rates[..., 1, :, :] - rates[..., 0, :, :]), axis=-1)
    variance = np.sum(weights ** 2 * (
        rates[..., 1, :, :] * (1 - rates[..., 1, :, :]) / shots[..., 1, :, :] +
        rates[..., 0, :, :] * (1 - rates[..., 0, :, :]) / shots[..., 0, :, :]),
        axis=-1)
    return delta, variance


def exact_contrast(probability: np.ndarray,
                   shots_per_label: int = SHOTS_PER_LABEL) -> tuple[np.ndarray, np.ndarray]:
    """Contrast and variance at the design budget from exact probabilities."""
    shots = cell_shots(shots_per_label)
    return contrast(probability * shots, shots, design_weights(shots_per_label))


def chi3_survival(values) -> np.ndarray:
    return np.vectorize(audit3.chi_square_three_survival)(np.asarray(values, dtype=float))


def wald(delta_a, var_a, delta_b, var_b) -> tuple[np.ndarray, np.ndarray]:
    statistic = np.sum((np.asarray(delta_a) - delta_b) ** 2 /
                       (np.asarray(var_a) + var_b), axis=-1)
    return statistic, chi3_survival(statistic)


def pooled(table: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum a stored table over pulse signs: (joint, clock, shots)."""
    shots = sum(np.asarray(v, dtype=np.int64) for v in table["shots_by_sign"].values())
    joint = sum(np.asarray(v, dtype=np.int64) for v in table["joint_by_sign"].values())
    clock = sum(np.asarray(v, dtype=np.int64) for v in table["clock_by_sign"].values())
    return joint, clock, shots


def total_preparations(tables: dict) -> int:
    return int(sum(pooled(table)[2].sum() for table in tables.values()))


# --------------------------------------------------------------------------
# Seeds and the twirl split
# --------------------------------------------------------------------------

def split_table(seed: int, shots_per_label: int = SHOTS_PER_LABEL) -> dict:
    """Per-cell number of sigma=+1 shots in the twirl condition."""
    rng = np.random.default_rng(seed)
    shots = cell_shots(shots_per_label)
    return {name: rng.binomial(shots, 0.5) for name, _, _ in CLASSES}


def seed_for(base: int, class_index: int, condition_index: int, label: int,
             block: int, axis: int, sign_index: int) -> int:
    return (base + 1_000_000 * class_index + 100_000 * condition_index +
            1_000 * label + 10 * (3 * block + axis) + sign_index)


def seed_set(base: int, classes: int, conditions: int, signs: int,
             labels: int = LABELS, blocks: int = 2, axes: int = N) -> set[int]:
    """Every :func:`seed_for` value drawn from *base*, for seed-overlap tests.

    The span above *base* exceeds 1e6 as soon as there are two classes, so
    bases must sit at least 1e7 apart (see docs/PREREGISTRATION_GUIDE.md §6).
    """
    return {seed_for(base, k, c, label, block, axis, s)
            for k in range(classes) for c in range(conditions) for label in range(labels)
            for block in range(blocks) for axis in range(axes) for s in range(signs)}


# --------------------------------------------------------------------------
# Calibration audit (before acquisition)
# --------------------------------------------------------------------------

def calibration(exact: dict, seed: int, shots_per_label: int = SHOTS_PER_LABEL, *,
                comparison_panels: int = CALIBRATION_PANELS,
                weak_panels: int = CALIBRATION_WEAK_PANELS) -> dict:
    """Pre-acquisition audit; the panel defaults are those of stages 27b-29b.

    New protocols should raise *weak_panels* (see docs/PREREGISTRATION_GUIDE.md)
    and may judge rates with :func:`binomial_calibration_check`.
    """
    rng = np.random.default_rng(seed)
    shots = cell_shots(shots_per_label)
    weights, alloc = design_weights(shots_per_label), allocation(shots_per_label)
    comparison = {}
    for name in ALLOWED:
        probability = exact[name]["plus"]
        size = (comparison_panels, 2, N, LABELS)
        first = rng.binomial(shots, probability, size=size)
        second = rng.binomial(shots, probability, size=size)
        _, pvalues = wald(*contrast(first, shots, weights),
                          *contrast(second, shots, weights))
        rate = float(np.mean(pvalues <= 0.05))
        comparison[name] = {
            "false_positive_rate_at_0.05": rate,
            "false_positive_rate_at_family_threshold": float(
                np.mean(pvalues <= FAMILY_THRESHOLD)),
            "passed": bool(0.035 <= rate <= 0.065),
        }
    weak_rows = {}
    for label, name, condition in (("conjugate_plus", "conjugate_partner", "plus"),
                                   ("same_support_twirl", "same_support", "twirl")):
        probability = exact[name][condition]
        pvalues = []
        for _ in range(weak_panels):
            first = rng.binomial(alloc, probability[0])
            second = rng.binomial(alloc, probability[1])
            test = weak.weak_null_test(first, second, alloc,
                                       CALIBRATION_WEAK_BOOTSTRAPS, rng)
            pvalues.append(test["weak_null_bootstrap_pvalue"])
        rate = float(np.mean(np.asarray(pvalues) <= 0.05))
        weak_rows[label] = {"false_positive_rate_at_0.05": rate,
                            "passed": bool(0.02 <= rate <= 0.09)}
    return {
        "comparison_test": comparison,
        "weak_null_test": weak_rows,
        "comparison_passed": all(row["passed"] for row in comparison.values()),
        "weak_null_passed": all(row["passed"] for row in weak_rows.values()),
    }


# --------------------------------------------------------------------------
# Acquisition
# --------------------------------------------------------------------------

Builder = Callable[[int, int, np.ndarray, int], object]


def sign_tables(condition: str, name: str, splits: dict,
                shots_per_label: int = SHOTS_PER_LABEL) -> dict:
    shots = cell_shots(shots_per_label)
    if condition == "twirl":
        return {1: splits[name], -1: shots - splits[name]}
    return {1 if condition == "plus" else -1: shots}


def table_jobs(class_index: int, condition_index: int, build: Builder,
               method: str, noise_model, aer_seed: int, splits: dict,
               cells=None) -> tuple[list, list]:
    """Jobs for one (class, condition) table; *cells* optionally restricts it."""
    name, source, return_ = CLASSES[class_index]
    by_sign = sign_tables(CONDITIONS[condition_index], name, splits)
    jobs, index = [], []
    for block, axis, label, angles in design.cutoff_one_settings():
        if cells is not None and (block, axis, label) not in cells:
            continue
        for sign_index, (sign, table) in enumerate(by_sign.items()):
            count = int(table[block, axis, label])
            if count == 0:
                continue
            jobs.append((build(source, return_, angles, sign), count,
                         seed_for(aer_seed, class_index, condition_index, label,
                                  block, axis, sign_index), method, noise_model))
            index.append((sign, block, axis, label))
    return jobs, index


def acquire(*, build: Builder, method: str, noise_model, aer_seed: int,
            split_seed: int, checkpoint, header: dict, processes: int = 1) -> dict:
    """Resumable acquisition of all 12 tables; one seeded Aer run per circuit."""
    splits = split_table(split_seed)
    tables = {}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("header") == header:
            tables = saved.get("tables", {})
    started = time.time()
    for class_index, (name, _, _) in enumerate(CLASSES):
        for condition_index, condition in enumerate(CONDITIONS):
            key = f"{name}/{condition}"
            if key in tables:
                print(f"resumed {key}", flush=True)
                continue
            by_sign = sign_tables(condition, name, splits)
            jobs, index = table_jobs(class_index, condition_index, build, method,
                                     noise_model, aer_seed, splits)
            joint = {s: np.zeros((2, N, LABELS), dtype=np.int64) for s in by_sign}
            clock = {s: np.zeros((2, N, LABELS), dtype=np.int64) for s in by_sign}
            for (sign, block, axis, label), (zero, accepted) in zip(
                    index, run_jobs(jobs, processes)):
                joint[sign][block, axis, label] = zero
                clock[sign][block, axis, label] = accepted
            tables[key] = {
                "shots_by_sign": {str(s): t.tolist() for s, t in by_sign.items()},
                "joint_by_sign": {str(s): t.tolist() for s, t in joint.items()},
                "clock_by_sign": {str(s): t.tolist() for s, t in clock.items()},
            }
            checkpoint.write_text(json.dumps({"header": header, "tables": tables}),
                                  encoding="utf-8")
            print(f"completed {key} ({time.time() - started:.0f} s)", flush=True)
    return tables


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def analyze(tables: dict, exact: dict, calibrated: dict, *, bootstrap_seed: int,
            direction_reference: dict,
            shots_per_label: int = SHOTS_PER_LABEL,
            residual_key: str = "standardized_residuals_vs_exact",
            reference_analysis: dict | None = None,
            reference_key: str = "observed_difference_norm_ratio_vs_reference") -> dict:
    """Frozen analysis of the 12-test family plus exploratory summaries.

    *direction_reference* maps each allowed class to the vector that the
    observed plus-minus difference must point along (secondary prediction).
    *reference_analysis* (optional) is an earlier run's analysis used for the
    exploratory norm ratio of observed differences.
    """
    weights, alloc = design_weights(shots_per_label), allocation(shots_per_label)
    estimates, exact_contrasts, acceptance = {}, {}, {}
    for name, _, _ in CLASSES:
        for condition in CONDITIONS:
            joint, clock, shots = pooled(tables[f"{name}/{condition}"])
            if np.any(joint > clock):
                raise AssertionError("joint count exceeds clock acceptance")
            estimates[(name, condition)] = contrast(joint, shots, weights)
            exact_contrasts[(name, condition)] = exact_contrast(exact[name][condition],
                                                               shots_per_label)[0]
            acceptance[f"{name}/{condition}"] = float(clock.sum() / shots.sum())

    positive = {}
    for test, name, first, second in POSITIVE:
        statistic, pvalue = wald(*estimates[(name, first)], *estimates[(name, second)])
        positive[test] = {
            "class": name, "comparison": f"{first} vs {second}",
            "wald_chi_square_df3": float(statistic), "pvalue": float(pvalue),
            "observed_difference": (estimates[(name, first)][0] -
                                    estimates[(name, second)][0]).tolist(),
            "exact_difference": (exact_contrasts[(name, first)] -
                                 exact_contrasts[(name, second)]).tolist(),
            "passed": bool(pvalue <= FAMILY_THRESHOLD),
        }

    rng = np.random.default_rng(bootstrap_seed)
    null = {}
    for test, name, condition in NULLS:
        joint, _, shots = pooled(tables[f"{name}/{condition}"])
        if np.any(shots != alloc):
            raise AssertionError("pooled shots differ from the design allocation")
        result = weak.weak_null_test(joint[0], joint[1], alloc, BOOTSTRAPS, rng)
        null[test] = {
            "class": name, "condition": condition,
            "weak_null_bootstrap_pvalue": result["weak_null_bootstrap_pvalue"],
            "wald_chi_square_df3": result["wald_chi_square_df3"],
            "chi_square_df3_pvalue_crosscheck":
                result["chi_square_df3_pvalue_crosscheck"],
            "observed_contrast": result["axis_differences"],
            "exact_contrast": exact_contrasts[(name, condition)].tolist(),
            "passed": bool(result["weak_null_bootstrap_pvalue"] > NULL_LEVEL),
        }

    direction = {}
    for index, name in enumerate(ALLOWED, start=1):
        observed = estimates[(name, "plus")][0] - estimates[(name, "minus")][0]
        product = float(observed @ np.asarray(direction_reference[name]))
        direction[f"D{index}"] = {"class": name, "inner_product": product,
                                  "passed": bool(product > 0)}

    kept = {}
    for name in ALLOWED:
        table = tables[f"{name}/twirl"]
        by_sign = {sign: contrast(
            np.asarray(table["joint_by_sign"][sign], dtype=np.int64),
            np.asarray(table["shots_by_sign"][sign], dtype=np.int64), weights)
            for sign in ("1", "-1")}
        statistic, pvalue = wald(*by_sign["1"], *by_sign["-1"])
        kept[name] = {"wald_chi_square_df3": float(statistic), "pvalue": float(pvalue),
                      "observed_sign_difference":
                          (by_sign["1"][0] - by_sign["-1"][0]).tolist()}

    exploratory = {
        "twirl_with_record_kept_plus_vs_minus": kept,
        residual_key: {
            f"{name}/{condition}": ((delta - exact_contrasts[(name, condition)]) /
                                    np.sqrt(variance)).tolist()
            for (name, condition), (delta, variance) in estimates.items()},
        "twirl_projection_ratio_onto_plus": {
            name: float(estimates[(name, "twirl")][0] @ estimates[(name, "plus")][0] /
                        (estimates[(name, "plus")][0] @ estimates[(name, "plus")][0]))
            for name in ALLOWED},
        "clock_acceptance": acceptance,
    }
    if reference_analysis is not None:
        exploratory[reference_key] = {
            test: float(np.linalg.norm(positive[test]["observed_difference"]) /
                        np.linalg.norm(reference_analysis["positive_family"][test][
                            "observed_difference"]))
            for test in positive}

    withheld = []
    if not calibrated["comparison_passed"]:
        withheld += list(positive)
    if not calibrated["weak_null_passed"]:
        withheld += list(null)
    return {
        "positive_family": positive,
        "null_predictions": null,
        "secondary_direction": direction,
        "family_threshold": FAMILY_THRESHOLD,
        "null_level": NULL_LEVEL,
        "all_positive_passed": all(row["passed"] for row in positive.values()),
        "all_null_passed": all(row["passed"] for row in null.values()),
        "all_secondary_passed": all(row["passed"] for row in direction.values()),
        "withheld_by_calibration": withheld,
        "exploratory": exploratory,
        "total_preparations": total_preparations(tables),
    }


# --------------------------------------------------------------------------
# Design aids added after the stage-29 review (2026-12-01).  They leave the
# frozen analyses of stages 27b-29b unchanged; new protocols may adopt them.
# --------------------------------------------------------------------------

def null_family_decision(null_predictions: dict, alpha: float = 0.05) -> dict:
    """Family-level reading of the no-detection predictions (Bonferroni).

    Judging m true nulls each at *alpha* fails with probability about
    1 - (1 - alpha)**m (26.5% for six at 0.05).  Here the family fails only
    if some test rejects at alpha / m, so a false failure has probability at
    most *alpha* when every null is true.
    """
    tests = len(null_predictions)
    threshold = alpha / tests
    pvalues = {test: row["weak_null_bootstrap_pvalue"]
               for test, row in null_predictions.items()}
    rejected = sorted(test for test, value in pvalues.items() if value <= threshold)
    return {"tests": tests, "alpha": alpha, "threshold": threshold,
            "smallest_pvalue": min(pvalues.values()), "rejected": rejected,
            "passed": not rejected}


def _retention_terms(delta, variance, reference) -> tuple[float, float]:
    reference = np.asarray(reference, dtype=float)
    norm = float(reference @ reference)
    ratio = float(np.asarray(delta) @ reference) / norm
    error = math.sqrt(float(np.asarray(variance) @ (reference * reference))) / norm
    return ratio, error


def twirl_retention(tables: dict, exact: dict, *, shots_per_label: int = SHOTS_PER_LABEL,
                    alpha: float = 0.05, margin: float = 0.5) -> dict:
    """Upper confidence bound on the share of the contrast that survives the twirl.

    For each allowed class, R = <Delta_twirl, u> / <u, u> with u the exact
    plus-condition contrast: the interference account predicts R near 0 and a
    twirl that changes nothing gives R = 1.  The one-sided bound at
    alpha / (number of classes) must lie below *margin*.  Unlike a
    non-rejection, a passing bound is evidence with known power
    (:func:`retention_power`).
    """
    weights = design_weights(shots_per_label)
    z = NormalDist().inv_cdf(1 - alpha / len(ALLOWED))
    rows = {}
    for name in ALLOWED:
        joint, _, shots = pooled(tables[f"{name}/twirl"])
        delta, variance = contrast(joint, shots, weights)
        reference = exact_contrast(exact[name]["plus"], shots_per_label)[0]
        ratio, error = _retention_terms(delta, variance, reference)
        bound = ratio + z * error
        rows[name] = {"ratio": ratio, "standard_error": error, "upper_bound": bound,
                      "passed": bool(bound < margin)}
    return {"alpha": alpha, "margin": margin, "z": z, "classes": rows,
            "passed": all(row["passed"] for row in rows.values())}


def retention_power(exact: dict, *, shots_per_label: int = SHOTS_PER_LABEL,
                    alpha: float = 0.05, margin: float = 0.5) -> dict:
    """Exact-model power of :func:`twirl_retention` before any data exist."""
    z = NormalDist().inv_cdf(1 - alpha / len(ALLOWED))
    rows = {}
    for name in ALLOWED:
        delta, variance = exact_contrast(exact[name]["twirl"], shots_per_label)
        reference = exact_contrast(exact[name]["plus"], shots_per_label)[0]
        ratio, error = _retention_terms(delta, variance, reference)
        rows[name] = {"expected_ratio": ratio, "standard_error": error,
                      "power": NormalDist().cdf((margin - ratio) / error - z)}
    return {"alpha": alpha, "margin": margin, "z": z, "classes": rows,
            "minimum_power": min(row["power"] for row in rows.values())}


def binomial_calibration_check(rejections: int, panels: int, nominal: float = 0.05,
                               alpha: float = 0.01) -> dict:
    """Exact two-sided binomial test of a calibration rejection count.

    Replaces fixed acceptance bands such as [0.02, 0.09] at 200 panels, where
    0.09 already sits 2.6 standard errors above 0.05 yet passes.
    """
    pvalue = float(binomtest(rejections, panels, nominal).pvalue)
    return {"rejections": rejections, "panels": panels, "rate": rejections / panels,
            "nominal": nominal, "pvalue": pvalue, "passed": bool(pvalue > alpha)}


def pilot_shots_for_expected_count(minimum_probability: float, target: float = 16.0,
                                   start_exponent: int = 10, max_exponent: int = 40) -> int:
    """Smallest power-of-two shots per cell giving the rarest category *target* counts.

    Computed from the exact probabilities before a pilot is frozen, so a
    minimum-expected-count criterion cannot fail by construction (as the
    first stage-29a pilot did: 6.17e-5 x 65,536 = 4.04 < 5).
    """
    if not 0 < minimum_probability <= 1:
        raise ValueError("minimum_probability must lie in (0, 1]")
    for exponent in range(start_exponent, max_exponent + 1):
        if minimum_probability * (1 << exponent) >= target:
            return 1 << exponent
    raise ValueError("target not reachable within the exponent range")

