"""Stage 27b: finite-shot twirl on/off family for the paired-access contrast.

Frozen in notes/research_protocol27b_twirl_shots_2026-11-13.md, committed
before the original module.  Three conditions per support class on the
cutoff-one circuit: plus (sigma=+1), minus (sigma=-1) and twirl (independent
random sigma per shot; the per-sign record is stored but discarded by the
confirmatory analysis).  A calibration audit runs before acquisition.

This module defines the stage (circuit, seeds, exact model, frozen Lambda).
The shared statistics, calibration, acquisition and analysis live in
``_twirl_family`` and are re-exported here for stages 28a/28b, scripts and
tests.  The refactor reproduces the recorded run exactly (see the tests).
"""

from __future__ import annotations

import argparse
from functools import cache
import json
import math

import numpy as np

from relational_atlas_i01.paths import PROJECT_ROOT
from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design
from relational_atlas_i01.holdout._twirl_family import (  # noqa: F401 (re-exports)
    ALLOWED, BOOTSTRAPS, CALIBRATION_PANELS, CALIBRATION_WEAK_BOOTSTRAPS,
    CALIBRATION_WEAK_PANELS, CLASSES, CONDITIONS, FAMILY_THRESHOLD, LABELS, N,
    NULL_LEVEL, NULLS, POSITIVE, SHOTS_PER_LABEL, allocation, cell_shots,
    chi3_survival, contrast, design_weights, exact_contrast, pooled,
    total_preparations, wald)


RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout27b_twirl_shots.json"
CHECKPOINT = PROJECT_ROOT / "results" / "qiskit_rank_holdout27b_twirl_shots_checkpoint.json"
PROTOCOL = "notes/research_protocol27b_twirl_shots_2026-11-13.md"
ANGLE = math.pi / 2
AER_SEED = 20261127
SPLIT_SEED = 20261128
BOOTSTRAP_SEED = 20261129
CALIBRATION_SEED = 20261130
FROZEN_LAMBDA = {"S1": 668.7, "S2": 173.0, "S3": 502.4,
                 "W1": 149.9, "W2": 41.3, "W3": 117.5}


def exact_probabilities() -> dict:
    prepared, reference = design.sector.vectors(N, design.BETA, design.REFERENCE_BETA)
    output = {}
    for name, source, return_ in CLASSES:
        plus = design.signed_cutoff_one(source, return_, ANGLE, 1, prepared, reference)
        minus = design.signed_cutoff_one(source, return_, ANGLE, -1, prepared, reference)
        output[name] = {"plus": plus, "minus": minus, "twirl": (plus + minus) / 2}
    return output


def exact_lambda(exact: dict) -> dict:
    output = {}
    for test, name, first, second in POSITIVE:
        delta_a, var_a = exact_contrast(exact[name][first])
        delta_b, var_b = exact_contrast(exact[name][second])
        output[test] = float(np.sum((delta_a - delta_b) ** 2 / (var_a + var_b)))
    return output


def split_table() -> dict:
    return family.split_table(SPLIT_SEED)


def seed_for(class_index: int, condition_index: int, label: int,
             block: int, axis: int, sign_index: int) -> int:
    return family.seed_for(AER_SEED, class_index, condition_index, label,
                           block, axis, sign_index)


def calibration(exact: dict) -> dict:
    return family.calibration(exact, CALIBRATION_SEED)


@cache
def _template():
    return design.model15.template(N)


def build_circuit(source: int, return_: int, angles: np.ndarray, sign: int):
    base, theta, _ = _template()
    circuit = base.assign_parameters({theta[i]: float(angles[i]) for i in range(N)})
    circuit = design.insert_at_barriers(circuit, design.pulses(source, return_, ANGLE, sign))
    circuit.measure_all()
    return circuit


def checkpoint_header() -> dict:
    return {"shots_per_label": SHOTS_PER_LABEL, "aer_seed": AER_SEED,
            "split_seed": SPLIT_SEED, "angle": ANGLE}


def acquire(processes: int = 1) -> dict:
    return family.acquire(build=build_circuit, method="statevector", noise_model=None,
                          aer_seed=AER_SEED, split_seed=SPLIT_SEED,
                          checkpoint=CHECKPOINT, header=checkpoint_header(),
                          processes=processes)


def analyze(tables: dict, exact: dict, calibrated: dict) -> dict:
    law = design.sector.angle_law_coefficients(N, design.BETA, design.REFERENCE_BETA)
    return family.analyze(
        tables, exact, calibrated, bootstrap_seed=BOOTSTRAP_SEED,
        direction_reference={name: law[name]["cross_coefficient_C"] for name in ALLOWED})


def checks() -> dict:
    lambdas = exact_lambda(exact_probabilities())
    mismatch = {test: (value, FROZEN_LAMBDA[test]) for test, value in lambdas.items()
                if abs(value - FROZEN_LAMBDA[test]) > 0.06}
    if mismatch:
        raise AssertionError(f"design noncentrality differs from protocol: {mismatch}")
    if int(cell_shots().sum()) * len(CLASSES) * len(CONDITIONS) != 528_482_304:
        raise AssertionError("frozen budget changed")
    return {"exact_lambda": lambdas}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6,
                        help="processes for the per-circuit Aer runs")
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    design_checks = checks()
    if args.checks_only:
        print(json.dumps(design_checks, indent=2))
        return
    exact = exact_probabilities()
    calibrated = calibration(exact)
    print(json.dumps({"calibration": calibrated}, indent=2), flush=True)
    tables = acquire(args.workers)
    analysis = analyze(tables, exact, calibrated)
    output = {
        "protocol": PROTOCOL,
        "parameters": {
            "n": N, "labels": LABELS, "angle": ANGLE,
            "shots_per_label": SHOTS_PER_LABEL,
            "allocation": allocation().tolist(), "conditions": CONDITIONS,
            "aer_seed": AER_SEED, "split_seed": SPLIT_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED, "calibration_seed": CALIBRATION_SEED,
            "bootstraps": BOOTSTRAPS, "workers": args.workers,
        },
        "design_checks": design_checks,
        "calibration": calibrated,
        "twirl_splits": {name: table.tolist() for name, table in split_table().items()},
        "tables": tables,
        "analysis": analysis,
    }
    RESULT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "positive": {k: (round(v["pvalue"], 6), v["passed"])
                     for k, v in analysis["positive_family"].items()},
        "null": {k: (round(v["weak_null_bootstrap_pvalue"], 5), v["passed"])
                 for k, v in analysis["null_predictions"].items()},
        "secondary": {k: v["passed"] for k, v in analysis["secondary_direction"].items()},
        "withheld": analysis["withheld_by_calibration"],
        "total_preparations": analysis["total_preparations"],
    }, indent=2))


if __name__ == "__main__":
    main()
