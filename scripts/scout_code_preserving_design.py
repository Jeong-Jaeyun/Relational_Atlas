"""Shot-free design scouting for a stage-26 (code-preserving) twirl on/off family.

This is design data for the successor stage, not a preregistered experiment.
It computes exact contrasts and stage-27b-style noncentralities (Lambda) for
the code-preserving cutoff-two circuit of stage 26 under three conditions
(plus, minus, return-sign twirl), for several budgets and pulse angles.

Usage (from the project root):
    python scripts/scout_code_preserving_design.py
Writes results/scout_code_preserving_design_2026-11-30.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from relational_atlas_i01.holdout import qiskit_rank_holdout3_shots as shots3  # noqa: E402
from relational_atlas_i01.holdout import qiskit_rank_holdout24_charge_graph as graph  # noqa: E402
from relational_atlas_i01.holdout import qiskit_rank_holdout25_invalid_extension as extension  # noqa: E402
from relational_atlas_i01.holdout import qiskit_rank_holdout26_physical_access as physical  # noqa: E402
from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as stage27b  # noqa: E402

OUTPUT = PROJECT_ROOT / "results" / "scout_code_preserving_design_2026-11-30.json"
N, CUTOFF = graph.N, graph.CUTOFF
CLOCK = graph.clock_bits(N, CUTOFF)
LABELS = 2 * N + 1
ALLOWED = ("same_bit", "other_same_sign", "other_opposite_sign")
BUDGET_EXPONENTS = (20, 22, 24, 26)
ANGLES = (0.83, 1.2, math.pi / 2, 2.0, 2.4, 2.8)


def grids(angle: float) -> dict:
    prepared, reference, _, _ = graph.weights_and_vectors(N, CUTOFF)
    s = math.sin(angle / 2)
    output = {}
    for name, source, return_ in extension.classes(CUTOFF):
        plus = np.zeros((2, N, LABELS))
        minus = np.zeros_like(plus)
        for block, axis, label, angles in graph.settings(N):
            phases = extension.phase_diagonal(N, CUTOFF, angles, "additive")
            _, terms = physical.analytic_probability(
                prepared, reference, phases, source, return_, CUTOFF, CLOCK, angle)
            for table, sign in ((plus, 1), (minus, -1)):
                table[block, axis, label] = abs(
                    terms["diagonal"] + sign * s * s * terms["transfer"]
                ) ** 2 / (1 << CLOCK)
        output[name] = {"plus": plus, "minus": minus, "twirl": (plus + minus) / 2}
    return output


def contrast(probability: np.ndarray, shots_per_label: int):
    allocation = shots3.shot_allocation(shots_per_label, "skewed").astype(float)
    shots = np.broadcast_to(allocation, (2, N, LABELS))
    return stage27b.contrast(probability * shots, shots, allocation / allocation.sum())


def pair_lambda(first, second, shots_per_label: int) -> float:
    delta_a, var_a = contrast(first, shots_per_label)
    delta_b, var_b = contrast(second, shots_per_label)
    return float(np.sum((delta_a - delta_b) ** 2 / (var_a + var_b)))


def single_lambda(probability, shots_per_label: int) -> float:
    delta, variance = contrast(probability, shots_per_label)
    return float(np.sum(delta ** 2 / variance))


def main() -> None:
    frozen = grids(graph.ANGLE)
    budgets = {}
    for exponent in BUDGET_EXPONENTS:
        spl = 1 << exponent
        row = {"total_preparations_12_conditions": 12 * 2 * N * int(
            shots3.shot_allocation(spl, "skewed").sum())}
        for name in ALLOWED:
            row[f"S_{name}"] = pair_lambda(frozen[name]["plus"], frozen[name]["minus"], spl)
            row[f"W_{name}"] = pair_lambda(frozen[name]["plus"], frozen[name]["twirl"], spl)
            row[f"Z_{name}"] = single_lambda(frozen[name]["twirl"], spl)
        for condition in ("plus", "minus", "twirl"):
            row[f"N_conjugate_{condition}"] = single_lambda(
                frozen["conjugate"][condition], spl)
        budgets[f"2^{exponent}"] = row
    angles = {}
    for angle in ANGLES:
        table = grids(angle)
        angles[f"{angle:.4f}"] = {
            "min_W_at_2^20": min(pair_lambda(table[n]["plus"], table[n]["twirl"], 1 << 20)
                                 for n in ALLOWED),
            "min_S_at_2^20": min(pair_lambda(table[n]["plus"], table[n]["minus"], 1 << 20)
                                 for n in ALLOWED),
            "max_Z_at_2^20": max(single_lambda(table[n]["twirl"], 1 << 20)
                                 for n in ALLOWED),
            "max_abs_plus_contrast": max(float(np.max(np.abs(
                contrast(table[n]["plus"], 1 << 20)[0]))) for n in ALLOWED),
        }
    output = {
        "note": "Design scouting only; not a preregistered result.",
        "circuit": {"n": N, "cutoff": CUTOFF, "clock_bits": CLOCK, "labels": LABELS,
                    "frozen_angle": graph.ANGLE, "tau": graph.TAU},
        "joint_probability_range_frozen_angle": [
            float(min(v.min() for e in frozen.values() for v in e.values())),
            float(max(v.max() for e in frozen.values() for v in e.values()))],
        "max_abs_contrast_frozen_angle_2^20": {
            name: {c: float(np.max(np.abs(contrast(v, 1 << 20)[0])))
                   for c, v in table.items()} for name, table in frozen.items()},
        "lambda_by_budget_frozen_angle": budgets,
        "angle_scan": angles,
    }
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"budgets": {k: {m: round(v, 2) for m, v in row.items()
                                      if m[0] in "SW"} for k, row in budgets.items()},
                      "angles": angles}, indent=2))


if __name__ == "__main__":
    main()
