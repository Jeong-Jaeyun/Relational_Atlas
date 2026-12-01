"""Stage 33: aliasing account of the uniform-label failure for repeated blocks.

Frozen in notes/research_protocol33_repetition_aliasing_2026-12-01.md,
committed before this module.  The repeated cutoff-one block (27a part C) is
evolved with the accumulated charge index Q = sum_t P(x_t) kept as an extra
register, giving label- and block-free amplitudes A_Q.  The uniform-label
contrast is then compared with the aliasing sum over nonzero multiples of L;
a direct run with L' = 53 labels and the onset of |Q - Q'| >= 7 test the
hypothesis.  Criteria are recorded with observed values.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol33_repetition_aliasing_2026-12-01.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout33_repetition_aliasing.json"
N, LABELS = design.N, design.LABELS
SYSTEM = 2 * N
CLOCK_FACTOR = 1 / (1 << design.model15.clock_qubits(N))
SHIFTS = design.model15.SHIFTS
BIAS = design.BIAS
ANGLES = design.REPETITION_ANGLES
REPETITIONS = design.REPETITIONS
LARGE_LABELS = 53
NONZERO_AMPLITUDE = 1e-14
NONZERO_CONTRAST = 1e-12
TOLERANCE = 1e-15
AFFECTED = ("conjugate_partner", "different_pair_same_sign", "different_pair_opposite_sign")

WORDS = np.arange(1 << SYSTEM)
AXIS_CHARGE = np.array([((WORDS >> (2 * a)) & 1) - ((WORDS >> (2 * a + 1)) & 1)
                        for a in range(N)])
CHARGE = AXIS_CHARGE.sum(axis=0)


def q_amplitudes(prepared: np.ndarray, reference: np.ndarray, source: int, return_: int,
                 angle: float, repetitions: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Charge-resolved final amplitudes A_Q (Q values, amplitudes) for one bias axis."""
    offset = int(np.max(np.abs(CHARGE))) * repetitions
    rows = 2 * offset + 1
    amplitudes = np.zeros((rows, len(WORDS)), dtype=complex)
    amplitudes[offset] = prepared
    bias_phase = np.exp(-1j * BIAS * AXIS_CHARGE[axis])
    c, s = math.cos(angle / 2), math.sin(angle / 2)
    for _ in range(repetitions):
        amplitudes = c * amplitudes - 1j * s * amplitudes[:, WORDS ^ (1 << source)]
        shifted = np.zeros_like(amplitudes)
        for charge in np.unique(CHARGE):
            mask = CHARGE == charge
            moved = amplitudes[:, mask] * bias_phase[mask]
            if charge >= 0:
                shifted[charge:, mask] += moved[:rows - charge]
            else:
                shifted[:charge, mask] += moved[-charge:]
        amplitudes = shifted
        amplitudes = c * amplitudes + 1j * s * amplitudes[:, WORDS ^ (1 << return_)]
    return np.arange(-offset, offset + 1), amplitudes @ reference.conj()


def grid_from_amplitudes(charges: np.ndarray, amplitudes: dict, labels: int) -> np.ndarray:
    """p[block, axis, label] = clock * |sum_Q A_Q exp(i phi Q)|^2."""
    values = np.zeros((2, N, labels))
    for block, shift in enumerate(SHIFTS):
        for label in range(labels):
            phi = shift + 2 * math.pi * label / labels
            phase = np.exp(1j * phi * charges)
            for axis in range(N):
                values[block, axis, label] = abs(amplitudes[axis] @ phase) ** 2
    return values * CLOCK_FACTOR


def aliasing_sum(charges: np.ndarray, amplitude: np.ndarray, labels: int) -> float:
    difference = charges[:, None] - charges[None, :]
    keep = (difference % labels == 0) & (difference != 0)
    outer = np.outer(amplitude, amplitude.conj())
    blocks = [np.exp(1j * shift * difference) for shift in SHIFTS]
    return float((CLOCK_FACTOR * np.sum(outer * (blocks[1] - blocks[0]) * keep)).real)


def max_pair_gap(charges: np.ndarray, amplitudes: dict) -> int:
    gap = 0
    for amplitude in amplitudes.values():
        present = charges[np.abs(amplitude) > NONZERO_AMPLITUDE]
        if present.size:
            gap = max(gap, int(present.max() - present.min()))
    return gap


def large_label_uniform(prepared, reference, source, return_, angle, repetitions) -> float:
    uniform = np.full(LARGE_LABELS, 1 / LARGE_LABELS)
    values = np.zeros((2, N, LARGE_LABELS))
    for block, shift in enumerate(SHIFTS):
        for axis in range(N):
            for label in range(LARGE_LABELS):
                angles = np.full(N, shift + 2 * math.pi * label / LARGE_LABELS)
                angles[axis] -= BIAS
                values[block, axis, label] = design.repeated_probability(
                    prepared, reference, design.sector.phase_diagonal(N, angles),
                    source, return_, angle, repetitions)
    return float(np.max(np.abs(design.pooled_contrast(values, uniform))))


def same_support_telescoping(prepared, reference) -> dict:
    """Post hoc (not preregistered): for a = b consecutive blocks telescope.

    R_a(-e) R_a(e) = I between blocks, so k blocks equal R_a(-e) Phi^k R_a(e):
    only Q in {0, +-k} survive and Q - Q' in {0, +-k, +-2k}.  Aliasing at L = 7
    therefore first appears at k = 7.  Checked for k = 1..8 at both angles.
    """
    uniform = np.full(LABELS, 1 / LABELS)
    _, source, return_ = design.CLASSES[0]
    rows = {}
    for angle in ANGLES:
        for k in range(1, 9):
            amplitudes = {}
            for axis in range(N):
                charges, amplitudes[axis] = q_amplitudes(
                    prepared, reference, source, return_, angle, k, axis)
            present = sorted({int(q) for axis in range(N)
                              for q in charges[np.abs(amplitudes[axis]) > NONZERO_AMPLITUDE]})
            values = grid_from_amplitudes(charges, amplitudes, LABELS)
            rows[f"{angle:.6f}_k{k}"] = {
                "charges_present": present,
                "only_zero_and_plus_minus_k": set(present) <= {0, k, -k},
                "max_abs_uniform_contrast_L7": float(np.max(np.abs(
                    design.pooled_contrast(values, uniform))))}
    return rows


def study() -> dict:
    prepared, reference = design.sector.vectors(N, design.BETA, design.REFERENCE_BETA)
    skewed = design.model15.frozen_label_weights(LABELS)
    uniform = np.full(LABELS, 1 / LABELS)
    stored_saved = json.loads(design.RESULT.read_text(encoding="utf-8"))
    stored = stored_saved["C_repetition"]["contrast_table"]
    p0_grid = p0_table = p1 = p2 = 0.0
    rows = {}
    for name, source, return_ in design.CLASSES:
        rows[name] = {}
        for angle in ANGLES:
            for k in REPETITIONS:
                charges, amplitudes = None, {}
                for axis in range(N):
                    charges, amplitudes[axis] = q_amplitudes(
                        prepared, reference, source, return_, angle, k, axis)
                values = grid_from_amplitudes(charges, amplitudes, LABELS)
                direct = design.repeated_grid(source, return_, angle, k, prepared, reference)
                p0_grid = max(p0_grid, float(np.max(np.abs(values - direct))))
                skewed_contrast = design.pooled_contrast(values, skewed)
                uniform_contrast = design.pooled_contrast(values, uniform)
                key = f"{angle:.6f}_k{k}"
                p0_table = max(p0_table,
                               abs(float(np.max(np.abs(skewed_contrast))) -
                                   stored[name][key]["max_abs_contrast_skewed"]),
                               abs(float(np.max(np.abs(uniform_contrast))) -
                                   stored[name][key]["max_abs_contrast_uniform"]))
                aliased = np.array([aliasing_sum(charges, amplitudes[axis], LABELS)
                                    for axis in range(N)])
                p1 = max(p1, float(np.max(np.abs(uniform_contrast - aliased))))
                large = large_label_uniform(prepared, reference, source, return_, angle, k)
                p2 = max(p2, large)
                by_gap = {}
                for axis in range(N):
                    difference = charges[:, None] - charges[None, :]
                    outer = np.outer(amplitudes[axis], amplitudes[axis].conj())
                    for gap in (7, 14):
                        for signed in (gap, -gap):
                            keep = difference == signed
                            term = CLOCK_FACTOR * np.sum(outer * keep * (
                                np.exp(1j * SHIFTS[1] * difference) -
                                np.exp(1j * SHIFTS[0] * difference)))
                            by_gap.setdefault(str(signed), []).append(
                                [float(term.real), float(term.imag)])
                rows[name][key] = {
                    "max_abs_uniform_contrast_L7": float(np.max(np.abs(uniform_contrast))),
                    "max_abs_uniform_contrast_L53": large,
                    "max_pair_gap": max_pair_gap(charges, amplitudes),
                    "aliasing_terms_by_gap_per_axis": by_gap,
                }

    onset = {}
    for name in AFFECTED:
        for angle in ANGLES:
            keys = [f"{angle:.6f}_k{k}" for k in REPETITIONS]
            gap_onset = next((k for k, key in zip(REPETITIONS, keys)
                              if rows[name][key]["max_pair_gap"] >= LABELS), None)
            contrast_onset = next((k for k, key in zip(REPETITIONS, keys)
                                   if rows[name][key]["max_abs_uniform_contrast_L7"]
                                   > NONZERO_CONTRAST), None)
            onset[f"{name}@{angle:.6f}"] = {"gap_onset": gap_onset,
                                            "contrast_onset": contrast_onset,
                                            "equal": gap_onset == contrast_onset}
    criteria = {
        "P0": {"observed": {"grid": p0_grid, "stored_table": p0_table},
               "threshold": TOLERANCE, "passed": bool(max(p0_grid, p0_table) <= TOLERANCE)},
        "P1": {"observed": p1, "threshold": TOLERANCE, "passed": bool(p1 <= TOLERANCE)},
        "P2": {"observed": p2, "threshold": TOLERANCE, "passed": bool(p2 <= TOLERANCE)},
        "P3": {"observed": onset,
               "passed": bool(all(row["equal"] for row in onset.values()))},
    }
    return {"criteria": criteria,
            "all_preregistered_checks_passed": all(c["passed"] for c in criteria.values()),
            "rows": rows,
            "posthoc_same_support_telescoping": same_support_telescoping(prepared, reference)}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    output = {"protocol": PROTOCOL,
              "parameters": {"n": N, "labels": LABELS, "large_labels": LARGE_LABELS,
                             "angles": ANGLES, "repetitions": REPETITIONS,
                             "shifts": SHIFTS, "bias": BIAS},
              **study()}
    RESULT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": output["criteria"],
                      "all_preregistered_checks_passed":
                          output["all_preregistered_checks_passed"]}, indent=2))
    for name, row in output["rows"].items():
        print(name, {key: (value["max_pair_gap"], f"{value['max_abs_uniform_contrast_L7']:.2e}")
                     for key, value in row.items()})


if __name__ == "__main__":
    main()
