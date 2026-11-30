"""Stage 28a: exact noise robustness of the twirl on/off discrimination.

Frozen in notes/research_protocol28a_noisy_twirl_2026-11-30.md, committed
before this module.  Thirteen scenarios (ideal; amplitude damping, phase
damping, readout flips and their combination at three levels) on the stage-27b
circuit.  Each circuit is run separately as an exact Aer density matrix; the
joint event is the all-zero outcome after symmetric readout flips.  Criteria
are recorded with observed values; failures are reported, not raised.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import amplitude_damping_error, phase_damping_error

from relational_atlas_i01.paths import PROJECT_ROOT
from relational_atlas_i01.holdout import qiskit_rank_holdout7_noise_stress as noise
from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design
from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as stage27b


RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout28a_noisy_twirl.json"
PROTOCOL = "notes/research_protocol28a_noisy_twirl_2026-11-30.md"
N, LABELS = design.N, design.LABELS
ANGLE = stage27b.ANGLE
LEVELS = (0.001, 0.01, 0.03)
KINDS = ("AD", "PD", "RO", "COMB")
SIGN_PAIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
POSITIVE_MIN = 20.0
NULL_MAX = 1.0
PD_TWIRL_MAX = 1e-7
ZERO = 1e-14
ALLOWED = stage27b.ALLOWED


def scenarios():
    yield "ideal", None, 0.0
    for kind in KINDS:
        for level in LEVELS:
            yield f"{kind}_{level:.3f}", kind, level


def error_slots(kind: str | None, level: float) -> tuple[dict, float]:
    """Channel insertions per barrier slot, plus the readout flip rate."""
    slots: dict = {}
    if kind in ("AD", "COMB"):
        damping = amplitude_damping_error(level).to_instruction()
        slots.setdefault(1, []).extend(
            [lambda qc, q=q, op=damping: qc.append(op, [q]) for q in range(8)])
    if kind in ("PD", "COMB"):
        dephasing = phase_damping_error(level).to_instruction()
        slots.setdefault(2, []).extend(
            [lambda qc, q=q, op=dephasing: qc.append(op, [q]) for q in range(6)])
    readout = level if kind in ("RO", "COMB") else 0.0
    return slots, readout


def signed_pulses(source: int, return_: int, sign_a: int, sign_b: int) -> dict:
    return {1: [lambda qc: qc.rx(sign_a * ANGLE, source)],
            2: [lambda qc: qc.rx(-sign_b * ANGLE, return_)]}


def joint_grid(template, slots: dict, readout: float, simulator) -> np.ndarray:
    base, theta, _ = template
    values = np.zeros((2, N, LABELS))
    for block, axis, label, angles in design.cutoff_one_settings():
        circuit = base.assign_parameters(
            {theta[i]: float(angles[i]) for i in range(N)})
        circuit = design.insert_at_barriers(circuit, slots)
        circuit.save_probabilities()
        result = simulator.run(circuit, shots=1).result()
        if not result.success:
            raise RuntimeError(result.status)
        probabilities = np.asarray(result.data(0)["probabilities"], dtype=float)
        values[block, axis, label] = noise.readout_events(probabilities, readout)[0]
    return values


def single_lambda(probability: np.ndarray) -> float:
    delta, variance = stage27b.exact_contrast(probability)
    return float(np.sum(delta ** 2 / variance))


def pair_lambda(first: np.ndarray, second: np.ndarray) -> float:
    delta_a, var_a = stage27b.exact_contrast(first)
    delta_b, var_b = stage27b.exact_contrast(second)
    return float(np.sum((delta_a - delta_b) ** 2 / (var_a + var_b)))


def evaluate(conditions: dict) -> dict:
    """Noncentralities of the stage-27b family for one scenario."""
    positive = {test: pair_lambda(conditions[name][first], conditions[name][second])
                for test, name, first, second in stage27b.POSITIVE}
    null = {test: single_lambda(conditions[name][condition])
            for test, name, condition in stage27b.NULLS}
    return {"positive_lambda": positive, "null_lambda": null}


def study(workers: int) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    simulator = AerSimulator(method="density_matrix", max_parallel_threads=workers)
    template = design.model15.template(N)
    started = time.time()
    rows = {}
    for scenario, kind, level in scenarios():
        error, readout = error_slots(kind, level)
        conditions = {}
        contrasts = {}
        for name, source, return_ in design.CLASSES:
            by_sign = {pair: joint_grid(template, design.merge_slots(
                error, signed_pulses(source, return_, *pair)), readout, simulator)
                for pair in SIGN_PAIRS}
            conditions[name] = {
                "plus": by_sign[(1, 1)],
                "minus": by_sign[(1, -1)],
                "twirl": (by_sign[(1, 1)] + by_sign[(1, -1)]) / 2,
                "twirl_both": sum(by_sign.values()) / 4,
            }
            contrasts[name] = {
                condition: stage27b.exact_contrast(values)[0].tolist()
                for condition, values in conditions[name].items()}
        rows[scenario] = {"kind": kind, "level": level, "readout": readout,
                          "contrasts": contrasts, **evaluate(conditions)}
        print(f"completed {scenario} ({time.time() - started:.0f} s)", flush=True)
    return judge(rows) | {"rows": rows}


def _max_abs(values) -> float:
    return float(np.max(np.abs(np.asarray(values))))


def judge(rows: dict) -> dict:
    ideal = rows["ideal"]["positive_lambda"]
    p1_error = max(abs(ideal[test] - frozen)
                   for test, frozen in stage27b.FROZEN_LAMBDA.items())
    noisy = [s for s in rows if s != "ideal"]
    p2 = {s: min(rows[s]["positive_lambda"].values()) for s in noisy}
    pd = [s for s in noisy if rows[s]["kind"] == "PD"]
    p3_twirl = max(_max_abs(rows[s]["contrasts"][name]["twirl"])
                   for s in pd for name in ALLOWED)
    p3_conjugate = max(_max_abs(rows[s]["contrasts"]["conjugate_partner"][c])
                       for s in pd for c in ("plus", "minus", "twirl"))
    nondiagonal = [s for s in noisy if rows[s]["kind"] in ("AD", "RO", "COMB")]
    p4 = {s: max(rows[s]["null_lambda"].values()) for s in nondiagonal}
    criteria = {
        "P1": {"rule": "ideal Lambda vs frozen 27b values", "observed": p1_error,
               "threshold": 0.06, "passed": bool(p1_error <= 0.06)},
        "P2": {"rule": "min positive Lambda >= 20 in every noisy scenario",
               "observed": p2, "threshold": POSITIVE_MIN,
               "passed": bool(min(p2.values()) >= POSITIVE_MIN)},
        "P3_twirl": {"rule": "PD: max |Delta_twirl| over allowed classes",
                     "observed": p3_twirl, "threshold": PD_TWIRL_MAX,
                     "passed": bool(p3_twirl <= PD_TWIRL_MAX)},
        "P3_conjugate": {"rule": "PD: conjugate max |Delta| (plus, minus, twirl)",
                         "observed": p3_conjugate, "threshold": ZERO,
                         "passed": bool(p3_conjugate <= ZERO)},
        "P4": {"rule": "AD/RO/COMB: max null Lambda (Z1-Z3, N1-N3) <= 1",
               "observed": p4, "threshold": NULL_MAX,
               "passed": bool(max(p4.values()) <= NULL_MAX)},
    }
    selected = None
    for level in sorted(LEVELS, reverse=True):
        scenario = f"COMB_{level:.3f}"
        if p2[scenario] >= POSITIVE_MIN and p4[scenario] <= NULL_MAX:
            selected = scenario
            break
    return {
        "criteria": criteria,
        "all_preregistered_checks_passed": all(c["passed"] for c in criteria.values()),
        "stage28b_selected_scenario": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = study(args.workers)
    output = {"protocol": PROTOCOL,
              "parameters": {"n": N, "labels": LABELS, "angle": ANGLE,
                             "levels": LEVELS, "kinds": KINDS,
                             "sign_pairs": SIGN_PAIRS,
                             "lambda_budget_shots_per_label":
                                 stage27b.SHOTS_PER_LABEL,
                             "workers": args.workers},
              **output}
    RESULT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "criteria": {k: {"observed": v["observed"], "passed": v["passed"]}
                     for k, v in output["criteria"].items()},
        "all_preregistered_checks_passed": output["all_preregistered_checks_passed"],
        "stage28b_selected_scenario": output["stage28b_selected_scenario"],
    }, indent=2))


if __name__ == "__main__":
    main()
