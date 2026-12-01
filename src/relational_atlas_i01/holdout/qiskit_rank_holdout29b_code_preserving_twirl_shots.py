"""Stage 29b: finite-shot sign and twirl tests of the cutoff-two circuit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as design
from relational_atlas_i01.holdout import qiskit_rank_holdout29a2_sampler_audit as audit
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol29b_code_preserving_twirl_shots_2026-11-30.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout29b_code_preserving_twirl_shots.json"
CHECKPOINT = PROJECT_ROOT / "tmp" / "qiskit_rank_holdout29b_code_preserving_twirl_shots_checkpoint.json"
SHOTS_PER_LABEL = 1 << 24
ANGLE = 2.0
ALLOCATION = [22649242, 20438364, 15470567, 11486704, 11486704, 15470567, 20438364]
TOTAL_PREPARATIONS = 8_455_716_864
MULTINOMIAL_SEED = 202612200
SPLIT_SEED = 202612301
BOOTSTRAP_SEED = 202612302
CALIBRATION_SEED = 202612303
FROZEN_LAMBDA = {"S1": 1261.4512, "S2": 127.6753, "S3": 6077.2741,
                 "W1": 300.6955, "W2": 30.6428, "W3": 1500.9207}


def validated_inputs() -> tuple[dict, dict, dict]:
    selection, events = audit.frozen_design()
    if (selection["angle"] != ANGLE or
            selection["selected_budget"]["shots_per_label"] != SHOTS_PER_LABEL or
            selection["allocation"] != ALLOCATION or
            family.allocation(SHOTS_PER_LABEL).tolist() != ALLOCATION or
            selection["total_preparations"] != TOTAL_PREPARATIONS):
        raise ValueError("stage 29b setup differs from the registered design")
    exact = design.condition_probabilities({name: table[..., 0] for name, table in events.items()})
    lambdas = design.noncentralities(exact, SHOTS_PER_LABEL)
    if ({test: round(value, 4) for test, value in lambdas["positive"].items()} != FROZEN_LAMBDA or
            min(lambdas["positive"].values()) < design.MIN_POSITIVE_LAMBDA or
            max(lambdas["null"].values()) > design.NULL_LAMBDA_LIMIT):
        raise ValueError("exact noncentralities differ from the registered design")

    source = audit.RESULT.read_text(encoding="utf-8")
    saved = json.loads(source)
    pilot = saved["pilot"]
    if (saved["protocol"] != audit.PROTOCOL or saved["design_sha256"] != audit.DESIGN_SHA256 or
            saved["angle"] != ANGLE or not saved["ready_for_29b"] or
            pilot["shots_per_signed_cell_per_method"] != audit.SHOTS_PER_CELL or
            pilot["aer_seed_base"] != audit.AER_SEED or
            pilot["multinomial_seed_base"] != audit.MULTINOMIAL_SEED):
        raise ValueError("the independent stage 29a2 gate has not passed")
    checks = design.pilot_statistics(pilot["raw_category_counts"], events, audit.SHOTS_PER_CELL)
    if not all(check["passed"] for check in checks.values()):
        raise ValueError("the stage 29a2 counts do not reproduce a passing gate")
    return events, exact, {
        "noncentralities": lambdas,
        "design_sha256": audit.DESIGN_SHA256,
        "pilot_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "pilot_criteria": checks,
    }


def write_record(path: Path, data: dict) -> None:
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def acquire(events: dict, splits: dict, checkpoint: Path = CHECKPOINT, *,
            multinomial_seed: int = MULTINOMIAL_SEED, split_seed: int = SPLIT_SEED) -> dict:
    """Resume per-condition tables pinned to the frozen design and seeds.

    The seed arguments default to this stage's; stage 29c passes its own.
    """
    header = {"design_sha256": audit.DESIGN_SHA256, "shots_per_label": SHOTS_PER_LABEL,
              "multinomial_seed": multinomial_seed, "split_seed": split_seed}
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    tables = {}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["header"] != header:
            raise ValueError("checkpoint differs from the registered design and seeds")
        tables = saved["tables"]
    for class_index, (name, _, _, _) in enumerate(design.CLASSES):
        for condition_index, condition in enumerate(family.CONDITIONS):
            key = f"{name}/{condition}"
            if key in tables:
                print(f"resumed {key}", flush=True)
                continue
            signs = family.sign_tables(condition, name, splits, SHOTS_PER_LABEL)
            table = {"shots_by_sign": {}, "joint_by_sign": {}, "clock_by_sign": {}}
            for sign_index, (sign, shots) in enumerate(signs.items()):
                sign_probabilities = events[name][design.SIGNS.index(sign)]
                counts = np.empty_like(sign_probabilities, dtype=np.int64)
                for block, axis, label in np.ndindex(design.SHAPE):
                    cell = block, axis, label
                    seed = family.seed_for(multinomial_seed, class_index, condition_index,
                                           label, block, axis, sign_index)
                    counts[cell] = design.multinomial_events(int(shots[cell]),
                                                             sign_probabilities[cell], seed)
                table["shots_by_sign"][str(sign)] = shots.tolist()
                table["joint_by_sign"][str(sign)] = counts[..., 0].tolist()
                table["clock_by_sign"][str(sign)] = counts[..., :2].sum(axis=-1).tolist()
            tables[key] = table
            write_record(checkpoint, {"header": header, "tables": tables})
            print(f"completed {key}", flush=True)
    return tables


def analyze(tables: dict, exact: dict, calibrated: dict) -> dict:
    direction = {}
    for name in family.ALLOWED:
        plus = family.exact_contrast(exact[name]["plus"], SHOTS_PER_LABEL)[0]
        minus = family.exact_contrast(exact[name]["minus"], SHOTS_PER_LABEL)[0]
        direction[name] = (plus - minus) / 2
    return family.analyze(tables, exact, calibrated, bootstrap_seed=BOOTSTRAP_SEED,
                          direction_reference=direction, shots_per_label=SHOTS_PER_LABEL)


def study(events: dict, exact: dict, gate: dict) -> dict:
    calibrated = family.calibration(exact, CALIBRATION_SEED, SHOTS_PER_LABEL)
    print(json.dumps({"calibration": calibrated}, indent=2), flush=True)
    splits = family.split_table(SPLIT_SEED, SHOTS_PER_LABEL)
    tables = acquire(events, splits)
    analysis = analyze(tables, exact, calibrated)
    if analysis["total_preparations"] != TOTAL_PREPARATIONS:
        raise ValueError("actual preparations differ from the registered budget")
    passed = (not analysis["withheld_by_calibration"] and analysis["all_positive_passed"]
              and analysis["all_null_passed"])
    output = {"protocol": PROTOCOL,
              "parameters": {"n": design.N, "cutoff": design.CUTOFF,
                             "clock_bits": design.CLOCK, "angle": ANGLE,
                             "classes": design.CLASSES, "conditions": family.CONDITIONS,
                             "shots_per_label": SHOTS_PER_LABEL, "allocation": ALLOCATION,
                             "acquisition": "multinomial_from_exact_aer",
                             "multinomial_seed_base": MULTINOMIAL_SEED, "split_seed": SPLIT_SEED,
                             "bootstrap_seed": BOOTSTRAP_SEED, "calibration_seed": CALIBRATION_SEED,
                             "bootstraps": family.BOOTSTRAPS},
              "design_and_pilot_gate": gate, "calibration": calibrated,
              "twirl_splits": {name: values.tolist() for name, values in splits.items()},
              "tables": tables, "analysis": analysis, "confirmatory_passed": passed}
    write_record(RESULT, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    events, exact, gate = validated_inputs()
    if args.checks_only:
        print(json.dumps(gate, indent=2))
        return
    output = study(events, exact, gate)
    print(json.dumps({"confirmatory_passed": output["confirmatory_passed"],
                      "result": str(RESULT)}))


if __name__ == "__main__":
    main()
