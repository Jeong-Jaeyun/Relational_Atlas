"""Stage 29c: independent replication of 29b under the revised null design.

Frozen in notes/research_protocol29c_replication_2026-12-01.md, committed
before this module.  Same pinned design, sampler and budget as 29b with new
seeds.  The no-detection predictions are judged as a family at 0.05/6 and
complemented by one-sided twirl-retention bounds; calibration uses 1,000
weak-null panels and exact binomial checks.  Failures are recorded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout29b_code_preserving_twirl_shots as b29
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol29c_replication_2026-12-01.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout29c_replication.json"
CHECKPOINT = PROJECT_ROOT / "tmp" / "qiskit_rank_holdout29c_replication_checkpoint.json"
SHOTS_PER_LABEL = b29.SHOTS_PER_LABEL
MULTINOMIAL_SEED = 202612600
SPLIT_SEED = 202612701
BOOTSTRAP_SEED = 202612702
CALIBRATION_SEED = 202612703
COMPARISON_PANELS = 2000
WEAK_PANELS = 1000
CALIBRATION_ALPHA = 0.01
ALPHA = 0.05
RETENTION_MARGIN = 0.5


def calibration(exact: dict) -> dict:
    """27b-style audit with 1,000 weak-null panels, judged by binomial tests."""
    audit = family.calibration(exact, CALIBRATION_SEED, SHOTS_PER_LABEL,
                               comparison_panels=COMPARISON_PANELS,
                               weak_panels=WEAK_PANELS)
    comparison = {
        name: family.binomial_calibration_check(
            round(row["false_positive_rate_at_0.05"] * COMPARISON_PANELS),
            COMPARISON_PANELS, alpha=CALIBRATION_ALPHA)
        for name, row in audit["comparison_test"].items()}
    weak = {
        name: family.binomial_calibration_check(
            round(row["false_positive_rate_at_0.05"] * WEAK_PANELS),
            WEAK_PANELS, alpha=CALIBRATION_ALPHA)
        for name, row in audit["weak_null_test"].items()}
    return {"audit": audit, "binomial_comparison": comparison, "binomial_weak_null": weak,
            "comparison_passed": all(row["passed"] for row in comparison.values()),
            "weak_null_passed": all(row["passed"] for row in weak.values())}


def analyze(tables: dict, exact: dict, calibrated: dict) -> dict:
    direction = {}
    for name in family.ALLOWED:
        plus = family.exact_contrast(exact[name]["plus"], SHOTS_PER_LABEL)[0]
        minus = family.exact_contrast(exact[name]["minus"], SHOTS_PER_LABEL)[0]
        direction[name] = (plus - minus) / 2
    analysis = family.analyze(tables, exact, calibrated, bootstrap_seed=BOOTSTRAP_SEED,
                              direction_reference=direction,
                              shots_per_label=SHOTS_PER_LABEL)
    null_family = family.null_family_decision(analysis["null_predictions"], ALPHA)
    retention = family.twirl_retention(tables, exact, shots_per_label=SHOTS_PER_LABEL,
                                       alpha=ALPHA, margin=RETENTION_MARGIN)
    withheld = analysis["withheld_by_calibration"]
    criteria = {
        "positive_family": analysis["all_positive_passed"],
        "null_family": null_family["passed"],
        "twirl_retention": retention["passed"],
        "calibration_not_withholding": not withheld,
    }
    return {"analysis": analysis, "null_family": null_family, "twirl_retention": retention,
            "retention_design_power": family.retention_power(
                exact, shots_per_label=SHOTS_PER_LABEL, alpha=ALPHA, margin=RETENTION_MARGIN),
            "criteria": criteria, "confirmatory_passed": all(criteria.values()),
            "exploratory_individual_nominal_nulls_all_passed": analysis["all_null_passed"]}


def study(checkpoint: Path = CHECKPOINT) -> dict:
    events, exact, gate = b29.validated_inputs()
    calibrated = calibration(exact)
    print(json.dumps({k: calibrated[k] for k in ("comparison_passed", "weak_null_passed")}),
          flush=True)
    splits = family.split_table(SPLIT_SEED, SHOTS_PER_LABEL)
    tables = b29.acquire(events, splits, checkpoint, multinomial_seed=MULTINOMIAL_SEED,
                         split_seed=SPLIT_SEED)
    judged = analyze(tables, exact, calibrated)
    if judged["analysis"]["total_preparations"] != b29.TOTAL_PREPARATIONS:
        raise ValueError("actual preparations differ from the registered budget")
    output = {"protocol": PROTOCOL,
              "parameters": {"angle": b29.ANGLE, "shots_per_label": SHOTS_PER_LABEL,
                             "allocation": b29.ALLOCATION,
                             "acquisition": "multinomial_from_exact_aer",
                             "multinomial_seed_base": MULTINOMIAL_SEED, "split_seed": SPLIT_SEED,
                             "bootstrap_seed": BOOTSTRAP_SEED,
                             "calibration_seed": CALIBRATION_SEED,
                             "comparison_panels": COMPARISON_PANELS, "weak_panels": WEAK_PANELS,
                             "calibration_alpha": CALIBRATION_ALPHA, "alpha": ALPHA,
                             "retention_margin": RETENTION_MARGIN,
                             "bootstraps": family.BOOTSTRAPS},
              "design_and_pilot_gate": gate, "calibration": calibrated,
              "twirl_splits": {name: values.tolist() for name, values in splits.items()},
              "tables": tables, **judged}
    b29.write_record(RESULT, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    if args.checks_only:
        _, exact, gate = b29.validated_inputs()
        print(json.dumps({"gate_noncentralities": gate["noncentralities"],
                          "retention_power": family.retention_power(
                              exact, shots_per_label=SHOTS_PER_LABEL)}, indent=2))
        return
    output = study()
    print(json.dumps({"criteria": output["criteria"],
                      "confirmatory_passed": output["confirmatory_passed"],
                      "null_family": output["null_family"],
                      "retention": {k: round(v["upper_bound"], 4) for k, v in
                                    output["twirl_retention"]["classes"].items()}}, indent=2))


if __name__ == "__main__":
    main()
