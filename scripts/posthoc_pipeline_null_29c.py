"""Post hoc end-to-end null check of the 29b/29c pipeline (2026-12-01). NOT preregistered.

The preregistered calibration audits draw binomial joint counts straight from
the exact probabilities and test only the statistic.  This script replays the
whole acquisition path used by 29b/29c -- per-cell multinomial categories,
binomial twirl split, per-sign tables, pooling, contrasts -- for the six
no-detection tables (twirled allowed classes; conjugate under plus, minus,
twirl), whose exact contrasts are null, and applies the same weak-null test.
It reports per-test and family-level (0.05/6) false-rejection rates.

Usage:  python scripts/posthoc_pipeline_null_29c.py [--replicates 500] [--processes 6]
Writes results/posthoc_pipeline_null_29c_2026-12-01.json.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

OUTPUT = PROJECT_ROOT / "results" / "posthoc_pipeline_null_29c_2026-12-01.json"
BASE = 2026120500
BOOTSTRAPS = 999


def _replicates(job: tuple) -> list[dict]:
    first, count = job
    from relational_atlas_i01.holdout import _twirl_family as family
    from relational_atlas_i01.holdout import qiskit_rank_holdout4b_weaknull as weak
    from relational_atlas_i01.holdout import qiskit_rank_holdout29b_code_preserving_twirl_shots as b29
    events, _, _ = b29.validated_inputs()
    spl = b29.SHOTS_PER_LABEL
    alloc = family.allocation(spl)
    weights = family.design_weights(spl)
    rows = []
    for replicate in range(first, first + count):
        base = BASE + 10_000_000 * replicate
        rng = np.random.default_rng(base + 7)
        splits = family.split_table(base + 1, spl)
        pvalues = {}
        for test, name, condition in family.NULLS:
            class_index = [c[0] for c in b29.design.CLASSES].index(name)
            condition_index = family.CONDITIONS.index(condition)
            joint = np.zeros((2, b29.design.N, len(alloc)), dtype=np.int64)
            for sign_index, (sign, shots) in enumerate(
                    family.sign_tables(condition, name, splits, spl).items()):
                probabilities = events[name][b29.design.SIGNS.index(sign)]
                for block, axis, label in np.ndindex(b29.design.SHAPE):
                    seed = family.seed_for(base, class_index, condition_index, label,
                                           block, axis, sign_index)
                    joint[block, axis, label] += b29.design.multinomial_events(
                        int(shots[block, axis, label]),
                        probabilities[block, axis, label], seed)[0]
            pvalues[test] = weak.weak_null_test(joint[0], joint[1], alloc, BOOTSTRAPS,
                                                rng)["weak_null_bootstrap_pvalue"]
        rows.append(pvalues)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()
    from relational_atlas_i01.holdout import _twirl_family as family
    blocks = [(start, min(25, args.replicates - start))
              for start in range(0, args.replicates, 25)]
    with ProcessPoolExecutor(args.processes) as pool:
        rows = [row for block in pool.map(_replicates, blocks) for row in block]
    tests = [test for test, *_ in family.NULLS]
    per_test = {test: family.binomial_calibration_check(
        sum(row[test] <= 0.05 for row in rows), len(rows)) for test in tests}
    family_failures = sum(min(row.values()) <= 0.05 / 6 for row in rows)
    any_nominal = sum(min(row.values()) <= 0.05 for row in rows)
    output = {
        "note": "Post hoc end-to-end null check; not preregistered; recorded verdicts unchanged.",
        "replicates": len(rows), "bootstraps": BOOTSTRAPS, "seed_base": BASE,
        "per_test_rate_at_0.05": per_test,
        "family_failure_rate_at_0.05_over_6": {
            "failures": family_failures, "rate": family_failures / len(rows),
            "design_bound": 0.05},
        "any_nominal_rejection_rate": {"count": any_nominal, "rate": any_nominal / len(rows),
                                       "independent_expectation": 1 - 0.95 ** 6},
        "pvalues": rows,
    }
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "pvalues"}, indent=2))


if __name__ == "__main__":
    main()
