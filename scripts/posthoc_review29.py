"""Post hoc review of stages 27b-29b (2026-12-01).  NOT a preregistered analysis.

Recorded verdicts of 27b, 28b and 29b stay as they are.  This script only
supports their interpretation and the design of later protocols:

1. Weak-null type-I rate at the 29b budget with 2,000 panels for two exact
   null models (the Z2 model and conjugate/plus); the preregistered audit
   used 200 panels and hit the upper edge of its band (0.090).
2. The family-level null reading (Bonferroni) applied to the stored results.
3. The twirl-retention upper bound applied to the stored results.
4. The exact-model power of that bound at each stage's design budget.

Usage (from the project root):
    python scripts/posthoc_review29.py [--processes 6]
Writes results/posthoc_review29_2026-12-01.json.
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

OUTPUT = PROJECT_ROOT / "results" / "posthoc_review29_2026-12-01.json"
PANELS = 2000
BLOCKS = 8
BOOTSTRAPS = 999
SEED = 2026120101
NULL_MODELS = (("different_pair_same_sign", "twirl"), ("conjugate_partner", "plus"))


def _panel_block(job: tuple) -> list[float]:
    name, condition, panels, seed = job
    from relational_atlas_i01.holdout import _twirl_family as family
    from relational_atlas_i01.holdout import qiskit_rank_holdout4b_weaknull as weak
    from relational_atlas_i01.holdout import qiskit_rank_holdout29b_code_preserving_twirl_shots as b29
    _, exact, _ = b29.validated_inputs()
    alloc = family.allocation(b29.SHOTS_PER_LABEL)
    probability = exact[name][condition]
    rng = np.random.default_rng(seed)
    return [weak.weak_null_test(rng.binomial(alloc, probability[0]),
                                rng.binomial(alloc, probability[1]),
                                alloc, BOOTSTRAPS, rng)["weak_null_bootstrap_pvalue"]
            for _ in range(panels)]


def weak_null_diagnostic(processes: int) -> dict:
    from relational_atlas_i01.holdout import _twirl_family as family
    output = {}
    for index, (name, condition) in enumerate(NULL_MODELS):
        jobs = [(name, condition, PANELS // BLOCKS, SEED + 1000 * index + block)
                for block in range(BLOCKS)]
        with ProcessPoolExecutor(processes) as pool:
            pvalues = [p for block in pool.map(_panel_block, jobs) for p in block]
        rejections = int(sum(p <= 0.05 for p in pvalues))
        output[f"{name}/{condition}"] = family.binomial_calibration_check(rejections, len(pvalues))
    return output


def stage_inputs() -> dict:
    from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as b27
    from relational_atlas_i01.holdout import qiskit_rank_holdout28b_noisy_twirl_shots as b28
    from relational_atlas_i01.holdout import qiskit_rank_holdout29b_code_preserving_twirl_shots as b29
    _, exact29, _ = b29.validated_inputs()
    return {
        "27b": (b27.RESULT, b27.exact_probabilities(), b27.SHOTS_PER_LABEL),
        "28b": (b28.RESULT, b28.exact_probabilities(6), b28.family.SHOTS_PER_LABEL),
        "29b": (b29.RESULT, exact29, b29.SHOTS_PER_LABEL),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()
    from relational_atlas_i01.holdout import _twirl_family as family
    stages = {}
    for stage, (path, exact, budget) in stage_inputs().items():
        saved = json.loads(path.read_text(encoding="utf-8"))
        stages[stage] = {
            "recorded_null_verdict": saved["analysis"]["all_null_passed"],
            "null_family_bonferroni": family.null_family_decision(
                saved["analysis"]["null_predictions"]),
            "twirl_retention_margin_0.5": family.twirl_retention(
                saved["tables"], exact, shots_per_label=budget),
            "retention_power_at_design_budget": family.retention_power(
                exact, shots_per_label=budget),
        }
        print(f"{stage}: family null passed={stages[stage]['null_family_bonferroni']['passed']}, "
              f"retention passed={stages[stage]['twirl_retention_margin_0.5']['passed']}", flush=True)
    diagnostic = weak_null_diagnostic(args.processes)
    print(json.dumps(diagnostic, indent=2), flush=True)
    output = {
        "note": "Post hoc review, not preregistered. Recorded verdicts are unchanged.",
        "weak_null_type_I_at_29b_budget": {"panels_per_model": PANELS,
                                           "bootstraps": BOOTSTRAPS, "seed": SEED,
                                           "models": diagnostic},
        "stages": stages,
    }
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
