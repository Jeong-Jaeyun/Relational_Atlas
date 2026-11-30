"""Stage 29a2: independent sampler audit with adequate expected counts."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as design
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol29a2_sampler_audit_2026-11-30.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout29a2_sampler_audit.json"
DESIGN_SHA256 = "1c95794e7097d35697ca1a26827fcb12a5fd26f85b520e2d8da6ace32ea8c96c"
SHOTS_PER_CELL = 1 << 18
MIN_PLANNING_COUNT = 16
AER_SEED = 202612400
MULTINOMIAL_SEED = 202612500


def frozen_design() -> tuple[dict, dict]:
    source = design.RESULT.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != DESIGN_SHA256:
        raise ValueError("stage 29a design record differs from the registered hash")
    saved = json.loads(source)
    if not all(row["passed"] for row in saved["exact"]["criteria"].values()):
        raise ValueError("stage 29a exact gate did not pass")
    return saved["selection"], {name: np.asarray(table) for name, table in
                                saved["exact"]["signed_event_probabilities"].items()}


def study(workers: int) -> dict:
    selection, aer = frozen_design()
    minimum = float(min(table.min() for table in aer.values()))
    if not (minimum * SHOTS_PER_CELL / 2 < MIN_PLANNING_COUNT <= minimum * SHOTS_PER_CELL):
        raise ValueError("registered pilot budget is not the first power of two meeting the target")
    joint, reference = design.extension.joint_preparation(design.N, design.CUTOFF)
    readout = design.inverse_readout(reference)
    pilot = design.sampler_pilot(selection["angle"], workers, joint, readout, aer,
                                 shots_per_cell=SHOTS_PER_CELL, aer_seed=AER_SEED,
                                 multinomial_seed=MULTINOMIAL_SEED)
    output = {"protocol": PROTOCOL, "design_sha256": DESIGN_SHA256,
              "angle": selection["angle"], "sign_order": design.SIGNS, "event_order": design.EVENTS,
              "exact_minimum_expected_count": minimum * SHOTS_PER_CELL, "workers": workers,
              "pilot": pilot, "ready_for_29b": pilot["passed"]}
    RESULT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = study(args.workers)
    print(json.dumps({"ready_for_29b": output["ready_for_29b"], "result": str(RESULT)}))


if __name__ == "__main__":
    main()
