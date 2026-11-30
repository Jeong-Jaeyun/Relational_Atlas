import json
import unittest

import numpy as np

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as stage29a
from relational_atlas_i01.holdout import qiskit_rank_holdout29a2_sampler_audit as stage


class IndependentSamplerAuditTests(unittest.TestCase):
    def test_budget_and_seeds_are_independent_of_original_counts(self):
        _, exact = stage.frozen_design()
        minimum = min(table.min() for table in exact.values()) * stage.SHOTS_PER_CELL
        self.assertGreaterEqual(minimum, stage.MIN_PLANNING_COUNT)
        self.assertLess(minimum / 2, stage.MIN_PLANNING_COUNT)
        bases = (stage29a.PILOT_AER_SEED, stage29a.PILOT_MULTINOMIAL_SEED,
                 stage.AER_SEED, stage.MULTINOMIAL_SEED)
        seeds = [family.seed_for(base, class_index, 0, label, block, axis, sign)
                 for base in bases for class_index in range(len(stage29a.CLASSES))
                 for sign in range(len(stage29a.SIGNS))
                 for block, axis, label in np.ndindex(stage29a.SHAPE)]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_stored_counts_reproduce_independent_gate(self):
        _, exact = stage.frozen_design()
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        pilot = saved["pilot"]
        for tables in pilot["raw_category_counts"].values():
            for name, counts in tables.items():
                self.assertEqual(np.asarray(counts).shape, exact[name].shape)
                self.assertTrue(np.all(np.asarray(counts).sum(axis=-1) == stage.SHOTS_PER_CELL))
        checks = stage29a.pilot_statistics(pilot["raw_category_counts"], exact, stage.SHOTS_PER_CELL)
        self.assertEqual(checks, pilot["criteria"])
        self.assertEqual(saved["ready_for_29b"], all(check["passed"] for check in checks.values()))


if __name__ == "__main__":
    unittest.main()
