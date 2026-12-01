"""Checks for stage 33: aliasing of the accumulated charge index."""

import json
import unittest

import numpy as np

from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design
from relational_atlas_i01.holdout import qiskit_rank_holdout33_repetition_aliasing as stage


class ChargeResolvedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared, cls.reference = design.sector.vectors(
            design.N, design.BETA, design.REFERENCE_BETA)

    def test_q_resolved_model_matches_direct_repetition(self):
        _, source, return_ = design.CLASSES[1]
        amplitudes = {}
        for axis in range(design.N):
            charges, amplitudes[axis] = stage.q_amplitudes(
                self.prepared, self.reference, source, return_, 0.7, 3, axis)
        values = stage.grid_from_amplitudes(charges, amplitudes, design.LABELS)
        direct = design.repeated_grid(source, return_, 0.7, 3, self.prepared, self.reference)
        self.assertLess(np.max(np.abs(values - direct)), 1e-15)

    def test_single_block_conjugate_has_no_charge_gap(self):
        _, source, return_ = design.CLASSES[1]
        charges, amplitude = stage.q_amplitudes(self.prepared, self.reference, source, return_,
                                                1.0, 1, 0)
        present = charges[np.abs(amplitude) > stage.NONZERO_AMPLITUDE]
        self.assertEqual(present.tolist(), [0])


class StoredResultTests(unittest.TestCase):
    def test_stored_verdict_and_posthoc_pattern(self):
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        self.assertTrue(saved["all_preregistered_checks_passed"])
        for row in saved["criteria"]["P3"]["observed"].values():
            self.assertEqual(row["gap_onset"], 3)
        telescoping = saved["posthoc_same_support_telescoping"]
        for key, row in telescoping.items():
            self.assertTrue(row["only_zero_and_plus_minus_k"])
            failing = row["max_abs_uniform_contrast_L7"] > 1e-12
            self.assertEqual(failing, key.endswith("_k7"), key)


if __name__ == "__main__":
    unittest.main()
