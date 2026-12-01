"""Checks for stage 32: the unified two-pulse amplitude law."""

import json
import unittest

import numpy as np

from relational_atlas_i01.holdout import qiskit_rank_holdout32_unified_amplitude as stage


class GeneratorTests(unittest.TestCase):
    def test_partial_flip_satisfies_g_cubed_equals_g(self):
        rng = np.random.default_rng(1)
        size = 1 << 8
        active = stage.code_active(2)(size, 2)
        vector = rng.standard_normal(size) + 1j * rng.standard_normal(size)
        once = stage.generator(vector, 2, active)
        thrice = stage.generator(stage.generator(once, 2, active), 2, active)
        self.assertLess(np.max(np.abs(thrice - once)), 1e-15)
        self.assertLess(np.max(np.abs(stage.generator(once, 2, active) -
                                      stage.projector(vector, active))), 1e-15)

    def test_rotation_is_unitary_and_composes(self):
        rng = np.random.default_rng(2)
        size = 1 << 6
        active = stage.all_active(size, 3)
        vector = rng.standard_normal(size) + 1j * rng.standard_normal(size)
        rotated = stage.rotation(vector, 3, active, 0.7)
        self.assertAlmostEqual(np.linalg.norm(rotated), np.linalg.norm(vector), places=12)
        twice = stage.rotation(stage.rotation(vector, 3, active, 0.3), 3, active, 0.4)
        self.assertLess(np.max(np.abs(twice - rotated)), 1e-14)

    def test_proposition_matches_direct_amplitude_off_design_angle(self):
        encoding = stage.cutoff_one()
        pieces = stage.terms(encoding, 1.1)
        for sign in (1, -1):
            direct = stage.direct_grid(encoding, 1.1, 1, sign)
            self.assertLess(np.max(np.abs(stage.proposition_grid(pieces, 1.1, sign, encoding.clock)
                                          - direct)), 1e-15)


class StoredResultTests(unittest.TestCase):
    def test_study_reproduces_the_stored_verdict(self):
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        fresh = stage.study()
        self.assertTrue(saved["all_preregistered_checks_passed"])
        for key, row in saved["criteria"].items():
            with self.subTest(criterion=key):
                self.assertEqual(fresh["criteria"][key]["passed"], row["passed"])
        self.assertEqual(fresh["criteria"]["C7"]["observed"], saved["criteria"]["C7"]["observed"])


if __name__ == "__main__":
    unittest.main()
