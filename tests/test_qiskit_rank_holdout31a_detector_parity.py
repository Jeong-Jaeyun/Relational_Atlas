"""Checks for stage 31a: detector parity and readout leakage."""

import json
import unittest

import numpy as np
from qiskit.quantum_info import Operator

from relational_atlas_i01.holdout import qiskit_rank_holdout31a_detector_parity as stage


class DetectorModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joint, cls.reference, cls.circuits = stage.readouts()
        cls.unitaries = {k: Operator(c).data for k, c in cls.circuits.items()}

    def test_d1_is_a_product_of_two_level_rotations_on_the_reference_support(self):
        d1 = self.unitaries["D1"]
        support = set(np.flatnonzero(np.abs(self.reference) > 0).tolist())
        for word in range(1 << stage.SYSTEM):
            if word not in support:
                column = np.zeros(1 << stage.SYSTEM)
                column[word] = 1
                self.assertLess(np.max(np.abs(d1 @ column - column)), 1e-12)
        mapped = d1 @ self.reference
        self.assertAlmostEqual(abs(mapped[0]), 1.0, places=12)

    def test_both_readouts_accept_the_reference(self):
        for unitary in self.unitaries.values():
            self.assertAlmostEqual(abs((unitary @ self.reference)[0]), 1.0, places=12)

    def test_accept_weights_match_the_28a_symmetric_flip_model(self):
        p = 0.03
        weights = stage.accept_weights(stage.CHANNELS["RO_0.03"])
        words = np.arange(1 << stage.TOTAL)
        expected = np.array([p ** int(w).bit_count() * (1 - p) ** (stage.TOTAL - int(w).bit_count())
                             for w in words])
        np.testing.assert_allclose(weights, expected, rtol=1e-14, atol=0)
        ideal = stage.accept_weights(stage.CHANNELS["ideal"])
        self.assertEqual(ideal[0], 1.0)
        self.assertEqual(ideal[1:].sum(), 0.0)

    def test_synthetic_effects_have_the_declared_support(self):
        parity = np.array([int(w).bit_count() % 2 for w in range(1 << stage.SYSTEM)])
        sector = np.abs(self.reference) > 0
        for draw in range(stage.DRAWS):
            self.assertEqual(np.abs(stage.synthetic_vector("E_parity", draw)[:, parity == 1]).sum(), 0)
            self.assertEqual(np.abs(stage.synthetic_vector("E_sector", draw)[:, ~sector]).sum(), 0)
            self.assertAlmostEqual(np.linalg.norm(stage.synthetic_vector("E_generic", draw)), 1.0)


class StoredResultTests(unittest.TestCase):
    def test_study_reproduces_the_stored_verdict(self):
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        fresh = stage.study(workers=2)
        self.assertTrue(saved["all_preregistered_checks_passed"])
        self.assertEqual(fresh["stage31b"], saved["stage31b"])
        self.assertEqual(saved["stage31b"]["shots_per_label_exponent"], 29)
        for key, row in saved["criteria"].items():
            with self.subTest(criterion=key):
                self.assertEqual(fresh["criteria"][key]["passed"], row["passed"])
        for detector, channels in saved["exact_probabilities"].items():
            for channel, values in channels.items():
                self.assertLess(np.max(np.abs(
                    np.asarray(values["joint"]) -
                    np.asarray(fresh["exact_probabilities"][detector][channel]["joint"]))), 1e-15)


if __name__ == "__main__":
    unittest.main()
