"""Checks for stage 34: code-preserving circuit at n = 4 and cutoff 3."""

import json
import unittest

import numpy as np

from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as design29a
from relational_atlas_i01.holdout import qiskit_rank_holdout34_code_preserving_extension as stage


class ModelTests(unittest.TestCase):
    def test_control_encoding_reproduces_stage_29a(self):
        enc = stage.encoding(3, 2, 2.0)
        sparse, _ = design29a.sparse_model(2.0)
        for k, (name, _, _, _) in enumerate(design29a.CLASSES):
            for index, sign in enumerate(design29a.SIGNS):
                direct = stage.unified.direct_grid(enc, 2.0, 1, sign)[k]
                self.assertLess(np.max(np.abs(direct - sparse[name][index])), 1e-15)

    def test_generic_contrast_has_the_skewed_weights(self):
        probability = np.zeros((2, 4, 9))
        probability[1] = 0.25
        probability[0] = 0.2
        delta, variance = stage.contrast(probability, 1 << 20)
        self.assertTrue(np.allclose(delta, 0.05))
        self.assertTrue(np.all(variance > 0))


class StoredResultTests(unittest.TestCase):
    def test_stored_verdict(self):
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        self.assertTrue(saved["all_preregistered_checks_passed"])
        for name, expected in stage.EXPECTED_PATHS.items():
            paths = saved["configurations"][name]["paths"]
            self.assertEqual(paths["partial_flip"], list(expected))
            self.assertEqual(paths["formula"], list(expected))
        self.assertEqual(saved["configurations"]["A"]["qubits"], 21)
        self.assertEqual(saved["configurations"]["B"]["qubits"], 23)

    def test_paths_recompute(self):
        for name, (n, cutoff) in stage.CONFIGURATIONS.items():
            enc = stage.encoding(n, cutoff, 2.0)
            indices, _ = stage.graph.support(n, cutoff)
            counts = stage.unified.path_counts(indices, indices, len(enc.prepared), enc.classes,
                                               stage.unified.code_active(cutoff))
            self.assertEqual(counts, list(stage.physical.predicted_counts(n, cutoff)), name)


if __name__ == "__main__":
    unittest.main()
