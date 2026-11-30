"""Checks for the stage-28b finite-shot twirl on/off family under noise."""

import itertools
import json
import unittest

import numpy as np

from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as stage27b
from relational_atlas_i01.holdout import qiskit_rank_holdout28b_noisy_twirl_shots as study


class DesignTests(unittest.TestCase):
    def test_seeds_are_unique_and_disjoint_from_stage27b(self):
        product = list(itertools.product(range(4), range(3), range(study.LABELS),
                                         range(2), range(study.N), range(2)))
        seeds = {study.seed_for(*key) for key in product}
        self.assertEqual(len(seeds), len(product))
        self.assertFalse(seeds & {stage27b.seed_for(*key) for key in product})
        self.assertNotIn(study.GATE_SEED, seeds)

    def test_twirl_splits_are_new_and_reproducible(self):
        ours, again, old = study.split_table(), study.split_table(), stage27b.split_table()
        for name in ours:
            np.testing.assert_array_equal(ours[name], again[name])
            self.assertFalse(np.array_equal(ours[name], old[name]))

    def test_frozen_noise_model(self):
        slots, readout = study.channel_slots()
        self.assertEqual({k: len(v) for k, v in slots.items()}, {1: 8, 2: 6})
        self.assertEqual(readout, 0.03)
        self.assertIn("measure", study.noise_model().noise_instructions)
        self.assertEqual(set(study.FROZEN_LAMBDA),
                         {t for t, *_ in stage27b.POSITIVE} | {t for t, *_ in stage27b.NULLS})


class SavedResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads(study.RESULT.read_text(encoding="utf-8"))

    def test_raw_tables_follow_the_frozen_design(self):
        tables = self.saved["tables"]
        self.assertEqual(len(tables), 12)
        self.assertEqual(stage27b.total_preparations(tables), 528_482_304)
        splits = study.split_table()
        for key, table in tables.items():
            with self.subTest(table=key):
                joint, clock, shots = stage27b.pooled(table)
                np.testing.assert_array_equal(shots, stage27b.cell_shots())
                self.assertTrue(np.all(joint <= clock))
                if key.endswith("/twirl"):
                    np.testing.assert_array_equal(table["shots_by_sign"]["1"],
                                                  splits[key.split("/")[0]])

    def test_positive_family_reproduces_from_raw_counts(self):
        tables, weights = self.saved["tables"], stage27b.design_weights()
        for test, name, first, second in stage27b.POSITIVE:
            with self.subTest(test=test):
                a = stage27b.contrast(*stage27b.pooled(tables[f"{name}/{first}"])[::2],
                                      weights)
                b = stage27b.contrast(*stage27b.pooled(tables[f"{name}/{second}"])[::2],
                                      weights)
                statistic, _ = stage27b.wald(*a, *b)
                self.assertAlmostEqual(
                    float(statistic),
                    self.saved["analysis"]["positive_family"][test]["wald_chi_square_df3"],
                    places=9)

    def test_shared_analysis_reproduces_the_count_based_record(self):
        # Guards the _twirl_family refactor without the slow exact noisy model
        # (its full reproduction, exact fields included, was checked once when
        # the refactor was made).  A placeholder exact model only affects the
        # exact-derived fields, which are not compared here.
        placeholder = {name: {c: np.full((2, study.N, study.LABELS), 0.5)
                              for c in stage27b.CONDITIONS}
                       for name, _, _ in study.CLASSES}
        analysis = study.family.analyze(
            self.saved["tables"], placeholder, self.saved["calibration"],
            bootstrap_seed=study.BOOTSTRAP_SEED,
            direction_reference={name: np.ones(3) for name in stage27b.ALLOWED})
        stored = self.saved["analysis"]
        for test, row in stored["positive_family"].items():
            with self.subTest(positive=test):
                for key in ("wald_chi_square_df3", "pvalue", "observed_difference", "passed"):
                    self.assertEqual(analysis["positive_family"][test][key], row[key])
        for test, row in stored["null_predictions"].items():
            with self.subTest(null=test):
                for key in ("weak_null_bootstrap_pvalue", "observed_contrast", "passed"):
                    self.assertEqual(analysis["null_predictions"][test][key], row[key])

    def test_gate_and_calibration_recorded(self):
        self.assertTrue(self.saved["implementation_gate"]["passed"])
        self.assertIn("comparison_passed", self.saved["calibration"])
        self.assertIn("weak_null_passed", self.saved["calibration"])


if __name__ == "__main__":
    unittest.main()
