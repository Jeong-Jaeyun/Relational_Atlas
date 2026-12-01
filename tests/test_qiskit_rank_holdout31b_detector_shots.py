"""Checks for stage 31b: finite-shot detector comparison under readout error."""

import itertools
import json
import unittest

import numpy as np

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as design29a
from relational_atlas_i01.holdout import qiskit_rank_holdout31b_detector_shots as stage

CELLS = list(itertools.product(range(7), range(2), range(3)))  # label, block, axis


def main_seeds() -> set:
    seeds = set()
    for detector, condition in stage.TABLES:
        d, c = stage.DETECTORS.index(detector), stage.CONDITIONS.index(condition)
        pairs = {"plus": [0], "minus": [1], "twirl": [0, 1], "twirl_both": [0, 1, 2, 3]}[condition]
        seeds |= {family.seed_for(stage.MULTINOMIAL_SEED, d, c, label, block, axis, pair)
                  for label, block, axis in CELLS for pair in pairs}
    return seeds


def pilot_seeds(base: int) -> set:
    return {family.seed_for(base, d, 0, label, block, axis, pair)
            for d in range(2) for label, block, axis in CELLS for pair in range(4)}


def earlier_stage_seeds() -> set:
    seeds = set()
    for base in (20261127, 20261201, 202612200, 202612600):  # 27b, 28b, 29b, 29c
        seeds |= {family.seed_for(base, k, c, label, block, axis, s)
                  for k in range(4) for c in range(3) for label, block, axis in CELLS
                  for s in range(2)}
    for base in (202612010, 202612100, 202612400, 202612500):  # 29a, 29a2 pilots
        seeds |= {family.seed_for(base, k, 0, label, block, axis, s)
                  for k in range(4) for label, block, axis in CELLS for s in range(2)}
    seeds |= {20261128, 20261129, 20261130, 20261202, 20261203, 20261204,
              202612301, 202612302, 202612303, 202612701, 202612702, 202612703}
    seeds |= {2026123100 + 100 * k + d for k in range(3) for d in range(5)}  # 31a
    return seeds


class SeedTests(unittest.TestCase):
    def test_no_overlap_with_earlier_stages(self):
        ours = (main_seeds() | pilot_seeds(stage.PILOT_AER_SEED) |
                pilot_seeds(stage.PILOT_MULTINOMIAL_SEED) |
                {stage.SPLIT_SEED, stage.BOOTSTRAP_SEED, stage.CALIBRATION_SEED})
        self.assertFalse(ours & earlier_stage_seeds())

    def test_within_stage_collisions_are_exactly_the_recorded_deviation(self):
        """Recorded in the 31b result note: the bases were spaced 1e6 apart,
        but seed_for reaches 1.3e6 above its base here."""
        singles = {stage.SPLIT_SEED, stage.BOOTSTRAP_SEED, stage.CALIBRATION_SEED}
        main = main_seeds()
        pilot_numpy = pilot_seeds(stage.PILOT_MULTINOMIAL_SEED)
        pilot_aer = pilot_seeds(stage.PILOT_AER_SEED)
        self.assertFalse(main & pilot_numpy)
        self.assertFalse(main & singles)
        # numpy streams shared by one pilot cell (D1, label 0, block 0, axis 0, pairs 1-3)
        self.assertEqual(pilot_numpy & singles, singles)
        # Aer pilot (D0) vs numpy main (D1/plus): different generators
        d1_plus = {family.seed_for(stage.MULTINOMIAL_SEED, 1, 0, label, block, axis, 0)
                   for label, block, axis in CELLS}
        self.assertEqual(pilot_aer & main, d1_plus)


    def test_seed_set_enumerates_seed_for(self):
        self.assertEqual(family.seed_set(stage.PILOT_AER_SEED, 2, 1, 4),
                         pilot_seeds(stage.PILOT_AER_SEED))
        span = family.seed_set(0, 2, 4, 4)
        self.assertEqual(len(span), 2 * 4 * 7 * 2 * 3 * 4)
        self.assertGreater(max(span), 1_000_000)


class StoredResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        cls.probabilities = stage.exact_inputs()

    def test_verdict_reproduces_from_raw_counts(self):
        judged = stage.analyze(self.saved["tables"], self.probabilities, self.saved["calibration"])
        for key in ("criteria", "confirmatory_passed", "null_family", "tests",
                    "secondary_removal_bounds", "total_preparations"):
            with self.subTest(field=key):
                self.assertEqual(json.dumps(judged[key], sort_keys=True),
                                 json.dumps(self.saved[key], sort_keys=True))
        self.assertTrue(self.saved["confirmatory_passed"])
        self.assertEqual(self.saved["total_preparations"], stage.TOTAL_PREPARATIONS)

    def test_splits_and_counts_regenerate_from_seeds(self):
        splits = stage.split_tables()
        for key, values in splits.items():
            self.assertEqual(values.tolist(), self.saved["twirl_splits"][key])
        for detector, condition in (("D0", "twirl"), ("D1", "twirl_both")):
            table = self.saved["tables"][f"{detector}/{condition}"]
            d, c = stage.DETECTORS.index(detector), stage.CONDITIONS.index(condition)
            for pair, shots in stage.pair_shots(detector, condition, splits).items():
                for label, block, axis in ((0, 0, 0), (6, 1, 2)):
                    seed = family.seed_for(stage.MULTINOMIAL_SEED, d, c, label, block, axis, pair)
                    counts = design29a.multinomial_events(
                        int(shots[block, axis, label]),
                        self.probabilities[detector][pair, block, axis, label], seed)
                    self.assertEqual(counts[0], table["joint_by_sign"][str(pair)][block][axis][label])

    def test_pilot_statistics_reproduce(self):
        raw = {method: {d: np.asarray(v) for d, v in rows.items()}
               for method, rows in self.saved["pilot"]["raw_category_counts"].items()}
        checks = design29a.pilot_statistics(raw, self.probabilities, stage.PILOT_SHOTS)
        self.assertEqual(json.dumps(checks, sort_keys=True),
                         json.dumps(self.saved["pilot"]["criteria"], sort_keys=True))


if __name__ == "__main__":
    unittest.main()
