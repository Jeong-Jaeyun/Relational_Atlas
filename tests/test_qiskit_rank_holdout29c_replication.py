"""Checks for the stage-29c replication under the revised null design."""

import itertools
import json
import unittest

from relational_atlas_i01.paths import PROJECT_ROOT
from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout29b_code_preserving_twirl_shots as b29
from relational_atlas_i01.holdout import qiskit_rank_holdout29c_replication as stage


class ReplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        cls.events, cls.exact, _ = b29.validated_inputs()

    def test_seed_ranges_are_disjoint_from_earlier_stages(self):
        cells = list(itertools.product(range(4), range(3), range(7), range(2), range(3), range(2)))
        ours = {family.seed_for(stage.MULTINOMIAL_SEED, *cell) for cell in cells}
        for base in (b29.MULTINOMIAL_SEED, 202612400, 202612500, 202612010, 202612100):
            self.assertFalse(ours & {family.seed_for(base, *cell) for cell in cells}, base)
        self.assertFalse(ours & {stage.SPLIT_SEED, stage.BOOTSTRAP_SEED, stage.CALIBRATION_SEED})

    def test_stored_verdict_reproduces_from_raw_counts(self):
        judged = stage.analyze(self.saved["tables"], self.exact, self.saved["calibration"])
        for key in ("criteria", "confirmatory_passed", "null_family", "twirl_retention"):
            with self.subTest(field=key):
                self.assertEqual(json.dumps(judged[key], sort_keys=True),
                                 json.dumps(self.saved[key], sort_keys=True))
        self.assertEqual(json.dumps(judged["analysis"]["positive_family"], sort_keys=True),
                         json.dumps(self.saved["analysis"]["positive_family"], sort_keys=True))
        self.assertFalse(self.saved["confirmatory_passed"])
        self.assertEqual(self.saved["null_family"]["rejected"], ["N2"])

    def test_counts_regenerate_from_frozen_seeds(self):
        splits = family.split_table(stage.SPLIT_SEED, stage.SHOTS_PER_LABEL)
        names = [c[0] for c in b29.design.CLASSES]
        for name, condition in (("conjugate_partner", "minus"), ("different_pair_same_sign", "twirl")):
            table = self.saved["tables"][f"{name}/{condition}"]
            signs = family.sign_tables(condition, name, splits, stage.SHOTS_PER_LABEL)
            for sign_index, (sign, shots) in enumerate(signs.items()):
                for block, axis, label in ((0, 0, 6), (1, 2, 3)):
                    seed = family.seed_for(stage.MULTINOMIAL_SEED, names.index(name),
                                           family.CONDITIONS.index(condition), label,
                                           block, axis, sign_index)
                    counts = b29.design.multinomial_events(
                        int(shots[block, axis, label]),
                        self.events[name][b29.design.SIGNS.index(sign)][block, axis, label], seed)
                    self.assertEqual(counts[0], table["joint_by_sign"][str(sign)][block][axis][label])

    def test_pipeline_null_check_supports_calibration(self):
        check = json.loads((PROJECT_ROOT / "results" /
                            "posthoc_pipeline_null_29c_2026-12-01.json").read_text(encoding="utf-8"))
        self.assertEqual(check["replicates"], 1000)
        self.assertTrue(all(row["passed"] for row in check["per_test_rate_at_0.05"].values()))
        self.assertLess(abs(check["family_failure_rate_at_0.05_over_6"]["rate"] - 0.05), 0.025)


if __name__ == "__main__":
    unittest.main()
