import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout29b_code_preserving_twirl_shots as stage


class CodePreservingTwirlShotsTests(unittest.TestCase):
    def test_counts_reproduce_frozen_analysis_and_calibration(self):
        _, exact, gate = stage.validated_inputs()
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        self.assertEqual(gate, saved["design_and_pilot_gate"])
        calibrated = family.calibration(exact, stage.CALIBRATION_SEED, stage.SHOTS_PER_LABEL)
        self.assertEqual(calibrated, saved["calibration"])
        analysis = stage.analyze(saved["tables"], exact, calibrated)
        self.assertEqual(analysis, saved["analysis"])
        self.assertEqual(analysis["total_preparations"], stage.TOTAL_PREPARATIONS)
        self.assertEqual(saved["confirmatory_passed"],
                         not analysis["withheld_by_calibration"] and
                         analysis["all_positive_passed"] and analysis["all_null_passed"])

    def test_seeded_draws_and_resume_match_stored_counts(self):
        events, _, _ = stage.validated_inputs()
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        splits = family.split_table(stage.SPLIT_SEED, stage.SHOTS_PER_LABEL)
        self.assertEqual({name: values.tolist() for name, values in splits.items()},
                         saved["twirl_splits"])
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            tables = stage.acquire(events, splits, checkpoint)
            self.assertEqual(saved["tables"], tables)
            self.assertEqual(stage.acquire(events, splits, checkpoint), tables)
        for table in tables.values():
            for sign, shots in table["shots_by_sign"].items():
                joint = np.asarray(table["joint_by_sign"][sign])
                clock = np.asarray(table["clock_by_sign"][sign])
                self.assertTrue(np.all((0 <= joint) & (joint <= clock) & (clock <= shots)))


if __name__ == "__main__":
    unittest.main()
