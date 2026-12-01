"""Checks for the design aids added after the stage-29 review (2026-12-01)."""

import json
import unittest

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from relational_atlas_i01.paths import PROJECT_ROOT
from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as stage27b
from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as stage29a


REVIEW = PROJECT_ROOT / "results" / "posthoc_review29_2026-12-01.json"


def _nulls(*pvalues):
    return {f"T{i}": {"weak_null_bootstrap_pvalue": p} for i, p in enumerate(pvalues)}


class NullFamilyTests(unittest.TestCase):
    def test_family_threshold_is_bonferroni(self):
        decision = family.null_family_decision(_nulls(0.9, 0.04, 0.3, 0.5, 0.2, 0.7))
        self.assertAlmostEqual(decision["threshold"], 0.05 / 6)
        self.assertTrue(decision["passed"])
        failing = family.null_family_decision(_nulls(0.9, 0.004, 0.3, 0.5, 0.2, 0.7))
        self.assertFalse(failing["passed"])
        self.assertEqual(failing["rejected"], ["T1"])


class RetentionTests(unittest.TestCase):
    def test_power_grows_with_budget_and_vanishes_without_margin(self):
        exact = stage27b.exact_probabilities()
        small = family.retention_power(exact, shots_per_label=1 << 16)
        large = family.retention_power(exact, shots_per_label=1 << 20)
        self.assertLess(small["minimum_power"], large["minimum_power"])
        none = family.retention_power(exact, margin=0.0)
        self.assertLess(none["minimum_power"], 0.05)

    def test_stage27b_bound_matches_the_review_record(self):
        saved = json.loads(stage27b.RESULT.read_text(encoding="utf-8"))
        bound = family.twirl_retention(saved["tables"], stage27b.exact_probabilities())
        review = json.loads(REVIEW.read_text(encoding="utf-8"))
        self.assertEqual(json.dumps(bound, sort_keys=True), json.dumps(
            review["stages"]["27b"]["twirl_retention_margin_0.5"], sort_keys=True))


class CalibrationAndPilotTests(unittest.TestCase):
    def test_binomial_check_flags_a_liberal_rate(self):
        self.assertTrue(family.binomial_calibration_check(97, 2000)["passed"])
        self.assertFalse(family.binomial_calibration_check(30, 200)["passed"])

    def test_pilot_budget_reproduces_the_stage29_choices(self):
        minimum = 6.17e-5
        # 65,536 shots gave 4.04 < 5 in the first 29a pilot.
        self.assertEqual(family.pilot_shots_for_expected_count(minimum, target=5), 1 << 17)
        self.assertEqual(family.pilot_shots_for_expected_count(minimum, target=16), 1 << 18)

    def test_calibration_panel_defaults_are_unchanged(self):
        self.assertEqual(family.CALIBRATION_PANELS, 2000)
        self.assertEqual(family.CALIBRATION_WEAK_PANELS, 200)


class AerMultiControlledRYTests(unittest.TestCase):
    def test_native_aer_mcry_equals_the_standard_definition(self):
        rng = np.random.default_rng(5)
        state = rng.normal(size=32) + 1j * rng.normal(size=32)
        state /= np.linalg.norm(state)
        circuit = QuantumCircuit(5)
        circuit.initialize(state, range(5))
        circuit.x([1, 2, 3, 4])
        circuit.append(stage29a.AerMultiControlledRY(5, 0.731), [1, 2, 3, 4, 0])
        circuit.x([1, 2, 3, 4])
        reference = Statevector(circuit).data
        circuit.save_statevector()
        native = np.asarray(AerSimulator(method="statevector").run(circuit)
                            .result().get_statevector())
        self.assertLess(np.max(np.abs(native - reference)), 1e-12)

    def test_gate_can_be_transpiled_away(self):
        circuit = QuantumCircuit(4)
        circuit.append(stage29a.AerMultiControlledRY(4, 0.4), range(4))
        lowered = transpile(circuit, basis_gates=["u3", "cx"], optimization_level=0)
        self.assertNotIn("mcry", lowered.count_ops())


class ReviewRecordTests(unittest.TestCase):
    def test_family_decisions_follow_from_the_stored_analyses(self):
        review = json.loads(REVIEW.read_text(encoding="utf-8"))
        paths = {"27b": "qiskit_rank_holdout27b_twirl_shots.json",
                 "28b": "qiskit_rank_holdout28b_noisy_twirl_shots.json",
                 "29b": "qiskit_rank_holdout29b_code_preserving_twirl_shots.json"}
        for stage, name in paths.items():
            with self.subTest(stage=stage):
                saved = json.loads((PROJECT_ROOT / "results" / name).read_text(encoding="utf-8"))
                self.assertEqual(family.null_family_decision(saved["analysis"]["null_predictions"]),
                                 review["stages"][stage]["null_family_bonferroni"])
        rates = review["weak_null_type_I_at_29b_budget"]["models"]
        self.assertTrue(all(row["passed"] for row in rates.values()))


if __name__ == "__main__":
    unittest.main()
