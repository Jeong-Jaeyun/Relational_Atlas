"""Checks for the stage-28a exact noisy twirl scan."""

import json
import math
import unittest

import numpy as np
from qiskit_aer import AerSimulator

from relational_atlas_i01.holdout import qiskit_rank_holdout28a_noisy_twirl as study


def _probability(slots, readout):
    base, theta, _ = study.design.model15.template(study.N)
    _, _, _, angles = next(study.design.cutoff_one_settings())
    circuit = base.assign_parameters({theta[i]: float(angles[i]) for i in range(study.N)})
    circuit = study.design.insert_at_barriers(circuit, slots)
    circuit.save_probabilities()
    result = AerSimulator(method="density_matrix").run(circuit, shots=1).result()
    values = np.asarray(result.data(0)["probabilities"], dtype=float)
    return study.noise.readout_events(values, readout)[0]


class DesignTests(unittest.TestCase):
    def test_thirteen_frozen_scenarios(self):
        names = [name for name, _, _ in study.scenarios()]
        self.assertEqual(len(names), 13)
        self.assertEqual(names[0], "ideal")
        self.assertIn("COMB_0.030", names)

    def test_channels_land_in_the_frozen_slots(self):
        expected = {"AD": ({1: 8}, 0.0), "PD": ({2: 6}, 0.0),
                    "RO": ({}, 0.03), "COMB": ({1: 8, 2: 6}, 0.03)}
        for kind, (counts, readout) in expected.items():
            with self.subTest(kind=kind):
                slots, flip = study.error_slots(kind, 0.03)
                self.assertEqual({k: len(v) for k, v in slots.items()}, counts)
                self.assertEqual(flip, readout)

    def test_errors_precede_pulses_in_each_slot(self):
        slots, _ = study.error_slots("COMB", 0.01)
        merged = study.design.merge_slots(slots, study.signed_pulses(0, 1, 1, -1))
        base, theta, _ = study.design.model15.template(study.N)
        circuit = study.design.insert_at_barriers(
            base.assign_parameters({t: 0.1 for t in theta}), merged)
        names = [item.operation.name for item in circuit.data]
        barriers = [i for i, name in enumerate(names) if name == "barrier"]
        self.assertEqual(names[barriers[0] + 1:barriers[0] + 9], ["quantum_channel"] * 8)
        self.assertEqual(names[barriers[0] + 9], "rx")
        self.assertEqual(names[barriers[1] + 1:barriers[1] + 7], ["quantum_channel"] * 6)
        self.assertEqual(names[barriers[1] + 7], "rx")

    def test_phase_damping_cannot_make_the_conjugate_sign_dependent(self):
        # Diagonal Kraus operators leave no conjugate transfer path, so the
        # pulse sign cannot matter for any single setting.
        slots, readout = study.error_slots("PD", 0.03)
        plus = _probability(study.design.merge_slots(
            slots, study.signed_pulses(0, 1, 1, 1)), readout)
        minus = _probability(study.design.merge_slots(
            slots, study.signed_pulses(0, 1, 1, -1)), readout)
        self.assertAlmostEqual(plus, minus, delta=1e-15)


class SavedResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads(study.RESULT.read_text(encoding="utf-8"))

    def test_judgement_reproduces_from_stored_rows(self):
        rejudged = study.judge(self.saved["rows"])
        self.assertEqual(rejudged["stage28b_selected_scenario"],
                         self.saved["stage28b_selected_scenario"])
        for name, criterion in rejudged["criteria"].items():
            with self.subTest(criterion=name):
                self.assertEqual(criterion["passed"],
                                 self.saved["criteria"][name]["passed"])

    def test_ideal_scenario_matches_stage27b_design(self):
        ideal = self.saved["rows"]["ideal"]["positive_lambda"]
        for test, frozen in study.stage27b.FROZEN_LAMBDA.items():
            self.assertAlmostEqual(ideal[test], frozen, delta=0.06)


if __name__ == "__main__":
    unittest.main()
