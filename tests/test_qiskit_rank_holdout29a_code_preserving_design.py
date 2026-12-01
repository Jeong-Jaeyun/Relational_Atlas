import json
import math
import unittest

import numpy as np

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as stage


class CodePreservingDesignTests(unittest.TestCase):
    def test_design_selects_maximin_angle_and_first_adequate_budget(self):
        selection, _, _ = stage.choose_design()
        self.assertEqual(selection["angle"], 2.0)
        self.assertEqual(selection["selected_budget"]["shots_per_label"], 1 << 24)
        self.assertEqual(min(selection["selected_budget"]["positive"],
                             key=selection["selected_budget"]["positive"].get), "W2")
        self.assertLess(min(selection["budget_scan"][-2]["positive"].values()), 20)

    def test_pilot_seeds_are_disjoint_and_multinomial_preserves_nesting(self):
        seeds = {base: {family.seed_for(base, class_index, 0, label, block, axis, sign)
                        for class_index in range(len(stage.CLASSES))
                        for sign in range(len(stage.SIGNS))
                        for block, axis, label in np.ndindex(stage.SHAPE)}
                 for base in (stage.PILOT_AER_SEED, stage.PILOT_MULTINOMIAL_SEED)}
        self.assertEqual(len(set.union(*seeds.values())), 2 * len(stage.CLASSES) *
                         len(stage.SIGNS) * math.prod(stage.SHAPE))
        probabilities = stage.event_probabilities(0.002, stage.CLOCK_ACCEPTANCE)
        counts = stage.multinomial_events(stage.PILOT_SHOTS, probabilities, 21)
        self.assertEqual(counts.sum(), stage.PILOT_SHOTS)
        self.assertLess(counts[0], counts[:2].sum())

    def test_readout_gate_class_reproduces_the_stored_exact_grid(self):
        # The opaque Gate("mcry") was replaced by AerMultiControlledRY on
        # 2026-12-01; Aer must still return the recorded probabilities exactly.
        from qiskit_aer import AerSimulator
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        stored = {name: np.asarray(table) for name, table in
                  saved["exact"]["signed_event_probabilities"].items()}
        joint, reference = stage.extension.joint_preparation(stage.N, stage.CUTOFF)
        readout = stage.inverse_readout(reference)
        gates = {type(item.operation) for item in readout.data
                 if item.operation.name == "mcry"}
        self.assertEqual(gates, {stage.AerMultiControlledRY})
        settings = list(stage.graph.settings(stage.N))[::20]
        simulator = AerSimulator(method="statevector")
        for name, _, source, return_ in stage.CLASSES[1:3]:
            for sign_index, sign in enumerate(stage.SIGNS):
                for block, axis, label, angles in settings:
                    circuit = stage.readout_circuit(joint, readout, source, return_,
                                                    angles, sign, saved["selection"]["angle"])
                    circuit.save_amplitudes_squared(range(1 << stage.SYSTEM), label="clock_zero")
                    clock_zero = np.asarray(simulator.run(circuit, shots=1).result()
                                            .data(0)["clock_zero"])
                    np.testing.assert_array_equal(
                        stage.event_probabilities(clock_zero[0], clock_zero.sum()),
                        stored[name][sign_index, block, axis, label])

    def test_stored_aer_grid_and_raw_pilot_reproduce_gate(self):
        saved = json.loads(stage.RESULT.read_text(encoding="utf-8"))
        selection, signed, law = stage.choose_design()
        self.assertEqual(saved["selection"]["selected_budget"], selection["selected_budget"])
        aer = {name: np.asarray(table) for name, table in
               saved["exact"]["signed_event_probabilities"].items()}
        _, checks = stage.exact_checks(signed, law, aer,
                                       selection["selected_budget"]["shots_per_label"])
        self.assertEqual(checks, saved["exact"]["criteria"])
        raw = saved["pilot"]["raw_category_counts"]
        for tables in raw.values():
            for counts in tables.values():
                self.assertTrue(np.all(np.asarray(counts).sum(axis=-1) == stage.PILOT_SHOTS))
        pilot_checks = stage.pilot_statistics(raw, aer)
        self.assertEqual(pilot_checks, saved["pilot"]["criteria"])
        self.assertEqual(saved["ready_for_29b"], all(row["passed"] for row in
                                                   (*checks.values(), *pilot_checks.values())))


if __name__ == "__main__":
    unittest.main()
