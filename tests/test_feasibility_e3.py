"""Consistency of the recorded E3 feasibility check."""

import json
import unittest

from relational_atlas_i01.paths import PROJECT_ROOT


class FeasibilityRecordTests(unittest.TestCase):
    def test_sixteen_qubit_density_matrix_was_refused_for_memory(self):
        record = json.loads((PROJECT_ROOT / "results" /
                             "feasibility_e3_density_matrix_2026-12-01.json").read_text(encoding="utf-8"))
        self.assertEqual(record["circuit_qubits"], 16)
        self.assertEqual(record["density_matrix_memory"]["16"]["double_GiB"], 64.0)
        sixteen = [row for row in record["aer_probes"] if row["qubits"] == 16]
        self.assertEqual({row["precision"] for row in sixteen}, {"double", "single"})
        for row in sixteen:
            self.assertFalse(row["success"])
            self.assertIn("Insufficient memory", row["status"])
            self.assertGreater(row["required_MiB"], row["aer_max_memory_mb"])
        self.assertTrue(all(row["success"] for row in record["aer_probes"] if row["qubits"] < 16))
        self.assertFalse(record["full_density_matrix_feasible"])
        self.assertTrue(record["decision"].startswith("defer"))


if __name__ == "__main__":
    unittest.main()
