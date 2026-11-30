"""The process-pool dispatcher must reproduce sequential seeded counts exactly."""

import math
import unittest

from qiskit import QuantumCircuit

from relational_atlas_i01.holdout._parallel_shots import run_jobs


def _circuit(angle: float) -> QuantumCircuit:
    circuit = QuantumCircuit(8)
    circuit.rx(angle, 0)
    circuit.rx(angle / 2, 6)
    circuit.measure_all()
    return circuit


class ParallelShotsTests(unittest.TestCase):
    def test_pool_matches_sequential_counts(self):
        jobs = [(_circuit(math.pi / (k + 2)), 20000, 1000 + k, "statevector", None)
                for k in range(4)]
        sequential = run_jobs(jobs, processes=1)
        pooled = run_jobs(jobs, processes=2)
        self.assertEqual(sequential, pooled)
        for joint, clock in pooled:
            self.assertLessEqual(joint, clock)
            self.assertLessEqual(clock, 20000)


if __name__ == "__main__":
    unittest.main()
