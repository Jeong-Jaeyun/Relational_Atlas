"""Process-level parallel dispatch for per-circuit seeded Aer shot runs.

Stages 27b-28b ran one circuit per ``simulator.run`` call so that every
circuit had its own preregistered seed.  Under the project's
``OMP_NUM_THREADS=1`` convention that left Aer effectively single-core.  This
helper keeps the per-circuit seeds and runs the jobs in a process pool, so the
counts are identical to the sequential runs while all cores are used.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os

from qiskit_aer import AerSimulator


def _run(job: tuple, *, clock_bits: int) -> tuple[int, int]:
    circuit, shots, seed, method, noise_model = job
    simulator = AerSimulator(method=method, noise_model=noise_model,
                             max_parallel_threads=1)
    result = simulator.run(circuit, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(result.status)
    counts = result.get_counts()
    joint = counts.get("0" * circuit.num_qubits, 0)
    clock = sum(value for bits, value in counts.items()
                if bits.startswith("0" * clock_bits))
    return joint, clock


def run_jobs(jobs: list[tuple], processes: int | None = None,
             *, clock_bits: int = 2) -> list[tuple[int, int]]:
    """Run (circuit, shots, seed, method, noise_model) jobs; keep input order.

    Each job returns (all-zero joint count, clock-zero count) for a
    measure_all circuit whose highest qubits are the clock.
    """
    processes = processes or max(1, (os.cpu_count() or 2) - 1)
    run = partial(_run, clock_bits=clock_bits)
    if processes == 1:
        return [run(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        return list(pool.map(run, jobs, chunksize=1))
