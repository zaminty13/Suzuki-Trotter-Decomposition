"""Check Aer sampling, sweep metrics and offline transpilation."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector

from hardware import prepare_circuits
from simulation import run_sweep, simulate
from theory import BITS, INITIAL, trotter_unitary, tvd


class SimulationTests(unittest.TestCase):
    def test_invalid_sampling_workload(self):
        for times, shots in [([], 1024), ([0], 0), ([0], 2.5)]:
            with self.assertRaises((ValueError, TypeError)):
                simulate(1, 2, times, 1, shots)

    def test_aer_statevectors_and_counts(self):
        times = [0, 0.27, 0.61, 1.13]
        shots = 1024
        states, counts = simulate(1, 3, times, 4, shots, 520)
        assert_array_equal(counts[0], [0, shots, 0, 0])
        for t, state, count in zip(times, states, counts, strict=True):
            expected = trotter_unitary(1, 3, t, 4) @ INITIAL
            self.assertTrue(Statevector(state).equiv(expected, atol=1e-12, rtol=0))
            p = np.abs(expected[2]) ** 2
            self.assertEqual(sum(count), shots)
            self.assertEqual(count[0] + count[3], 0)
            self.assertLessEqual(
                abs(count[2] / shots - p), 5 * np.sqrt(p * (1 - p) / shots) + 1 / shots
            )

    def test_reproducibility_and_metrics(self):
        args = (0.5, [0, 4], [1, 3], [0, 0.4], 512, 71)
        rows = run_sweep(*args)
        self.assertEqual(rows, run_sweep(*args))
        self.assertEqual(len(rows), 8)
        for row in rows:
            exact, ideal, counts = [
                np.array([row[f"{label}_{b}"] for b in BITS])
                for label in ["exact", "ideal", "count"]
            ]
            assert_allclose([sum(exact), sum(ideal), sum(counts)], [1, 1, 512], atol=1e-13)
            self.assertAlmostEqual(row["t"] * row["J"], row["Jt"])
            self.assertAlmostEqual(row["delta"] / row["J"], row["delta_over_J"])
            for key, p, q in [
                ("tvd_ideal_exact", ideal, exact),
                ("tvd_sample_ideal", counts / 512, ideal),
                ("tvd_sample_exact", counts / 512, exact),
            ]:
                self.assertAlmostEqual(row[key], tvd(p, q))

    def test_offline_transpilation_preserves_measurements(self):
        backend = GenericBackendV2(num_qubits=2, seed=520)
        compiled = prepare_circuits(backend, (1, 0), 1, 4, [0.32], 2)[0]
        self.assertEqual(compiled.cregs[0].name, "meas")
        self.assertEqual(compiled.metadata["physical_q0"], 1)
        for inst in compiled.data:
            if inst.operation.name != "barrier":
                self.assertIn(inst.operation.name, backend.operation_names)
        meas = [inst for inst in compiled.data if inst.operation.name == "measure"]
        self.assertEqual(
            {
                (compiled.find_bit(i.qubits[0]).index, compiled.find_bit(i.clbits[0]).index)
                for i in meas
            },
            {(1, 0), (0, 1)},
        )
        # Reverse physical wire order to recover logical q1,q0.
        state = Statevector.from_instruction(compiled.remove_final_measurements(inplace=False))
        self.assertTrue(state.reverse_qargs().equiv(trotter_unitary(1, 4, 0.32, 2) @ INITIAL))
