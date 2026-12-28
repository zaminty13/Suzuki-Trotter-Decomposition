"""Check the gate sequence, including phases invisible in measurement counts."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from qiskit.quantum_info import Operator, Statevector

from circuits import evolution_circuit, experiment_circuit
from theory import INITIAL, exact_unitary, trotter_unitary, tvd


class CircuitTests(unittest.TestCase):
    def test_one_step_detuning_changes_relative_phase(self):
        states = [
            Statevector.from_instruction(experiment_circuit(1, d, 0.4, 1, measure=False))
            for d in (0, 4)
        ]
        assert_allclose(states[0].probabilities(), states[1].probabilities(), atol=1e-13)
        self.assertFalse(states[0].equiv(states[1]))

    def test_preparation_and_bit_order(self):
        qc = experiment_circuit(1, 4, 0, 1, measure=False)
        assert_allclose(Statevector.from_instruction(qc).data, INITIAL, atol=1e-13)

    def test_gate_order_qubits_and_angles(self):
        qc = evolution_circuit(0.75, -4, 1.2, 3)
        expected = [
            ("rxx", [0, 1], 0.6),
            ("ryy", [0, 1], 0.6),
            ("rz", [0], 0.8),
            ("rz", [1], -0.8),
        ] * 3
        for inst, (name, bits, angle) in zip(qc.data, expected, strict=True):
            self.assertEqual(inst.operation.name, name)
            self.assertEqual([qc.find_bit(q).index for q in inst.qubits], bits)
            self.assertAlmostEqual(inst.operation.params[0], angle)

    def test_full_operator_matches_ordered_product(self):
        for J, delta, t, r in [(1, 4, 0.73, 1), (-0.4, 2, 1.3, 2), (1.7, -3, 0.8, 7)]:
            with self.subTest(J=J, delta=delta, t=t, r=r):
                actual = Operator(evolution_circuit(J, delta, t, r))
                self.assertTrue(
                    actual.equiv(Operator(trotter_unitary(J, delta, t, r)), atol=1e-12, rtol=0)
                )

    def test_resonance_is_exact_for_any_tested_step_count(self):
        for t in [0, 0.31, np.pi / 4, 1.6]:
            for r in [1, 2, 4, 8]:
                actual = Operator(evolution_circuit(1, 0, t, r))
                self.assertTrue(actual.equiv(Operator(exact_unitary(1, 0, t)), atol=1e-12, rtol=0))

    def test_detuned_time_averaged_convergence(self):
        def mean_error(r):
            errors = []
            for t in np.linspace(0, np.pi / 2, 25):
                qc = experiment_circuit(1, 4, t, r, measure=False)
                p = Statevector.from_instruction(qc).probabilities()
                errors.append(tvd(p, np.abs(exact_unitary(1, 4, t) @ INITIAL) ** 2))
            return np.mean(errors)

        self.assertGreater(mean_error(1), 0.2)
        self.assertLess(mean_error(16), 0.002)

    def test_invalid_step_count(self):
        for r in [0, -1, 2.5, True]:
            with self.assertRaises((TypeError, ValueError)):
                evolution_circuit(1, 2, 1, r)
