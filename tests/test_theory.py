"""Check the Hamiltonian, conservation laws and closed-form solution."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from theory import (
    INITIAL,
    analytical_transfer,
    exact_probabilities,
    exact_unitary,
    excitations,
    hamiltonian,
    trotter_unitary,
)


class TheoryTests(unittest.TestCase):
    def test_batched_probabilities_match_scalar(self):
        times = [0, 0.17, -0.8]
        for delta in (0, 3.1):
            batch = exact_probabilities(0.7, delta, times)
            self.assertEqual(batch.shape, (3, 4))
            assert_allclose(
                batch, [exact_probabilities(0.7, delta, t) for t in times], atol=1e-14, rtol=0
            )

    def test_hamiltonian_entries(self):
        for J, delta in [(1, 0), (0.7, -3), (-2, 4)]:
            expected = np.zeros((4, 4))
            expected[1:3, 1:3] = [[delta / 2, 2 * J], [2 * J, -delta / 2]]
            assert_allclose(hamiltonian(J, delta), expected, atol=1e-14)

    def test_resonant_exchange(self):
        for t in np.linspace(0, np.pi, 31):
            p = exact_probabilities(0.8, 0, t)
            assert_allclose(
                excitations(p), [np.cos(1.6 * t) ** 2, np.sin(1.6 * t) ** 2], atol=1e-13
            )

    def test_detuned_transfer(self):
        for J, delta in [(1, 2), (1, 4), (-1.3, -8), (0, 2), (0, 0)]:
            times = np.linspace(0, 3, 29)
            exact = [excitations(exact_probabilities(J, delta, t))[1] for t in times]
            assert_allclose(analytical_transfer(J, delta, times), exact, atol=1e-13)

    def test_normalization_unitarity_and_number_conservation(self):
        number = np.diag([0, 1, 1, 2])
        for delta in [0, -2, 8]:
            for t in [0, 0.37, 1.9]:
                for U in [exact_unitary(1, delta, t), trotter_unitary(1, delta, t, 3)]:
                    assert_allclose(U.conj().T @ U, np.eye(4), atol=1e-13)
                    assert_allclose(number @ U, U @ number, atol=1e-13)
                    p = np.abs(U @ INITIAL) ** 2
                    assert_allclose(
                        [sum(p), p[0], p[3], sum(excitations(p))], [1, 0, 0, 1], atol=1e-13
                    )

    def test_marginals_include_both_excited(self):
        assert_allclose(excitations([0.1, 0.2, 0.3, 0.4]), [0.6, 0.7])
