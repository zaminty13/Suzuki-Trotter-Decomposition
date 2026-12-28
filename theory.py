"""Exact and first-order exchange dynamics in Qiskit's |q1 q0> basis."""

import operator

import numpy as np
from scipy.linalg import expm

BITS = ("00", "01", "10", "11")
INITIAL = np.array([0, 1, 0, 0], dtype=complex)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
IDENTITY = np.eye(2)
# XX and YY add on |01> <-> |10> and cancel on |00> <-> |11>.
EXCHANGE = np.kron(X, X) + np.kron(Y, Y)
# The left factor acts on q1, so positive detuning raises |01> by delta/2.
DETUNING = (np.kron(Z, IDENTITY) - np.kron(IDENTITY, Z)) / 4


def terms(J, delta):
    """Return the exchange and detuning matrices A and B in |q1 q0> order."""
    return J * EXCHANGE, delta * DETUNING


def hamiltonian(J, delta):
    """Build the full 4-by-4 Hamiltonian in angular-frequency units."""
    a, b = terms(J, delta)
    return a + b


def exact_unitary(J, delta, t):
    """Compute exp(-iHt) at one time or over a grid with fixed J and delta."""
    return expm(-1j * np.asarray(t)[..., None, None] * hamiltonian(J, delta))


def exact_probabilities(J, delta, t):
    """Evolve |01> and return probabilities in BITS order for each time."""
    return np.abs(exact_unitary(J, delta, t) @ INITIAL) ** 2


def excitations(probabilities):
    """Return the two marginal excited-state probabilities, including |11>."""
    p = np.asarray(probabilities)
    return p[..., 1] + p[..., 3], p[..., 2] + p[..., 3]


def analytical_transfer(J, delta, t):
    """Evaluate the two-state solution for transfer from q0 to q1."""
    omega = np.hypot(2 * J, delta / 2)
    if omega == 0:
        return np.zeros_like(t, dtype=float)
    return ((2 * J / omega) * np.sin(omega * np.asarray(t))) ** 2


def step_time(t, r):
    """Divide the evolution time into a positive integer number of steps."""
    if isinstance(r, (bool, np.bool_)) or operator.index(r) < 1:
        raise ValueError("r must be a positive integer")
    return t / r


def trotter_unitary(J, delta, t, r):
    """Apply exchange first, then detuning, using independent matrix exponentials."""
    dt = step_time(t, r)
    a, b = terms(J, delta)
    return np.linalg.matrix_power(expm(-1j * dt * b) @ expm(-1j * dt * a), r)


def tvd(p, q):
    """Compute total variation distance along the bitstring axis."""
    return 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum(axis=-1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exact excitation probabilities from |01>.")
    parser.add_argument("--J", type=float, default=1)
    parser.add_argument("--delta", type=float, default=0)
    parser.add_argument("--t", type=float, default=np.pi / 4)
    args = parser.parse_args()
    p0, p1 = excitations(exact_probabilities(args.J, args.delta, args.t))
    print(f"P(q0 excited) = {p0:.10f}    P(q1 excited) = {p1:.10f}")
    print(f"Analytical P(q1 excited) = {analytical_transfer(args.J, args.delta, args.t):.10f}")
