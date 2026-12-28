"""First-order exchange-then-detuning circuits."""

from qiskit import QuantumCircuit

from theory import step_time


def _append_evolution(qc, J, delta, t, r):
    """Append r exchange steps, each followed by a detuning phase."""
    dt = step_time(t, r)
    for _ in range(r):
        # R_P(theta) = exp(-i theta P/2). XX and YY commute.
        qc.rxx(2 * J * dt, 0, 1)
        qc.ryy(2 * J * dt, 0, 1)
        # The opposite signs implement delta (Z1 - Z0) / 4.
        qc.rz(-delta * dt / 2, 0)
        qc.rz(+delta * dt / 2, 1)


def evolution_circuit(J, delta, t, r):
    """Build the evolution operator without preparation or measurement."""
    qc = QuantumCircuit(2)
    _append_evolution(qc, J, delta, t, r)
    return qc


def experiment_circuit(J, delta, t, r, *, measure=True):
    """Prepare |01>, evolve for time t, and optionally read both qubits."""
    qc = QuantumCircuit(2)
    qc.x(0)
    _append_evolution(qc, J, delta, t, r)
    if measure:
        qc.measure_all()  # q0 -> meas[0], q1 -> meas[1]
    return qc
