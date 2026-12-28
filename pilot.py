"""Select a physical qubit pair and verify the compiled exchange circuits."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite, pi

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler.exceptions import TranspilerError

from hardware import prepare_circuits
from theory import INITIAL, exact_probabilities, trotter_unitary

SHOTS = 1024
PILOT = ((0, 1, (0, pi / 8, pi / 4, 3 * pi / 8, pi / 2)),) + tuple(
    (4, r, (pi / 4, 3 * pi / 8)) for r in (1, 2, 4)
)


def error_rate(target, name, wires):
    """Return the calibration for this instruction and direction, if usable."""
    prop = target[name].get(wires)
    error = getattr(prop, "error", None)
    return error if error is not None and 0 <= error < 1 else None


@dataclass
class Pair:
    """Calibration data in logical q0, q1 order for a connected pair."""

    wires: tuple
    gate: str
    gate_error: float
    readout: tuple
    t1: tuple
    t2: tuple


def calibrated_pairs(backend):
    """Screen connected pairs using calibrated native entanglers and both qubits."""
    target = backend.target
    if backend.coupling_map is None or not target.qubit_properties:
        return []
    candidates = []
    for edge in backend.coupling_map.get_edges():
        wires = tuple(edge)
        native = []
        for gate in target.operation_names_for_qargs(wires):
            if gate in {"cz", "cx", "ecr", "rzz"}:
                rate = error_rate(target, gate, wires)
                if rate is not None:
                    native.append((rate, gate))
        readout = tuple(error_rate(target, "measure", (q,)) for q in wires)
        props = [target.qubit_properties[q] for q in wires]
        t1 = tuple(getattr(p, "t1", None) for p in props)
        t2 = tuple(getattr(p, "t2", None) for p in props)
        if not native or None in readout or not all(x and isfinite(x) and x > 0 for x in t1 + t2):
            continue
        rate, gate = min(native)
        candidates.append(Pair(wires, gate, rate, readout, t1, t2))
    # Use six entanglers as a rough screening cost. Rank finalists by the
    # actual native gates and directions in the compiled circuits.
    return sorted(
        candidates, key=lambda p: (sum(p.readout) + 6 * p.gate_error, -min(p.t1 + p.t2), p.wires)
    )


def check_circuit(qc, target, pair, delta, r, t):
    """Replay only the two occupied physical wires and verify the logical state."""
    expected = dict(J=1, delta=delta, t=t, r=r, physical_q0=pair[0], physical_q1=pair[1])
    if any(qc.metadata.get(k) != v for k, v in expected.items()):
        raise ValueError("Pilot circuit metadata mismatch.")
    if qc.layout.initial_index_layout(filter_ancillas=True) != list(pair):
        raise ValueError("Initial layout differs from the selected pair.")
    if qc.num_clbits != 2 or len(qc.cregs) != 1 or qc.cregs[0].name != "meas":
        raise ValueError("Expected the two-bit meas register.")

    logical = QuantumCircuit(2)
    measured = []
    two_qubit = Counter()
    error_sum = 0.0
    for inst in qc.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        wires = tuple(qc.find_bit(q).index for q in inst.qubits)
        if not set(wires) <= set(pair) or not target.instruction_supported(name, wires):
            raise ValueError("Circuit uses an unexpected wire or nonnative instruction.")
        if name == "measure":
            measured.append((wires[0], qc.find_bit(inst.clbits[0]).index))
            continue
        if any(q in wires for q, _ in measured):
            raise ValueError("A gate follows measurement on the same wire.")
        logical.append(inst.operation, [pair.index(q) for q in wires])
        if len(wires) == 2:
            two_qubit[name] += 1
            rate = error_rate(target, name, wires)
            if rate is None:
                raise ValueError("A transpiled two-qubit gate lacks a valid calibration.")
            error_sum += rate
    if sorted(measured) != sorted(zip(pair, (0, 1))):
        raise ValueError("Final measurements do not preserve q0->meas[0], q1->meas[1].")

    state = Statevector.from_instruction(logical)
    reference = trotter_unitary(1, delta, t, r) @ INITIAL
    if not state.equiv(reference, rtol=0, atol=1e-9):
        raise ValueError("Transpiled state differs from the ordered Trotter evolution.")
    return dict(
        depth=qc.depth(),
        gates=two_qubit,
        error=error_sum,
        ideal=state.probabilities()[2],
        exact=exact_probabilities(1, delta, t)[2],
    )


def compile_pilot(backend, pair):
    """Compile the pilot in submission order and check each premeasurement state."""
    circuits, details = [], []
    for delta, r, times in PILOT:
        batch = prepare_circuits(backend, pair, 1, delta, times, r)
        for qc, t in zip(batch, times, strict=True):
            details.append(check_circuit(qc, backend.target, pair, delta, r, t))
            circuits.append(qc)
    return circuits, details


def recommend(backends):
    """Compare up to two distinct calibrated pairs per operational processor."""
    best = None
    for backend in backends:
        try:
            status = backend.status()
            if not status.operational or backend.is_mock:
                continue
            backend.refresh()
            pairs = calibrated_pairs(backend)
        except Exception as exc:
            print(f"Skipped {backend.name}: calibration/status unavailable ({type(exc).__name__}).")
            continue
        tried = set()
        accepted = 0
        for pair in pairs:
            edge = frozenset(pair.wires)
            if edge in tried:
                continue
            try:
                circuits, details = compile_pilot(backend, pair.wires)
            except (ValueError, TranspilerError) as exc:
                print(f"Skipped {backend.name} {pair.wires} ({type(exc).__name__}).")
                continue
            tried.add(edge)
            accepted += 1
            gates = sum(sum(row["gates"].values()) for row in details)
            depth = max(row["depth"] for row in details)
            # A ranking heuristic, not a predicted circuit failure probability.
            score = sum(pair.readout) + sum(row["error"] for row in details) / len(details)
            rank = (score, depth, gates, -min(pair.t1 + pair.t2), status.pending_jobs)
            print(
                f"{backend.name} {pair.wires}  error score {score:.5f}  "
                f"max depth {depth}  total 2Q {gates}  pending {status.pending_jobs}"
            )
            if best is None or rank < best[0]:
                best = rank, backend, pair, circuits, details
            if accepted == 2:
                break
        if not accepted:
            print(f"{backend.name} has no verified pair with complete calibration.")
    if best is None:
        raise ValueError("No operational processor had a suitable calibrated pair.")
    return best[1:]
