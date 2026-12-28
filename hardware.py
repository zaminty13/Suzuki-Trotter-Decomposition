"""Compile for a fixed layout and decode IBM Sampler measurements."""

from getpass import getpass
from pathlib import Path

from qiskit.transpiler import generate_preset_pass_manager

from circuits import experiment_circuit
from simulation import write_csv
from theory import BITS


def connect_backend(instance=None):
    """Select a connected processor on a user-specified US East instance."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    if instance is None:
        instance = getpass("IBM Quantum instance name or CRN (hidden): ").strip()
    if not instance:
        raise ValueError("Specify an IBM Quantum instance.")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", instance=instance)
    crn = service.active_instance()
    if crn.split(":")[5:6] != ["us-east"]:
        raise ValueError("Expected an instance in us-east.")
    backend = service.least_busy(
        instance=crn,
        min_num_qubits=2,
        operational=True,
        simulator=False,
        filters=lambda b: b.coupling_map is not None and bool(b.coupling_map.get_edges()),
    )
    return service, backend


def prepare_circuits(backend, pair, J, delta, times, r):
    """Compile a time series with logical q0 and q1 mapped to the ordered pair."""
    if tuple(pair) not in backend.coupling_map.get_edges():
        raise ValueError("Choose a directed edge from backend.coupling_map.get_edges().")
    pm = generate_preset_pass_manager(
        backend=backend, optimization_level=1, initial_layout=list(pair), seed_transpiler=520
    )
    circuits = []
    for t in times:
        qc = experiment_circuit(J, delta, t, r)
        qc.metadata = dict(
            J=float(J),
            delta=float(delta),
            t=float(t),
            r=int(r),
            physical_q0=int(pair[0]),
            physical_q1=int(pair[1]),
        )
        circuits.append(pm.run(qc))
    if not circuits:
        raise ValueError("Choose at least one simulation time.")
    return circuits


def submit(backend, isa_circuits, shots=1024, *, tag=None):
    """Submit a real Sampler job after the caller has confirmed hardware use."""
    from qiskit_ibm_runtime import Sampler

    sampler = Sampler(mode=backend)
    if tag:
        sampler.options.environment.job_tags = [tag]
    return sampler.run(isa_circuits, shots=shots, dry_run=False)


def measurement_rows(job, *, verified_wires=None):
    """Read the logical two-bit register without discarding 00 or 11."""
    rows = []
    backend = job.backend().name
    if backend.startswith("mock_"):
        raise ValueError("A dry-run backend does not produce hardware measurements.")
    job_id = job.job_id()
    for pub in job.result():
        bits = pub.data.meas
        if set(pub.data.keys()) != {"meas"} or bits.num_bits != 2 or bits.shape != ():
            raise ValueError("Expected one scalar two-bit meas register per circuit.")
        counts = bits.get_counts()
        metadata = pub.metadata["circuit_metadata"]
        if verified_wires is not None and metadata.get("meas_physical_by_bit") != list(
            verified_wires
        ):
            raise ValueError("Returned measurement mapping differs from the verified mapping.")
        row = {k: metadata[k] for k in ("J", "delta", "t", "r", "physical_q0", "physical_q1")}
        row.update(job_id=job_id, backend=backend, shots=pub.data.meas.num_shots)
        row.update({"count_" + bit: counts.get(bit, 0) for bit in BITS})
        if (
            not counts.keys() <= set(BITS)
            or row["shots"] < 1
            or sum(counts.values()) != row["shots"]
        ):
            raise ValueError("Expected a two-bit outcome for every shot.")
        rows.append(row)
    return rows


def save_measurements(job, path):
    """Export one measured row per circuit to a new CSV, keeping all bitstrings."""
    rows = measurement_rows(job)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, rows, exclusive=True)
