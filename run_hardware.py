"""Review a usage estimate, confirm a hardware run or retrieve an existing job."""

import argparse
import logging
import sys
import warnings
from getpass import GetPassWarning, getpass
from time import sleep

from pilot import SHOTS, recommend


def verified_service():
    """Check the requested instance and plan before accessing any backend."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    if not sys.stdin.isatty():
        raise SystemExit("Run this script in an interactive terminal.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        token = getpass("IBM Quantum API key (hidden): ").strip()
        crn = getpass("IBM Quantum instance CRN (hidden): ").strip()
        name = getpass("Expected instance name (hidden): ").strip()
    if not token or not name or not crn.startswith("crn:") or crn.split(":")[5:6] != ["us-east"]:
        raise SystemExit("Enter an API key, instance name and CRN for us-east.")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=crn)
    active = next((item for item in service.instances() if item["crn"] == crn), {})
    if (
        service.active_instance() != crn
        or active.get("name") != name
        or "premium" not in (active.get("plan") or "").lower().replace("-", " ").split()
    ):
        raise SystemExit("Could not verify the requested Premium instance in us-east.")
    print("Verified the requested Premium instance in us-east.")
    return service


def available_backends():
    """List operational processors on the verified instance."""
    service = verified_service()
    return service.backends(
        instance=service.active_instance(), operational=True, simulator=False, min_num_qubits=2
    )


def show_pilot(backend, pair, circuits, details):
    """Display the physical layout, calibration and compiled circuit costs."""
    print(f"\nRecommended {backend.name}: physical q0={pair.wires[0]}, q1={pair.wires[1]}")
    print(f"Calibration updated {backend.properties().last_update_date}")
    print(f"Screening gate {pair.gate} error {pair.gate_error:.3%}")
    for i in range(2):
        print(
            f"q{i}: readout error {pair.readout[i]:.3%}, "
            f"T1 {pair.t1[i] * 1e6:.1f} us, T2 {pair.t2[i] * 1e6:.1f} us"
        )
    print("Delta/J   r       Jt   depth   native 2Q counts    exact P(q1)   ideal P(q1)")
    for qc, row in zip(circuits, details, strict=True):
        m = qc.metadata
        gates = ", ".join(f"{name}={n}" for name, n in row["gates"].items()) or "0"
        print(
            f"{m['delta']:7g} {m['r']:3d} {m['t']:8.5f} {row['depth']:6d}   "
            f"{gates:18s} {row['exact']:.6f}      {row['ideal']:.6f}"
        )
    print(
        f"{len(circuits)} circuits x {SHOTS:,} shots = {len(circuits) * SHOTS:,} requested shots."
    )
    print("Verified the initial layout, meas[0:2] bit mapping, metadata and premeasurement states.")


def confirmed_dry_run(backend, isa_circuits):
    """Submit only on explicit opt-in. Discard random mock measurements."""
    from qiskit_ibm_runtime import Sampler

    if len(isa_circuits) != 11:
        raise ValueError("The pilot requires exactly eleven circuits.")
    if input("Type DRY RUN to submit the usage estimate, or Enter to stop: ").strip() != "DRY RUN":
        print("Stopped before submission.")
        return
    sampler = Sampler(mode=backend)
    job = sampler.run(isa_circuits, shots=1024, dry_run=True)
    print(f"Dry-run job ID {job.job_id()}. Waiting for IBM to finish.", flush=True)
    job.result()
    # Runtime returns zero while accounting is pending, even for a completed job.
    usage = job.metrics().get("usage") or {}
    while usage.get("status") == "pending":
        sleep(5)
        usage = job.metrics().get("usage") or {}
    ru = job.usage(resource_units=True)
    if not usage.get("status") and not ru:
        print("IBM has not reported final usage. Recheck the displayed job ID later.")
        return
    print("Estimated real-QPU usage (RU):", ru if ru is not None else "unavailable")
    try:
        seconds = job.usage()
    except Exception:
        seconds = None
    print("Estimated real-QPU usage (seconds):", seconds if seconds is not None else "unavailable")


def main():
    """Keep estimation, confirmed execution and retrieval mutually exclusive."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--real", action="store_true", help="review and confirm one pinned real job")
    modes.add_argument("--retrieve", metavar="JOB_ID", help="download an existing real pilot")
    args = parser.parse_args()
    # SDK diagnostics and transport exceptions can contain the private instance CRN.
    logging.disable(logging.CRITICAL)
    stage = "private login and instance discovery"
    try:
        if args.real or args.retrieve is not None:
            from real_pilot import collect, run_real

            service = verified_service()
            verified_crn = service.active_instance()
            if args.real:
                stage = "real pilot preflight or submission (check IBM Workloads before any retry)"
                job = run_real(service, show_pilot)
                if job is None:
                    return
            else:
                stage = "existing job lookup"
                job = service.job(args.retrieve)
                if job.job_id() != args.retrieve:
                    raise SystemExit("The returned job ID differs from the requested ID.")
            stage = "result retrieval or analysis (resume with --retrieve JOB_ID)"
            collect(job, verified_crn)
            return
        backends = available_backends()
        stage = "calibration and circuit verification"
        print(f"Found {len(backends)} processors. Comparing verified pilot layouts.")
        backend, pair, circuits, details = recommend(backends)
        show_pilot(backend, pair, circuits, details)
        stage = "dry-run confirmation, submission or usage retrieval"
        confirmed_dry_run(backend, circuits)
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(
            "Stopped. Check IBM Workloads if submission was in progress. "
            "Resume a real job with --retrieve JOB_ID."
        ) from None
    except Exception as exc:
        raise SystemExit(
            f"Stopped during {stage} ({type(exc).__name__}). "
            "Check terminal input, instance access or IBM service status."
        ) from None


if __name__ == "__main__":
    main()
