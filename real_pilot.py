"""Guard a single Boston submission and support repeatable result retrieval."""

import json
import os
import re
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from hardware import measurement_rows, submit
from pilot import SHOTS, calibrated_pairs, compile_pilot
from simulation import RESULTS, write_csv

BACKEND = "ibm_boston"
PAIR = (43, 56)
ROOT = RESULTS / "hardware_real"
# Keep a separate record of the estimated circuit order to catch grid changes.
POINTS = [(0, 1, k * pi / 8) for k in range(5)] + [
    (4, r, t) for r in (1, 2, 4) for t in (pi / 4, 3 * pi / 8)
]
ESTIMATE = dict(resource_units=0.077876, seconds=5, cz=72, max_depth=83, shots=1024)


class WorkloadChanged(ValueError):
    """The current backend or compiled workload differs from the pilot."""


def write_record(path, record, *, reserve=False):
    """Reserve a submission once or replace a completed record atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        dest = path if reserve else Path(temp) / "record.json"
        with os.fdopen(
            os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8"
        ) as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        if not reserve:
            os.replace(dest, path)


def verify_points(rows):
    """Match the parameters and physical layout to the original circuit order."""
    if len(rows) != len(POINTS):
        raise WorkloadChanged("Expected eleven pilot circuits.")
    for row, (delta, r, t) in zip(rows, POINTS):
        expected = dict(J=1, delta=delta, r=r, t=t, physical_q0=43, physical_q1=56)
        if any(row.get(key) != value for key, value in expected.items()):
            raise WorkloadChanged("A pilot parameter, physical qubit or PUB position changed.")


def prepare_real(service):
    """Verify the pinned processor and recheck the estimated native gate counts."""
    backend = service.backend(BACKEND, instance=service.active_instance())
    backend.refresh()
    status = backend.status()
    if (
        backend.name != BACKEND
        or backend.is_mock
        or not status.operational
        or status.status_msg.lower() not in {"active", "online"}
    ):
        raise WorkloadChanged("The pinned processor is not active.")
    pair = next((p for p in calibrated_pairs(backend) if p.wires == PAIR), None)
    if pair is None:
        raise WorkloadChanged("The ordered pair has no usable connectivity/calibration.")
    circuits, details = compile_pilot(backend, PAIR)
    verify_points([qc.metadata for qc in circuits])
    totals = Counter()
    for qc, info in zip(circuits, details, strict=True):
        backend.check_faulty(qc)
        totals.update(info["gates"])
        # check_circuit already verified the two terminal measurement instructions.
        qc.metadata["meas_physical_by_bit"] = list(PAIR)
    depth = max(info["depth"] for info in details)
    if SHOTS != 1024 or totals != {"cz": 72} or depth != 83:
        raise WorkloadChanged(
            f"Current workload: {SHOTS} shots per PUB, {dict(totals)}, max depth {depth}."
        )
    return backend, pair, circuits, details


def run_real(service, show_pilot, root=ROOT):
    """Confirm the workload and reserve a local record before submitting once."""
    guard = root / "submission.json"
    if guard.exists():
        raise SystemExit(
            f"A real submission attempt is already recorded in {guard}. "
            "Use --retrieve JOB_ID. For an unknown ID, check IBM Workloads."
        )
    try:
        backend, pair, circuits, details = prepare_real(service)
    except WorkloadChanged as exc:
        raise SystemExit(
            f"{exc} Obtain a new dry-run estimate before changing the pilot."
        ) from None
    except Exception as exc:
        raise SystemExit(
            f"Pinned Boston preflight failed ({type(exc).__name__}). Check device access, "
            "calibration and compilation. Any changed workload needs a new estimate."
        ) from None
    show_pilot(backend, pair, circuits, details)
    print("Previous dry-run estimate: 0.077876 RU, 5 QPU seconds; 72 CZ, max depth 83.")
    if input("Type exactly RUN HARDWARE to submit one real job: ") != "RUN HARDWARE":
        print("Stopped before submission.")
        return None
    tag = "trotter-" + uuid4().hex
    record = dict(
        mode="real",
        backend=BACKEND,
        region="us-east",
        tag=tag,
        started_utc=datetime.now(timezone.utc).isoformat(),
        job_id=None,
        estimate=ESTIMATE,
        calibration=asdict(pair),
        calibration_date=str(backend.properties().last_update_date),
        circuits=[
            dict(**qc.metadata, depth=row["depth"], gates=dict(row["gates"]))
            for qc, row in zip(circuits, details, strict=True)
        ],
    )
    try:
        write_record(guard, record, reserve=True)
    except FileExistsError:
        raise SystemExit(
            "Another submission attempt has reserved this pilot. Use retrieval."
        ) from None
    print(f"Submission tag {tag}. If interrupted, find this tag in IBM Workloads.", flush=True)
    job = submit(backend, circuits, SHOTS, tag=tag)
    record["job_id"] = job.job_id()
    try:
        write_record(guard, record)
    finally:
        print(f"Real hardware job ID: {record['job_id']}", flush=True)
    return job


def execution_record(job):
    """Store available metrics and calibration, leaving pending usage unset."""
    record = dict(
        job_id=job.job_id(),
        mode="real",
        backend=BACKEND,
        physical_pair=PAIR,
        shots_per_circuit=SHOTS,
        circuit_count=len(POINTS),
        estimated_usage=ESTIMATE,
        usage_status="unavailable",
        actual_ru=None,
        actual_qpu_seconds=None,
        execution_calibration=None,
    )
    try:
        metrics = job.metrics()
        record["timestamps"] = {
            k: str(v)
            for k, v in (metrics.get("timestamps") or {}).items()
            if k in {"created", "running", "finished"}
        }
        usage = metrics.get("usage") or {}
        record["usage_status"] = usage.get("status", "unavailable")
        if record["usage_status"] not in {"pending", "unavailable"}:
            record["actual_ru"] = job.usage(resource_units=True)
            record["actual_qpu_seconds"] = job.usage()
    except Exception:
        print("Execution metrics are partially unavailable. Retrieval can refresh them.")
    try:
        props = job.properties()
        if props:
            record["execution_calibration"] = dict(
                updated=str(props.last_update_date),
                t1_seconds=[props.t1(q) for q in PAIR],
                t2_seconds=[props.t2(q) for q in PAIR],
                readout=[props.readout_error(q) for q in PAIR],
            )
            record["execution_calibration"]["cz_error"] = props.gate_error("cz", PAIR)
    except Exception:
        print("Some execution-time calibration fields are unavailable.")
    return record


def collect(job, verified_crn, root=ROOT):
    """Validate and export an existing job without submitting another one."""
    backend = job.backend()
    if job.instance != verified_crn or backend.name != BACKEND or backend.is_mock:
        raise SystemExit("Job is outside the verified real Boston instance/backend.")
    job_id = job.job_id()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", job_id):
        raise ValueError("Invalid job ID.")
    print(f"Retrieving real job {job_id}. Waiting for the 11 Sampler results.", flush=True)
    rows = measurement_rows(job, verified_wires=PAIR)
    verify_points(rows)
    if any(row["shots"] != 1024 for row in rows):
        raise ValueError("A result has a different shot count from the estimated pilot.")
    folder = root / job_id
    folder.mkdir(parents=True, exist_ok=True)
    # A verified retrieval also prevents a duplicate submission from this workspace.
    guard = root / "submission.json"
    if not guard.exists():
        try:
            write_record(guard, dict(mode="real", job_id=job_id, backend=BACKEND), reserve=True)
        except FileExistsError:
            pass
    if guard.exists():
        saved = json.loads(guard.read_text(encoding="utf-8"))
        if saved.get("job_id") is None and saved.get("tag") in job.tags:
            write_record(guard, dict(saved, job_id=job_id))
    raw = folder / "raw_counts.csv"
    with TemporaryDirectory(dir=folder) as temp:
        new = Path(temp) / raw.name
        write_csv(new, rows)
        if raw.exists() and raw.read_bytes() != new.read_bytes():
            raise SystemExit("Retrieved counts differ from the saved CSV. Kept the original.")
        os.replace(new, raw)
    record = execution_record(job)
    path = folder / "execution.json"
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        for key in ("actual_ru", "actual_qpu_seconds", "timestamps", "execution_calibration"):
            if record.get(key) is None and key in previous:
                record[key] = previous[key]
        if previous.get("actual_ru") is not None and record["usage_status"] in {
            "pending",
            "unavailable",
        }:
            record["usage_status"] = previous["usage_status"]
    write_record(path, record)
    print(
        f"Actual usage: {record['actual_ru']} RU, {record['actual_qpu_seconds']} QPU seconds "
        f"({record['usage_status']}). Raw counts saved in {folder}."
    )
    from hardware_analysis import analyze

    analyze(rows, folder)
    print(f"Processed results and four comparison figures saved in {folder}.")
