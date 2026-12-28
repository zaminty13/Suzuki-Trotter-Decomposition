"""Compare exact evolution, ideal Aer statevectors and finite-shot counts."""

import argparse
import csv
from operator import index
from pathlib import Path

import numpy as np
from qiskit_aer import AerSimulator

from circuits import experiment_circuit
from theory import BITS, exact_probabilities, tvd

RESULTS = Path(__file__).resolve().parent / "results"
J_DEFAULT = 1.0
DETUNINGS = (0, 2, 4, 8)  # delta/J
STEPS = (1, 2, 4, 8)
JT = np.linspace(0, np.pi / 2, 65)
SHOTS = 1024
SEED = 520


def simulate(J, delta, times, r, shots=SHOTS, seed=SEED):
    """Return premeasurement statevectors and counts from the same Aer run.

    Each array has one row per time and columns ordered 00, 01, 10, 11.
    """
    shots = index(shots)
    if shots < 1:
        raise ValueError("shots must be a positive integer")
    backend = AerSimulator(method="statevector", max_parallel_threads=1)
    circuits = []
    for t in times:
        qc = experiment_circuit(J, delta, t, r, measure=False)
        qc.save_statevector()
        qc.measure_all()
        circuits.append(qc)
    if not circuits:
        raise ValueError("Choose at least one simulation time.")
    result = backend.run(circuits, shots=shots, seed_simulator=seed).result()
    states = []
    counts = []
    for i in range(len(circuits)):
        states.append(np.asarray(result.get_statevector(i)))
        outcomes = result.get_counts(i)
        counts.append([outcomes.get(bit, 0) for bit in BITS])
    return np.array(states), np.array(counts)


def run_sweep(J, detunings, steps, jt, shots, seed):
    """Compare exact, ideal-circuit and sampled distributions at each grid point."""
    if not np.isfinite(J) or J <= 0:
        raise ValueError("The relative-detuning and Jt sweep requires J > 0.")
    if shots < 1 or seed < 0:
        raise ValueError("Use positive shots and a nonnegative seed.")
    times = np.asarray(jt) / J
    rows = []
    for d, ratio in enumerate(detunings):
        delta = J * ratio
        exact = exact_probabilities(J, delta, times)
        for s, r in enumerate(steps):
            # Reserve a separate block of circuit seeds for each batch.
            batch_seed = seed + (d * len(steps) + s) * len(times)
            states, counts = simulate(J, delta, times, r, shots, batch_seed)
            ideal = np.abs(states) ** 2
            sampled = counts / shots
            approximation = tvd(ideal, exact)
            sampling = tvd(sampled, ideal)
            combined = tvd(sampled, exact)
            for i in range(len(times)):
                row = dict(
                    J=J,
                    delta=delta,
                    delta_over_J=ratio,
                    t=times[i],
                    Jt=jt[i],
                    r=r,
                    shots=shots,
                    batch_seed=batch_seed,
                    batch_index=i,
                )
                for label, values in (
                    ("exact", exact[i]),
                    ("ideal", ideal[i]),
                    ("count", counts[i]),
                ):
                    row.update({f"{label}_{bit}": v for bit, v in zip(BITS, values)})
                row.update(
                    tvd_ideal_exact=approximation[i],
                    tvd_sample_ideal=sampling[i],
                    tvd_sample_exact=combined[i],
                )
                rows.append(row)
    return rows


def write_csv(path, rows, *, exclusive=False):
    """Write rows in column order, optionally refusing to replace an existing file."""
    if not rows:
        raise ValueError("No result rows to export.")
    with Path(path).open("x" if exclusive else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    from plots import local_figures

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=J_DEFAULT)
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    rows = run_sweep(args.J, DETUNINGS, STEPS, JT, args.shots, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "local_sweep.csv", rows)
    local_figures(rows, args.output)
    print(f"Saved {len(rows)} parameter points and four figures in {args.output}")
