"""Plot the Aer sweep and individual hardware time series."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit.quantum_info import Statevector

from circuits import experiment_circuit
from theory import BITS, analytical_transfer, exact_probabilities, excitations

COLORS = ("#166581", "#be542a", "#695699", "#218369")


def panel(title, ylabel, xlabel="Simulated time  $Jt$"):
    """Create a single plot with shared axis styling."""
    fig, ax = plt.subplots(figsize=(8.1, 4.9), layout="constrained")
    ax.set_title(title, loc="left", weight="bold", pad=14)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    return fig, ax


def finish(fig, ax, path):
    """Place the legend below the axes, save the figure and close it."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def local_figures(rows, folder):
    """Draw the four local figures from one sweep with a shared time grid."""
    folder = Path(folder)
    ratios = sorted({row["delta_over_J"] for row in rows})
    steps = sorted({row["r"] for row in rows})
    if 0 not in ratios or len(ratios) < 2:
        raise ValueError("The figure set needs resonance and at least one nonzero detuning.")
    ratio = 4 if 4 in ratios else next(v for v in ratios if v != 0)
    groups = {}
    for row in rows:
        groups.setdefault((row["delta_over_J"], row["r"]), []).append(row)

    def series(d, r):
        return groups[d, r]

    def column(group, key):
        return np.array([row[key] for row in group])

    def ideal_transfer(group):
        return column(group, "ideal_10") + column(group, "ideal_11")

    group = series(0, steps[0])
    x = column(group, "Jt")
    fig, ax = panel("Resonant excitation exchange", "Excitation probability")
    for index, formula, prob, marker in (
        (0, np.cos(2 * x) ** 2, column(group, "ideal_01") + column(group, "ideal_11"), "o"),
        (1, np.sin(2 * x) ** 2, ideal_transfer(group), "s"),
    ):
        color = COLORS[index]
        ax.plot(x, formula, color=color, label=rf"Analytical $q_{index}$")
        ax.plot(
            x[::4],
            prob[::4],
            marker,
            mfc="white",
            ms=4.8,
            color=color,
            label=rf"Aer $q_{index}$, $r={steps[0]}$",
        )
    ax.set_ylim(-0.04, 1.04)
    finish(fig, ax, folder / "01_resonance.png")

    fig, ax = panel("Detuning limits excitation transfer", r"$P(q_1\ \mathrm{excited})$")
    for i, d in enumerate(ratios):
        group = series(d, steps[-1])
        x = column(group, "Jt")
        # Jt is dimensionless, so J=1 with delta=d gives the scaled solution.
        ax.plot(
            x,
            analytical_transfer(1, d, x),
            color=COLORS[i % len(COLORS)],
            label=rf"$\Delta/J={d:g}$  (max {16 / (16 + d * d):.0%})",
        )
    ax.set_ylim(-0.04, 1.04)
    finish(fig, ax, folder / "02_detuning.png")

    fig, ax = panel(
        rf"Exchange under detuning  ·  $\Delta/J={ratio:g}$", r"$P(q_1\ \mathrm{excited})$"
    )
    group = series(ratio, steps[0])
    ax.plot(
        column(group, "Jt"),
        column(group, "exact_10") + column(group, "exact_11"),
        color="#272c32",
        lw=2.6,
        label="Exact Hamiltonian",
    )
    for i, r in enumerate(steps):
        group = series(ratio, r)
        ax.plot(
            column(group, "Jt"),
            ideal_transfer(group),
            ls=("--", "-.", ":", "--")[i % 4],
            color=COLORS[i % len(COLORS)],
            label=f"Aer, r = {r}",
        )
    ax.set_ylim(-0.04, 1.04)
    finish(fig, ax, folder / "03_convergence.png")

    shots = group[0]["shots"]
    fig, ax = panel(
        rf"Mean distribution error  ·  $\Delta/J={ratio:g}$",
        "Mean total variation distance",
        "Trotter steps  $r$",
    )
    for i, (key, label) in enumerate(
        (
            ("tvd_ideal_exact", "Approximation (ideal vs exact)"),
            ("tvd_sample_ideal", f"Sampling ({shots:,} shots vs ideal)"),
            ("tvd_sample_exact", "Combined (sampled vs exact)"),
        )
    ):
        means = [column(series(ratio, r), key).mean() for r in steps]
        ax.plot(
            steps,
            means,
            marker=("o", "s", "D")[i],
            ls=("-", "--", ":")[i],
            color=COLORS[i],
            mfc="white",
            label=label,
        )
    ax.set_xticks(steps)
    ax.set_ylim(bottom=0)
    finish(fig, ax, folder / "04_error.png")


def read_measurements(path):
    """Validate a two-bit count export. Public copies omit the job ID column."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The hardware CSV is empty.")
    for row in rows:
        if not row["backend"].strip() or ("job_id" in row and not row["job_id"].strip()):
            raise ValueError("The backend and any supplied job ID must be nonempty.")
        if row["backend"].startswith("mock_"):
            raise ValueError("Dry-run results are unsuitable for a hardware comparison.")
        for key in ("J", "delta", "t"):
            row[key] = float(row[key])
        for key in ("r", "shots", *("count_" + bit for bit in BITS)):
            row[key] = int(row[key])
        counts = [row["count_" + bit] for bit in BITS]
        if min(counts) < 0 or sum(counts) != row["shots"] or row["shots"] < 1:
            raise ValueError("Invalid measurement counts or shot total.")
        if (
            row["J"] <= 0
            or row["r"] < 1
            or not np.isfinite([row["J"], row["delta"], row["t"]]).all()
        ):
            raise ValueError("Invalid hardware sweep parameters.")
        if ("physical_q0" in row) != ("physical_q1" in row):
            raise ValueError("The physical layout needs both physical-qubit columns.")
        if "physical_q0" in row:
            pair = [int(row[key]) for key in ("physical_q0", "physical_q1")]
            if min(pair) < 0 or pair[0] == pair[1]:
                raise ValueError("Expected two distinct physical qubits.")
            row["physical_q0"], row["physical_q1"] = pair
    if len({(row.get("job_id"), row["backend"]) for row in rows}) != 1:
        raise ValueError("Supply results from one job and backend.")
    return rows


def load_hardware(path, *, delta=None, r=None):
    """Select one time series at fixed coupling, detuning, step count and layout."""
    rows = read_measurements(path)
    rows = [
        row
        for row in rows
        if (delta is None or row["delta"] == delta) and (r is None or row["r"] == r)
    ]
    if not rows:
        raise ValueError("No measurements match the requested series.")
    if (
        len(
            {
                tuple(row.get(k) for k in ("J", "delta", "r", "physical_q0", "physical_q1"))
                for row in rows
            }
        )
        != 1
    ):
        raise ValueError("Select one parameter series and physical pair per comparison.")
    return sorted(rows, key=lambda row: row["t"])


def hardware_figure(csv_path, output_path, *, delta=None, r=None):
    """Plot measured q1 excitation with exact and ideal references for this series."""
    rows = load_hardware(csv_path, delta=delta, r=r)
    first = rows[0]
    J, delta, r = first["J"], first["delta"], first["r"]
    times = np.array([row["t"] for row in rows])
    single_time = times.min() == times.max()
    t_grid = times[:1] if single_time else np.linspace(times.min(), times.max(), 129)
    exact = excitations(exact_probabilities(J, delta, t_grid))[1]
    ideal = []
    for t in t_grid:
        qc = experiment_circuit(J, delta, t, r, measure=False)
        ideal.append(excitations(Statevector.from_instruction(qc).probabilities())[1])
    measured = [(row["count_10"] + row["count_11"]) / row["shots"] for row in rows]
    fig, ax = panel(
        rf"Hardware excitation transfer  ·  $\Delta/J={delta / J:g}$, $r={r}$",
        r"$P(q_1\ \mathrm{excited})$",
    )
    ax.plot(
        J * t_grid,
        exact,
        marker="_" if single_time else None,
        ms=18,
        color="#272c32",
        label="Exact Hamiltonian",
    )
    ax.plot(
        J * t_grid,
        ideal,
        "--",
        marker="x" if single_time else None,
        ms=9,
        color=COLORS[0],
        label="Ideal Trotter circuit",
    )
    ax.plot(J * times, measured, "o", color=COLORS[1], label=first["backend"])
    ax.set_ylim(-0.04, 1.04)
    finish(fig, ax, output_path)
