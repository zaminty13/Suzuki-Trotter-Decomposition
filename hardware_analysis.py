"""Rebuild the IBM Boston comparison from saved counts, entirely offline."""

import argparse
import os
from math import log, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.transforms import ScaledTranslation
from scipy.stats import binomtest

from plots import COLORS, finish, panel, read_measurements
from simulation import RESULTS, write_csv
from theory import (
    BITS,
    INITIAL,
    analytical_transfer,
    exact_probabilities,
    trotter_unitary,
    tvd,
)

COUNTS = Path(__file__).resolve().parent / "data" / "hardware" / "raw_counts.csv"


def load_pilot(path=COUNTS):
    """Check that the count table matches the circuit grid used by the figures."""
    from real_pilot import BACKEND, SHOTS, verify_points

    rows = read_measurements(path)
    verify_points(rows)
    if any(row["backend"] != BACKEND or row["shots"] != SHOTS for row in rows):
        raise ValueError("Unexpected processor or shot count for the Boston pilot.")
    return rows


def process(row):
    """Compare one count vector to exact evolution and its ideal circuit."""
    J, delta, t, r, n = (row[k] for k in ("J", "delta", "t", "r", "shots"))
    counts = np.array([row["count_" + b] for b in BITS])
    hw = counts / n
    exact = exact_probabilities(J, delta, t)
    ideal = np.abs(trotter_unitary(J, delta, t, r) @ INITIAL) ** 2
    out = dict(row, Jt=J * t, delta_over_J=delta / J)
    for name, values in [("hw", hw), ("ideal", ideal), ("exact", exact)]:
        out.update({f"{name}_{bit}": p for bit, p in zip(BITS, values)})
    # A shot of 11 contributes to both marginals and lies outside the model sector.
    for key, count in [
        ("q0", counts[1] + counts[3]),
        ("q1", counts[2] + counts[3]),
        ("outside", counts[0] + counts[3]),
    ]:
        ci = binomtest(count, n).proportion_ci(confidence_level=0.95, method="wilson")
        out[key] = count / n
        out[key + "_low"], out[key + "_high"] = ci.low, ci.high
    # TVD is the largest signed difference over the 14 nontrivial subsets.
    # A union bound on their Hoeffding tails covers either fixed reference.
    radius = sqrt(log(14 / 0.05) / (2 * n))
    for name, reference in [("hw_ideal", ideal), ("hw_exact", exact)]:
        key = "tvd_" + name
        out[key] = tvd(hw, reference)
        out[key + "_low"] = max(0, out[key] - radius)
        out[key + "_high"] = min(1, out[key] + radius)
    out["tvd_ideal_exact"] = tvd(ideal, exact)
    return out


def measurements(ax, rows, xkey, key, color, label, marker="o", offset=0):
    """Plot pointwise intervals with an optional horizontal offset in points."""
    x = [row[xkey] for row in rows]
    y = np.array([row[key] for row in rows])
    low = np.array([row[key + "_low"] for row in rows])
    high = np.array([row[key + "_high"] for row in rows])
    transform = ax.transData + ScaledTranslation(offset / 72, 0, ax.figure.dpi_scale_trans)
    ax.errorbar(
        x,
        y,
        yerr=np.maximum(0, [y - low, high - y]),
        transform=transform,
        fmt=marker,
        ls="none",
        color=color,
        mfc="white",
        capsize=3,
        label=label,
    )


def comparison_figures(rows, folder):
    """Plot exchange, matched detunings and the two fixed-time comparisons."""
    times = np.linspace(0, pi / 2, 201)
    resonance = [row for row in rows if row["delta"] == 0]
    detuned = [row for row in rows if row["delta"] == 4]
    backend = rows[0]["backend"]
    fig, ax = panel(f"Resonant exchange on {backend}", "Excitation probability")
    for q, theory in enumerate([np.cos(2 * times) ** 2, np.sin(2 * times) ** 2]):
        ax.plot(times, theory, color=COLORS[q], label=f"Exact = ideal, q{q}")
        measurements(
            ax, resonance, "Jt", f"q{q}", COLORS[q], f"Hardware q{q}, 95% CI", ("o", "s")[q]
        )
    ax.set_ylim(-0.05, 1.05)
    finish(fig, ax, folder / "01_resonant_exchange.png")

    fig, ax = panel(
        "Detuning at the matched pilot times",
        "Qubit 1 excitation probability (95% CI)",
        "Simulated time  $Jt$   (markers offset for readability)",
    )
    for d, color in [(0, COLORS[0]), (4, COLORS[1])]:
        ax.plot(times, analytical_transfer(1, d, times), color=color, label=f"Exact, Δ/J = {d}")
    matched = [row for row in resonance if row["t"] in (pi / 4, 3 * pi / 8)]
    measurements(ax, matched, "Jt", "q1", COLORS[0], "Hardware Δ/J = 0, r = 1", offset=-5)
    for r, color, marker in [(1, COLORS[2], "s"), (4, COLORS[1], "D")]:
        series = [row for row in detuned if row["r"] == r]
        measurements(
            ax,
            series,
            "Jt",
            "q1",
            color,
            f"Hardware Δ/J = 4, r = {r}",
            marker,
            offset=5 if r == 4 else 0,
        )
    ax.set_ylim(-0.05, 1.05)
    finish(fig, ax, folder / "02_detuning.png")

    for discrepancy in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True, layout="constrained")
        title = "Distribution discrepancy" if discrepancy else "Trotter convergence"
        fig.suptitle(f"{title} on {backend}  ·  Δ/J = 4", weight="bold")
        for ax, (t, label) in zip(axes, [(pi / 4, "π/4"), (3 * pi / 8, "3π/8")]):
            group = sorted((row for row in detuned if row["t"] == t), key=lambda row: row["r"])
            ax.set(title=f"Jt = {label}", xlabel="Trotter steps r", xticks=[1, 2, 4])
            ax.grid(axis="y", alpha=0.2)
            if discrepancy:
                ax.plot(
                    [1, 2, 4],
                    [row["tvd_ideal_exact"] for row in group],
                    "--x",
                    color="#30343b",
                    label="Ideal vs exact",
                )
                measurements(ax, group, "r", "tvd_hw_ideal", COLORS[0], "Hardware vs ideal")
                measurements(ax, group, "r", "tvd_hw_exact", COLORS[1], "Hardware vs exact", "s")
            else:
                ax.axhline(group[0]["exact_10"], color="#30343b", label="Exact Hamiltonian")
                ax.plot(
                    [1, 2, 4],
                    [row["ideal_10"] for row in group],
                    "--x",
                    color=COLORS[1],
                    label="Ideal Trotter",
                )
                measurements(ax, group, "r", "q1", COLORS[0], "Hardware (95% Wilson CI)")
        axes[0].set_ylabel(
            "Total variation distance (95% sampling bounds)"
            if discrepancy
            else "Qubit 1 excitation probability"
        )
        axes[0].set_ylim(-0.05, 1.05)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
        filename = "04_discrepancy.png" if discrepancy else "03_trotter_convergence.png"
        fig.savefig(folder / filename, dpi=170)
        plt.close(fig)


def analyze(raw, folder):
    """Stage the table and plots together so partial output stays out of the run."""
    rows = [process(row) for row in raw]
    with TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)
        write_csv(staging / "processed.csv", rows)
        comparison_figures(rows, staging)
        for file in staging.iterdir():
            os.replace(file, folder / file.name)
    return rows


def main():
    """Recompute the published hardware results without connecting to IBM."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "hardware")
    args = parser.parse_args()
    raw = load_pilot()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = analyze(raw, args.output)
    print(f"{len(rows)} circuits, {sum(row['shots'] for row in rows):,} measured shots")
    for row in rows:
        if row["delta"] == 0 and row["Jt"] in (pi / 4, pi / 2):
            key = "q1" if row["Jt"] == pi / 4 else "q0"
            print(f"Resonance at Jt = {row['Jt']:.5f}: P({key} excited) = {row[key]:.2%}")
    for r in (1, 2, 4):
        distances = [row["tvd_hw_exact"] for row in rows if row["delta"] == 4 and row["r"] == r]
        print(f"Delta/J = 4, r = {r}: mean hardware-to-exact TVD = {np.mean(distances):.6f}")
    print(f"Saved processed.csv and four figures in {args.output}")


if __name__ == "__main__":
    main()
