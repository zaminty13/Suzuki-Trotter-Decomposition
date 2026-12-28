"""Reconstruct the reported comparisons from the public data, offline."""

import csv
import unittest
from math import pi
from pathlib import Path
from statistics import mean

import numpy as np
from numpy.testing import assert_allclose
from qiskit.quantum_info import Statevector

from circuits import experiment_circuit
from hardware_analysis import load_pilot, process
from theory import BITS, INITIAL, analytical_transfer, trotter_unitary, tvd

DATA = Path(__file__).resolve().parents[1] / "data"


def read_table(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class SavedResultsTests(unittest.TestCase):
    def test_local_grid_and_distributions(self):
        rows = read_table("local_sweep.csv")
        self.assertEqual(len(rows), 1040)
        grid = {(d, r, i) for d in (0, 2, 4, 8) for r in (1, 2, 4, 8) for i in range(65)}
        for row in rows:
            d, r, i = (int(row[key]) for key in ("delta_over_J", "r", "batch_index"))
            grid.remove((d, r, i))
            t = i * pi / 128
            self.assertEqual(float(row["J"]), 1)
            self.assertEqual(float(row["delta"]), d)
            self.assertAlmostEqual(float(row["t"]), t)
            self.assertAlmostEqual(float(row["Jt"]), t)
            self.assertEqual(int(row["shots"]), 1024)
            counts = np.array([int(row["count_" + b]) for b in BITS])
            self.assertEqual(counts.sum(), 1024)
            self.assertGreaterEqual(counts.min(), 0)
            self.assertEqual(counts[0] + counts[3], 0)
            p = analytical_transfer(1, d, t)
            exact = np.array([0, 1 - p, p, 0])
            ideal = np.abs(trotter_unitary(1, d, t, r) @ INITIAL) ** 2
            for label, reference in (("exact", exact), ("ideal", ideal)):
                saved = [float(row[f"{label}_{b}"]) for b in BITS]
                assert_allclose(saved, reference, rtol=0, atol=1e-13)
            for key, a, b in (
                ("ideal_exact", ideal, exact),
                ("sample_ideal", counts / 1024, ideal),
                ("sample_exact", counts / 1024, exact),
            ):
                self.assertAlmostEqual(float(row["tvd_" + key]), tvd(a, b), places=13)
        self.assertFalse(grid)

    def test_hardware_table_and_circuit_references(self):
        raw = load_pilot()
        saved = read_table("hardware/processed.csv")
        self.assertEqual(len(raw), 11)
        self.assertEqual(sum(row["shots"] for row in raw), 11264)
        for row, stored in zip(raw, saved, strict=True):
            rebuilt = process(row)
            self.assertNotIn("job_id", rebuilt)
            self.assertEqual(stored.keys(), rebuilt.keys())
            for key, value in rebuilt.items():
                if key == "backend":
                    self.assertEqual(stored[key], value)
                else:
                    self.assertAlmostEqual(float(stored[key]), value, places=13, msg=key)
            qc = experiment_circuit(1, row["delta"], row["t"], row["r"], measure=False)
            state = Statevector.from_instruction(qc)
            assert_allclose(
                [rebuilt["ideal_" + b] for b in BITS], state.probabilities(), rtol=0, atol=1e-13
            )
            self.assertAlmostEqual(
                rebuilt["exact_10"], analytical_transfer(1, row["delta"], row["t"])
            )

    def test_compiled_workload(self):
        workload = read_table("hardware/workload.csv")
        for circuit, measurement in zip(workload, load_pilot(), strict=True):
            for key in ("J", "delta", "t", "r"):
                self.assertEqual(float(circuit[key]), measurement[key])
        self.assertEqual(sum(int(row["cz"]) for row in workload), 72)
        self.assertEqual(max(int(row["depth"]) for row in workload), 83)

    def test_reported_tvd_reductions(self):
        for file, metric, steps, points, percent in [
            ("local_sweep.csv", "tvd_ideal_exact", 8, 65, 98.6),
            ("hardware/processed.csv", "tvd_hw_exact", 4, 2, 94.2),
        ]:
            rows = [row for row in read_table(file) if float(row["delta_over_J"]) == 4]
            averages = []
            for r in (1, steps):
                values = [float(row[metric]) for row in rows if int(row["r"]) == r]
                self.assertEqual(len(values), points)
                averages.append(mean(values))
            self.assertEqual(round(100 * (1 - averages[1] / averages[0]), 1), percent)

    def test_resonant_marginals(self):
        resonance = {row["t"]: row for row in load_pilot() if row["delta"] == 0}
        for t, bit, key, count in [(pi / 4, "10", "q1", 1006), (pi / 2, "01", "q0", 1008)]:
            row = resonance[t]
            self.assertEqual(row["count_" + bit] + row["count_11"], count)
            self.assertEqual(process(row)[key], count / 1024)
