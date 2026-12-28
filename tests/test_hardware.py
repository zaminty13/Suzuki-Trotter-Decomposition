"""Offline I/O checks using Qiskit result containers and disposable test records."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
from qiskit.primitives.containers import BitArray, DataBin, SamplerPubResult

from hardware import save_measurements
from plots import hardware_figure, load_hardware
from simulation import write_csv


class HardwareDataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.csv"
        self.row = dict(
            J=1,
            delta=4,
            t=0.5,
            r=2,
            physical_q0=1,
            physical_q1=0,
            backend="offline_fixture",
            job_id="test-only",
            shots=10,
            count_00=1,
            count_01=2,
            count_10=3,
            count_11=4,
        )

    def test_export_all_outcomes_and_preserve_existing_file(self):
        bits = BitArray.from_samples(["00"] + ["01"] * 2 + ["10"] * 3 + ["11"] * 4)
        metadata = {k: self.row[k] for k in ("J", "delta", "t", "r", "physical_q0", "physical_q1")}
        job = Mock()
        job.backend.return_value.name = self.row["backend"]
        job.job_id.return_value = self.row["job_id"]
        job.result.return_value = [
            SamplerPubResult(DataBin(meas=bits), {"circuit_metadata": metadata})
        ]
        save_measurements(job, self.path)
        original = self.path.read_bytes()
        self.assertEqual(load_hardware(self.path), [self.row])
        with self.assertRaises(FileExistsError):
            save_measurements(job, self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_reject_dry_run_backend(self):
        job = Mock()
        job.backend.return_value.name = "mock_fixture"
        with self.assertRaisesRegex(ValueError, "dry-run"):
            save_measurements(job, self.path)
        job.result.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_select_series_and_validate_measurements(self):
        write_csv(self.path, [self.row, dict(self.row, delta=0, r=1)])
        self.assertEqual(load_hardware(self.path, delta=4, r=2), [self.row])
        for change in (dict(physical_q0=2), dict(job_id="other"), dict(count_01=7)):
            write_csv(self.path, [self.row, dict(self.row, **change)])
            with self.assertRaises(ValueError):
                load_hardware(self.path)

    def test_single_time_references_visible_and_marginal_includes_11(self):
        write_csv(self.path, [self.row])
        with patch("plots.finish") as finish:
            hardware_figure(self.path, self.path.with_suffix(".png"))
        fig, ax, _ = finish.call_args.args
        self.addCleanup(plt.close, fig)
        exact, ideal, measured = ax.lines
        for ref in (exact, ideal):
            self.assertEqual(len(ref.get_xdata()), 1)
            self.assertNotIn(ref.get_marker(), (None, "None", ""))
        self.assertAlmostEqual(measured.get_ydata()[0], 0.7)
