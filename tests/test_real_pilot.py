"""Exercise paid-job boundaries and analysis using only disposable local fixtures."""

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qiskit.primitives.containers import BitArray, DataBin, SamplerPubResult

from hardware_analysis import process
from pilot import Pair
from real_pilot import BACKEND, PAIR, POINTS, collect, prepare_real, run_real
from run_hardware import main


class RealPilotTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.pair = Pair(PAIR, "cz", 0.001, (0.01, 0.02), (0.0002, 0.0003), (0.0001, 0.0002))
        self.backend = Mock(is_mock=False)
        self.backend.name = BACKEND
        self.backend.status.return_value = SimpleNamespace(operational=True, status_msg="active")
        self.backend.properties.return_value.last_update_date = "offline fixture"
        self.service = Mock()
        self.service.backend.return_value = self.backend
        self.circuits = []
        self.details = []
        for delta, r, t in POINTS:
            meta = dict(J=1, delta=delta, r=r, t=t, physical_q0=43, physical_q1=56)
            self.circuits.append(SimpleNamespace(metadata=meta))
            self.details.append(dict(gates={"cz": 4 * r} if t else {}, depth=83 if r == 4 else 23))
        self.job = Mock(instance="fixture")
        self.job.backend.return_value = self.backend
        self.job.job_id.return_value = "test-job"
        self.job.properties.return_value = None
        self.job.metrics.return_value = {"usage": {"status": "done"}}
        self.job.usage.side_effect = lambda resource_units=False: 0.08 if resource_units else 5
        bits = BitArray.from_samples(["00"] * 128 + ["01"] * 512 + ["10"] * 256 + ["11"] * 128)
        self.pubs = [
            SamplerPubResult(
                DataBin(meas=bits),
                {"circuit_metadata": dict(qc.metadata, meas_physical_by_bit=list(PAIR))},
            )
            for qc in self.circuits
        ]
        self.job.result.return_value = self.pubs

    def test_pinned_preflight_detects_drift(self):
        with (
            patch("real_pilot.calibrated_pairs", return_value=[self.pair]),
            patch("real_pilot.compile_pilot", return_value=(self.circuits, self.details)),
        ):
            prepare_real(self.service)
            self.assertEqual(self.backend.check_faulty.call_count, 11)
            self.assertEqual(self.circuits[0].metadata["meas_physical_by_bit"], [43, 56])
            self.details[-1]["gates"] = {"cz": 15}
            with self.assertRaisesRegex(ValueError, "Current workload"):
                prepare_real(self.service)
            self.backend.name = "other"
            with self.assertRaisesRegex(ValueError, "pinned"):
                prepare_real(self.service)

    def test_exact_confirmation_single_submit_and_saved_id(self):
        prepared = (self.backend, self.pair, self.circuits, self.details)
        sdk = Mock()
        sampler = sdk.Sampler
        with (
            patch("real_pilot.prepare_real", return_value=prepared),
            patch("builtins.input", side_effect=["RUN HARDWARE ", "RUN HARDWARE"]),
            patch.dict(sys.modules, qiskit_ibm_runtime=sdk),
        ):
            sampler.return_value.run.return_value = self.job
            self.assertIsNone(run_real(self.service, Mock(), self.folder))
            sampler.assert_not_called()
            self.assertIs(run_real(self.service, Mock(), self.folder), self.job)
            with self.assertRaises(SystemExit):
                run_real(self.service, Mock(), self.folder)
            sampler.return_value.run.assert_called_once_with(
                self.circuits, shots=1024, dry_run=False
            )
            saved = json.loads((self.folder / "submission.json").read_text())
            self.assertEqual(saved["job_id"], "test-job")
            self.assertEqual(saved["tag"], sampler.return_value.options.environment.job_tags[0])

    def test_uncertain_submission_is_never_reissued(self):
        with (
            patch(
                "real_pilot.prepare_real",
                return_value=(self.backend, self.pair, self.circuits, self.details),
            ),
            patch("builtins.input", return_value="RUN HARDWARE"),
            patch("real_pilot.submit", side_effect=ConnectionError) as submit,
        ):
            with self.assertRaises(ConnectionError):
                run_real(self.service, Mock(), self.folder)
            with self.assertRaises(SystemExit):
                run_real(self.service, Mock(), self.folder)
            submit.assert_called_once()
        self.assertIsNone(json.loads((self.folder / "submission.json").read_text())["job_id"])

    def test_invalid_job_or_result_cannot_export(self):
        self.backend.is_mock = True
        with self.assertRaises(SystemExit):
            collect(self.job, "fixture", self.folder)
        self.backend.is_mock = False
        with self.assertRaises(SystemExit):
            collect(self.job, "wrong-instance", self.folder)
        self.job.result.assert_not_called()
        for bad in (self.pubs[:-1], self.pubs[::-1], self.pubs + [self.pubs[0]]):
            self.job.result.return_value = bad
            with self.assertRaises(ValueError):
                collect(self.job, "fixture", self.folder)
        self.job.result.return_value = self.pubs
        original = self.pubs[0]
        self.pubs[0] = SamplerPubResult(
            DataBin(meas=BitArray.from_samples(["01"], num_bits=2)), original.metadata
        )
        with self.assertRaisesRegex(ValueError, "shot count"):
            collect(self.job, "fixture", self.folder)
        self.pubs[0] = original
        self.pubs[0].metadata["circuit_metadata"]["meas_physical_by_bit"] = [56, 43]
        with self.assertRaisesRegex(ValueError, "mapping"):
            collect(self.job, "fixture", self.folder)
        self.assertFalse(any(self.folder.iterdir()))

    def test_failed_analysis_recovers_counts_and_all_figures(self):
        with patch("hardware_analysis.analyze", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                collect(self.job, "fixture", self.folder)
        folder = self.folder / "test-job"
        raw = (folder / "raw_counts.csv").read_bytes()
        collect(self.job, "fixture", self.folder)
        self.assertEqual((folder / "raw_counts.csv").read_bytes(), raw)
        self.assertEqual(len(list(folder.glob("*.png"))), 4)
        with (folder / "processed.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 11)
        first = rows[0]
        for key, value in dict(
            q0=0.625, q1=0.375, outside=0.25, tvd_hw_exact=0.5, tvd_hw_ideal=0.5, tvd_ideal_exact=0
        ).items():
            self.assertAlmostEqual(float(first[key]), value)
        self.assertLess(float(first["q1_low"]), 0.375)
        self.assertGreater(float(first["q1_high"]), 0.375)
        self.assertEqual(json.loads((folder / "execution.json").read_text())["actual_ru"], 0.08)

    def test_zero_outside_counts_have_positive_upper_uncertainty(self):
        row = dict(
            self.circuits[0].metadata, shots=1024, count_00=0, count_01=1024, count_10=0, count_11=0
        )
        out = process(row)
        self.assertEqual(out["outside"], 0)
        self.assertGreater(out["outside_high"], 0)
        self.assertAlmostEqual(out["tvd_hw_ideal"], 0)

    def test_retrieve_command_has_no_submission_path(self):
        self.service.job.return_value = self.job
        with (
            patch("sys.argv", ["run_hardware.py", "--retrieve", "test-job"]),
            patch("run_hardware.verified_service", return_value=self.service),
            patch("real_pilot.collect") as collect_job,
            patch("real_pilot.run_real") as pay,
            patch("run_hardware.logging.disable"),
        ):
            main()
        pay.assert_not_called()
        self.service.job.assert_called_once_with("test-job")
        collect_job.assert_called_once_with(self.job, self.service.active_instance.return_value)
