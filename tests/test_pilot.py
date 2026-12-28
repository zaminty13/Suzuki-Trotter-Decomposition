"""Exercise the hardware runner with local targets and in-memory service doubles."""

import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import pi
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
from qiskit.providers.fake_provider import GenericBackendV2

from pilot import SHOTS, calibrated_pairs, check_circuit, compile_pilot, recommend
from run_hardware import available_backends, confirmed_dry_run


class PilotTests(unittest.TestCase):
    def test_complete_pilot_on_nonconsecutive_reversed_wires(self):
        backend = GenericBackendV2(3, seed=520)
        pair = (2, 0)
        circuits, rows = compile_pilot(backend, pair)
        expected = [(0, 1, i * pi / 8) for i in range(5)]
        expected.extend((4, r, t) for r in (1, 2, 4) for t in (pi / 4, 3 * pi / 8))
        self.assertEqual(
            [(c.metadata["delta"], c.metadata["r"], c.metadata["t"]) for c in circuits], expected
        )
        self.assertEqual(len(circuits) * SHOTS, 11264)
        np.testing.assert_allclose(
            [row["ideal"] for row in rows],
            [0, 0.5, 1, 0.5, 0, 1, 0.5, 0.5, 0.0732233, 0.3566942, 0.0045891],
            rtol=0,
            atol=1e-7,
        )
        for qc, row in zip(circuits, rows, strict=True):
            self.assertEqual(row["depth"], qc.depth())
            self.assertEqual(row["gates"].get("cx", 0), qc.count_ops().get("cx", 0))
        broken = circuits[0].copy()
        broken.metadata = dict(broken.metadata, r=2)
        with self.assertRaisesRegex(ValueError, "metadata"):
            check_circuit(broken, backend.target, pair, 0, 1, 0)
        broken = circuits[0].remove_final_measurements(inplace=False)
        broken.add_register(circuits[0].cregs[0])
        broken.measure(pair, [1, 0])
        with self.assertRaisesRegex(ValueError, "measurements"):
            check_circuit(broken, backend.target, pair, 0, 1, 0)

    def test_calibration_precedes_queue_and_missing_data_is_excluded(self):
        devices = []
        for seed, readout, pending in [(1, 0.3, 0), (2, 0.001, 8)]:
            b = GenericBackendV2(2, seed=seed)
            for q in range(2):
                prop = b.target["measure"][(q,)]
                prop.error = readout
                b.target.update_instruction_properties("measure", (q,), prop)
            b.status = Mock(return_value=SimpleNamespace(operational=True, pending_jobs=pending))
            b.refresh = Mock()
            b.is_mock = False
            devices.append(b)
        with redirect_stdout(StringIO()):
            backend, pair, circuits, _ = recommend(devices)
        self.assertIs(backend, devices[1])
        self.assertEqual(len(circuits), 11)
        self.assertEqual(pair.readout, (0.001, 0.001))
        backend.target.update_instruction_properties("measure", (0,), None)
        self.assertEqual(calibrated_pairs(backend), [])

    def test_private_instance_scope(self):
        crn = "crn:v1:unit:test:service:us-east:fixture"
        sdk = Mock()
        service = sdk.QiskitRuntimeService.return_value
        service.active_instance.return_value = crn
        entry = dict(crn=crn, name="fixture", plan="premium")
        service.instances.return_value = [entry]
        output = StringIO()
        with (
            patch.dict(sys.modules, qiskit_ibm_runtime=sdk),
            patch("sys.stdin.isatty", return_value=True),
            patch("run_hardware.getpass", side_effect=["test-input", crn, "fixture"] * 2),
            redirect_stdout(output),
        ):
            available_backends()
            sdk.QiskitRuntimeService.assert_called_once_with(
                channel="ibm_quantum_platform", token="test-input", instance=crn
            )
            service.backends.assert_called_once_with(
                instance=crn, operational=True, simulator=False, min_num_qubits=2
            )
            service.instances.return_value = [dict(entry, name="other")]
            with self.assertRaises(SystemExit):
                available_backends()
            self.assertEqual(service.backends.call_count, 1)
        self.assertNotIn(crn, output.getvalue())
        self.assertNotIn("test-input", output.getvalue())

    def test_only_confirmed_dry_run_reads_usage(self):
        sdk = Mock()
        sampler = sdk.Sampler.return_value
        job = sampler.run.return_value
        job.metrics.side_effect = [{"usage": {"status": "pending"}}, {"usage": {"status": "done"}}]
        job.usage.side_effect = [0.4, 7.2]
        backend, circuits = object(), [object() for _ in range(11)]
        output = StringIO()
        with (
            patch.dict(sys.modules, qiskit_ibm_runtime=sdk),
            redirect_stdout(output),
            patch("builtins.input", side_effect=["", "yes", "DRY RUN"]),
            patch("run_hardware.sleep"),
        ):
            for _ in range(2):
                confirmed_dry_run(backend, circuits)
            sdk.Sampler.assert_not_called()
            confirmed_dry_run(backend, circuits)
        sdk.Sampler.assert_called_once_with(mode=backend)
        sampler.run.assert_called_once_with(circuits, shots=1024, dry_run=True)
        job.result.assert_called_once_with()
        self.assertFalse(job.result.return_value.mock_calls)
        self.assertEqual(job.usage.call_args_list, [call(resource_units=True), call()])
        self.assertIn("0.4", output.getvalue())
        self.assertIn("7.2", output.getvalue())
