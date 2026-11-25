"""Worker reporter/control-flow DATA checks; no Torch, brain or live GPU."""
import ast
import copy
import importlib
import importlib.util
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest


ENGINE = Path(__file__).resolve().parents[2] / "engine"
spec = importlib.util.spec_from_file_location("omni_worker_device_reporting_data", ENGINE / "worker_device_reporting.py")
REPORTING = importlib.util.module_from_spec(spec)
spec.loader.exec_module(REPORTING)


def grant(device="mps:0", execution="mps", group="ram:system", *, epoch=1):
    return {"deviceId": device, "executionDevice": execution, "memoryGroupId": group,
        "device_id": device, "execution_device": execution, "memory_group_id": group,
        "owner": "actor", "epoch": epoch, "ceiling": 1000, "selection_sha256": "a" * 64}


def measured(value, *, allocated=125):
    return {"deviceId": value["deviceId"], "executionDevice": value["executionDevice"],
        "memoryGroupId": value["memoryGroupId"], "allocatedBytes": allocated,
        "measuredAtNs": 100, "usageScope": "process-driver", "verified": True}


class LedgerData:
    """Control-flow stub; never presented as real Main/driver proof."""
    def __init__(self, grants):
        self.grants, self.records, self.attempted = copy.deepcopy(grants), [], []

    def process_device_grants(self, owner):
        if owner != "actor":
            raise ValueError("wrong owner")
        return copy.deepcopy(self.grants)

    def record_process_device_sample(self, owner, observation, *, expected_grant):
        self.attempted.append(copy.deepcopy(expected_grant))
        if expected_grant not in self.grants:
            raise ValueError("Main grant changed")
        self.records.append((owner, copy.deepcopy(observation), copy.deepcopy(expected_grant)))


class WorkerDeviceReporterTests(unittest.TestCase):
    def reporter(self, ledger, sample=None, **changes):
        return REPORTING.WorkerDeviceReporter("actor", ledger_provider=lambda: ledger,
            torch_module=SimpleNamespace(), sample_provider=sample or (lambda values, **_: [measured(value) for value in values]), **changes)

    def test_empty_current_grants_do_not_sample_or_publish(self):
        ledger = LedgerData([])
        reporter = self.reporter(ledger, lambda *_args, **_kwargs: self.fail("missing grant caused a driver query"))
        self.assertEqual(reporter.sample_once(), 0)
        self.assertEqual(ledger.records, [])
        self.assertFalse(reporter.status()["measurementVerified"])

    def test_real_record_shape_maps_names_and_captures_each_original_grant(self):
        ledger = LedgerData([grant(), grant("cuda:GPU-fixture", "cuda:0", "vram:fixture")])
        calls = []
        def samples(values, **_options):
            calls.append(copy.deepcopy(values))
            return [measured(value) for value in reversed(values)]
        reporter = self.reporter(ledger, samples)
        self.assertEqual(reporter.sample_once(), 2)
        self.assertEqual(len(calls), 1)  # One shared driver frame, not one query per device.
        observation = ledger.records[0][1]
        self.assertEqual(set(observation), {"deviceId", "executionDevice", "memoryGroupId", "allocatedBytes",
            "observedNs", "usageScope", "measurementVerified"})
        self.assertEqual(observation["observedNs"], 100)
        self.assertTrue(observation["measurementVerified"])
        self.assertEqual(ledger.records[0][2], ledger.grants[0])
        self.assertNotIn("pid", observation)
        self.assertNotIn("birthToken", observation)

    def test_optional_allocator_scope_survives_reporting_without_becoming_driver_proof(self):
        for backend in ("npu", "tpu", "lpu", "xpu"):
            selected = grant(backend + ":fixture", backend + ":0", backend + ":physical")
            ledger = LedgerData([selected])
            reporter = self.reporter(ledger, lambda values, **_: [{**measured(values[0]), "usageScope": "process-allocator"}])
            self.assertEqual(reporter.sample_once(), 1)
            self.assertEqual(ledger.records[0][1]["usageScope"], "process-allocator")
            self.assertEqual(reporter.status()["reason"], "current-process-device-samples")
            wrong = self.reporter(LedgerData([selected]))  # The legacy driver-shaped fixture is not valid NPU proof.
            self.assertEqual(wrong.sample_once(), 0)
        ledger = LedgerData([grant()])
        wrong = self.reporter(ledger, lambda values, **_: [{**measured(values[0]), "usageScope": "process-allocator"}])
        self.assertEqual(wrong.sample_once(), 0)

    def test_sample_io_cannot_rebind_its_captured_grant_to_a_new_epoch(self):
        ledger = LedgerData([grant()])
        def samples(values, **_options):
            ledger.grants[0]["epoch"] = 2
            values[0]["epoch"] = 2  # Even a mutating provider cannot rewrite the capture.
            return [measured(values[0])]
        reporter = self.reporter(ledger, samples)
        self.assertEqual(reporter.sample_once(), 0)
        self.assertEqual(ledger.records, [])
        self.assertEqual(ledger.attempted[0]["epoch"], 1)
        self.assertFalse(reporter.status()["measurementVerified"])

    def test_unknown_provider_does_not_publish_a_zero_or_reuse_a_previous_sample(self):
        ledger = LedgerData([grant()])
        reporter = self.reporter(ledger)
        self.assertEqual(reporter.sample_once(), 1)
        def unavailable(*_args, **_options):
            raise RuntimeError("driver unavailable")
        reporter.sample_provider = unavailable
        self.assertEqual(reporter.sample_once(), 0)
        self.assertEqual(len(ledger.records), 1)
        self.assertEqual(ledger.records[0][1]["allocatedBytes"], 125)
        self.assertFalse(reporter.status()["measurementVerified"])

    def test_incomplete_duplicate_or_mismatched_driver_frames_publish_nothing(self):
        for result in ([], [measured(grant("foreign"))], [measured(grant()), measured(grant())]):
            with self.subTest(result=result):
                ledger = LedgerData([grant()])
                reporter = self.reporter(ledger, lambda *_args, **_options: result)
                self.assertEqual(reporter.sample_once(), 0)
                self.assertEqual(ledger.records, [])

    def test_invalid_counter_scope_or_verification_is_unknown_but_measured_zero_is_valid(self):
        changes = ({"allocatedBytes": True}, {"allocatedBytes": -1}, {"allocatedBytes": 1.5},
            {"allocatedBytes": 1 << 53}, {"verified": False}, {"usageScope": "pytorch-allocator"}, {"measuredAtNs": 0})
        for changed in changes:
            with self.subTest(changed=changed):
                ledger = LedgerData([grant()])
                reporter = self.reporter(ledger, lambda values, **_: [{**measured(values[0]), **changed}])
                self.assertEqual(reporter.sample_once(), 0)
                self.assertEqual(ledger.records, [])
        ledger = LedgerData([grant()])
        self.assertEqual(self.reporter(ledger, lambda values, **_: [measured(values[0], allocated=0)]).sample_once(), 1)
        self.assertEqual(ledger.records[0][1]["allocatedBytes"], 0)

    def test_close_stops_the_metadata_thread_and_prevents_new_publication(self):
        ledger = LedgerData([grant()])
        sampled = threading.Event()
        def samples(values, **_options):
            sampled.set()
            return [measured(value) for value in values]
        reporter = self.reporter(ledger, samples, interval_seconds=0.05).start()
        self.assertTrue(sampled.wait(1))
        reporter.close()
        count = len(ledger.records)
        self.assertFalse(reporter._thread.is_alive())
        self.assertEqual(reporter.sample_once(), 0)
        self.assertEqual(len(ledger.records), count)
        self.assertFalse(reporter.status()["measurementVerified"])
        with self.assertRaises(RuntimeError):
            reporter.start()

    def test_startup_does_not_create_missing_ledgers_or_run_outside_trusted_pool(self):
        self.assertIsNone(REPORTING.start_worker_device_reporting(torch_module=None, environment={}))
        with tempfile.TemporaryDirectory(prefix="omni-reporter-data-") as folder:
            path = Path(folder) / "not-created.sqlite3"
            environment = {"OMNI_MEMORY_OWNER_SCOPE": "brain-worker-family", "OMNI_MEMORY_BRAIN_OWNER_ID": "actor",
                "OMNI_MEMORY_OWNER_SESSION": "11111111-1111-1111-1111-111111111111", "OMNI_SHARED_RESOURCE_LEDGER": str(path)}
            reporter = REPORTING.start_worker_device_reporting(torch_module=None, environment=environment,
                ledger_factory=lambda *_: self.fail("reporter created a missing Main ledger"),
                sample_provider=lambda *_args, **_options: self.fail("reporter sampled without a Main ledger"))
            try:
                self.assertEqual(reporter.sample_once(), 0)
                self.assertFalse(path.exists())
            finally:
                reporter.close()

    def test_process_sampler_to_reporter_to_real_sqlite_metadata_join(self):
        # Reuse the existing synthetic Main/PID-birth SQLite fixture. This
        # verifies only the joined DATA contracts, not OS/driver attribution.
        fixture_type = importlib.import_module("tests.engine.test_process_device_sample_ledger").ProcessDeviceLedgerDataTests
        fixture = fixture_type()
        fixture.setUp()
        try:
            sampler_spec = importlib.util.spec_from_file_location("omni_reporter_driver_data", ENGINE / "omni_core" / "process_device_usage.py")
            sampler = importlib.util.module_from_spec(sampler_spec)
            sampler_spec.loader.exec_module(sampler)
            fake_metal = SimpleNamespace(mps=SimpleNamespace(driver_allocated_memory=lambda: 125))
            def samples(values, *, torch_module):
                return sampler.sample_current_process_devices(values, torch_module=torch_module, now_ns=lambda: fixture.now)
            reporter = REPORTING.WorkerDeviceReporter(fixture.actor, ledger_provider=lambda: fixture.ledger,
                torch_module=fake_metal, sample_provider=samples)
            self.assertEqual(reporter.sample_once(), 1)
            with fixture.ledger._transaction() as db:
                rows = db.execute("SELECT owner,pid,bytes,observed_ns,source_kind FROM process_device_samples").fetchall()
            self.assertEqual(rows, [(fixture.actor, fixture.pid, 125, fixture.now, "process-driver")])
            # A current report from this PID is not silently promoted to
            # coverage for the other synthetic owned process.
            with self.assertRaises(ValueError):
                fixture.family()
        finally:
            fixture.doCleanups()


class WorkerReporterLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ENGINE / "worker.py").read_text())
        cls.worker = next(node for node in cls.tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")

    def test_startup_hook_is_unconditional_after_the_worker_role_allowlist(self):
        constructor = next(node for node in self.worker.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        hook = constructor.body[-1]
        self.assertIsInstance(hook, ast.Assign)
        self.assertEqual(hook.targets[0].attr, "_device_reporter")
        self.assertEqual(hook.value.func.id, "start_worker_device_reporting")

    def test_shutdown_stops_reporting_before_other_worker_cleanup(self):
        methods = [copy.deepcopy(node) for node in self.worker.body if isinstance(node, ast.FunctionDef)
            and node.name in {"_stop_device_reporting", "shutdown"}]
        fixture = ast.ClassDef(name="WorkerFixture", bases=[], keywords=[], body=methods, decorator_list=[])
        namespace = {}
        nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), fixture]
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(ENGINE / "worker.py"), "exec"), namespace)
        value, events = namespace["WorkerFixture"](), []
        value._device_reporter = SimpleNamespace(close=lambda: events.append("reporter"))
        value.shutdown_native_mcp_sampling = lambda: events.append("sampling")
        value._shutdown_inline_generations = lambda: events.append("inline")
        value._release_all_owner_leases = lambda: events.append("leases")
        value._observation_lock, value._observation_sessions, value.brains = threading.Lock(), {}, {}
        self.assertTrue(value.shutdown({}, None)["stopping"])
        self.assertEqual(events[0], "reporter")
        self.assertFalse(value.running)

    def test_stdio_failure_also_stops_reporter_without_loading_a_brain(self):
        main = next(copy.deepcopy(node) for node in self.tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        events = []
        class WorkerFixture:
            _send = None
            brains = {}
            def _stop_device_reporting(self): events.append("reporter")
            def _shutdown_inline_generations(self): events.append("inline")
            def _release_all_owner_leases(self): events.append("leases")
        def failed_transport(*_args):
            raise RuntimeError("stdio ended unexpectedly")
        namespace = {"torch": SimpleNamespace(set_num_threads=lambda *_: None), "os": os,
            "Worker": WorkerFixture, "signal": SimpleNamespace(SIGBREAK=None, SIGUSR1=None),
            "serve_worker_stdio": failed_transport, "ProtocolLineReader": lambda *_: None,
            "sys": SimpleNamespace(stdin=SimpleNamespace(buffer=SimpleNamespace(fileno=lambda: 0))),
            "_available_memory_bytes": None, "RpcFault": RuntimeError}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[main], type_ignores=[])), str(ENGINE / "worker.py"), "exec"), namespace)
        with self.assertRaisesRegex(RuntimeError, "stdio ended unexpectedly"):
            namespace["main"]()
        self.assertEqual(events, ["reporter", "inline", "leases"])


if __name__ == "__main__":
    unittest.main()
