"""Tiny real CPU Ultra operators; other device labels are inert DATA fixtures.

No brain, saved instance, training corpus, SDK installation or hardware
qualification occurs here. Physical vendor execution remains unverified.
"""
import importlib
import types
import unittest
from unittest.mock import patch

import test_ultra_torch as F


torch, O, C = F.torch, F.operators, F.connections
R = importlib.import_module(F.PACKAGE + ".ultra_cpu_projection")
K = importlib.import_module(F.PACKAGE + ".ultra_operator_kernel")
D = importlib.import_module(F.PACKAGE + ".device_resources")
Q = importlib.import_module(F.PACKAGE + ".shared_resource_ledger")


class Lease:
    def __init__(self, host): self.host, self.closed = host, False; host.held += 1
    def release(self):
        if not self.closed: self.closed = True; self.host.held -= 1
    def __enter__(self): return self
    def __exit__(self, *_args): self.release()


class Policy:
    def __init__(self, names):
        self.epoch = 1
        rows = [{"id": "fixture-" + name, "executionDevice": name, "backend": name.split(":")[0],
            "memoryGroupId": "fixture-pool-" + name, "totalBytes": 65536, "unifiedMemory": False,
            "tensorStorageSupported": True} for name in names]
        self.device_resources = types.SimpleNamespace(settings={"version": 1, "allocations": [
            {"deviceId": row["id"], "enabled": True} for row in rows]}, topology=lambda: {"devices": rows})
        self.shared_ledger = types.SimpleNamespace(device_grant=lambda owner, name: {
            "owner": owner, "device": name, "epoch": self.epoch, "ceiling": 65536})
        self.shared_resource_owner_id = "operator-data-owner"


class Host:
    def __init__(self, names): self.policy, self.held = Policy(names), 0
    def reserve_ram(self, *_args): return Lease(self)


class Runner:
    calls, created, on_call = [], [], None
    def __init__(self, policy, row):
        self.policy, self.row, self.closed = policy, dict(row), False
        self.receipts = {}
        self.device = row["executionDevice"]; self.created.append(self)
    def qualify(self, law, cancelled=lambda: False, *, reference=None):
        if cancelled(): raise InterruptedError("fixture stopped")
        self.law = law
        self.receipts[law] = True
    def execute(self, matrix, incoming, *, transpose, law, cancelled):
        self.calls.append((self.device, matrix.shape, incoming.shape[0], transpose, law))
        if type(self).on_call is not None: type(self).on_call(self)
        return K.cpu_tile(matrix, incoming, transpose=transpose, law=law, cancelled=cancelled)
    def close(self): self.closed = True


class Plans:
    def __init__(self): self.checked, self.closed = [], False
    def execute(self, *, names, incumbent, extents, run, matches, cancelled, **_kwargs):
        axis, count = next(iter(extents.items()))
        reference = run(((incumbent, 0, count),), axis, cancelled)
        for axis, extent in extents.items():
            for name in names:
                value = run(((name, 0, extent),), axis, cancelled)
                self.assert_match(matches, value, reference)
                self.checked.append(((name,), axis))
            if extent >= len(names):
                start, plan = 0, []
                for index, name in enumerate(names):
                    count = extent // len(names) + int(index < extent % len(names))
                    plan.append((name, start, start + count)); start += count
                value = run(tuple(plan), axis, cancelled)
                self.assert_match(matches, value, reference)
                self.checked.append((tuple(names), axis))
        return reference
    def assert_match(self, matches, value, reference):
        if not matches(value, reference): raise AssertionError("routed partition changed the original numerical law")
    def close(self): self.closed = True


class UltraMeasuredOperatorCases(unittest.TestCase):
    def test_qualification_checks_dtype_and_signed_zero_bits(self):
        reference = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
        changed = torch.tensor([[-0.0, 1.0]], dtype=torch.float32)
        self.assertTrue(torch.equal(changed, reference))
        self.assertFalse(K.same_projection_bits(changed, reference))
        self.assertFalse(K.same_projection_bits(reference.double(), reference))
        self.assertTrue(K.same_projection_bits(reference.clone(), reference))

    def setUp(self):
        torch.set_num_threads(1)
        Runner.calls, Runner.created, Runner.on_call = [], [], None

    def matrix(self):
        matrix = C.UltraConnectionMatrix.from_values(4, 5,
            [1, -1, 0, 1, -1] * 4, [26, 3, 9, 17, 1] * 4)
        return matrix.with_parallel_contact(1, 2, sign=1, strength=25).with_parallel_contact(1, 2, sign=-1, strength=7)

    def test_packed_float_laws_keep_cancellation_and_transpose_precision(self):
        cancellation = C.UltraConnectionMatrix.from_values(1, 3, (1, 1, 1))
        for law, dtype, expected in ((K.CPU_LAW, torch.float64, 1.), (K.DEVICE_LAW, torch.float32, 0.)):
            values = torch.tensor([[2 ** 24, 1, -(2 ** 24)]], dtype=dtype)
            self.assertEqual(K.cpu_tile(cancellation, values, transpose=False, law=law).item(), expected)
        matrix = self.matrix()
        values = torch.arange(20, dtype=torch.float64).reshape(4, 5) / 8
        gradient = torch.arange(16, dtype=torch.float64).reshape(4, 4) / 4
        self.assertTrue(torch.equal(K.cpu_tile(matrix, values, transpose=False, law=K.CPU_LAW),
            torch.tensor(matrix.forward(values.tolist()), dtype=torch.float64)))
        self.assertTrue(torch.equal(K.cpu_tile(matrix, gradient, transpose=True, law=K.CPU_LAW),
            torch.tensor(matrix.input_gradient(gradient.tolist()), dtype=torch.float64)))
        with self.assertRaisesRegex(ValueError, "numerical law"):
            K.cpu_tile(matrix, values.float(), transpose=False, law=K.CPU_LAW)

    def invoke(self, router, owner, values, snapshot, *, transpose=False, bias=False):
        with owner._mutation("fixture immutable measured projection", allow_closed=True) as capability:
            def original():
                with R._suppressed():
                    return owner._project_in_phase(values, snapshot, transpose=transpose, use_bias=bias, capability=capability)
            return router.execute(owner, values, snapshot, transpose=transpose, use_bias=bias,
                capability=capability, original=original)

    def effective_device_fixture(self, *, disabled=False):
        host = Host(("cuda:0",))
        manager = host.policy.device_resources
        topology = manager.topology()
        topology["devices"][0].update(kind="gpu", nativeComputeSupported=True,
            availableBytes=65536, allocatedBytes=0, reservedBytes=0)
        graph_only = {**topology["devices"][0], "id": "fixture-graph", "executionDevice": "npu:0",
            "backend": "npu", "kind": "npu", "projectionOnly": True}
        topology["devices"].append(graph_only)
        manager.settings["allocations"] = ([{"deviceId": "fixture-cuda:0", "enabled": False}] if disabled else [])
        manager.topology = lambda: topology
        manager.effective_allocations = lambda *, observed_topology: D._effective_device_allocations(observed_topology, manager.settings)
        return host, manager

    def test_auto_reads_default_allocation_and_never_probes_graph_only_or_explicitly_disabled_device(self):
        for disabled, expected in ((False, {"cuda:0"}), (True, set())):
            with self.subTest(disabled=disabled):
                host, _manager = self.effective_device_fixture(disabled=disabled)
                router = R.UltraOperatorRouter(host); router.search.close(); router.search = Plans()
                owner = F.owner(self.matrix()); snapshot = owner.capture_projection()
                values = torch.ones((4, 5), dtype=torch.float64)
                try:
                    with patch.object(R, "UltraOperatorRunner", Runner):
                        output = self.invoke(router, owner, values, snapshot)
                    self.assertTrue(K.same_projection_bits(output, owner.project(values, snapshot)))
                    self.assertEqual(set(router.runners), expected)
                    self.assertEqual({name for name, *_ in Runner.calls}, expected)
                finally:
                    router.close(); snapshot.close(); owner.close(); Runner.calls = []

    def test_implicit_device_without_grant_uses_cpu_then_reconsiders_when_same_topology_gains_grant(self):
        host, manager = self.effective_device_fixture()
        router = R.UltraOperatorRouter(host); router.search.close(); router.search = Plans()
        owner = F.owner(self.matrix()); snapshot = owner.capture_projection()
        values = torch.ones((4, 5), dtype=torch.float64)
        grant = host.policy.shared_ledger.device_grant
        def no_grant(_owner, execution_device):
            raise Q.SharedQuotaPause("implicit fixture awaiting a Main grant", {
                "executionDevice": execution_device, "deviceGrantVerified": False})
        try:
            with patch.object(R, "UltraOperatorRunner", Runner):
                host.policy.shared_ledger.device_grant = no_grant
                result = self.invoke(router, owner, values, snapshot)
                self.assertTrue(K.same_projection_bits(result, owner.project(values, snapshot)))
                self.assertFalse(router.cpu_incumbent_only(owner, values))
                self.assertEqual(Runner.created, [])
                host.policy.shared_ledger.device_grant = grant
                self.invoke(router, owner, values, snapshot)
                self.assertEqual(set(router.runners), {"cuda:0"})
                manager.settings["allocations"] = [{"deviceId": "fixture-cuda:0", "enabled": True}]
                host.policy.shared_ledger.device_grant = no_grant
                with self.assertRaisesRegex(Q.SharedQuotaPause, "awaiting a Main grant"):
                    self.invoke(router, owner, values, snapshot)
        finally: router.close(); snapshot.close(); owner.close()

    def test_cpu_only_fast_path_reconsiders_a_new_device_even_without_a_manual_settings_change(self):
        host, manager = self.effective_device_fixture()
        topology = manager.topology()
        manager.topology = lambda: {"devices": []}
        router = R.UltraOperatorRouter(host); router.search.close(); router.search = Plans()
        owner = F.owner(self.matrix()); snapshot = owner.capture_projection()
        values = torch.ones((2, 5), dtype=torch.float64)
        try:
            with patch("time.monotonic", return_value=100.0):
                self.invoke(router, owner, values, snapshot)
                self.assertTrue(router.cpu_incumbent_only(owner, values))
            manager.topology = lambda: topology
            with patch("time.monotonic", return_value=106.0), patch.object(R, "UltraOperatorRunner", Runner):
                self.assertFalse(router.cpu_incumbent_only(owner, values))
                result = self.invoke(router, owner, values, snapshot)
                self.assertTrue(K.same_projection_bits(result, owner.project(values, snapshot)))
                self.assertEqual(set(router.runners), {"cuda:0"})
        finally: router.close(); snapshot.close(); owner.close()

    def test_each_device_and_mixed_axes_preserve_strengths_parallel_bias_and_owner(self):
        host = Host(("cuda:0", "cuda:1", "npu:0", "tpu:0", "lpu:0", "xpu:0"))
        owner = F.owner(self.matrix(), bias=F.matrix(1, 4, [1, -1, 1, 0], [26, 9, 7, 1]), scale=.37)
        snapshot = owner.capture_projection()
        router = R.UltraOperatorRouter(host); router.search.close(); router.search = Plans()
        values = torch.arange(40, dtype=torch.float64).reshape(8, 5) / 8
        before = owner.get_extra_state()
        try:
            with patch.object(R, "UltraOperatorRunner", Runner):
                actual = self.invoke(router, owner, values, snapshot, bias=True)
                expected = owner.project(values, snapshot, use_bias=True)
                self.assertTrue(torch.equal(actual, expected))
                gradient = torch.arange(32, dtype=torch.float64).reshape(8, 4) / 5
                actual = self.invoke(router, owner, gradient, snapshot, transpose=True)
                self.assertTrue(torch.equal(actual, owner.project(gradient, snapshot, transpose=True)))
            self.assertEqual(owner.get_extra_state(), before)
            seen = {name for name, *_args in Runner.calls}
            self.assertEqual(seen, {"cuda:0", "cuda:1", "npu:0", "tpu:0", "lpu:0", "xpu:0"})
            self.assertTrue(any(len(names) > 1 for names, _axis in router.search.checked))
            self.assertEqual({axis for _names, axis in router.search.checked}, {"samples", "output-rows"})
        finally:
            router.close(); snapshot.close(); owner.close()
        self.assertEqual(host.held, 0)
        self.assertTrue(all(runner.closed for runner in Runner.created))

    def test_changed_main_grant_cannot_return_a_selected_result(self):
        host = Host(("cuda:0",)); owner = F.owner(self.matrix())
        snapshot = owner.capture_projection()
        router = R.UltraOperatorRouter(host); router.search.close(); router.search = Plans()
        Runner.on_call = lambda runner: setattr(runner.policy, "epoch", 2)
        try:
            with patch.object(R, "UltraOperatorRunner", Runner), self.assertRaisesRegex(RuntimeError, "allocation changed"):
                self.invoke(router, owner, torch.ones((2, 5), dtype=torch.float32), snapshot)
        finally: router.close(); snapshot.close(); owner.close()
        self.assertEqual(host.held, 0)

    def test_actual_search_is_joined_without_storing_tensor_answers(self):
        host = Host(("cuda:0", "cuda:1")); owner = F.owner(self.matrix())
        snapshot = owner.capture_projection(); router = R.UltraOperatorRouter(host)
        try:
            with patch.object(R, "UltraOperatorRunner", Runner):
                result = self.invoke(router, owner, torch.ones((4, 5), dtype=torch.float32), snapshot)
            self.assertEqual(tuple(result.shape), (4, 4))
            status = router.search.status()
            self.assertEqual(set(status["eligibleDevices"]), {"cpu", "cuda:0", "cuda:1"})
            self.assertFalse(status["answersCached"])
            for state in router.search.states.values():
                self.assertFalse(any(isinstance(value, torch.Tensor) for value in state.values()))
        finally: router.close(); snapshot.close(); owner.close()
        self.assertEqual(host.held, 0)

    def test_cancellation_joins_workers_before_owned_metadata_retires(self):
        host = Host(("cuda:0", "cuda:1")); owner = F.owner(self.matrix())
        snapshot = owner.capture_projection(); router = R.UltraOperatorRouter(host)
        router.search.close(); router.search = Plans()
        before = owner.get_extra_state()
        def stop(_runner): raise InterruptedError("fixture cancellation")
        Runner.on_call = stop
        try:
            with patch.object(R, "UltraOperatorRunner", Runner), self.assertRaisesRegex(InterruptedError, "fixture cancellation"):
                self.invoke(router, owner, torch.ones((4, 5), dtype=torch.float64), snapshot)
            self.assertEqual(owner.get_extra_state(), before)
        finally: router.close(); snapshot.close(); owner.close()
        self.assertEqual(host.held, 0)
        self.assertTrue(all(runner.closed for runner in Runner.created))

    def test_private_manual_plugin_and_custom_executor_paths_are_not_overridden(self):
        host = Host(("cuda:0",)); host.policy._cooperative_ultra_projection_auto = True
        owner = F.owner(self.matrix()); snapshot = owner.capture_projection()
        host.operator_router = lambda: (_ for _ in ()).throw(AssertionError("manual/private router was invoked"))
        options = dict(transpose=False, use_bias=False, capability=None, original=lambda: None)
        registry = importlib.import_module(F.PACKAGE + ".operation_auto_registry")
        regional = importlib.import_module(F.PACKAGE + ".regional_execution")
        backend = importlib.import_module(F.PACKAGE + ".trusted_backend_extensions")
        try:
            with patch.object(R, "_host", return_value=host):
                token = registry.PRIVATE_OPERATION.set(True)
                try: self.assertIsNone(R.maybe_project(owner, torch.ones(1, 5), snapshot, **options))
                finally: registry.PRIVATE_OPERATION.reset(token)
                token = regional._ACTIVE_REGIONAL.set(object())
                try: self.assertIsNone(R.maybe_project(owner, torch.ones(1, 5), snapshot, **options))
                finally: regional._ACTIVE_REGIONAL.reset(token)
                with patch.object(backend, "current_backend_fingerprint", return_value="fixture plugin"):
                    self.assertIsNone(R.maybe_project(owner, torch.ones(1, 5), snapshot, **options))
                host.policy.device_resources.settings["regionalExecution"] = {"enabled": True}
                self.assertIsNone(R.maybe_project(owner, torch.ones(1, 5), snapshot, **options))
                host.policy.device_resources.settings.pop("regionalExecution")
                owner.executor = F.RecordingExecutor()
                self.assertIsNone(R.maybe_project(owner, torch.ones(1, 5), snapshot, **options))
        finally: snapshot.close(); owner.close()

    def test_shared_close_noops_for_unregistered_inert_policy_facades(self):
        for policy in (None, {}, types.SimpleNamespace(), object()):
            R.close_ultra_operator_routing(policy)
            self.assertEqual(R.ultra_operator_routing_status(policy), [])

    def test_actual_cpu_abi_rounding_mismatch_cannot_acquire_an_operator_receipt(self):
        runner = object.__new__(K.UltraOperatorRunner)
        runner.receipts = {}
        runner.identity = lambda: ("inert numeric fixture",)
        runner._run = lambda matrix, incoming, transpose, law, cancelled: K.cpu_tile(
            matrix, incoming, transpose=transpose, law=law)
        def fused_reference(matrix, values):
            result = matrix.forward(values)
            if matrix.shape == (1, 2): result[0][0] = 26. * 2. ** -52
            return result
        reference = types.SimpleNamespace(native=types.SimpleNamespace(sha256="fixture-fused-double-ABI"),
            forward=fused_reference, input_gradient=lambda matrix, values: matrix.input_gradient(values))
        with self.assertRaisesRegex(R.CandidateUnavailable, "CPU ABI multiply/add rounding"):
            runner.qualify(K.CPU_LAW, reference=reference)
        self.assertEqual(runner.receipts, {})

    def test_transient_capacity_refusal_is_retried_without_tightening_user_settings(self):
        host = Host(("cuda:0",)); owner = F.owner(self.matrix())
        snapshot = owner.capture_projection(); router = R.UltraOperatorRouter(host)
        router.search.close(); router.search = Plans()
        attempts = []
        original = Runner.qualify
        def qualify(instance, *args, **kwargs):
            attempts.append(True)
            if len(attempts) == 1:
                error = RuntimeError("fixture RAM pressure")
                error.status = {"memoryPressure": True}
                raise error
            return original(instance, *args, **kwargs)
        settings = dict(host.policy.device_resources.settings)
        try:
            with patch.object(R, "UltraOperatorRunner", Runner), patch.object(Runner, "qualify", qualify):
                self.invoke(router, owner, torch.ones((2, 5), dtype=torch.float32), snapshot)
                self.assertFalse(router.unavailable)
                self.invoke(router, owner, torch.ones((2, 5), dtype=torch.float32), snapshot)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(host.policy.device_resources.settings, settings)
        finally: router.close(); snapshot.close(); owner.close()


if __name__ == "__main__": unittest.main()
