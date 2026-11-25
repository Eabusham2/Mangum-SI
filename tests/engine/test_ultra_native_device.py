"""Tiny actual six-destination native forest, never a decoder/model/brain.

Real MPS + policy/SQLite admission; controlled source/failure fixtures are not
package-runtime qualification or an OS memory-containment guarantee.
"""
from __future__ import annotations

import gc
import ast
import importlib
from contextlib import ExitStack
from pathlib import Path
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_ultra_device_resources as fixture


H = importlib.import_module(fixture.PACKAGE + ".ultra_native_brain_host")
D = importlib.import_module(fixture.PACKAGE + ".ultra_native_device")
N = importlib.import_module(fixture.PACKAGE + ".model")
S = importlib.import_module(fixture.PACKAGE + ".spiking")
L = importlib.import_module(fixture.PACKAGE + ".liquid")
V = importlib.import_module(fixture.PACKAGE + ".vsa")
NC = importlib.import_module(fixture.PACKAGE + ".native_projection_construction")
R = importlib.import_module(fixture.PACKAGE + ".ultra_native_regional_layout")
C = importlib.import_module(fixture.PACKAGE + ".ultra_connections")
P = importlib.import_module(fixture.PACKAGE + ".ultra_paged_connections")
APP = importlib.import_module(fixture.PACKAGE + ".ultra_app_activity")
A = importlib.import_module(fixture.PACKAGE + ".ultra_device_activity")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS device is unavailable")
class NativeDeviceCases(unittest.TestCase):
    def main_grant(self):
        fixture.DeviceStorageCases.main_grant(self)
        self.policy.configure_shared_resources(owner_id="brain-device", storage_pool_bytes=32 * fixture.O.MIB)

    def setUp(self):
        self.hosts = []
        fixture.DeviceStorageCases.setUp(self)
        self.directory = self.directory.resolve()
        # Explicit tiny-fixture disk envelope only. This machine currently has
        # <20GiB free; the production app reserve is deliberately NOT changed.
        self.policy = fixture.O.ResourcePolicy(self.directory, hardware_tier="ultra-workstation",
            disk_reserve_bytes=fixture.O.GIB, shared_storage_pool_bytes=32 * fixture.O.MIB,
            shared_resource_owner_id="brain-device", shared_ledger=self.ledger,
            device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": True,
                "autoIncreaseStorage": False, "storageDirectories": []})
        # ResourcePolicy deliberately takes max(configured, adaptive); this
        # instance-only fixture policy has an explicit1GiB safety floor while
        # keeping the actual disk/RAM/device readings and32MiB quota. The app's
        # class/default20GiB reserve is never modified.
        self.policy._adaptive_disk_reserve = lambda _total: fixture.O.GIB
        self.policy.execution_device = "cpu"

    def cleanup(self):
        for host in self.hosts: host.close()
        self.hosts.clear()
        fixture.DeviceStorageCases.cleanup(self)

    def host(self):
        host = H.UltraNativeBrainHost(self.policy, self.directory / ("pages-" + str(len(self.hosts))),
            "tiny-device-forest-" + str(len(self.hosts)), seed=17, cpu_hot_bytes=32768,
            envelopes={"metadata_budget_bytes": 4 * fixture.O.MIB, "auxiliary_budget_bytes": 256 * 1024})
        self.hosts.append(host)
        return host

    @staticmethod
    def source(host):
        root = torch.nn.Module()
        root.decoder = torch.nn.Module()
        root.decoder.embedding = N.PackedAdaptiveTernaryEmbedding(4, 2)
        root.decoder.projection = N.PackedAdaptiveBitLinear(2, 2)
        root.decoder.norm = N.RMSNorm(2)
        root.decoder.scalar = N.PackedAdaptiveTernaryScalar(.1, digits=4)
        root.decoder._ultra_cortical_region = host.backend.construct_cortical_region(2)
        root.memory_bridge = N.PackedAdaptiveBitLinear(2, 2)
        root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(2, 4), torch.nn.SiLU(), N.PackedAdaptiveBitLinear(4, 2))
        root.router = S.AssociativeSpikingRouter(2, 2)
        root.liquid = L.LiquidController(2)
        root.modalities = torch.nn.Module()
        root.modalities.image = N.PackedAdaptiveBitConv2d(2, 2, 1)
        root.modalities.regional_heads = torch.nn.ModuleDict({row["name"]: N.PackedAdaptiveBitLinear(row["inputFeatures"], row["outputFeatures"])
            for row in R.regional_head_layout(2, 2, 8)})
        alias = torch.arange(4, dtype=torch.float32)
        root.liquid.register_buffer("shared_fixture", alias)
        root.modalities.register_buffer("shared_fixture", alias)
        root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (16,), {"seed": 17})
        return root

    def build(self):
        host = self.host()
        with patch.object(N, "OmniDecoder", side_effect=AssertionError("full decoder construction is forbidden")):
            root = host.build(lambda: self.source(host))
        return host, root

    def test_actual_six_destination_forest_moves_only_fixed_buffers_and_runs_mps_without_cpu_matrix_fallback(self):
        self.main_grant(); rng = torch.get_rng_state().clone()
        host, root = self.build()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        identities = tuple(owner.owner_id for owner in host.result.owners)
        memory = root.memory
        # Establish a genuine native learned recurrent block before placement;
        # an empty route alone would not prove packed recurrent GPU arithmetic.
        root.router.synapses.step(torch.tensor([1., 0.]), torch.zeros(2))
        root.router.synapses.step(torch.zeros(2), torch.tensor([0., 1.]))
        # A closed tiny fixture gives the actual retained block an explicit
        # high-strength26 contact, rather than relying on a zero-valued cold
        # block to prove signed5-bit device decoding.
        state = root.router.synapses.capture()
        old_matrix = state["layers"][0]["matrix"]
        changed = root.router.synapses._blocks["r0_c0"].matrix.apply_local_updates([C.UltraConnectionUpdate(1, 0, 1, 26, 15)])
        try:
            state["layers"][0]["matrix"] = changed.snapshot()
            root.router.synapses.restore(state)
        finally:
            root.router.synapses.release_capture(state); P.release_snapshot_readers(old_matrix); changed.close()
        expected_recurrent = root.router.synapses.recurrent(torch.tensor([1., 0.]))
        self.assertEqual(expected_recurrent.tolist(), [0., 26.])
        self.assertTrue(root.router.synapses._blocks)
        adapter = D.UltraNativeDeviceAdapter(host).prepare()
        self.assertIs(root.memory, memory)
        self.assertEqual(tuple(owner.owner_id for owner in host.result.owners), identities)
        self.assertEqual(root.liquid.shared_fixture.device.type, "mps")
        self.assertEqual(root.liquid.shared_fixture.untyped_storage()._cdata, root.modalities.shared_fixture.untyped_storage()._cdata)
        self.assertTrue(all("_ultra_native_neural_state_fence" not in node.__dict__ for node in root.modules()))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        with host.result.registry_domain.execution_read(), torch.no_grad(), patch.object(C.UltraConnectionMatrix, "forward", side_effect=AssertionError("CPU packed matrix fallback")):
            device = adapter.allocator
            ids = device.from_cpu(torch.tensor([0, 1], dtype=torch.long), device="mps", purpose="tiny same-domain token IDs")
            embedded = root.decoder.embedding(ids)
            latent = root.decoder.norm(root.decoder.projection(embedded))
            bridged = root.memory_bridge(latent)
            idea = root.idea_adapter(bridged)
            routed, metrics = root.router.route(idea[:1], steps=1, learn=False)
            recurrent = root.router.synapses.recurrent(device.from_cpu(torch.tensor([1., 0.]), device="mps", purpose="tiny learned recurrence source"))
            liquid, controls = root.liquid(idea)
            image = root.modalities.image(device.from_cpu(torch.ones(1, 2, 2, 2), device="mps", purpose="tiny modality source"))
            scalar = root.decoder.scalar()
            for row in R.regional_head_layout(2, 2, 8):
                source = device.from_cpu(torch.ones(1, row["inputFeatures"]), device="mps", purpose="tiny regional head source")
                output = root.modalities.regional_heads[row["name"]](source)
                self.assertEqual(output.device.type, "mps"); self.assertTrue(device.owns_storage(output))
            for value in (embedded, latent, bridged, idea, routed, recurrent, liquid, image, scalar, *controls.values()):
                self.assertEqual(value.device.type, "mps"); self.assertTrue(device.owns_storage(value))
        torch.testing.assert_close(recurrent.cpu(), expected_recurrent, rtol=0, atol=0)
        self.assertEqual(set(root._modules), set(H.MODULE_NAMES)); self.assertEqual(len(root.modalities.regional_heads), 14)
        self.assertIs(root.memory.pool, host.pool); self.assertIs(root.router.synapses.pool, host.pool)
        self.assertFalse(host.core_pager.status()["deviceActivityAllocationVerified"])

    def test_trusted_app_call_callbacks_and_real_generator_slices_restore_modes_and_thread_policy(self):
        self.main_grant(); host, root = self.build(); adapter = D.UltraNativeDeviceAdapter(host).prepare()
        before = torch.autograd.is_multithreading_enabled()
        events = []
        def callback(*args):
            self.assertIsNone(A.current_device_activity())
            self.assertIsNone(torch.utils._python_dispatch._get_current_dispatch_mode())
            self.assertIsNone(torch.overrides._get_current_function_mode())
            self.assertEqual(torch.autograd.is_multithreading_enabled(), before)
            events.append(args)
            with adapter.domain_activity():
                value = torch.tensor([2.], device="mps")
                self.assertTrue(adapter.allocator.owns_storage(value))
            return 7
        def trusted(*, progress, cancel_check):
            outer = A.current_device_activity()
            self.assertIsNotNone(outer); self.assertFalse(torch.autograd.is_multithreading_enabled())
            self.assertEqual(progress("outside", 1), 7)
            self.assertIs(A.current_device_activity(), outer)
            self.assertTrue(cancel_check())
            self.assertIs(A.current_device_activity(), outer)
            with APP.native_module_activity_scope(root.decoder):
                self.assertIs(A.current_device_activity(), outer)
            return torch.tensor([3.], device="mps")
        result = APP._call_in_host(adapter, trusted, (), {"progress": callback, "cancel_check": lambda: callback("nested") == 7})
        self.assertIsNone(A.current_device_activity()); self.assertEqual(torch.autograd.is_multithreading_enabled(), before)
        self.assertTrue(adapter.allocator.owns_storage(result)); del result
        self.assertEqual(len(events), 2)
        def failed(*, progress):
            with self.assertRaisesRegex(ValueError, "external callback failure"):
                progress()
            self.assertIsNotNone(A.current_device_activity())
            raise ValueError("native body failure")
        def fail_callback():
            self.assertIsNone(A.current_device_activity()); raise ValueError("external callback failure")
        with self.assertRaisesRegex(ValueError, "native body failure"):
            APP._call_in_host(adapter, failed, (), {"progress": fail_callback})
        self.assertIsNone(A.current_device_activity()); self.assertEqual(torch.autograd.is_multithreading_enabled(), before)
        def source():
            try:
                self.assertIsNotNone(A.current_device_activity())
                yield torch.tensor([4.], device="mps")
                self.fail("throw must reach the real generator")
            except ValueError:
                self.assertIsNotNone(A.current_device_activity())
                yield torch.tensor([5.], device="mps")
            finally:
                self.assertIsNotNone(A.current_device_activity()); events.append("closed")
        iterator = APP._call_in_host(adapter, source, (), {})
        first = next(iterator); self.assertIsNone(A.current_device_activity())
        second = iterator.throw(ValueError("advance")); self.assertIsNone(A.current_device_activity())
        iterator.close(); self.assertIsNone(A.current_device_activity())
        self.assertTrue(adapter.allocator.owns_storage(first)); self.assertTrue(adapter.allocator.owns_storage(second))
        self.assertEqual(host.result.registry_domain.execution_status()["activeReadLeases"], 0)
        self.assertEqual(events[-1], "closed"); del first, second, iterator

    def test_exact_observation_inbox_waits_outside_mode_and_services_native_work_in_owned_scope(self):
        self.main_grant(); host, root = self.build(); adapter = D.UltraNativeDeviceAdapter(host).prepare()
        inbox_module = importlib.import_module(fixture.PACKAGE + ".chat_tool_observation")
        inbox = inbox_module.ChatToolObservationInbox("tiny-device", "tiny-turn", lambda _size: True)
        events = []
        def wait(*, service_exact_context):
            self.assertIsNone(A.current_device_activity()); events.append("outside-wait")
            value = service_exact_context()
            self.assertIsNone(A.current_device_activity()); events.append("outside-again")
            return value
        inbox.wait_pending = wait
        inbox.note_context_occupancy = lambda _value: self.assertIsNone(A.current_device_activity())
        def native(*, tool_observation_provider):
            outer = A.current_device_activity()
            self.assertEqual(tool_observation_provider(), [])
            tool_observation_provider.note_context_occupancy(1)
            def service():
                self.assertIsNotNone(A.current_device_activity()); self.assertIsNot(A.current_device_activity(), outer)
                return torch.tensor([1.], device="mps")
            value = tool_observation_provider.wait_pending(service_exact_context=service)
            self.assertIs(A.current_device_activity(), outer)
            self.assertTrue(adapter.allocator.owns_storage(value))
            return value
        value = APP._call_in_host(adapter, native, (), {"tool_observation_provider": inbox})
        self.assertEqual(events, ["outside-wait", "outside-again"]); self.assertIsNone(A.current_device_activity())
        self.assertTrue(adapter.allocator.owns_storage(value)); del value

    def test_ordinary_app_commands_are_identical_and_unprepared_ultra_mps_refuses_before_body(self):
        called = []
        body = lambda *args, **kwargs: called.append((args, kwargs)) or "unchanged"
        ordinary = SimpleNamespace(config=SimpleNamespace(hardware_tier="workstation"), device="mps")
        callback = lambda: None
        self.assertEqual(APP.native_activity_call(ordinary, body, 1, progress=callback), "unchanged")
        self.assertIs(called[0][1]["progress"], callback)
        denied = SimpleNamespace(config=SimpleNamespace(hardware_tier="ultra-workstation"), device="mps")
        with self.assertRaisesRegex(A.UltraTemporalPause, "prepared loaded native host"):
            APP.native_activity_call(denied, body, 2)
        self.assertEqual(len(called), 1)

    def test_actual_worker_neural_calls_and_decoder_next_have_explicit_scopes_not_dispatch_wrapping(self):
        worker = ast.parse((fixture.ROOT / "engine/worker.py").read_text())
        calls = [node for node in ast.walk(worker) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "native_activity_call"]
        names = {node.args[1].attr for node in calls if len(node.args) > 1 and isinstance(node.args[1], ast.Attribute)}
        self.assertTrue({"chat", "resume_chat", "train", "ingest", "feedback", "idle_cycle", "generate_modality",
            "observe_live_packet", "consolidate_pending_chat_learning", "learn_action_result"} <= names)
        worker_class = next(node for node in worker.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        dispatch = next(node for node in worker_class.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch")
        self.assertFalse(any(isinstance(node, ast.Name) and node.id == "native_activity_call" for node in ast.walk(dispatch)))
        model = ast.parse((fixture.ROOT / "engine/omni_core/model.py").read_text())
        decoder = next(node for node in model.body if isinstance(node, ast.ClassDef) and node.name == "OmniDecoder")
        method = next(node for node in decoder.body if isinstance(node, ast.FunctionDef) and node.name == "_generate_scoped_iter")
        advances = [node for node in ast.walk(method) if isinstance(node, ast.With) and any(isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Name) and item.context_expr.func.id == "native_module_activity_scope" for item in node.items)]
        self.assertTrue(advances)
        self.assertFalse(any(isinstance(node, ast.Yield) for scope in advances for node in ast.walk(scope)))

    def test_cancellation_and_resource_callback_source_changes_never_partially_publish_buffers(self):
        self.main_grant(); host, root = self.build(); adapter = D.UltraNativeDeviceAdapter(host)
        source = tuple(value for module in root.modules() for value in module._buffers.values() if isinstance(value, torch.Tensor))
        with self.assertRaises(D.UltraNativeDevicePreparationError) as raised:
            adapter.prepare(cancelled=lambda: True)
        self.assertFalse(raised.exception.committed); self.assertFalse(adapter.prepared)
        self.assertTrue(all(value.device.type == "cpu" for value in source))
        self.assertEqual(host._phase, None)
        # Clear owned failure frames explicitly before retrying native cleanup.
        error = raised.exception
        traceback.clear_frames(error.__traceback__); traceback.clear_frames(error.operation_error.__traceback__)
        error.__traceback__ = error.operation_error.__traceback__ = None; error.__cause__ = error.__context__ = None
        adapter.retry_cleanup()
        counter = [0]
        def mutate_last_boundary():
            counter[0] += 1
            if counter[0] == len(source) + 1:
                root.liquid.shared_fixture.numpy()[0] += 1  # bypass Tensor._version; raw guard must still detect it
            return False
        with self.assertRaises(D.UltraNativeDevicePreparationError) as changed:
            adapter.prepare(cancelled=mutate_last_boundary)
        self.assertFalse(changed.exception.committed); self.assertFalse(adapter.prepared)
        self.assertTrue(all(value.device.type == "cpu" for value in source))
        error = changed.exception
        traceback.clear_frames(error.__traceback__); traceback.clear_frames(error.operation_error.__traceback__)
        error.__traceback__ = error.operation_error.__traceback__ = None; error.__cause__ = error.__context__ = None
        adapter.retry_cleanup()

    def test_closed_forest_retains_external_device_views_until_explicit_close_retry(self):
        self.main_grant(); host, root = self.build(); adapter = D.UltraNativeDeviceAdapter(host).prepare()
        value = adapter.allocator.from_cpu(torch.ones(2), device="mps", purpose="external output-view lifetime fixture")
        alias = value[1:]
        del value
        with self.assertRaises(fixture.D.UltraDeviceCustodyError) as raised:
            host.close()
        self.assertTrue(host.result._closed); self.assertFalse(host._closed)
        self.assertTrue(adapter.allocator.owns_storage(alias))
        self.assertGreater(adapter.allocator.status()["retainedLogicalBytes"], 0)
        error = raised.exception
        traceback.clear_frames(error.__traceback__); error.__traceback__ = None; error.__cause__ = error.__context__ = None
        del alias; gc.collect(); torch.mps.synchronize()
        host.close()
        self.assertTrue(host._closed)


if __name__ == "__main__": unittest.main()
