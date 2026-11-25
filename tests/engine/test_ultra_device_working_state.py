"""Actual tiny GPU accepted cursor/Store bytes; no brain/model constructors."""
from __future__ import annotations

import importlib
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch

from . import test_ultra_native_device as F
from .test_ultra_device_resources import PACKAGE

A = importlib.import_module(PACKAGE + ".ultra_device_activity")
R = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")
W = importlib.import_module(PACKAGE + ".ultra_working_continuation")
S = importlib.import_module(PACKAGE + ".ultra_working_state")
STORE = importlib.import_module(PACKAGE + ".ultra_state_store")
RESTORE = importlib.import_module(PACKAGE + ".ultra_device_working_restore")
HOST = importlib.import_module(PACKAGE + ".ultra_host_activity_state")
NEURAL = importlib.import_module(PACKAGE + ".ultra_native_neural_state")
TEMPORAL = importlib.import_module(PACKAGE + ".ultra_temporal")
PAGING = importlib.import_module(PACKAGE + ".working_attention_paging")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class DeviceWorkingCases(unittest.TestCase):
    setUp = F.NativeDeviceCases.setUp
    cleanup = F.NativeDeviceCases.cleanup
    main_grant = F.NativeDeviceCases.main_grant
    host = F.NativeDeviceCases.host

    def accepted(self, *, declared_native_only=False):
        host = self.host()
        def source():
            root = F.NativeDeviceCases.source(host)
            if declared_native_only:
                # Device alias fixtures are intentionally not native saved
                # activity; never loosen the persistence closure for them.
                root.liquid._buffers.pop("shared_fixture")
                root.modalities._buffers.pop("shared_fixture")
            return root
        root = host.build(source)
        adapter = F.D.UltraNativeDeviceAdapter(host).prepare()
        region = root.decoder._ultra_cortical_region
        with adapter.activity(), torch.no_grad():
            activity = R.UltraGenerationActivity(root.decoder, invocation_id="gpu-accepted-working")
            owner = W.UltraWorkingContinuation(root.decoder, owner_id="gpu-accepted-owner")
            history = R._Readouts(region, root.decoder)
            cursor = region.new_cursor(activity.invocation_id, 1, dtype=torch.float32, device="mps")
            value = adapter.allocator.from_cpu(torch.ones(1, 2), device="mps", purpose="one real accepted cortical observation")
            result = region.step(cursor, value, token_index=0); result.close()
            history.append("g:0", cursor._receipt[2])
            activity.sessions[region.owner_id] = R._Session(cursor, frontier=1, history=history)
            owner.activity = activity
            self.addCleanup(owner.close)
        return host, adapter, owner, cursor

    def test_exact_gpu_accepted_state_streams_under_one_callback_free_final_window(self):
        self.main_grant(); host, adapter, owner, cursor = self.accepted()
        store = STORE.UltraStateStore(self.directory / "gpu-working-store", "gpu-working-record", chunk_bytes=64)
        with owner.save_boundary() as boundary:
            with S.capture_working_state(boundary, resources=host.resources.hooks(), chunk_bytes=64) as state:
                with boundary.validation_window():
                    with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("new resource callback in final validation")):
                        boundary.validate()
                    pointer = store.save(state, 0, validate_source=boundary.validate)
                    boundary.validate()
        saved = store.load(pointer, lazy=True)
        staged = S.StagedWorkingState(saved, resources=host.resources.hooks(), pager=None)
        try:
            record = staged.record
            decoded = record["accepted"].state["sessions"][cursor.region.owner_id]
            self.assertEqual(decoded["nextIndex"], cursor.next_index)
            self.assertEqual(decoded["states"]["V"]["activity"].device.type, "cpu")
            torch.testing.assert_close(decoded["states"]["V"]["activity"], cursor.states["V"]["activity"].cpu(), rtol=0, atol=0)
            self.assertEqual(decoded["history"]["keys"], {"g:0": 0})
            self.assertIsNotNone(decoded["coordination"])
        finally: staged.close()

    def test_first_gpu_accepted_admission_cannot_mutate_another_live_source_leaf(self):
        self.main_grant(); host, adapter, owner, cursor = self.accepted()
        original = self.policy.reserve_ram
        def mutate(size, purpose):
            if purpose == "Ultra frozen accepted GPU working source metadata":
                cursor.states["V"]["activity"].data.add_(1)
            return original(size, purpose)
        with patch.object(self.policy, "reserve_ram", mutate), self.assertRaisesRegex(RuntimeError, "frozen Ultra device source"):
            with owner.save_boundary(): self.fail("a mutated live source reached publication")
        self.assertFalse(adapter.allocator.storage_frozen(cursor.states["V"]["activity"]))
        self.assertEqual(owner._phase, None)

    def test_working_restore_preserves_stop_and_original_ram_lease_on_failed_retirement(self):
        self.main_grant()
        host, _adapter, owner, _cursor = self.accepted(declared_native_only=True)
        root = host.result.module.decoder
        hooks = host.resources.hooks()
        record = {"format": W.FORMAT, "version": W.VERSION, "ownerId": owner.owner_id,
                  "revision": 0, "epoch": 0, "recentSpans": [], "accepted": None}
        staged = S.StagedWorkingState({"format": S.FORMAT, "version": S.VERSION, "tree": S._encode(record, 4096)},
                                      resources=hooks, pager=None)
        self.addCleanup(staged.close)
        for in_body, stop in ((False, InterruptedError("stop before device publication")),
                              (True, PAGING.WorkingAttentionCancelled("stop in borrowed placement"))):
            with self.subTest(in_body=in_body):
                issued, releases = [], []
                refused = RuntimeError("placement lease release was not acknowledged")
                if in_body:
                    stop.retirement_owner = staged  # An earlier real owner must survive too.

                def reserve(size, purpose):
                    token = hooks.reserve(size, purpose)
                    issued.append(token)
                    return token

                def release(token):
                    releases.append(token)
                    if len(releases) == 1:
                        raise refused
                    if hooks.release is None:
                        token.release()
                    else:
                        hooks.release(token)

                def cancelled():
                    raise stop

                resources = TEMPORAL.ResourceHooks(reserve, release, hooks.device_allocator)
                placement = RESTORE.UltraDeviceWorkingRestore(
                    root, staged, resources=resources, cancelled=None if in_body else cancelled)
                try:
                    with self.assertRaises(type(stop)) as caught:
                        with placement:
                            if not in_body:
                                self.fail("cancelled placement was returned")
                            raise stop
                    self.assertIs(caught.exception, stop)
                    self.assertIs(stop.cleanup_error, refused)
                    self.assertIs(stop.cleanup_retirement_owner, placement)
                    self.assertIs(stop.retirement_owner, staged if in_body else placement)
                    self.assertEqual(issued, releases)
                    self.assertEqual(len(issued), 1)
                    self.assertIs(placement._retired[0].token, issued[0])
                    with self.ledger._transaction() as connection:
                        self.assertIsNotNone(connection.execute(
                            "SELECT state FROM leases WHERE token=?", (issued[0]._lease.token,)
                        ).fetchone())
                finally:
                    placement.retry_cleanup()
                self.assertEqual(releases, issued * 2)
                self.assertEqual(placement._retired, [])
                with self.ledger._transaction() as connection:
                    self.assertIsNone(connection.execute(
                        "SELECT state FROM leases WHERE token=?", (issued[0]._lease.token,)
                    ).fetchone())

    def test_saved_mps_activity_authenticates_real_target_before_upload_and_resumes_on_gpu(self):
        self.main_grant(); host, adapter, owner, cursor = self.accepted(declared_native_only=True)
        root = host.result.module.decoder
        resources = host.resources.hooks()
        store = STORE.UltraStateStore(self.directory / "gpu-working-target", "gpu-working-target", chunk_bytes=4096)
        self.addCleanup(store.close)
        neural_store = STORE.UltraStateStore(self.directory / "gpu-neural-target", host.pool.owner_scope,
            chunk_bytes=4096, metadata_budget_bytes=524288)
        self.addCleanup(neural_store.close)
        neural_root, _modules = NEURAL._roots(tuple(getattr(host.result.module, name) for name in F.H.MODULE_NAMES))
        neural = NEURAL.UltraNativeNeuralState(neural_root, neural_store, resources=resources)
        self.addCleanup(neural.close); self.addCleanup(neural.retry_cleanup)
        with adapter.activity(), ExitStack() as sources:
            liquid = adapter.allocator.from_cpu(torch.tensor([[.25, -.5]]), device="mps", purpose="tiny actual joined host source")
            brain = SimpleNamespace(liquid_state=liquid, working_memory=[liquid[0]], workspace_items=[{"id": "joined-working"}],
                memory_lifecycle=HOST.OrganicMemoryLifecycle(afterimage_vectors=[liquid[0]], afterimage_items=[{"id": "joined-episode"}]),
                _optimizer=HOST.PackedOnlyOptimizer(), _optimizer_offloaded=False, _optimizer_scratch_pointer=None,
                slow_anchors={}, slow_importance={}, _starter_action_language_cache=liquid, _starter_action_internal_cache=None,
                _starter_action_target_cache=torch.tensor([7], dtype=torch.int64))
            leaves = (*W.accepted_working_tensor_leaves(owner), *NEURAL.neural_tensor_leaves(neural), *HOST.host_tensor_leaves(brain, host))
            sources.enter_context(adapter.allocator.read_fence(tuple(value for _path, value in leaves if value.device.type != "cpu")))
            boundary = sources.enter_context(owner.save_boundary())
            accepted_state = sources.enter_context(S.capture_working_state(boundary, resources=resources, chunk_bytes=4096))
            neural_boundary = sources.enter_context(neural.save_boundary())
            host_boundary = sources.enter_context(HOST.host_activity_boundary(brain, host, resources=resources, chunk_bytes=4096))
            host_state = host_boundary.capture()
            neural_saved = neural_boundary.save_streamed(0)
            sources.enter_context(boundary.validation_window())
            sources.enter_context(neural_boundary.validation_window())
            sources.enter_context(host_boundary.validation_window())
            window = adapter.allocator.current_command_window()
            self.assertIs(boundary.device_read.workspace._window, window)
            self.assertIs(neural_boundary._device_read.workspace._window, window)
            self.assertIs(host_boundary.device_read.workspace._window, window)
            def validate_sources():
                boundary.validate(); neural_boundary.validate(); host_boundary.validate()
            with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("new callback in joined final validation")):
                validate_sources()
            pointer = store.save({"accepted": accepted_state, "host": host_state, "neural": neural_saved["pointer"]},
                0, validate_source=validate_sources)
            validate_sources()
        staged = S.StagedWorkingState(store.load(pointer, lazy=True)["accepted"], resources=resources, pager=None)
        try:
            capsule = staged.record["accepted"]
            implementation = capsule.state["implementationSha256"]
            capsule.state["implementationSha256"] = "0" * 64
            try:
                with patch.object(adapter.allocator, "from_cpu", side_effect=AssertionError("unverified accepted upload")):
                    with self.assertRaisesRegex(ValueError, "cannot execute on changed"):
                        with RESTORE.UltraDeviceWorkingRestore(root, staged, resources=host.resources.hooks()): pass
            finally: capsule.state["implementationSha256"] = implementation
            with patch.object(adapter.allocator, "from_cpu", side_effect=AssertionError("cancelled accepted upload")):
                with self.assertRaisesRegex(A.UltraTemporalPause, "cancelled before publication"):
                    with RESTORE.UltraDeviceWorkingRestore(root, staged, resources=host.resources.hooks(), cancelled=lambda: True): pass
            original, borrowed = self.policy.reserve_ram, []
            def reserve(size, purpose):
                if purpose == "Ultra authenticated accepted target placement metadata":
                    with self.assertRaisesRegex(RuntimeError, "borrowed accepted"):
                        staged.close()
                    borrowed.append(True)
                return original(size, purpose)
            with patch.object(self.policy, "reserve_ram", reserve), RESTORE.UltraDeviceWorkingRestore(
                    root, staged, resources=host.resources.hooks()) as placement:
                placed = placement.record["accepted"].state["sessions"][cursor.region.owner_id]
                self.assertEqual(placement.record["accepted"].state["implementationSha256"], implementation)
                self.assertEqual(placed["states"]["V"]["activity"].device.type, "mps")
                self.assertEqual(capsule.state["sessions"][cursor.region.owner_id]["states"]["V"]["activity"].device.type, "cpu")
                self.assertTrue(adapter.allocator.storage_frozen(placed["states"]["V"]["activity"]))
                candidate = W.UltraWorkingContinuation.restore(root, placement.record, owner_id=owner.owner_id)
                try:
                    restored = candidate.activity.sessions[cursor.region.owner_id].cursor
                    self.assertEqual(restored.device.type, "mps")
                    self.assertEqual(restored.next_index, 1)
                    with adapter.activity(), torch.no_grad():
                        torch.testing.assert_close(restored.states["V"]["activity"], cursor.states["V"]["activity"], rtol=0, atol=0)
                        next_input = adapter.allocator.from_cpu(torch.ones(1, 2), device="mps", purpose="restored exact GPU continuation input")
                        receipt = cursor.region.step(restored, next_input, token_index=1)
                        receipt.close()
                        self.assertEqual(restored.next_index, 2)
                        self.assertEqual(restored.states["V"]["activity"].device.type, "mps")
                finally: candidate.close()
            self.assertEqual(borrowed, [True])
            self.assertIsNone(A.current_device_activity())
        finally: staged.close()
