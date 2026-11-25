"""Actual tiny native MPS neural-family bytes, no brain/model constructors."""
from __future__ import annotations

import importlib
import traceback
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch

from . import test_ultra_native_device as F
from .test_ultra_device_resources import PACKAGE

N = importlib.import_module(PACKAGE + ".ultra_native_neural_state")
STORE = importlib.import_module(PACKAGE + ".ultra_state_store")
ACTIVITY = importlib.import_module(PACKAGE + ".ultra_device_activity")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class DeviceNeuralCases(unittest.TestCase):
    setUp = F.NativeDeviceCases.setUp
    cleanup = F.NativeDeviceCases.cleanup
    main_grant = F.NativeDeviceCases.main_grant
    host = F.NativeDeviceCases.host

    def native(self):
        host = self.host()
        def source():
            root = F.NativeDeviceCases.source(host)
            # The device-placement fixture adds two intentionally generic
            # alias buffers. They are not any native persistence schema and
            # must remain rejected there; this checkpoint fixture uses only
            # the actual declared native buffers instead.
            root.liquid._buffers.pop("shared_fixture")
            root.modalities._buffers.pop("shared_fixture")
            return root
        root = host.build(source)
        device = F.D.UltraNativeDeviceAdapter(host).prepare()
        neural_root, _modules = N._roots(tuple(getattr(root, name) for name in F.H.MODULE_NAMES))
        store = STORE.UltraStateStore(self.directory / "gpu-neural", host.pool.owner_scope, chunk_bytes=4096,
            metadata_budget_bytes=524288)
        adapter = N.UltraNativeNeuralState(neural_root, store, resources=host.resources.hooks())
        self.addCleanup(store.close); self.addCleanup(adapter.close); self.addCleanup(adapter.retry_cleanup)
        return host, device, root, adapter, store

    def test_actual_gpu_neural_sources_stream_and_validate_final_cas_without_new_callbacks(self):
        self.main_grant(); host, device, root, adapter, store = self.native()
        records = N.neural_tensor_leaves(adapter)
        expected = {(id(module), name) for module in adapter.root.modules()
            for name, value in module._buffers.items() if value is not None}
        actual = {(id(module), name) for module in adapter.root.modules()
            for name, value in module._buffers.items() if any(value is leaf for _path, leaf in records)}
        self.assertEqual(actual, expected)
        with adapter.save_boundary() as boundary:
            self.assertIsNotNone(boundary._device_read)
            saved = boundary.save_streamed(0)
            pointer = boundary.saved_pointer
            loaded = store.load(pointer, lazy=False)
            self.assertEqual(saved["pointer"], pointer.record())
            self.assertEqual(loaded["recurrences"][0]["state"]["preTrace"], root.router.synapses.pre_trace.cpu().numpy().tobytes())
            self.assertEqual(loaded["recurrences"][0]["state"]["plasticityEvents"], 0)
            # New page-pin/typed-tree construction is admitted BEFORE the
            # final CAS window; only its existing streams validate there.
            state = boundary.read_only_state()
            with boundary.validation_window(), ExitStack() as final:
                for target, name in ((self.policy, "reserve_ram"), (device.allocator, "_allocate"),
                        (device.allocator, "_allocate_outputs"), (device.allocator, "from_cpu")):
                    final.enter_context(patch.object(target, name, side_effect=AssertionError("new GPU/RCC callback at final neural CAS")))
                boundary.validate()
                self.assertEqual(state["recurrences"][0]["state"]["preTrace"].size, root.router.synapses.pre_trace.numel() * 4)
                self.assertEqual(b"".join(state["recurrences"][0]["state"]["preTrace"].iter_chunks()), loaded["recurrences"][0]["state"]["preTrace"])
                boundary.validate()
        self.assertIsNone(ACTIVITY.current_device_activity())

    def test_first_gpu_neural_workspace_admission_cannot_mutate_another_original_source(self):
        self.main_grant(); host, device, root, adapter, _store = self.native()
        original, attempted = self.policy.reserve_ram, []
        def reserve(size, purpose):
            if purpose == "Ultra frozen addressed GPU tensor-source metadata":
                attempted.append(True)
                root.router.synapses.pre_trace.data.add_(1)
            return original(size, purpose)
        with patch.object(self.policy, "reserve_ram", reserve), self.assertRaisesRegex(RuntimeError, "frozen Ultra device source"):
            with adapter.save_boundary(): self.fail("mutated neural source reached publication")
        self.assertEqual(attempted, [True])
        self.assertFalse(device.allocator.storage_frozen(root.router.synapses.pre_trace))

    def test_postcommit_final_device_ack_failure_preserves_committed_receipt_and_retry_owner(self):
        self.main_grant(); _host, device, root, adapter, store = self.native()
        scope = adapter.save_boundary()
        boundary = scope.__enter__()
        saved = boundary.save_streamed(3)
        with boundary.validation_window(): pass
        original = self.ledger.bind_device
        def lost(token, **options):
            original(token, **options); raise OSError("neural final device acknowledgement lost")
        with patch.object(self.ledger, "bind_device", lost), self.assertRaises(N.UltraNativeNeuralCleanupError) as raised:
            scope.__exit__(None, None, None)
        error = raised.exception
        self.assertTrue(error.committed)
        self.assertIs(error.retirement_owner, adapter)
        self.assertEqual(error.receipt["pointer"], saved["pointer"])
        self.assertEqual(store.current_pointer().record(), saved["pointer"])
        adapter.retry_cleanup()
        self.assertFalse(adapter._retired)
        self.assertFalse(device.allocator.storage_frozen(root.router.synapses.pre_trace))
        # Traceback-held native source views are real external storage pins.
        # Retire those fixture-only diagnostic frames, not the storage ledger.
        seen, pending = set(), [error]
        while pending:
            value = pending.pop()
            if value is None or id(value) in seen: continue
            seen.add(id(value)); pending.extend((value.__cause__, value.__context__, getattr(value, "operation_error", None)))
            traceback.clear_frames(value.__traceback__)
            value.__traceback__ = value.__cause__ = value.__context__ = None


if __name__ == "__main__": unittest.main()
