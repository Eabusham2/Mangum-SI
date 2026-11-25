"""Actual tiny MPS cursor-activity reads, no brain/model constructors."""
from __future__ import annotations

import gc
import importlib
import struct
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch

from . import test_ultra_native_device as fixture


P = fixture.fixture.PACKAGE
READ = importlib.import_module(P + ".ultra_execution_tensor_reader")
WRITE = importlib.import_module(P + ".ultra_execution_tensor_writer")
STATE = importlib.import_module(P + ".ultra_device_tensor_state")


class _InertRestoreRoot:
    """Real device-owner checks need a weak/hashable root, not a model."""
    def __init__(self, **state):
        self.__dict__.update(state)


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class ReaderDeviceCases(unittest.TestCase):
    setUp = fixture.NativeDeviceCases.setUp
    cleanup = fixture.NativeDeviceCases.cleanup
    main_grant = fixture.NativeDeviceCases.main_grant
    host = fixture.NativeDeviceCases.host
    build = fixture.NativeDeviceCases.build
    source = staticmethod(fixture.NativeDeviceCases.source)

    def prepared(self):
        self.main_grant(); host, root = self.build()
        adapter = fixture.D.UltraNativeDeviceAdapter(host).prepare()
        engine = self.directory / "engine"; engine.mkdir()
        directory = engine / ".execution" / ("a" * 32); directory.mkdir(parents=True)
        brain = _InertRestoreRoot(engine_path=engine, device=torch.device("mps:0"), resource_policy=self.policy,
            config=SimpleNamespace(hardware_tier="ultra-workstation"), _ultra_native_host=host, memory=root.memory)
        for name in fixture.H.MODULE_NAMES: setattr(brain, name, getattr(root, name))
        return brain, host, adapter, directory

    def encoded(self, host, adapter, directory):
        cpu = torch.arange(51200, dtype=torch.float32).reshape(200, 256)
        rng = host.backend.private_rng_state()
        with adapter.activity():
            value = adapter.allocator.from_cpu(cpu, device="mps", purpose="exact native reader source")
            with STATE.UltraDeviceTensorFamily(host.resources.hooks(), ((("source",), value),)) as family:
                writer = WRITE.UltraExecutionStateWriter(directory, policy=self.policy, resources=host.resources.hooks(), family=family)
                try:
                    encoded = writer.encode({"activity": value, "rng": rng})
                    files = writer.files
                finally: writer.close()
        return cpu, value, rng, encoded, files

    def test_actual_main_granted_gpu_restore_is_bounded_and_cpu_rng_stays_cpu(self):
        brain, host, adapter, directory = self.prepared()
        cpu, original, rng, encoded, files = self.encoded(host, adapter, directory)
        reader = READ.UltraExecutionStateReader(directory, files, brain=brain, pager=None, device=brain.device, policy=self.policy)
        self.addCleanup(reader.close)
        reserve, attempts = self.policy.reserve_ram, []
        def reentry(size, purpose):
            if purpose == "Ultra exact native execution header and bounded transfer":
                for callback in (lambda: reader.decode(None), lambda: reader.tensor("t-0.safetensors"), reader.release, reader.close):
                    with self.assertRaisesRegex(RuntimeError, "active Ultra execution reader"):
                        callback()
                attempts.append(True)
            return reserve(size, purpose)
        with patch.object(self.policy, "require_device", side_effect=AssertionError("legacy device budget fallback")), \
                patch.object(self.policy, "reserve_ram", reentry):
            restored = reader.decode(encoded)
        self.assertTrue(attempts)
        self.assertEqual(restored["activity"].device, brain.device)
        self.assertTrue(adapter.allocator.owns_storage(restored["activity"]))
        torch.testing.assert_close(restored["activity"].cpu(), cpu, rtol=0, atol=0)
        self.assertEqual(restored["rng"].device.type, "cpu")
        self.assertTrue(torch.equal(restored["rng"], rng))
        self.assertEqual(reader.peak_transfer_bytes, 65536)
        self.assertIsNone(fixture.A.current_device_activity())
        reader.close()
        # The independent result alias keeps genuine storage custody, even
        # after the codec withdraws its own cache references.
        self.assertTrue(adapter.allocator.owns_storage(restored["activity"]))
        del restored, original
        gc.collect(); torch.mps.synchronize(); adapter.retry_cleanup()

    def test_corrupt_geometry_and_cancelled_candidate_never_publish_or_change_source(self):
        brain, host, adapter, directory = self.prepared()
        cpu, original, _rng, encoded, files = self.encoded(host, adapter, directory)
        first = encoded["entries"][0][1]["file"]
        bad = dict(files); bad[first] = dict(files[first], shape=[1])
        reader = READ.UltraExecutionStateReader(directory, bad, brain=brain, pager=None, device=brain.device, policy=self.policy)
        try:
            with patch.object(adapter.allocator, "_allocate", side_effect=AssertionError("invalid source allocated GPU")), \
                    self.assertRaisesRegex(ValueError, "geometry changed"):
                reader.tensor(first)
        finally: reader.close()
        stopped = [False]
        reader = READ.UltraExecutionStateReader(directory, files, brain=brain, pager=None, device=brain.device,
            policy=self.policy, cancelled=lambda: stopped[0])
        allocate = adapter.allocator._allocate
        def cancel_after_allocate(size, device, purpose, factory):
            result = allocate(size, device, purpose, factory)
            if purpose == "Ultra exact native execution activity": stopped[0] = True
            return result
        with patch.object(adapter.allocator, "_allocate", cancel_after_allocate):
            try: reader.tensor(first)
            except InterruptedError as error:
                self.assertIs(error.retirement_owner, reader)
                self.assertEqual(reader._values, {})
                traceback.clear_frames(error.__traceback__)
            else: self.fail("a cancelled GPU activity candidate became visible")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            reader.decode(None)
        reader.close()
        self.assertTrue((directory / first).is_file())
        torch.testing.assert_close(original.cpu(), cpu, rtol=0, atol=0)
        del original
        gc.collect(); torch.mps.synchronize(); adapter.retry_cleanup()

    def test_lost_cpu_allocation_ack_retains_unpublished_candidate_and_charge_until_retry(self):
        brain, host, adapter, directory = self.prepared()
        _cpu, original, rng, encoded, files = self.encoded(host, adapter, directory)
        name = encoded["entries"][1][1]["file"]
        reader = READ.UltraExecutionStateReader(directory, files, brain=brain, pager=None, device=brain.device, policy=self.policy)
        denied, reserve = [True], self.policy.reserve_ram
        class HeldAllocation:
            def __init__(self, token): self.token = token
            def mark_allocated(self, size):
                if denied[0]: raise OSError("held native CPU allocation acknowledgement")
                return self.token.mark_allocated(size)
            def release(self): return self.token.release()
        def allocation(size, purpose):
            value = reserve(size, purpose)
            return HeldAllocation(value) if purpose == "Ultra exact native CPU execution activity" else value
        with patch.object(self.policy, "reserve_ram", allocation):
            try: reader.tensor(name)
            except OSError as error:
                self.assertIs(error.retirement_owner, reader)
                self.assertEqual(reader._values, {})
                self.assertEqual(len(reader._retired), 1)
                self.assertGreaterEqual(self.ledger.status()["ramEscrowBytes"], rng.numel())
                traceback.clear_frames(error.__traceback__)
            else: self.fail("an unacknowledged CPU source allocation became visible")
        denied[0] = False
        reader.retry_cleanup()
        self.assertEqual(reader._retired, [])
        reader.close()
        self.assertTrue((directory / name).is_file())
        del original
        gc.collect(); torch.mps.synchronize(); adapter.retry_cleanup()

    def post_admission_source_fault(self, *, shorten):
        brain, host, adapter, directory = self.prepared()
        cpu, original, _rng, encoded, files = self.encoded(host, adapter, directory)
        name = encoded["entries"][0][1]["file"]
        path = directory / name
        with path.open("rb") as wire:
            body = 8 + struct.unpack("<Q", wire.read(8))[0]
        # Retire the writer's temporary device blocks; the original source
        # remains held deliberately, so this baseline is host + source only.
        gc.collect(); torch.mps.synchronize(); adapter.retry_cleanup()
        old_owner_bytes = self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"]
        allocate = adapter.allocator._allocate
        stage = []
        def arm(size, device, purpose, factory):
            value = allocate(size, device, purpose, factory)
            if purpose == "Ultra exact native execution activity":
                stage.append("allocated")
            return value
        def change_at_copy_boundary():
            if stage == ["allocated"]:
                with path.open("r+b") as wire:
                    if shorten:
                        wire.truncate(body + 65535)
                    else:
                        wire.seek(body)
                        original_byte = wire.read(1)
                        wire.seek(body)
                        wire.write(bytes([original_byte[0] ^ 1]))
                stage.append("changed before copy")
            return False
        reader = READ.UltraExecutionStateReader(directory, files, brain=brain, pager=None,
            device=brain.device, policy=self.policy, cancelled=change_at_copy_boundary)
        self.addCleanup(reader.close)
        expected = "was truncated during exact restore" if shorten else "changed during its admitted restore"
        with patch.object(adapter.allocator, "_allocate", arm):
            try:
                reader.tensor(name)
            except ValueError as error:
                self.assertIn(expected, str(error))
                self.assertIs(error.retirement_owner, reader)
                traceback.clear_frames(error.__traceback__)
            else:
                self.fail("a changed second pass became visible")
        self.assertEqual(stage, ["allocated", "changed before copy"])
        self.assertEqual(reader._values, {})
        self.assertEqual(reader._retired, [])
        self.assertEqual(reader.peak_transfer_bytes, 0 if shorten else 65536)
        reader.close()
        gc.collect(); torch.mps.synchronize(); adapter.retry_cleanup()
        self.assertEqual(self.ledger.device_status("brain-device", "ram:system")["ownerDeviceBytes"], old_owner_bytes)
        torch.testing.assert_close(original.cpu(), cpu, rtol=0, atol=0)
        del original
        gc.collect(); torch.mps.synchronize(); adapter.retry_cleanup()

    def test_real_short_second_read_never_copies_a_partial_chunk(self):
        self.post_admission_source_fault(shorten=True)

    def test_same_size_second_pass_mutation_never_becomes_visible(self):
        self.post_admission_source_fault(shorten=False)


if __name__ == "__main__": unittest.main()
