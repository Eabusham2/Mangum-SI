"""Exact source/CAS protocol over tiny CPU storage and a numeric SDK adapter.

The device names are simulated. No brain, neural weights, accelerator or SDK
is created. Real CPU StorageImpl weak lifetimes and SQLite grants are reused.
"""
import gc
import hashlib
import importlib
from contextlib import ExitStack, nullcontext
from pathlib import Path
import threading
import types
import unittest
from unittest.mock import patch

import test_optional_storage_ownership as F

ByteTensor, CPU, D, PACKAGE = F.ByteTensor, F.CPU, F.D, F.PACKAGE

READ = importlib.import_module(PACKAGE + ".ultra_device_tensor_state")
H = importlib.import_module(PACKAGE + ".ultra_host_resources")
P = importlib.import_module(PACKAGE + ".working_attention_paging")
C = importlib.import_module(PACKAGE + ".ultra_working_continuation")
COORD = importlib.import_module(PACKAGE + ".ultra_torch_coordination")
WRITER = importlib.import_module(PACKAGE + ".ultra_execution_tensor_writer")
IO = importlib.import_module(PACKAGE + ".bounded_tensor_io")
SOURCES = importlib.import_module(PACKAGE + ".ultra_execution_sources")


class RamLease:
    def __init__(self): self.released = False
    def release(self): self.released = True
    def __enter__(self): return self
    def __exit__(self, *_): self.release()


class SpillLease(RamLease):
    def bind_path(self, _path): return self
    def commit(self, *_args, **_kwargs): return self


class OptionalSourceFamilyCases(unittest.TestCase):
    fixture = F.OptionalOwnershipCases.fixture

    def aliases(self, fake):
        held = ExitStack()
        fake._C, fake.strided, fake.int16 = CPU._C, CPU.strided, CPU.int16
        fake.empty = lambda shape, *, dtype, device: ByteTensor(CPU.empty(shape, dtype=dtype), device)
        properties = {"ndim": property(lambda value: value.value.ndim), "layout": property(lambda value: value.value.layout),
            "_version": property(lambda value: value.value._version)}
        methods = {"stride": lambda value, *axis: value.value.stride(*axis), "storage_offset": lambda value: value.value.storage_offset(),
            "is_conj": lambda value: value.value.is_conj(), "is_neg": lambda value: value.value.is_neg(),
            "detach": lambda value: ByteTensor(value.value.detach(), value.device),
            "as_strided": lambda value, *args: ByteTensor(value.value.as_strided(*args), value.device),
            "view": lambda value, *shape: ByteTensor(value.value.view(*shape), value.device),
            "narrow": lambda value, axis, start, count: ByteTensor(value.value.narrow(axis, start, count), value.device),
            "__getitem__": lambda value, index: ByteTensor(value.value[index], value.device),
            "numpy": lambda value: value.value.numpy(),
            "copy_": lambda value, source, **_kwargs: (value.value.copy_(source.value), value)[1]}
        for name, value in {**properties, **methods}.items(): held.enter_context(patch.object(ByteTensor, name, value, create=True))
        for module in (D, READ, P, C, WRITER, SOURCES): held.enter_context(patch.object(module, "torch", fake))
        return held

    def page(self, target, policy):
        pager = object.__new__(P.WorkingAttentionPager)
        pager._state_lock, pager._closed, pager.resource_policy = threading.RLock(), False, policy
        pager._pages = {"owned-page": P._ActivityPage("owned-page", tuple(target.shape), target.dtype,
            target.numel() * target.element_size(), target)}
        return pager

    def test_CPU_root_optional_hot_page_has_bounded_callback_free_fingerprint_and_wire_bytes(self):
        for backend in ("npu", "tpu", "lpu", "xpu"):
            with self.subTest(backend=backend):
                temporary, manager, policy, ledger, fake, _observed, _allocated = self.fixture(backend, "ultra-workstation")
                ram_calls = []
                def reserve(size, label): ram_calls.append((size, label)); return RamLease()
                with self.aliases(fake), patch.object(policy, "reserve_ram", reserve), patch.object(policy, "reserve_spill", return_value=SpillLease()):
                    host = H.UltraHostResources(policy); resources = host.hooks()
                    owner = manager.optional_storage_owner()
                    original = CPU.arange(200, dtype=CPU.uint8)
                    floats = CPU.tensor([0x7fc00001, 0xffc01234, 0x80000000, 0x3f800000], dtype=CPU.int64).to(CPU.int32).repeat(8).view(CPU.float32)
                    source = ByteTensor(floats if backend in ("npu", "lpu") else original)
                    target = owner.from_cpu_storage(source, device=backend + ":0", purpose="source fixture bytes")
                    pager = self.page(target, policy)
                    expected = source.value.numpy().tobytes()
                    records = ((("accepted", "page"), target),)
                    self.assertIsNone(READ.current_device_activity())
                    with READ.UltraDeviceTensorFamily(resources, records, chunk_bytes=64) as family:
                        with family.validation_window():
                            before = len(ram_calls)
                            with patch.object(owner, "_reserve", side_effect=AssertionError("allocation callback inside CAS")), \
                                    patch.object(ByteTensor, "to", side_effect=AssertionError("whole Tensor restore inside CAS")):
                                chunks = tuple(family.chunks(target))
                                self.assertEqual(b"".join(chunks), expected)
                                self.assertTrue(all(len(value) <= 64 for value in chunks))
                                self.assertEqual(pager.content_signatures(("owned-page",), device_read=family)[0][4], hashlib.sha256(expected).hexdigest())
                                self.assertEqual(family.digest(target), hashlib.sha256(expected).hexdigest())
                                fingerprint = SOURCES.fingerprint({"page": target}, device_read=family)
                                self.assertEqual(SOURCES.fingerprint({"page": target}, device_read=family), fingerprint)
                            self.assertEqual(len(ram_calls), before)
                        output = Path(temporary.name) / "source-wire"; output.mkdir()
                        writer = WRITER.UltraExecutionStateWriter(output, policy=policy, resources=resources, family=family)
                        record = writer.tensor(target)
                        restored = IO.BoundedTensorFile(output / record["file"]).tensor("activity")
                        self.assertTrue(CPU.equal(restored.view(CPU.uint8), source.value.view(CPU.uint8)))
                        self.assertFalse(_observed["nativeComputeSupported"])
                    pager._pages.clear()
                    del target, source, records, family, writer, restored
                    gc.collect(); manager.retire_optional_storage(); host.close()
                temporary.cleanup()

    def test_actual_CPU_root_save_boundary_prepares_optional_hot_page_without_Metal_scope(self):
        temporary, manager, policy, _ledger, fake, _observed, _allocated = self.fixture("npu", "ultra-workstation")
        with self.aliases(fake), patch.object(policy, "reserve_ram", side_effect=lambda *_args: RamLease()):
            host = H.UltraHostResources(policy); resources = host.hooks()
            allocator = manager.optional_storage_owner()
            source = ByteTensor(CPU.tensor([1, 3, 5, 7], dtype=CPU.uint8))
            target = allocator.from_cpu_storage(source, device="npu:0", purpose="accepted source fixture")
            pager = self.page(target, policy)
            sequence = object.__new__(P.PagedTensorSequence)
            sequence.pager, sequence.pages, sequence.ends = pager, ["owned-page"], [4]
            sequence._closed, sequence._shape, sequence.axis, sequence.dtype = False, [4], 0, target.dtype
            cursor = types.SimpleNamespace(_phase=None, states={}, spikes={}, counts={}, _receipt=None, steps=(), _signature=lambda: ())
            history = types.SimpleNamespace(closed=False, keys={}, values=[], sequence=sequence)
            activity = object.__new__(C.UltraGenerationActivity)
            activity._revision = 0
            activity._closed, activity._phase, activity._trial_readers = False, None, set()
            activity.invocation_id, activity.branch_id, activity.source_prefix, activity.source_namespace, activity.pending = "i", "b", (), "n", {}
            activity.sessions, activity.portable = {"s": types.SimpleNamespace(cursor=cursor, history=history, frontier=0,
                exact_ids=(), observation_ids=(), internal_cycle=0, cycle_origin=0)}, lambda: None
            accepted = object.__new__(C.UltraWorkingContinuation)
            accepted.root = lambda: None
            accepted.owner_id, accepted.resources, accepted.activity = "fixture-owner", resources, activity
            accepted._lock, accepted._closed, accepted._phase, accepted._retired = threading.RLock(), False, None, []
            accepted.revision, accepted.epoch, accepted.recent_spans = 0, 0, ()
            with patch.object(COORD, "schedule_tensor_leaves", return_value=()), patch.object(COORD, "schedule_source_digest", return_value=()):
                with accepted._gpu_save_boundary(types.SimpleNamespace(modules=lambda: ()), None) as boundary:
                    self.assertIsNone(READ.current_device_activity())
                    with boundary.validation_window(): boundary.validate()
                    self.assertEqual(boundary.portable()["ownerId"], "fixture-owner")
            self.assertIsNone(accepted._phase)
            pager._pages.clear(); del accepted, activity, target, source, history, sequence, boundary
            gc.collect(); manager.retire_optional_storage(); host.close()
        temporary.cleanup()

    def test_foreign_views_mutation_and_lost_grants_cannot_publish_optional_bytes(self):
        temporary, manager, policy, ledger, fake, _observed, _allocated = self.fixture("tpu", "ultra-workstation")
        ram_calls = []
        def reserve(size, label): ram_calls.append((size, label)); return RamLease()
        with self.aliases(fake), patch.object(policy, "reserve_ram", reserve):
            host = H.UltraHostResources(policy); resources = host.hooks()
            owner = manager.optional_storage_owner()
            with READ.UltraDeviceTensorFamily(resources, (), chunk_bytes=64) as empty:
                with empty.validation_window(): self.assertFalse(empty.contains_tensor(None))
                self.assertIsNone(READ.current_device_activity())
            source = ByteTensor(CPU.arange(16, dtype=CPU.uint8))
            target = owner.from_cpu_storage(source, device="tpu:0", purpose="negative source fixture")
            before = len(ram_calls)
            foreign = ByteTensor(CPU.tensor([1, 2], dtype=CPU.uint8), "tpu:0")
            with self.assertRaisesRegex(ValueError, "storage lifetime owner"):
                with READ.UltraDeviceTensorFamily(resources, ((("foreign",), foreign),)): pass
            self.assertEqual(len(ram_calls), before)
            noncontiguous = ByteTensor(target.value[::2], "tpu:0")
            with self.assertRaisesRegex(ValueError, "contiguous page"):
                with READ.UltraDeviceTensorFamily(resources, ((("strided",), noncontiguous),)): pass
            self.assertEqual(len(ram_calls), before)
            with READ.UltraDeviceTensorFamily(resources, ((("owned",), target),), chunk_bytes=64) as family:
                with family.validation_window():
                    target.value.add_(1)  # Deliberate raw fixture mutation; not a neural operation.
                    with self.assertRaisesRegex(RuntimeError, "changed before publication"):
                        family.digest(target)
            with READ.UltraDeviceTensorFamily(resources, ((("owned",), target),), chunk_bytes=64) as family:
                with ledger._transaction() as db: db.execute("DELETE FROM active_runtime_devices")
                with self.assertRaises(F.O.NeuralStateResourcePause):
                    with family.validation_window(): self.fail("revoked grant reached the source CAS")
                self.assertFalse(owner._busy)
            del target, source, foreign, noncontiguous, family
            gc.collect(); manager.retire_optional_storage(); host.close()
        temporary.cleanup()


if __name__ == "__main__": unittest.main()
