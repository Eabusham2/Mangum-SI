"""Private issued finalization with CPU-backed optional SDK DATA fixtures.

Actual SQLite, CPU Tensor bytes and source scopes; projected device metadata
is numeric fixture DATA, never evidence that optional hardware or a brain ran.
"""
import gc
import hashlib
import importlib
import os
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_chat_finalization_tensor_reader import FinalizationReaderCases, R, C, D, O
from test_unbounded_generation import PACKAGE


U = importlib.import_module(PACKAGE + ".ultra_device_resources")
A = importlib.import_module(PACKAGE + ".accelerator_storage")
P = importlib.import_module(PACKAGE + ".working_attention_paging")
_DEVICE = torch.device
_DEVICE_PROPERTY = torch.Tensor.device
_TO = torch.Tensor.to


class Device:
    def __init__(self, value):
        self.type, _, raw = str(value).partition(":")
        self.index = int(raw) if raw else None
    def __str__(self): return self.type + (":" + str(self.index) if self.index is not None else "")
    def __eq__(self, value): return str(self) == str(value)


class OptionalFinalizationReaderCases(FinalizationReaderCases):
    # Run only these added cases, not inherited physical-MPS qualifications.
    pass


def optional_fixture(case, backend="npu", *, ultra=False):
    case.scope.leave()
    if ultra:
        old = case.policy
        case.policy = type(old)(old.probe_path, reading_provider=old.reading_provider, hardware_tier="ultra-workstation",
            shared_resource_owner_id=old.shared_resource_owner_id, shared_storage_pool_bytes=old.shared_storage_pool_bytes,
            shared_ledger=case.ledger, execution_device="cpu")
        case.brain.resource_policy = case.policy
    tags, allocations = {}, []
    def allocated(_index=0):
        for weak, size in tuple(allocations):
            if torch.UntypedStorage._expired(weak):
                torch.UntypedStorage._free_weak_ref(weak); allocations.remove((weak, size))
        return sum(size for _weak, size in allocations)
    sdk = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
        get_device_properties=lambda _index: SimpleNamespace(uuid="reader-physical", is_integrated=False),
        mem_get_info=lambda _index: (8 * 1024 ** 2 - allocated(), 8 * 1024 ** 2),
        memory_allocated=allocated, memory_reserved=allocated, synchronize=lambda _index: None)
    class Runtime:
        def __getattr__(self, name): return getattr(torch, name)
        def device(self, value, *args, **kwargs):
            return Device(value) if str(value).startswith(backend + ":") else _DEVICE(value, *args, **kwargs)
    runtime = Runtime(); setattr(runtime, backend, sdk)
    observed = A.optional_device_snapshot(runtime, backend + ":0")
    settings = {"version": 1, "allocations": [{"deviceId": observed["id"], "enabled": True, "mode": "manual", "percent": 100,
        "autoIncrease": False}], "allowStorageSpill": False, "autoIncreaseStorage": False, "storageDirectories": []}
    manager = D.DeviceResourceManager(settings, policy=case.policy, torch_module=runtime,
        topology_provider=lambda: {"devices": [A.optional_device_snapshot(runtime, backend + ":0")], "links": []})
    case.policy.device_resources = manager
    # Issue a new genuine request after its actual manager is installed;
    # never mutate/relabel an old private request's captured RCC identity.
    case.scope = O.issue_chat_output_request(case.worker, case.brain, "actual-reader-request",
        turn_id="original-turn", input_sha256="a" * 64)
    ram = case.policy.status()["systemRamBudgetBytes"]
    with case.ledger._transaction() as db:
        db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
        db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
        db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("source-fixture", ram, ram, 0, 1, "manual", 1, os.getpid(), "main-reader-fixture"))
        db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", ("source-fixture", observed["id"], backend + ":0",
            observed["memoryGroupId"], 4 * 1024 ** 2, 0, 1, os.getpid(), "main-reader-fixture", "a" * 64))
    def tagged_device(value):
        return tags.get(value.untyped_storage()._cdata) or _DEVICE_PROPERTY.__get__(value, type(value))
    def move(value, *args, **kwargs):
        target = kwargs.get("device")
        if str(target).startswith(backend + ":"):
            result = value.clone()
            storage = result.untyped_storage()
            tags[storage._cdata] = Device(target)
            allocations.append((storage._weak_ref(), storage.nbytes()))
            return result
        return _TO(value, *args, **kwargs)
    case.stack.enter_context(patch.object(torch.Tensor, "device", property(tagged_device)))
    case.stack.enter_context(patch.object(torch.Tensor, "to", move))
    case.stack.enter_context(patch.object(R, "torch", runtime))
    case.stack.enter_context(patch.object(U, "torch", runtime))
    case.stack.enter_context(patch.object(P, "torch", runtime))
    owner = manager.optional_storage_owner()
    case.stack.callback(lambda: (gc.collect(), manager.retire_optional_storage(), U.retry_optional_tensor_storage_cleanup()))
    return manager, owner, observed, tags


def test_optional_owned_page_finalization_is_bounded_prepared_and_callback_free(case):
    manager, owner, observed, _tags = optional_fixture(case)
    source = torch.arange(R.CHUNK_BYTES + 37, dtype=torch.int64).to(dtype=torch.uint8)
    value = owner.from_cpu_storage(source, device="npu:0", purpose="controlled optional source DATA")
    reader = case.reader()
    cursor = case.cursor(cue=value)
    reader.bind_sources(cursor)
    expected = hashlib.sha256(source.numpy().tobytes()).hexdigest()
    pointer = reader._buffer.data_ptr()
    with patch.object(case.policy, "reserve_ram", side_effect=AssertionError("late RAM callback")), \
            patch.object(case.policy, "require_device", side_effect=AssertionError("late device callback")), \
            patch.object(owner, "_reserve", side_effect=AssertionError("late allocator reservation")), \
            patch.object(torch, "empty", side_effect=AssertionError("late output allocation")), \
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("whole source transfer")), \
            patch.object(torch.Tensor, "clone", side_effect=AssertionError("whole source clone")):
        with reader.read_scope(cursor):
            case.assertEqual(reader.digest(value), expected)
    case.assertEqual(reader._buffer.data_ptr(), pointer)
    case.assertEqual(str(case.brain.device), "cpu")
    case.assertFalse(observed["nativeComputeSupported"])
    case.assertIsNotNone(reader._optional_reads)
    cursor.close(); reader.close()
    case.assertIsNone(reader._optional_reads)
    case.assertFalse(owner._busy)
    del value, source, cursor
    gc.collect(); manager.retire_optional_storage(); U.retry_optional_tensor_storage_cleanup()


def test_optional_raw_alias_mutation_is_detected_and_foreign_storage_is_refused(case):
    manager, owner, _observed, tags = optional_fixture(case)
    source = torch.tensor([1, 3, 5, 7], dtype=torch.uint8)
    value = owner.from_cpu_storage(source, device="npu:0", purpose="controlled optional source DATA")
    reader = case.reader(); cursor = case.cursor(cue=value); reader.bind_sources(cursor)
    foreign = torch.tensor([8, 6], dtype=torch.uint8)
    tags[foreign.untyped_storage()._cdata] = Device("npu:0")
    with case.assertRaisesRegex(ValueError, "original storage owner"):
        reader._optional_source_owner(foreign)
    with reader.read_scope(cursor): before = reader.digest(value)
    version = value._version
    with torch._C._DisableTorchDispatch(): value.data.fill_(99)
    case.assertEqual(value._version, version)
    with reader.read_scope(cursor): case.assertNotEqual(reader.digest(value), before)
    with case.assertRaisesRegex(ValueError, "raw tensor bytes changed"):
        with reader.admission_guard(cursor):
            with torch._C._DisableTorchDispatch(): value.data.zero_()
    cursor.close(); reader.close()
    del value, source, cursor, foreign
    gc.collect(); manager.retire_optional_storage(); U.retry_optional_tensor_storage_cleanup()


def test_failed_optional_read_lease_retirement_keeps_original_window_for_exact_retry(case):
    manager, owner, _observed, _tags = optional_fixture(case)
    source = torch.tensor([1, 2, 3], dtype=torch.uint8)
    value = owner.from_cpu_storage(source, device="npu:0", purpose="controlled optional source DATA")
    reader = case.reader(); cursor = case.cursor(cue=value); reader.bind_sources(cursor)
    device_lease = reader._optional_reads["leases"][0]
    buffer = reader._buffer
    cursor.close()
    with patch.object(device_lease, "release", side_effect=OSError("controlled device close ACK")), \
            case.assertRaisesRegex(OSError, "device close ACK") as failed:
        reader.close()
    case.assertIs(failed.exception.retirement_owner, reader)
    case.assertIs(reader._buffer, buffer)
    case.assertIs(reader._optional_reads["leases"][0], device_lease)
    case.assertEqual(reader._state, "retiring")
    reader.retry_cleanup()
    case.assertIsNone(reader._buffer)
    case.assertIsNone(reader._optional_reads)
    case.assertFalse(owner._busy)
    del value, source, cursor, buffer
    gc.collect(); manager.retire_optional_storage(); U.retry_optional_tensor_storage_cleanup()


def test_actual_optional_paged_sequence_uses_private_finalization_reader_for_source_fingerprint(case):
    manager, _owner, observed, _tags = optional_fixture(case)
    pager = P.WorkingAttentionPager(case.policy.shared_ledger.path.parent / "optional-source-pages", resident_budget_bytes=0, scratch_budget_bytes=0,
        device_tile_budget_bytes=4096, resource_policy=case.policy, page_tokens=256,
        retained_context_pools=({"deviceId": observed["id"], "memoryGroupId": observed["memoryGroupId"],
            "executionDevice": "npu:0", "budgetBytes": 4096},))
    original = torch.arange(1024, dtype=torch.int64).to(dtype=torch.uint8)
    sequence = pager.sequence(original, axis=0)
    case.assertEqual(len(sequence.pages), 4)
    case.assertTrue(all(str(pager._pages[key].tensor.device) == "npu:0" for key in sequence.pages))
    reader = case.reader()
    cursor = case.cursor(cue=sequence)  # Executes real paged source fingerprint.
    with patch.object(case.policy, "reserve_ram", side_effect=AssertionError("late source allocation")), \
            patch.object(case.policy, "require_device", side_effect=AssertionError("late source callback")):
        with reader.read_scope(cursor):
            signatures = pager.content_signatures(sequence.pages, device_read=reader)
    case.assertEqual([item[-1] for item in signatures], [hashlib.sha256(original[start:start + 256].numpy().tobytes()).hexdigest()
        for start in range(0, 1024, 256)])
    cursor.close(); reader.close(); sequence.close(); pager.close()
    del sequence, cursor, original
    gc.collect(); manager.retire_optional_storage(); U.retry_optional_tensor_storage_cleanup()


def test_retained_reader_does_not_block_other_owner_allocation_or_same_policy_checkpoint_read(case):
    manager, owner, observed, _tags = optional_fixture(case, ultra=True)
    runtime = manager.torch
    fractions = []
    runtime.npu.set_per_process_memory_fraction = lambda fraction, _index: fractions.append(fraction)
    value = owner.from_cpu_storage(torch.tensor([11, 13, 17], dtype=torch.uint8), device="npu:0", purpose="retained source DATA")
    reader = case.reader(); cursor = case.cursor(cue=value); reader.bind_sources(cursor)
    case.assertFalse(owner._busy)
    case.assertFalse(reader._optional_reads["locked"])
    unlocked = []
    def check_lock():
        acquired = owner._lock.acquire(blocking=False)
        unlocked.append(acquired)
        if acquired: owner._lock.release()
    observer = threading.Thread(target=check_lock)
    observer.start(); observer.join(1)
    case.assertFalse(observer.is_alive())
    case.assertEqual(unlocked, [True])
    read_lease = reader._optional_reads["leases"][0]
    owner.retry_cleanup()
    case.assertFalse(read_lease.closed)  # An inactive reader still owns its charged promise.
    initial_charge = case.ledger.device_status("source-fixture", observed["memoryGroupId"])["ownerReadEnvelopeBytes"]
    case.assertGreater(initial_charge, 0)
    other = type(case.policy)(case.policy.probe_path / "other", reading_provider=case.policy.reading_provider,
        hardware_tier="ultra-workstation", shared_resource_owner_id="other-source", shared_ledger=case.ledger, execution_device="cpu")
    other.device_resources = D.DeviceResourceManager(manager.settings, policy=other, torch_module=runtime,
        topology_provider=manager.topology_provider)
    other.shared_ledger.register_owner("other-source", 0, case.policy.status()["systemRamBudgetBytes"])
    ram = case.policy.status()["systemRamBudgetBytes"]
    with case.ledger._transaction() as db:
        db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("other-source", ram, ram, 0, 1, "manual", 1, os.getpid(), "main-reader-fixture"))
        db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", ("other-source", observed["id"], "npu:0",
            observed["memoryGroupId"], 8 * 1024 ** 2, 0, 1, os.getpid(), "main-reader-fixture", "b" * 64))
    other_owner = other.device_resources.optional_storage_owner()
    second = other_owner.from_cpu_storage(torch.tensor([19, 23], dtype=torch.uint8), device="npu:0", purpose="other owner DATA")
    required = runtime.npu.memory_reserved(0) + initial_charge
    case.assertGreaterEqual(fractions[-1] * observed["totalBytes"], required)
    other.device_resources.apply_allocator_limit("npu:0", other.status(), fresh=True)
    case.assertGreaterEqual(fractions[-1] * observed["totalBytes"], required)
    host_module = importlib.import_module(PACKAGE + ".ultra_host_resources")
    family_module = importlib.import_module(PACKAGE + ".ultra_device_tensor_state")
    resources = host_module.UltraHostResources(case.policy)
    with family_module.UltraDeviceTensorFamily(resources.hooks(), ((('page',), value),)) as family:
        with family.validation_window():
            case.assertEqual(family.digest(value), hashlib.sha256(bytes([11, 13, 17])).hexdigest())
    resources.close()
    case.assertFalse(owner._busy)
    with patch.object(owner, "_reserve", side_effect=AssertionError("late read reservation")), \
            patch.object(case.policy, "reserve_ram", side_effect=AssertionError("late CPU reservation")):
        with reader.read_scope(cursor):
            case.assertEqual(reader.digest(value), hashlib.sha256(bytes([11, 13, 17])).hexdigest())
    case.assertEqual(case.ledger.device_status("source-fixture", observed["memoryGroupId"])["ownerReadEnvelopeBytes"], initial_charge)
    cursor.close(); reader.close()
    del value, second, cursor
    gc.collect(); manager.retire_optional_storage(); other.device_resources.retire_optional_storage(); U.retry_optional_tensor_storage_cleanup()


OptionalFinalizationReaderCases.test_optional_owned_page_finalization_is_bounded_prepared_and_callback_free = test_optional_owned_page_finalization_is_bounded_prepared_and_callback_free
OptionalFinalizationReaderCases.test_optional_raw_alias_mutation_is_detected_and_foreign_storage_is_refused = test_optional_raw_alias_mutation_is_detected_and_foreign_storage_is_refused
OptionalFinalizationReaderCases.test_failed_optional_read_lease_retirement_keeps_original_window_for_exact_retry = test_failed_optional_read_lease_retirement_keeps_original_window_for_exact_retry
OptionalFinalizationReaderCases.test_actual_optional_paged_sequence_uses_private_finalization_reader_for_source_fingerprint = test_actual_optional_paged_sequence_uses_private_finalization_reader_for_source_fingerprint
OptionalFinalizationReaderCases.test_retained_reader_does_not_block_other_owner_allocation_or_same_policy_checkpoint_read = test_retained_reader_does_not_block_other_owner_allocation_or_same_policy_checkpoint_read


def load_tests(_loader, _tests, _pattern):
    return unittest.TestSuite(OptionalFinalizationReaderCases(name) for name in (
        "test_optional_owned_page_finalization_is_bounded_prepared_and_callback_free",
        "test_optional_raw_alias_mutation_is_detected_and_foreign_storage_is_refused",
        "test_failed_optional_read_lease_retirement_keeps_original_window_for_exact_retry",
        "test_actual_optional_paged_sequence_uses_private_finalization_reader_for_source_fingerprint",
        "test_retained_reader_does_not_block_other_owner_allocation_or_same_policy_checkpoint_read"))


if __name__ == "__main__": unittest.main()
