"""The actual stock prefix proof, its FP environment and late observer."""
import gc
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from omni_core import cpu_prefix_finite as P, jsonl_span_runtime as R
from omni_core import offload, persistent_prefix_reuse as disk
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.ultra_state_store import UltraStateStore


class CpuPrefixFiniteCases(unittest.TestCase):
    def setUp(self):
        if not R.initialize_at_worker_startup() or not P.initialize_at_worker_startup():
            self.skipTest("requires the pinned Darwin arm64 CPU float proof")

    def test_exact_value_refusal_and_original_sticky_flags(self):
        # Access only the authentic startup binding. Do not invent ctypes
        # signatures or stub a restoration to make these flags match.
        get, put, buffer = P._binding[11], P._binding[12], P._binding[14]
        original, after = buffer(), buffer()
        self.assertEqual(get(original), 0)
        bits = (0, 0x80000000, 1, 0x80000001, 0x00800000, 0x7f7fffff, 0xff7fffff, 0x3f800000)
        words = bytearray(struct.pack("<8I", *bits) * (P._LOW // 32))
        value = torch.frombuffer(words, dtype=torch.float32)
        gc.collect()
        try:
            for flags in (0, 1, 2, 4, 8, 16, 31, 128):
                expected = buffer(flags, 0)
                self.assertEqual(put(expected), 0)
                self.assertTrue(P.prove_finite(value, P._LOW))
                self.assertEqual(get(after), 0)
                self.assertEqual(tuple(after), tuple(expected))
            for code in (0x7f800000, 0xff800000, 0x7f800001, 0x7fc12345):
                struct.pack_into("<I", words, 0, code)
                self.assertEqual(put(buffer(16, 0)), 0)
                self.assertFalse(P.prove_finite(value, P._LOW))
                self.assertEqual(get(after), 0)
                self.assertEqual(tuple(after), (16, 0))
            struct.pack_into("<I", words, 0, 0)
            self.assertEqual(put(buffer(0, 1 << 24)), 0)
            self.assertFalse(P.prove_finite(value, P._LOW))
            self.assertEqual(get(after), 0)
            self.assertEqual(tuple(after), (0, 1 << 24))
        finally:
            self.assertEqual(put(original), 0)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertFalse(P.prove_finite(value, P._LOW))

    def test_real_verified_leaf_restores_original_bits_and_observes_late_stop(self):
        with tempfile.TemporaryDirectory(prefix="cpu-prefix-finite-components-") as directory:
            root = Path(directory).resolve()
            ledger = SharedResourceLedger(root / "quota.sqlite3")
            policy = offload.ResourcePolicy(root, ram_reserve_bytes=offload.MIB, disk_reserve_bytes=offload.GIB,
                shared_resource_owner_id="cpu-prefix-finite-test", shared_ledger=ledger,
                shared_storage_pool_bytes=64 * offload.MIB, execution_device="cpu", include_accelerator_memory=False)
            ops = SimpleNamespace(brain=SimpleNamespace(), policy=policy)
            raw = struct.pack("<4f", -0., 0., 0.125, -2.5) * (P._LOW // 16)
            with UltraStateStore(root / "verified", "fixture:prefix-finite", reserve=policy.reserve_ram,
                    reserve_spill=policy.reserve_spill, chunk_bytes=1 << 20) as store:
                pointer = store.save(dict(dtype="float32", shape=(len(raw)//4,), endianness="little", data=raw), 0)
                record = store.load(pointer=pointer.record(), lazy=True)
                restored = disk._Decode(ops)
                try:
                    value = restored.tensor(record)
                    self.assertEqual(memoryview(value.view(torch.uint8).numpy()), raw)
                    self.assertEqual(value._version, 4)
                    del value
                finally:
                    restored.finish()
                stop = InterruptedError("original finite check Stop after the verified read")
                observed = []
                absolute = torch.ops.aten.abs.default

                class LateObserver(TorchDispatchMode):
                    def __torch_dispatch__(self, function, _types, args=(), kwargs=None):
                        if function is absolute:
                            observed.append(function)
                            raise stop
                        return function(*args, **(kwargs or {}))

                reader, mode = store._blob_chunks, LateObserver()
                active = False
                def read(blob):
                    nonlocal active
                    yield from reader(blob)  # The actual digest, EOF and close.
                    mode.__enter__()
                    active = True

                restored = disk._Decode(ops)
                try:
                    with patch.object(store, "_blob_chunks", read), self.assertRaises(InterruptedError) as caught:
                        restored.tensor(record)
                    self.assertIs(caught.exception, stop)
                    self.assertEqual(observed, [absolute])
                finally:
                    if active: mode.__exit__(None, None, None)
                    stop.__traceback__ = None
                    restored.close()
                gc.collect()
                with ledger._transaction() as db:
                    self.assertEqual(db.execute(
                        "SELECT count(*) FROM leases WHERE kind='ram' AND state='pending'").fetchone(), (0,))
