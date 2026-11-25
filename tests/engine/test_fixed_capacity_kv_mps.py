"""Constructor-free MPS attention over real CPU spill, with live RCC transfers."""
from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import unittest

import torch

from omni_core import AdaptiveBrain, OmniDecoder
from omni_core.device_resources import DeviceResourceManager
from omni_core.model import CausalSelfAttention, RotaryEmbedding
from omni_core.offload import MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionCancelled, WorkingAttentionPager


def _raw(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8)


def _forbid_full(*_args, **_kwargs):
    raise AssertionError("full brain/decoder construction is forbidden")


class _KnownQKV(torch.nn.Module):
    def forward(self, hidden):
        return torch.cat((hidden, hidden * 0.125, hidden * -0.25), dim=-1)


@unittest.skipUnless(torch.backends.mps.is_available() and sys.implementation.name == "cpython"
    and not hasattr(sys, "monitoring") and all(hasattr(os, name) for name in ("pread", "pwrite", "statvfs")),
    "the ordinary MPS lane and real positional filesystem I/O are required")
class FixedCapacityMpsKVCases(TestCase):
    def setUp(self):
        self.enterContext(torch.no_grad())
        self.enterContext(patch.object(AdaptiveBrain, "__init__", side_effect=_forbid_full))
        self.enterContext(patch.object(OmniDecoder, "__init__", side_effect=_forbid_full))
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="fixed-mps-kv-fixture-"))).resolve()
        self.unit = max(4096, int(os.statvfs(self.root).f_frsize))
        self.hidden = (torch.arange(32, dtype=torch.float32).reshape(1, 4, 8) * 0.03125 - 0.5).to("mps")

    def _fixture(self, label, units, *, selected=False):
        root = self.root / label
        root.mkdir()
        ledger = SharedResourceLedger(root / "quota.sqlite")
        budget = self.unit * units
        owner = "fixed-mps-kv-" + label
        policy = ResourcePolicy(root, execution_device="mps", shared_ledger=ledger,
            shared_resource_owner_id=owner, shared_storage_pool_bytes=budget)
        settings = {"version": 1, "allocations": [{"deviceId": "mps:0", "enabled": True, "mode": "manual",
            "percent": 90, "autoIncrease": False}], "allowStorageSpill": True, "autoIncreaseStorage": False,
            "storageDirectories": []}
        if selected:
            drive = root / "selected"
            backing = drive / ".omni-spill-fixture"
            backing.mkdir(parents=True)
            original, owned = drive.stat(), backing.stat()
            with ledger._transaction() as db:
                # Local fixture grant for the actual owned backing; a saved
                # directory setting by itself has no placement authority.
                db.execute("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)",
                    ("fixture", str(drive), str(backing), str(original.st_dev), str(original.st_ino),
                        str(owned.st_dev), str(owned.st_ino), "fixed-mps-kv-fixture-volume", 100))
                db.execute("INSERT INTO drive_access VALUES(?,?)", (owner, "fixture"))
            settings["storageDirectories"] = [str(drive)]
            settings["allocations"].append({"deviceId": "storage:" + hashlib.sha256(str(drive).encode()).hexdigest()[:24],
                "enabled": True, "mode": "manual", "percent": 100, "autoIncrease": False})
        policy.device_resources = DeviceResourceManager(settings, policy=policy)
        pager = WorkingAttentionPager(root / "activity", resource_policy=policy, resident_budget_bytes=0,
            scratch_budget_bytes=budget, device_tile_budget_bytes=MIB, page_tokens=4,
            compute_device=torch.device("mps"))
        self.addCleanup(lambda: self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0))
        self.addCleanup(pager.close)
        return pager, ledger

    @staticmethod
    def _attention():
        attention = CausalSelfAttention.__new__(CausalSelfAttention)
        torch.nn.Module.__init__(attention)
        attention.n_heads, attention.head_dim = 1, 8
        attention.dropout = 0.0
        attention.query_chunk_tokens, attention.key_chunk_tokens = 2, 3
        attention.qkv = _KnownQKV()
        attention.output, attention.rotary = torch.nn.Identity(), RotaryEmbedding(8, 16)
        return attention.eval().to("mps")

    @staticmethod
    def _rows(ledger):
        with ledger._transaction() as db:
            return db.execute("SELECT token,identity,held FROM leases WHERE kind='spill' ORDER BY token").fetchall()

    @staticmethod
    def _pages(pager, cache):
        return tuple(pager._pages[seq.pages[-1]] for seq in (cache.key, cache.value))

    @staticmethod
    def _cursor(cache, pages):
        return tuple((tuple(seq.pages), tuple(seq.ends), seq.shape, page.size, page.digest)
            for seq, page in zip((cache.key, cache.value), pages))

    @contextmanager
    def _observe_transfers(self, pager, before_copy=None):
        copies, grants, holds = [], [], []
        original_copy = pager._copy
        original_require = pager.resource_policy.require_device
        original_reserve = pager.resource_policy.reserve_ram

        def observe_copy(tensor, device, **kwargs):
            direction = tensor.device.type, torch.device(device).type
            if direction[0] != direction[1]:
                copies.append((*direction, tensor.numel() * tensor.element_size(), tuple(tensor.shape), tuple(tensor.stride())))
            if before_copy is not None:
                return before_copy(original_copy, copies, direction, tensor, device, kwargs)
            return original_copy(tensor, device, **kwargs)

        def observe_require(device, size, operation):
            grant = original_require(device, size, operation)
            self.assertIs(grant["enabled"], True)
            self.assertIs(grant["capacityMeasured"], True)
            grants.append((str(device), size, operation))
            return grant

        def observe_reserve(size, operation, *args, **kwargs):
            if operation == "bounded retained-context transfer":
                holds.append(size)
            return original_reserve(size, operation, *args, **kwargs)

        with patch.object(pager, "_copy", new=observe_copy), \
                patch.object(pager.resource_policy, "require_device", new=observe_require), \
                patch.object(pager.resource_policy, "reserve_ram", new=observe_reserve):
            yield copies, grants, holds

    def test_actual_mps_cached_attention_matches_raw_transfers_and_output(self):
        cpu_rng, mps_rng = torch.random.get_rng_state(), torch.mps.get_rng_state()
        results, traces = [], []
        for fixed, units, label in ((False, 3, "ordinary"), (True, 2, "fixed")):
            with ExitStack() as stack:
                pager, ledger = self._fixture(label, units)
                if not fixed:
                    stack.enter_context(patch.object(pager, "_supports_fixed_kv_tail", return_value=False))
                stack.enter_context(pager.activate())
                attention = self._attention()
                initial, cache = attention.forward_cached(self.hidden[:, :1])
                self.addCleanup(cache.close)
                pages = self._pages(pager, cache)
                quota = self._rows(ledger)
                inodes = tuple(page.path.stat().st_ino for page in pages)
                self.assertEqual([page.capacity for page in pages], [self.unit if fixed else None] * 2)
                with self._observe_transfers(pager) as trace:
                    continued, same = attention.forward_cached(self.hidden[:, 1:], cache)
                self.assertIs(same, cache)
                self.assertEqual(continued.device.type, "mps")
                self.assertEqual(pager.status()["peakSpillBytes"], units * self.unit)
                if fixed:
                    self.assertEqual(self._rows(ledger), quota)
                    self.assertEqual(tuple(page.path.stat().st_ino for page in self._pages(pager, cache)), inodes)
                traces.append(trace)
                results.append(tuple(map(_raw, (initial, continued, cache.key.read(0, 4, torch.device("cpu")),
                    cache.value.read(0, 4, torch.device("cpu"))))))
        for raw, padded in zip(*results):
            self.assertTrue(torch.equal(raw, padded))
        self.assertEqual(traces[0], traces[1])
        copies, grants, holds = traces[1]
        self.assertEqual([item[2] for item in copies if item[:2] == ("mps", "cpu")], [96, 96])
        self.assertEqual([item[2] for item in copies if item[:2] == ("cpu", "mps")], [96] * 4 + [32] * 2)
        self.assertEqual([row[1] for row in grants], [96] * 4 + [32] * 2)
        self.assertEqual(holds, [96, 96])
        self.assertTrue(torch.equal(cpu_rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(mps_rng, torch.mps.get_rng_state()))

    def test_corrupt_committed_prefix_refuses_before_the_mps_download(self):
        pager, ledger = self._fixture("corrupt", 2)
        attention = self._attention()
        with pager.activate():
            _, cache = attention.forward_cached(self.hidden[:, :1])
            self.addCleanup(cache.close)
            key, value = self._pages(pager, cache)
            self.assertEqual(key.capacity, self.unit)
            cursor, quota = self._cursor(cache, (key, value)), self._rows(ledger)
            fd = os.open(key.path, os.O_RDWR | os.O_NOFOLLOW)
            try:
                original = os.pread(fd, 1, 0)
                self.assertEqual(os.pwrite(fd, bytes((original[0] ^ 1,)), 0), 1)
                os.fsync(fd)
            finally:
                os.close(fd)
            with self._observe_transfers(pager) as (copies, grants, holds), self.assertRaisesRegex(ValueError, "checksum|committed bytes changed"):
                attention.forward_cached(self.hidden[:, 1:], cache)
            self.assertEqual((copies, grants, holds), ([], [], []))
            self.assertEqual(self._cursor(cache, (key, value)), cursor)
            self.assertEqual(self._rows(ledger), quota)

    def test_stop_after_actual_second_mps_download_keeps_both_prefixes(self):
        pager, ledger = self._fixture("stop", 2)
        attention = self._attention()
        with pager.activate():
            _, cache = attention.forward_cached(self.hidden[:, :1])
            self.addCleanup(cache.close)
            pages = self._pages(pager, cache)
            self.assertTrue(all(page.capacity == self.unit for page in pages))
            cursor, quota = self._cursor(cache, pages), self._rows(ledger)
            old = tuple(_raw(seq.read(0, 1, torch.device("cpu"))) for seq in (cache.key, cache.value))
            stop = WorkingAttentionCancelled("Stop after the real value download and before its RAM mark")
            inside_value, polls = False, 0

            def copy_with_cancel(original, copies, direction, tensor, device, kwargs):
                nonlocal inside_value
                inside_value = direction == ("mps", "cpu") and sum(copy[:2] == direction for copy in copies) == 2
                try:
                    return original(tensor, device, **kwargs)
                finally:
                    inside_value = False

            def cancel():
                nonlocal polls
                if inside_value:
                    polls += 1
                    if polls == 2:
                        raise stop
                return False

            with self._observe_transfers(pager, copy_with_cancel), pager.activate(cancel), self.assertRaises(WorkingAttentionCancelled) as caught:
                attention.forward_cached(self.hidden[:, 1:], cache)
            self.assertIs(caught.exception, stop)
            self.assertEqual(polls, 2)
            self.assertEqual(self._cursor(cache, pages), cursor)
            self.assertEqual(self._rows(ledger), quota)
            for seq, prefix in zip((cache.key, cache.value), old):
                self.assertTrue(torch.equal(_raw(seq.read(0, 1, torch.device("cpu"))), prefix))
            stop.__traceback__ = None
            continued, same = attention.forward_cached(self.hidden[:, 1:], cache)
            self.assertIs(same, cache)
            self.assertEqual(continued.device.type, "mps")
            self.assertEqual((cache.key.length, cache.value.length), (4, 4))
            self.assertEqual(self._rows(ledger), quota)

    def test_selected_drive_mps_pair_preserves_its_grant_and_transfer_boundary(self):
        pager, ledger = self._fixture("selected-mps", 2, selected=True)
        attention = self._attention()
        drive, = pager.resource_policy.device_resources.settings["storageDirectories"]
        cpu_rng, mps_rng = torch.random.get_rng_state(), torch.mps.get_rng_state()
        with pager.activate():
            initial, cache = attention.forward_cached(self.hidden[:, :1])
            self.addCleanup(cache.close)
            key, value = pages = self._pages(pager, cache)
            self.assertTrue(all(page.capacity == self.unit and page.path.is_relative_to(drive) for page in pages))
            self.assertTrue(all(page.backing.placed_open is not None for page in pages))
            self.assertFalse(pager.directory.exists())
            names = tuple((page.path, page.path.stat().st_ino) for page in pages)
            prefix = tuple(page.path.read_bytes()[:page.size] for page in pages)
            cursor, quota = self._cursor(cache, pages), self._rows(ledger)
            charge = ledger.status()["physicalSpillUsageBytes"]
            grant = (pager.resource_policy.shared_resource_owner_id, key.quota_lease.grant["pool_id"])
            writes = []
            pwrite = os.pwrite

            def write_then_revoke(fd, block, offset):
                wrote = pwrite(fd, block, offset)
                writes.append(os.fstat(fd).st_ino)
                if len(writes) == 1:
                    with ledger._transaction() as db:
                        db.execute("DELETE FROM drive_access WHERE owner=? AND pool_id=?", grant)
                return wrote

            try:
                with patch.object(os, "pwrite", new=write_then_revoke), self._observe_transfers(pager) as (copies, grants, holds), \
                        self.assertRaises(NeuralStateResourcePause):
                    attention.forward_cached(self.hidden[:, 1:], cache)
                self.assertEqual(writes, [names[0][1]])
                self.assertEqual([item[:3] for item in copies], [("mps", "cpu", 96)])
                self.assertEqual((grants, holds), ([], [96]))
                self.assertEqual(self._rows(ledger), quota)
                self.assertEqual(ledger.status()["physicalSpillUsageBytes"], charge)
                self.assertEqual(self._cursor(cache, pages), cursor)
                self.assertEqual(tuple(page.path.read_bytes()[:page.size] for page in pages), prefix)
            finally:
                with ledger._transaction() as db:
                    db.execute("INSERT OR IGNORE INTO drive_access VALUES(?,?)", grant)
            with self._observe_transfers(pager) as fixed_trace:
                continued, same = attention.forward_cached(self.hidden[:, 1:], cache)
            self.assertIs(same, cache)
            self.assertEqual((cache.key.length, cache.value.length), (4, 4))
            self.assertEqual(tuple((page.path, page.path.stat().st_ino) for page in self._pages(pager, cache)), names)
            self.assertEqual(self._rows(ledger), quota)
            self.assertEqual(pager.status()["peakSpillBytes"], 2 * self.unit)
            self.assertFalse(pager.directory.exists())
            fixed = tuple(map(_raw, (initial, continued, cache.key.read(0, 4, torch.device("cpu")),
                cache.value.read(0, 4, torch.device("cpu")))))
        raw, _ = self._fixture("raw-selected-mps", 3, selected=True)
        original = self._attention()
        with raw.activate(), patch.object(raw, "_supports_fixed_kv_tail", return_value=False):
            initial, cache = original.forward_cached(self.hidden[:, :1])
            self.addCleanup(cache.close)
            with self._observe_transfers(raw) as raw_trace:
                continued, _ = original.forward_cached(self.hidden[:, 1:], cache)
            expected = tuple(map(_raw, (initial, continued, cache.key.read(0, 4, torch.device("cpu")),
                cache.value.read(0, 4, torch.device("cpu")))))
            self.assertEqual(raw.status()["peakSpillBytes"], 3 * self.unit)
        for left, right in zip(fixed, expected):
            self.assertTrue(torch.equal(left, right))
        self.assertEqual(fixed_trace, raw_trace)
        self.assertTrue(torch.equal(cpu_rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(mps_rng, torch.mps.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
