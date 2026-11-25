"""Real MPS attention over shared cold K/V, without a brain constructor."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omni_core import AdaptiveBrain, OmniDecoder
from omni_core.device_resources import DeviceResourceManager
from omni_core.model import CausalSelfAttention, RotaryEmbedding, _AttentionInferenceCache
from omni_core.offload import MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionCancelled, WorkingAttentionPager

from tests.engine import test_fixed_capacity_kv_mps as fixed_mps


@unittest.skipUnless(torch.backends.mps.is_available() and sys.implementation.name == "cpython"
    and not hasattr(sys, "monitoring") and all(hasattr(os, name) for name in ("pread", "pwrite", "statvfs")),
    "the ordinary MPS lane and real positional filesystem I/O are required")
class SharedColdKVMpsCases(unittest.TestCase):
    _observe_transfers = fixed_mps.FixedCapacityMpsKVCases._observe_transfers

    def setUp(self):
        self.enterContext(torch.no_grad())
        self.enterContext(patch.object(AdaptiveBrain, "__init__", side_effect=fixed_mps._forbid_full))
        self.enterContext(patch.object(OmniDecoder, "__init__", side_effect=fixed_mps._forbid_full))
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="shared-mps-kv-fixture-"))).resolve()
        self.unit = max(4096, int(os.statvfs(self.root).f_frsize))
        if self.unit > 65536 or self.unit % 128:
            self.skipTest("fixture requires an allocation unit divisible into rotary rows")
        self.width = self.unit // 32  # B=2; one token per K/V is a quarter allocation unit.
        self.hidden = (torch.arange(2 * 5 * self.width, dtype=torch.float32)
            .reshape(2, 5, self.width) * 0.0009765625 - 0.5).to("mps")

    def _fixture(self, name, units):
        root = self.root / name
        root.mkdir()
        budget = units * self.unit
        ledger = SharedResourceLedger(root / "quota.sqlite")
        policy = ResourcePolicy(root, execution_device="mps", shared_ledger=ledger,
            shared_resource_owner_id=name, shared_storage_pool_bytes=budget)
        policy.device_resources = DeviceResourceManager({"version": 1, "allocations": [
            {"deviceId": "mps:0", "enabled": True, "mode": "manual", "percent": 90, "autoIncrease": False}],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=policy)
        pager = WorkingAttentionPager(root / "activity", resource_policy=policy, resident_budget_bytes=0,
            scratch_budget_bytes=budget, device_tile_budget_bytes=MIB, page_tokens=5,
            compute_device=torch.device("mps"))
        self.addCleanup(lambda: self.assertEqual(self._rows(ledger), []))
        self.addCleanup(lambda: self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0))
        self.addCleanup(pager.close)
        return pager, ledger

    def _attention(self):
        attention = CausalSelfAttention.__new__(CausalSelfAttention)
        torch.nn.Module.__init__(attention)
        attention.n_heads, attention.head_dim = 2, self.width // 2
        attention.dropout, attention.query_chunk_tokens, attention.key_chunk_tokens = 0.0, 2, 5
        attention.qkv, attention.output = fixed_mps._KnownQKV(), torch.nn.Identity()
        attention.rotary = RotaryEmbedding(attention.head_dim, 16)
        return attention.eval().to("mps")

    @staticmethod
    def _rows(ledger):
        with ledger._transaction() as db:
            return db.execute("SELECT token,state,bytes,identity,path,held FROM leases "
                "WHERE kind='spill' ORDER BY token").fetchall()

    @staticmethod
    def _sequences(cache):
        return cache.key, cache.value

    @classmethod
    def _cursor(cls, cache):
        return tuple((tuple(seq.pages), tuple(seq.ends), seq.shape) for seq in cls._sequences(cache))

    @classmethod
    def _prefix(cls, pager, parent):
        result = []
        for seq in cls._sequences(parent):
            page = pager._pages[seq.pages[0]]
            info = page.path.stat()
            result.append((page, (info.st_dev, info.st_ino), page.quota_lease, page.path.read_bytes(), page.digest))
        return tuple(result)

    def _fork(self, pager, ledger, attention):
        initial, parent = attention.forward_cached(self.hidden[:, :3])
        self.addCleanup(parent.close)
        child = _AttentionInferenceCache(parent.key.fork(), parent.value.fork())
        self.addCleanup(child.close)
        for seq in self._sequences(parent):
            identifier, = seq.pages
            page = pager._pages[identifier]
            self.assertIsNone(page.tensor)
            self.assertEqual(page.references, 2)
            self.assertEqual(page.path.stat().st_blocks * 512, self.unit)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 2 * self.unit)
        return initial, parent, child

    def test_actual_mps_fork_preserves_stock_layout_transfers_and_bytes(self):
        cpu_rng, mps_rng = torch.random.get_rng_state(), torch.mps.get_rng_state()
        results, traces = [], []
        for optimized, units, label in ((False, 6, "ordinary"), (True, 4, "shared")):
            with ExitStack() as stack:
                pager, ledger = self._fixture(label, units)
                if not optimized:
                    stack.enter_context(patch.object(pager, "append_shared_kv_pair", return_value=False))
                stack.enter_context(pager.activate())
                attention = self._attention()
                initial, parent, child = self._fork(pager, ledger, attention)
                prefix, quota = self._prefix(pager, parent), self._rows(ledger)
                parent_cursor = self._cursor(parent)
                with self._observe_transfers(pager) as trace:
                    output, returned = attention.forward_cached(self.hidden[:, 3:], child)
                self.assertIs(returned, child)
                self.assertEqual(output.device.type, "mps")
                self.assertEqual(self._cursor(parent), parent_cursor)
                self.assertEqual(self._prefix(pager, parent), prefix)
                self.assertTrue(set(quota).issubset(self._rows(ledger)))
                self.assertEqual(pager.status()["peakSpillBytes"], units * self.unit)
                for old, grown in zip(self._sequences(parent), self._sequences(child)):
                    self.assertEqual((old.length, grown.length), (3, 5))
                    self.assertEqual(pager._pages[old.pages[0]].references, 2 if optimized else 1)
                    if optimized:
                        self.assertEqual((tuple(grown.ends), grown.pages[0]), ((3, 5), old.pages[0]))
                        self.assertEqual(pager._pages[grown.pages[1]].split_predecessor, old.pages[0])
                    else:
                        self.assertEqual((tuple(grown.ends), len(grown.pages)), ((5,), 1))
                captures = [initial, output]
                for seq in self._sequences(child):
                    for target in (torch.device("cpu"), torch.device("mps")):
                        for start, end in ((0, 5), (2, 4), (0, 3), (3, 5)):
                            captures.append(seq.read(start, end, target))
                results.append([(tuple(tensor.shape), tuple(tensor.stride()), fixed_mps._raw(tensor)) for tensor in captures])
                traces.append(trace)
        for before, after in zip(*results):
            self.assertEqual(before[:2], after[:2])
            self.assertTrue(torch.equal(before[2], after[2]))
        self.assertEqual(traces[0], traces[1])
        copies, grants, holds = traces[1]
        self.assertEqual([copy[2] for copy in copies if copy[:2] == ("mps", "cpu")], [self.unit // 2] * 2)
        self.assertEqual([copy[2] for copy in copies if copy[:2] == ("cpu", "mps")], [5 * self.unit // 4] * 2)
        self.assertEqual([grant[1] for grant in grants], [5 * self.unit // 4] * 2)
        self.assertEqual(holds, [self.unit // 2] * 2)
        self.assertTrue(torch.equal(cpu_rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(mps_rng, torch.mps.get_rng_state()))

    def test_read_across_shared_seam_and_next_page_keeps_distinct_logical_transfers(self):
        results, traces = [], []
        for optimized, units, label in ((False, 6, "ordinary-next"), (True, 4, "shared-next")):
            with ExitStack() as stack:
                pager, ledger = self._fixture(label, units)
                if not optimized:
                    stack.enter_context(patch.object(pager, "append_shared_kv_pair", return_value=False))
                stack.enter_context(pager.activate())
                attention = self._attention()
                _, parent, child = self._fork(pager, ledger, attention)
                _, same = attention.forward_cached(self.hidden[:, 3:], child)
                self.assertIs(same, child)
                # Only the new ordinary K/V page needs two more allocation units.
                # Keep the original sibling live while the child continues.
                budget = (units + 2) * self.unit
                policy = pager.resource_policy
                policy.configure_shared_resources(owner_id=policy.shared_resource_owner_id, storage_pool_bytes=budget)
                pager.scratch_budget_bytes = budget
                _, same = attention.forward_cached(self.hidden[:, :1], child)
                self.assertIs(same, child)
                self.assertTrue(all(seq.length == 3 for seq in self._sequences(parent)))
                self.assertEqual(pager.status()["peakSpillBytes"], budget)
                for seq in self._sequences(child):
                    self.assertEqual(tuple(seq.ends), (3, 5, 6) if optimized else (5, 6))
                with self._observe_transfers(pager) as trace:
                    tensors = [seq.read(2, 6, torch.device("mps")) for seq in self._sequences(child)]
                results.append([(tuple(tensor.stride()), fixed_mps._raw(tensor)) for tensor in tensors])
                traces.append(trace)
        for (ordinary_stride, ordinary), (shared_stride, shared) in zip(*results):
            self.assertEqual(ordinary_stride, shared_stride)
            self.assertTrue(torch.equal(ordinary, shared))
        self.assertEqual(traces[0], traces[1])
        copies, grants, holds = traces[1]
        self.assertEqual([copy[:2] for copy in copies], [("cpu", "mps")] * 4)
        self.assertEqual([copy[2] for copy in copies], [3 * self.unit // 4, self.unit // 4] * 2)
        self.assertEqual([grant[1] for grant in grants], [3 * self.unit // 4, self.unit // 4] * 2)
        self.assertEqual(holds, [])

    def test_corrupt_second_shared_prefix_refuses_before_any_download(self):
        pager, ledger = self._fixture("corrupt-shared", 4)
        attention = self._attention()
        with pager.activate():
            _, parent, child = self._fork(pager, ledger, attention)
            old, quota = self._cursor(child), self._rows(ledger)
            tail = pager._pages[parent.value.pages[0]]
            fd = os.open(tail.path, os.O_RDWR | os.O_NOFOLLOW)
            original = None
            try:
                original = os.pread(fd, 1, 0)
                self.assertEqual(os.pwrite(fd, bytes((original[0] ^ 1,)), 0), 1)
                os.fsync(fd)
                with self._observe_transfers(pager) as trace, self.assertRaisesRegex(ValueError, "checksum|committed bytes changed|prefix changed"):
                    attention.forward_cached(self.hidden[:, 3:], child)
                self.assertEqual(trace, ([], [], []))
                self.assertEqual(self._rows(ledger), quota)
                self.assertEqual(self._cursor(child), old)
            finally:
                if original:
                    self.assertEqual(os.pwrite(fd, original, 0), 1)
                    os.fsync(fd)
                os.close(fd)

    def test_second_backing_changed_during_first_descriptor_exit_never_transfers(self):
        pager, ledger = self._fixture("shared-read-exit", 4)
        attention = self._attention()
        with pager.activate():
            _, _parent, child = self._fork(pager, ledger, attention)
            attention.forward_cached(self.hidden[:, 3:], child)
            prefix, suffix = (pager._pages[identifier] for identifier in child.key.pages)
            expected = child.key.read(0, 5, torch.device("cpu"))
            original_cursor, quota = self._cursor(child), self._rows(ledger)
            real = pager._verified_page_file
            fd = os.open(suffix.path, os.O_RDWR | os.O_NOFOLLOW)
            original = os.pread(fd, 1, 0)
            changes = []

            @contextmanager
            def change_after_exit(page, **options):
                with real(page, **options) as handle:
                    yield handle
                if page is prefix:
                    self.assertEqual(os.pwrite(fd, bytes((original[0] ^ 1,)), 0), 1)
                    os.fsync(fd)
                    changes.append(True)

            try:
                with patch.object(pager, "_verified_page_file", new=change_after_exit), \
                        self._observe_transfers(pager) as trace, self.assertRaisesRegex(ValueError, "closing its logical read"):
                    child.key.read(0, 5, torch.device("mps"))
                self.assertEqual((changes, trace), ([True], ([], [], [])))
                self.assertEqual(self._cursor(child), original_cursor)
                self.assertEqual(self._rows(ledger), quota)
            finally:
                self.assertEqual(os.pwrite(fd, original, 0), 1)
                os.fsync(fd)
                os.close(fd)
            self.assertTrue(torch.equal(fixed_mps._raw(child.key.read(0, 5, torch.device("cpu"))), fixed_mps._raw(expected)))

    def test_stop_after_second_native_download_never_spends_the_originals(self):
        pager, ledger = self._fixture("stop-shared", 4)
        attention = self._attention()
        with pager.activate():
            _, parent, child = self._fork(pager, ledger, attention)
            old, quota = self._cursor(child), self._rows(ledger)
            prefix = self._prefix(pager, parent)
            stop = WorkingAttentionCancelled("Stop at the second real shared-tail MPS download")
            inside_second, polls = False, 0

            def on_copy(original, copies, direction, tensor, device, kwargs):
                nonlocal inside_second
                inside_second = direction == ("mps", "cpu") and sum(c[:2] == direction for c in copies) == 2
                try:
                    return original(tensor, device, **kwargs)
                finally:
                    inside_second = False

            def cancel():
                nonlocal polls
                if inside_second:
                    polls += 1
                    if polls == 2:
                        raise stop
                return False

            with self._observe_transfers(pager, on_copy) as (copies, _, _), pager.activate(cancel), \
                    self.assertRaises(WorkingAttentionCancelled) as caught:
                attention.forward_cached(self.hidden[:, 3:], child)
            self.assertIs(caught.exception, stop)
            self.assertEqual(polls, 2)
            self.assertEqual([c[2] for c in copies if c[:2] == ("mps", "cpu")], [self.unit // 2] * 2)
            self.assertEqual(self._cursor(child), old)
            self.assertEqual(self._rows(ledger), quota)
            self.assertEqual(self._prefix(pager, parent), prefix)
            stop.__traceback__ = None
            output, _ = attention.forward_cached(self.hidden[:, 3:], child)
            self.assertEqual(output.device.type, "mps")
            self.assertTrue(all(tuple(seq.ends) == (3, 5) for seq in self._sequences(child)))
            self.assertEqual(self._prefix(pager, parent), prefix)


if __name__ == "__main__": unittest.main()
