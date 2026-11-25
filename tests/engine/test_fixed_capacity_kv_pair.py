"""Real local spill/SQLite tests for paired KV commits; no model construction."""
from contextlib import contextmanager
import errno
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omni_core.device_resources import DeviceResourceManager
from omni_core.model import CausalSelfAttention, RotaryEmbedding
from omni_core.offload import MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.paged_read_session import ReadSession
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionCancelled, WorkingAttentionPager
from omni_core import cold_kv_pair as Pair, fixed_kv_tail as Fixed, jsonl_span_runtime as Observer
from tests.engine.test_cold_kv_pair import bits, owned


def raw_words(tensor):
    return tensor.contiguous().view(torch.int32)


def time_major_bytes(tensor):
    return tensor.movedim(-2, 0).contiguous().view(torch.uint8).numpy().tobytes()


class CoalescedFixedScratchCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Pair._qualified_runtime() or not Observer.initialize_at_worker_startup():
            raise unittest.SkipTest("qualified fixed-tail scratch runtime unavailable")

    @torch.no_grad()
    def test_cpu_keeps_one_verified_scratch_in_original_fixed_pages(self):
        def check(device, active):
            with owned(fixed=True, device=device, length=62, heads=4, width=64) as (pager, ledger, args):
                _query, key, value = args[:3]
                original = (tuple(key.pages), tuple(value.pages))
                incoming = tuple(torch.full((1, 4, 1, 64), number, device=device) for number in (.125, -.25))
                used, transfer = [], Fixed._PairedScratch.transfer

                @contextmanager
                def witness(holder, plan):
                    with transfer(holder, plan):
                        token = holder.lease._lease.token
                        with ledger._transaction() as db:
                            record = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                        used.append((token, record))
                        yield

                if active:
                    with patch.object(Fixed._PairedScratch, "transfer", witness):
                        self.assertTrue(pager.append_fixed_kv_pair(key, value, *incoming))
                    self.assertEqual(len(used), 2)
                    self.assertEqual(used[0], used[1])
                    self.assertEqual(used[0][1], (3 * 63 * 4 * 64 * 4, "pending"))
                else:
                    with patch.object(Fixed, "_paired_scratch", return_value=None):
                        self.assertTrue(pager.append_fixed_kv_pair(key, value, *incoming))
                self.assertEqual((tuple(key.pages), tuple(value.pages)), original)
                with ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
                return bits(tuple(seq.read(0, 63, torch.device(device)) for seq in (key, value)))

        self.assertEqual(check("cpu", True), check("cpu", False))

    @torch.no_grad()
    def test_late_first_release_stop_still_prevents_second_original_write(self):
        with owned(fixed=True, length=62, heads=4, width=64) as (pager, ledger, args):
            _query, key, value = args[:3]
            incoming = torch.ones(1, 4, 1, 64)
            frontier = [(tuple(seq.pages), tuple(seq.ends)) for seq in (key, value)]
            write, calls = os.pwrite, []
            stop = WorkingAttentionCancelled("original K scratch release Stop")

            def interrupt_release(_token):
                raise stop

            def install_at_first_write(fd, data, offset):
                result = write(fd, data, offset)
                calls.append((fd, offset))
                if len(calls) == 1:
                    ledger.release = interrupt_release
                return result

            try:
                with patch.object(os, "pwrite", side_effect=install_at_first_write):
                    with self.assertRaises(WorkingAttentionCancelled) as received:
                        pager.append_fixed_kv_pair(key, value, incoming, -incoming)
                    self.assertIs(received.exception, stop)
                    self.assertEqual(len(calls), 1)
                    self.assertIsNotNone(pager._deferred_activity_readers)
                    self.assertEqual([(tuple(seq.pages), tuple(seq.ends)) for seq in (key, value)], frontier)
            finally:
                if "release" in vars(ledger):
                    del ledger.release

    @torch.no_grad()
    def test_lost_commit_ack_retires_same_real_scratch_without_writing(self):
        with owned(fixed=True, length=62, heads=4, width=64) as (pager, ledger, args):
            _query, key, value = args[:3]
            incoming = torch.ones(1, 4, 1, 64)
            before = [(tuple(seq.pages), tuple(seq.ends)) for seq in (key, value)]
            amount = 3 * 63 * 4 * 64 * 4
            connect, issued = sqlite3.connect, []
            stop = InterruptedError("lost real fixed KV scratch reserve acknowledgement")

            class LoseCommittedGrant:
                def __init__(self, live): self.live = live
                def __getattr__(self, name): return getattr(self.live, name)
                def commit(self):
                    pending = self.live.execute("SELECT token FROM leases WHERE kind='ram' AND state='pending' AND bytes=?",
                        (amount,)).fetchall() if not issued else ()
                    self.live.commit()
                    if pending:
                        issued.extend(token for token, in pending)
                        raise stop

            with patch.object(sqlite3, "connect", side_effect=lambda *a, **k: LoseCommittedGrant(connect(*a, **k))), \
                    patch.object(os, "pwrite", wraps=os.pwrite) as write, self.assertRaises(InterruptedError) as raised:
                pager.append_fixed_kv_pair(key, value, incoming, -incoming)
            self.assertIs(raised.exception, stop)
            self.assertEqual(len(issued), 1)
            self.assertEqual(write.call_count, 0)
            self.assertEqual([(tuple(seq.pages), tuple(seq.ends)) for seq in (key, value)], before)
            with ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (issued[0],)).fetchone())

    @torch.no_grad()
    def test_observed_copy_stays_on_original_transfer_scopes(self):
        with owned(fixed=True, length=62, heads=4, width=64) as (pager, _ledger, args):
            _query, key, value = args[:3]
            incoming = torch.ones(1, 4, 1, 64)
            with patch.object(pager, "_copy", wraps=pager._copy), patch.object(Fixed._PairedScratch, "acquire",
                    side_effect=AssertionError("observed writer entered opt-in scratch")):
                self.assertTrue(pager.append_fixed_kv_pair(key, value, incoming, -incoming))

    @torch.no_grad()
    def test_short_fixed_extent_keeps_two_original_scopes(self):
        with owned(fixed=True, length=17, heads=4, width=64) as (pager, _ledger, args):
            _query, key, value = args[:3]
            incoming = torch.ones(1, 4, 1, 64)
            with patch.object(Fixed._PairedScratch, "acquire", side_effect=AssertionError("short writer entered opt-in scratch")):
                self.assertTrue(pager.append_fixed_kv_pair(key, value, incoming, -incoming))


@unittest.skipUnless(sys.implementation.name == "cpython" and not hasattr(sys, "monitoring")
    and all(hasattr(os, name) for name in ("pread", "pwrite", "statvfs")),
    "the qualified ordinary CPython lane and real positional filesystem I/O are required")
class FixedCapacityKVPairCases(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.no_grad())
        root = Path(self.enterContext(TemporaryDirectory(prefix="fixed-cold-kv-pair-"))).resolve()
        self.unit = max(4096, int(os.statvfs(root).f_frsize))
        self.budget = 2 * self.unit
        self.ledger = SharedResourceLedger(root / "quota.sqlite")
        policy = ResourcePolicy(root, execution_device="cpu", shared_ledger=self.ledger,
            shared_storage_pool_bytes=self.budget, shared_resource_owner_id="fixed-cold-kv-pair-fixture")
        self.pager = WorkingAttentionPager(root / "pages", resource_policy=policy,
            resident_budget_bytes=0, scratch_budget_bytes=self.budget, device_tile_budget_bytes=MIB,
            page_tokens=4)
        self.addCleanup(self.assert_drained)
        self.addCleanup(self.pager.close)
        # Each logical token has a different raw prefix and exercises the
        # exact float32 storage bits, including signed zero, denormal and NaN.
        words = [0, -0x80000000, 1, 0x7FC01234, 0x3F012345, -0x400001, -0x7FFFFF, 0x3E400000]
        data = torch.tensor([words[(index + row) % len(words)]
            for row in range(4) for index in range(len(words))], dtype=torch.int32).reshape(1, 1, 4, 8)
        self.key_data = data.view(torch.float32)
        self.value_data = data.roll(3, dims=-1).flip(-2).view(torch.float32)

    def spill_rows(self):
        with self.ledger._transaction() as db:
            return db.execute("SELECT token,state,bytes,identity,path,held FROM leases "
                "WHERE kind='spill' ORDER BY token").fetchall()

    def assert_drained(self):
        self.assertEqual(self.spill_rows(), [])
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertEqual(self.pager.status()["spillBytes"], 0)
        self.assertEqual(self.pager.status()["logicalSpillBytes"], 0)

    def page(self, sequence):
        (identifier,) = sequence.pages
        return self.pager._pages[identifier]

    def cursor(self, sequence):
        page = self.page(sequence)
        return (tuple(sequence.pages), tuple(sequence.ends), sequence.shape, page.shape, page.size, page.digest)

    def create_pair(self, *, fixed=True):
        pair = []
        for source in (self.key_data, self.value_data):
            first = source[..., :1, :]
            seq = self.pager.sequence(first, _fixed_tail=True) if fixed else self.pager.sequence(first)
            self.addCleanup(seq.close)
            page = self.page(seq)
            self.assertIsNone(page.tensor)
            self.assertIsNotNone(page.path)
            self.assertEqual(page.size, len(time_major_bytes(first)))
            self.assertEqual(page.capacity, self.unit if fixed else None)
            info = page.path.stat()
            self.assertEqual(info.st_size, self.unit if fixed else page.size)
            self.assertEqual(info.st_blocks * 512, self.unit)
            self.assertTrue(torch.equal(raw_words(seq.read(0, 1, torch.device("cpu"))), raw_words(first)))
            pair.append(seq)
        self.assertEqual(len(self.spill_rows()), 2)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], self.budget)
        self.assertEqual(self.pager.status()["residentBytes"], 0)
        return tuple(pair)

    def append(self, pair):
        return self.pager.append_fixed_kv_pair(*pair, self.key_data[..., 1:, :], self.value_data[..., 1:, :])

    def inode(self, sequence):
        info = self.page(sequence).path.stat()
        return info.st_dev, info.st_ino

    def assert_prefix(self, sequences, length):
        for seq, expected in zip(sequences, (self.key_data, self.value_data)):
            target = expected[..., :length, :]
            self.assertEqual((seq.shape, seq.length, tuple(seq.ends)), (tuple(target.shape), length, (length,)))
            self.assertTrue(torch.equal(raw_words(seq.read(0, length, torch.device("cpu"))), raw_words(target)))
            payload = time_major_bytes(target)
            self.assertEqual((self.page(seq).size, self.page(seq).digest), (len(payload), sha256(payload).hexdigest()))

    def test_paired_success_uses_two_original_inodes_and_leases(self):
        pair = self.create_pair()
        original = [(self.inode(seq), self.page(seq).quota_lease) for seq in pair]
        quota = self.spill_rows()
        self.assertTrue(self.append(pair))
        self.assert_prefix(pair, 4)
        for seq, (inode, lease) in zip(pair, original):
            page = self.page(seq)
            self.assertEqual(self.inode(seq), inode)
            self.assertIs(page.quota_lease, lease)
            info = page.path.stat()
            self.assertEqual((page.capacity, info.st_size, info.st_blocks * 512), (self.unit, self.unit, self.unit))
        self.assertEqual(self.spill_rows(), quota)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], self.budget)
        self.assertEqual(self.pager.status()["logicalSpillBytes"], sum(self.page(seq).size for seq in pair))

    def test_stop_after_actual_writes_to_both_inodes_never_advances_either_cursor(self):
        pair = self.create_pair()
        old_cursors = tuple(self.cursor(seq) for seq in pair)
        inodes = tuple(self.inode(seq) for seq in pair)
        quota = self.spill_rows()
        stop = WorkingAttentionCancelled("Stop after second original KV file received its suffix")
        pwrite = os.pwrite
        written = []

        def write_then_stop(fd, payload, offset):
            info = os.fstat(fd)
            inode = (info.st_dev, info.st_ino)
            result = pwrite(fd, payload, offset)
            if inode in inodes and result:
                self.assertGreaterEqual(offset, old_cursors[0][4])
                written.append(inode)
                if all(item in written for item in inodes):
                    # The first file has already changed, but neither logical
                    # cursor may publish through the second file's callback.
                    self.assertEqual(tuple(self.cursor(seq) for seq in pair), old_cursors)
                    raise stop
            return result

        with patch.object(os, "pwrite", new=write_then_stop), self.assertRaises(WorkingAttentionCancelled) as caught:
            self.append(pair)
        self.assertIs(caught.exception, stop)
        self.assertEqual(set(written), set(inodes))
        self.assertEqual(tuple(self.cursor(seq) for seq in pair), old_cursors)
        self.assertEqual(tuple(self.inode(seq) for seq in pair), inodes)
        self.assertEqual(self.spill_rows(), quota)
        self.assert_prefix(pair, 1)
        for seq in pair:
            with self.assertRaises(ValueError): seq.read(0, 2, torch.device("cpu"))
        self.assertTrue(self.append(pair))
        self.assert_prefix(pair, 4)
        self.assertEqual(self.spill_rows(), quota)

    def test_shared_fork_and_retained_read_prohibit_writes_to_either_file(self):
        pair = self.create_pair()
        key, value = pair
        snapshots = tuple(self.page(seq).path.read_bytes() for seq in pair)
        cursors = tuple(self.cursor(seq) for seq in pair)
        quota = self.spill_rows()
        fork = key.fork()
        self.addCleanup(fork.close)
        self.assertEqual(self.page(key).references, 2)
        self.assertFalse(self.append(pair))
        self.assert_prefix((fork, value), 1)
        fork.close()
        with ReadSession((), activity_pagers=(self.pager,)):
            self.assertTrue(torch.equal(raw_words(value.read(0, 1, torch.device("cpu"))),
                raw_words(self.value_data[..., :1, :])))
            self.assertEqual(self.page(value).references, 2)
            self.assertFalse(self.append(pair))
        self.assertEqual(tuple(self.cursor(seq) for seq in pair), cursors)
        self.assertEqual(tuple(self.page(seq).path.read_bytes() for seq in pair), snapshots)
        self.assertEqual(self.spill_rows(), quota)
        self.assertTrue(self.append(pair))
        self.assert_prefix(pair, 4)

    def test_lost_value_close_ack_keeps_both_cursors_and_never_closes_reused_fd(self):
        pair = self.create_pair()
        value = pair[1]
        backing = self.page(value).backing
        value_inode = self.inode(value)
        cursors = tuple(self.cursor(seq) for seq in pair)
        quota = self.spill_rows()
        marker = b"fixture owns this unrelated descriptor"
        foreign = self.pager.directory.parent / "unrelated-descriptor-fixture"
        foreign.write_bytes(marker)
        foreign_stat = foreign.stat()
        stop = InterruptedError("lost acknowledgement after closing original value writer")
        close = os.close
        handles = []
        reused = []

        def close_then_lose_ack(fd):
            if fd != backing.descriptor or reused:
                return close(fd)
            info = os.fstat(fd)
            self.assertEqual((info.st_dev, info.st_ino), value_inode)
            close(fd)
            # The former directory FD may be a smaller free number. Fill only
            # known free slots; never dup2 over an arbitrary live descriptor.
            for _ in range(16):
                opened = os.open(foreign, os.O_RDONLY)
                handles.append(opened)
                if opened == fd:
                    reused.append(opened)
                    raise stop
            self.fail("fixture could not occupy the retired value writer descriptor")

        try:
            with patch.object(os, "close", new=close_then_lose_ack), self.assertRaises(InterruptedError) as caught:
                self.append(pair)
            self.assertIs(caught.exception, stop)
            self.assertEqual(reused, [backing.descriptor])
            self.assertTrue(backing.close_attempted)
            self.assertEqual(tuple(self.cursor(seq) for seq in pair), cursors)
            self.assertEqual(self.spill_rows(), quota)
            self.assert_prefix(pair, 1)
            self.assertTrue(self.append(pair))
            self.assertIsNone(backing.descriptor)
            self.assertEqual(os.pread(reused[0], len(marker), 0), marker)
            self.assert_prefix(pair, 4)
            self.assertEqual(self.spill_rows(), quota)
        finally:
            for fd in handles:
                try: info = os.fstat(fd)
                except OSError as error:
                    if error.errno != errno.EBADF: raise
                else:
                    if (info.st_dev, info.st_ino) == (foreign_stat.st_dev, foreign_stat.st_ino):
                        close(fd)

    def test_read_admission_pins_the_committed_prefix_before_any_descriptor(self):
        pair = self.create_pair()
        _, value = pair
        originals = tuple(self.page(seq).path.read_bytes() for seq in pair)
        cursors = tuple(self.cursor(seq) for seq in pair)
        reserve = self.pager.resource_policy.reserve_ram
        attempts = []

        def reenter(amount, operation, *args, **kwargs):
            if operation == "bounded cold activity fragment" and not attempts:
                self.assertEqual(self.page(value).references, 1)  # No retained reader owns this yet.
                attempts.append(None)
                attempts[-1] = self.append(pair)
            return reserve(amount, operation, *args, **kwargs)

        with patch.object(self.pager.resource_policy, "reserve_ram", new=reenter):
            actual = value.read(0, 1, torch.device("cpu"))
        self.assertEqual(attempts, [False])
        self.assertTrue(torch.equal(raw_words(actual), raw_words(self.value_data[..., :1, :])))
        self.assertEqual(tuple(self.cursor(seq) for seq in pair), cursors)
        self.assertEqual(tuple(self.page(seq).path.read_bytes() for seq in pair), originals)
        self.assertTrue(self.append(pair))
        self.assert_prefix(pair, 4)

    def test_legacy_pages_decline_and_keep_original_full_pool_pause(self):
        pair = self.create_pair(fixed=False)
        cursors = tuple(self.cursor(seq) for seq in pair)
        self.assertFalse(self.append(pair))
        with self.assertRaisesRegex(NeuralStateResourcePause, "spill pool is full"):
            pair[0].append(self.key_data[..., 1:, :])
        self.assertEqual(tuple(self.cursor(seq) for seq in pair), cursors)
        self.assert_prefix(pair, 1)

    def test_live_storage_disable_declines_without_writing_or_releasing_either_tail(self):
        pair = self.create_pair()
        policy = self.pager.resource_policy
        manager = DeviceResourceManager({"version": 1, "allocations": [], "allowStorageSpill": True,
            "autoIncreaseStorage": False, "storageDirectories": []}, policy=policy)
        policy.device_resources = manager
        cursors = tuple(self.cursor(seq) for seq in pair)
        prior_files = tuple(self.page(seq).path.read_bytes() for seq in pair)
        quota = self.spill_rows()
        with patch.object(os, "pwrite", wraps=os.pwrite) as write:
            self.assertTrue(self.pager._supports_fixed_kv_tail())
            manager.settings["allowStorageSpill"] = False
            self.assertFalse(self.append(pair))
            write.assert_not_called()
        self.assertEqual(tuple(self.cursor(seq) for seq in pair), cursors)
        self.assertEqual(tuple(self.page(seq).path.read_bytes() for seq in pair), prior_files)
        self.assertEqual(self.spill_rows(), quota)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], self.budget)
        self.assert_prefix(pair, 1)

    def test_actual_causal_cached_attention_matches_ordinary_larger_pool(self):
        class KnownProjection(torch.nn.Module):
            def forward(self, hidden):
                return torch.cat((hidden, hidden * 0.125, hidden * -0.25), dim=-1)

        def attention_shell():
            # The real projection/rotation/attention/cache consumer runs,
            # using fixed known activations instead of random model weights.
            attention = CausalSelfAttention.__new__(CausalSelfAttention)
            torch.nn.Module.__init__(attention)
            attention.n_heads, attention.head_dim = 1, 8
            attention.dropout = 0.0
            attention.query_chunk_tokens, attention.key_chunk_tokens = 2, 3
            attention.qkv, attention.output = KnownProjection(), torch.nn.Identity()
            attention.rotary = RotaryEmbedding(8, 16)
            return attention.eval()

        reference_root = self.pager.directory.parent / "ordinary"
        reference_root.mkdir()
        reference_ledger = SharedResourceLedger(reference_root / "quota.sqlite")
        reference_budget = 3 * self.unit  # Space for the original replacement page during serial append.
        policy = ResourcePolicy(reference_root, execution_device="cpu", shared_ledger=reference_ledger,
            shared_storage_pool_bytes=reference_budget, shared_resource_owner_id="ordinary-kv-reference")
        reference = WorkingAttentionPager(reference_root / "pages", resource_policy=policy,
            resident_budget_bytes=0, scratch_budget_bytes=reference_budget, device_tile_budget_bytes=MIB,
            page_tokens=4)
        self.addCleanup(lambda: self.assertEqual(reference_ledger.status()["physicalSpillUsageBytes"], 0))
        self.addCleanup(reference.close)
        hidden = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8) * 0.03125 - 0.5
        rng = torch.random.get_rng_state().clone()

        def exercise(pager, *, fixed):
            attention = attention_shell()
            with pager.activate():
                initial, cache = attention.forward_cached(hidden[:, :1])
                sequences = cache.key, cache.value
                before = []
                for seq in sequences:
                    self.addCleanup(seq.close)
                    (identifier,) = seq.pages
                    page = pager._pages[identifier]
                    self.assertEqual(page.capacity, self.unit if fixed else None)
                    before.append((page.path, page.path.stat().st_ino, page.quota_lease))
                continued, result = attention.forward_cached(hidden[:, 1:], cache)
                self.assertIs(result, cache)
                for seq, (path, inode, lease) in zip(sequences, before):
                    self.assertEqual((seq.length, tuple(seq.ends)), (4, (4,)))
                    if fixed:
                        page = pager._pages[seq.pages[-1]]
                        self.assertEqual((page.path, page.path.stat().st_ino), (path, inode))
                        self.assertIs(page.quota_lease, lease)
                return initial, continued, *(seq.read(0, 4, torch.device("cpu")) for seq in sequences)

        actual = exercise(self.pager, fixed=True)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        with patch.object(reference, "_supports_fixed_kv_tail", return_value=False):
            expected = exercise(reference, fixed=False)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        for result, original in zip(actual, expected):
            self.assertTrue(torch.equal(raw_words(result), raw_words(original)))
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], self.budget)
        self.assertEqual(reference.status()["peakSpillBytes"], reference_budget)
