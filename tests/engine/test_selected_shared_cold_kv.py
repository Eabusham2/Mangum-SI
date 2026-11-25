"""Selected-drive shared K/V pairs over actual placements, files and SQLite."""
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core import AdaptiveBrain, OmniDecoder
from omni_core.device_resources import DeviceResourceManager
from omni_core.drive_pool import DrivePoolManager, PlacedSpillLease
from omni_core.model import CausalSelfAttention, RotaryEmbedding, _AttentionInferenceCache
from omni_core.offload import GIB, MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.shared_resource_ledger import SharedQuotaPause
from omni_core.working_attention_paging import WorkingAttentionCancelled, WorkingAttentionPager
from tests.engine import test_fixed_capacity_kv_mps as fixed_mps
from tests.engine import test_multi_drive_spill as selected_fixture
from tests.engine import test_shared_cold_kv_append as shared_fixture


@unittest.skipUnless(os.name == "posix" and sys.implementation.name == "cpython"
    and not hasattr(sys, "monitoring") and all(hasattr(os, name) for name in ("pread", "pwrite", "statvfs")),
    "the ordinary shared-tail lane requires native POSIX positional I/O")
class SelectedSharedColdKVTests(unittest.TestCase):
    _observe_transfers = fixed_mps.FixedCapacityMpsKVCases._observe_transfers

    def setUp(self):
        self.enterContext(torch.no_grad())
        self.enterContext(patch.object(AdaptiveBrain, "__init__", side_effect=shared_fixture._forbid_brain))
        self.enterContext(patch.object(OmniDecoder, "__init__", side_effect=shared_fixture._forbid_brain))

    def _fixture(self, label, units, *, pager_units=None, split=True, device="cpu"):
        case = selected_fixture.MultiDriveSpillTests()
        case.setUp()
        self.addCleanup(case.tearDown)
        a, b = case.roots
        unit = max(4096, int(os.statvfs(a).f_frsize))
        if unit != max(4096, int(os.statvfs(b).f_frsize)) or unit > 65536 or unit % 128:
            self.skipTest("selected fixture requires two verified equal units divisible into rotary rows")
        if split:
            # At 4 units the prefixes both land on A, and the two suffixes
            # must use A and B. At 6 units the larger raw copies also fit.
            first = max(3, units - 2)
            case.free[str(a)], case.free[str(b)] = first * unit + 1, max(1, units - first) * unit + 1
        else:
            case.free[str(a)], case.free[str(b)] = 8 * unit + 1, unit + 1
        if device == "cpu":
            policy = case.policy(owner=label, pool=units * unit)
        else:
            with case.ledger._transaction() as db:
                for index in range(2):
                    db.execute("INSERT INTO drive_access VALUES(?,?)", (label, str(index)))
            policy = ResourcePolicy(case.root / label, execution_device=device, shared_ledger=case.ledger,
                shared_storage_pool_bytes=units * unit, shared_resource_owner_id=label)
            settings = {**case.settings, "allocations": [*case.settings["allocations"],
                {"deviceId": "mps:0", "enabled": True, "mode": "manual", "percent": 90, "autoIncrease": False}]}
            policy.device_resources = DeviceResourceManager(settings, policy=policy)
            policy.device_resources._drive_pool = DrivePoolManager(policy, policy.device_resources.settings,
                disk_usage=lambda path: SimpleNamespace(total=500 * GIB, free=case.free[str(path)]))
        pager = WorkingAttentionPager(case.root / "local-must-not-exist",
            resource_policy=policy, resident_budget_bytes=0, compute_device=torch.device(device),
            scratch_budget_bytes=(units if pager_units is None else pager_units) * unit,
            device_tile_budget_bytes=MIB, page_tokens=5)
        self.addCleanup(self._assert_settled, case, pager)
        self.addCleanup(pager.close)
        return case, pager, unit

    @staticmethod
    def _quota(ledger):
        with ledger._transaction() as db:
            return (
                db.execute("SELECT token,state,bytes,identity,path,held,pool_id,pool_group "
                           "FROM leases WHERE kind='spill' ORDER BY token").fetchall(),
                db.execute("SELECT identity,bytes,path,pool_group,physical FROM files ORDER BY identity").fetchall(),
            )

    @staticmethod
    def _paths(case):
        return {path for root in case.roots for path in root.rglob("*.activity")}

    def _assert_settled(self, case, pager):
        self.assertEqual(self._quota(case.ledger), ([], []))
        self.assertEqual(case.ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertEqual(pager.status()["logicalSpillBytes"], 0)
        self.assertEqual(pager._owned_spill_leases, {})
        self.assertEqual(self._paths(case), set())
        self.assertFalse(pager.directory.exists())

    @staticmethod
    def _sources(unit):
        width = unit // 16
        words = torch.tensor([0, -0x80000000, 1, 0x7FC01234, 0x3F012345, -0x400001, -0x7FFFFF,
            0x3E400000], dtype=torch.int32)
        offsets = (torch.arange(width)[None, :] + torch.arange(5)[:, None]) % len(words)
        raw = words[offsets].reshape(1, 1, 5, width)
        return raw.view(torch.float32), raw.roll(3, dims=-1).flip(-2).view(torch.float32)

    @staticmethod
    def _cursor(pair):
        return tuple((tuple(seq.pages), tuple(seq.ends), seq.shape) for seq in pair)

    @staticmethod
    def _prefix_state(pager, originals):
        facts = []
        for seq in originals:
            page = pager._pages[seq.pages[0]]
            found = page.path.stat()
            facts.append((page, page.references, page.quota_lease, found.st_dev, found.st_ino,
                page.digest, page.path.read_bytes()))
        return tuple(facts)

    def _shared(self, case, pager, unit):
        sources = self._sources(unit)
        originals, children = [], []
        for source in sources:
            seq = pager.sequence(source[..., :3, :], _fixed_tail=True)
            self.addCleanup(seq.close)
            originals.append(seq)
        for seq in originals:
            child = seq.fork()
            self.addCleanup(child.close)
            children.append(child)
            page = pager._pages[seq.pages[0]]
            self.assertEqual((page.references, page.allocated_size), (2, unit))
            self.assertIsNone(page.tensor)
            self.assertIs(type(page.quota_lease), PlacedSpillLease)
        self.assertEqual(case.ledger.status()["physicalSpillUsageBytes"], 2 * unit)
        self.assertFalse(pager.directory.exists())
        return tuple(originals), tuple(children), sources

    def _assert_bits(self, pair, sources, length):
        for seq, source in zip(pair, sources):
            self.assertEqual(seq.length, length)
            self.assertTrue(torch.equal(fixed_mps._raw(seq.read(0, length, torch.device("cpu"))),
                fixed_mps._raw(source[..., :length, :])))

    def _append(self, pager, children, sources):
        return pager.append_shared_kv_pair(*children, *(tensor[..., 3:, :] for tensor in sources))

    def _assert_first_writer_receives_pair(self, case, quota_before, unit, backing):
        leases, files = self._quota(case.ledger)
        original = {row[0] for row in quota_before[0]}
        pending = {row[0]: row for row in leases if row[0] not in original}
        self.assertEqual(files, quota_before[1])
        self.assertEqual(len(pending), 2)
        self.assertEqual(set(quota_before[0]), set(leases).difference(pending.values()))
        for row in pending.values():
            self.assertEqual(row[1:4], ("pending", unit, None))
            self.assertFalse(Path(row[4]).exists())
            self.assertEqual(row[5], 0)
        token = backing.quota.quota.token
        self.assertEqual((str(backing.quota.path), backing.quota.promised_bytes), (pending[token][4], unit))
        self.assertFalse(backing.open_attempted)
        return pending

    def test_both_real_selected_leases_are_pending_before_first_write_and_reused(self):
        case, pager, unit = self._fixture("selected-shared-success", 4)
        with pager.activate():
            originals, children, sources = self._shared(case, pager, unit)
            before, prefix = self._quota(case.ledger), self._prefix_state(pager, originals)
            parent_cursors, paths = self._cursor(originals), self._paths(case)
            rng = torch.random.get_rng_state().clone()
            real = pager._write_spill_page
            issued, written = {}, []

            def observe_writer(page, backing, *args, **kwargs):
                if not written:
                    issued.update(self._assert_first_writer_receives_pair(case, before, unit, backing))
                    self.assertEqual({row[6] for row in issued.values()}, {"0", "1"})
                    self.assertEqual(self._paths(case), paths)
                original_lease = backing.quota
                token = original_lease.quota.token
                self.assertIn(token, issued)
                self.assertEqual(str(original_lease.path), issued[token][4])
                result = real(page, backing, *args, **kwargs)
                self.assertIs(page.quota_lease, original_lease)
                written.append(token)
                return result

            with patch.object(pager, "_write_spill_page", new=observe_writer):
                self.assertTrue(self._append(pager, children, sources))
            self.assertEqual((len(written), set(written)), (2, set(issued)))
            self.assertEqual(self._cursor(originals), parent_cursors)
            self.assertEqual(self._prefix_state(pager, originals), prefix)
            self._assert_bits(children, sources, 5)
            self._assert_bits(originals, sources, 3)
            for seq, original in zip(children, originals):
                self.assertEqual((tuple(seq.ends), seq.pages[0]), ((3, 5), original.pages[0]))
                suffix = pager._pages[seq.pages[1]]
                self.assertIn(suffix.quota_lease.quota.token, issued)
                self.assertEqual(suffix.split_predecessor, original.pages[0])
            lease_rows = {row[0]: row for row in self._quota(case.ledger)[0]}
            for token in issued:
                row = lease_rows[token]
                info = Path(row[4]).stat()
                self.assertEqual((row[1], row[2], row[3], row[5]), ("allocated", 0, f"{info.st_dev}:{info.st_ino}", 1))
            self.assertEqual(case.ledger.status()["physicalSpillUsageBytes"], 4 * unit)
            self.assertEqual(pager.status()["peakSpillBytes"], 4 * unit)
            self.assertFalse(pager.directory.exists())
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_three_unit_shared_cap_refuses_second_real_reservation_before_either_write(self):
        case, pager, unit = self._fixture("selected-shared-second-denial", 3, pager_units=4)
        with pager.activate():
            originals, children, sources = self._shared(case, pager, unit)
            before, prefix = self._quota(case.ledger), self._prefix_state(pager, originals)
            cursors, paths = self._cursor(children), self._paths(case)
            real = case.ledger.reserve_drive
            issued, refused = [], []

            def reserve(*args, **kwargs):
                try:
                    lease = real(*args, **kwargs)
                except SharedQuotaPause as error:
                    # The ledger itself, not the outer pager allowance,
                    # must refuse while the first exact token is pending.
                    refused.append(error.status)
                    self.assertEqual(len(issued), 1)
                    rows, files = self._quota(case.ledger)
                    pending, = [row for row in rows if row[0] == issued[0]]
                    self.assertEqual(pending[1:4], ("pending", unit, None))
                    self.assertFalse(Path(pending[4]).exists())
                    self.assertEqual(files, before[1])
                    self.assertEqual(self._paths(case), paths)
                    raise
                issued.append(lease.token)
                return lease

            self.assertEqual(pager.scratch_budget_bytes, 4 * unit)
            with (
                patch.object(case.ledger, "reserve_drive", new=reserve),
                patch.object(pager, "_write_spill_page", side_effect=AssertionError("a suffix was written on second denial")),
                self.assertRaises(NeuralStateResourcePause),
            ):
                self._append(pager, children, sources)
            self.assertEqual(len(issued), 1)
            self.assertTrue(any(row.get("largestConfiguredPoolBytes") == 3 * unit
                                and row.get("pendingSpillBytes") == unit for row in refused))
            self.assertEqual(self._quota(case.ledger), before)
            self.assertEqual(pager._owned_spill_leases, {})
            self.assertEqual(self._paths(case), paths)
            self.assertEqual(self._cursor(children), cursors)
            self.assertEqual(self._prefix_state(pager, originals), prefix)
            self._assert_bits(children, sources, 3)

    def test_stop_after_first_real_suffix_retires_its_charge_and_unopened_sibling(self):
        case, pager, unit = self._fixture("selected-shared-stop", 4, split=False)
        with pager.activate():
            originals, children, sources = self._shared(case, pager, unit)
            before, prefix = self._quota(case.ledger), self._prefix_state(pager, originals)
            cursors, paths = self._cursor(children), self._paths(case)
            # Both already-paid prefixes live on A. Force the two new
            # suffixes into one new session directory on B, which really
            # becomes empty when the first materialized suffix is retired.
            case.free[str(case.roots[0])] = unit - 1
            case.free[str(case.roots[1])] = 3 * unit + 1
            stop = WorkingAttentionCancelled("Stop after the first real selected suffix file")
            writer = pager._write_spill_page
            materialized = []

            def write_then_stop(page, backing, *args, **kwargs):
                pending = self._assert_first_writer_receives_pair(case, before, unit, backing)
                self.assertEqual({row[6] for row in pending.values()}, {"1"})
                self.assertEqual(len({Path(row[4]).parent for row in pending.values()}), 1)
                writer(page, backing, *args, **kwargs)
                self.assertTrue(page.path.is_file())
                materialized.append(page.path)
                leases, files = self._quota(case.ledger)
                sibling, = [row for row in leases if row[0] in pending and row[1] == "pending"]
                self.assertEqual((len(files), Path(sibling[4]).parent), (3, page.path.parent))
                self.assertIsNone(sibling[3])
                self.assertFalse(Path(sibling[4]).exists())
                self.assertEqual(self._cursor(children), cursors)
                raise stop

            with (
                patch.object(pager, "_write_spill_page", new=write_then_stop),
                self.assertRaises(WorkingAttentionCancelled) as raised,
            ):
                self._append(pager, children, sources)
            self.assertIs(raised.exception, stop)
            (path,) = materialized
            self.assertFalse(path.exists())
            self.assertEqual(self._quota(case.ledger), before)
            self.assertEqual(pager._owned_spill_leases, {})
            self.assertEqual(self._paths(case), paths)
            self.assertEqual(self._cursor(children), cursors)
            self.assertEqual(self._prefix_state(pager, originals), prefix)
            self._assert_bits(children, sources, 3)
            stop.__traceback__ = None
            self.assertTrue(self._append(pager, children, sources))
            self._assert_bits(children, sources, 5)
            self.assertFalse(pager.directory.exists())

    def test_revoking_second_selected_grant_never_falls_back_or_publishes_either_suffix(self):
        case, pager, unit = self._fixture("selected-shared-revoked", 4)
        with pager.activate():
            originals, children, sources = self._shared(case, pager, unit)
            before, prefix = self._quota(case.ledger), self._prefix_state(pager, originals)
            cursors, paths = self._cursor(children), self._paths(case)
            writer = pager._write_spill_page
            completed, revoked = [], []
            owner = pager.resource_policy.shared_resource_owner_id

            def write_then_revoke(page, backing, *args, **kwargs):
                if not completed:
                    pending = self._assert_first_writer_receives_pair(case, before, unit, backing)
                    first = backing.quota.quota.token
                    second, = set(pending).difference({first})
                    self.assertNotEqual(pending[first][6], pending[second][6])
                    second_pool = pending[second][6]
                writer(page, backing, *args, **kwargs)
                completed.append(page.path)
                if len(completed) == 1:
                    with case.ledger._transaction() as db:
                        db.execute("DELETE FROM drive_access WHERE owner=? AND pool_id=?", (owner, second_pool))
                    revoked.append(second_pool)

            try:
                with (
                    patch.object(pager, "_write_spill_page", new=write_then_revoke),
                    self.assertRaises((NeuralStateResourcePause, SharedQuotaPause, OSError, ValueError)),
                ):
                    self._append(pager, children, sources)
                self.assertEqual((len(completed), len(revoked)), (1, 1))
                self.assertEqual(self._quota(case.ledger), before)
                self.assertEqual(pager._owned_spill_leases, {})
                self.assertEqual(self._paths(case), paths)
                self.assertEqual(self._cursor(children), cursors)
                self.assertEqual(self._prefix_state(pager, originals), prefix)
                self.assertFalse(pager.directory.exists())
                self._assert_bits(children, sources, 3)
            finally:
                for pool in revoked:
                    with case.ledger._transaction() as db:
                        db.execute("INSERT OR IGNORE INTO drive_access VALUES(?,?)", (owner, pool))
            self.assertTrue(self._append(pager, children, sources))
            self._assert_bits(children, sources, 5)

    def test_same_inode_tamper_after_native_commit_never_publishes_either_cursor(self):
        case, pager, unit = self._fixture("selected-shared-commit-tamper", 4)
        with pager.activate():
            originals, children, sources = self._shared(case, pager, unit)
            before, prefix = self._quota(case.ledger), self._prefix_state(pager, originals)
            paths, cursors = self._paths(case), self._cursor(children)
            original_ids = {identifier for seq in originals for identifier in seq.pages}
            cancel = pager.check_cancelled
            tampered = []

            def after_commit():
                cancel()
                if tampered:
                    return
                for identifier, page in pager._pages.items():
                    backing = page.backing
                    if identifier in original_ids or page.path is not None or not backing.finished or not backing.quota.allocated:
                        continue
                    fd = os.open(backing.receipt.path, os.O_RDWR | os.O_NOFOLLOW)
                    try:
                        previous = os.pread(fd, 1, 0)
                        self.assertEqual(os.pwrite(fd, bytes((previous[0] ^ 1,)), 0), 1)
                        os.fsync(fd)
                        tampered.append(backing.receipt.path)
                    finally:
                        os.close(fd)
                    return

            with patch.object(pager, "check_cancelled", new=after_commit), \
                    self.assertRaisesRegex(ValueError, "exact source bytes"):
                self._append(pager, children, sources)
            self.assertEqual(len(tampered), 1)
            self.assertEqual(self._quota(case.ledger), before)
            self.assertEqual(self._prefix_state(pager, originals), prefix)
            self.assertEqual(self._cursor(children), cursors)
            self.assertEqual(self._paths(case), paths)
            self.assertEqual(pager._owned_spill_leases, {})
            self.assertTrue(self._append(pager, children, sources))
            self._assert_bits(children, sources, 5)

    def test_second_reservation_cannot_fall_back_after_selected_roots_are_cleared(self):
        case, pager, unit = self._fixture("selected-shared-roots-cleared", 4)
        with pager.activate():
            originals, children, sources = self._shared(case, pager, unit)
            before, prefix = self._quota(case.ledger), self._prefix_state(pager, originals)
            paths, cursors = self._paths(case), self._cursor(children)
            policy = pager.resource_policy
            allocate = policy.allocate_spill_file
            pool = policy.device_resources._drive_pool
            calls = []

            def retune(*args, **kwargs):
                calls.append(True)
                if len(calls) == 1: return allocate(*args, **kwargs)
                with patch.dict(pool.settings, {"storageDirectories": []}):
                    self.assertIsNone(allocate(*args, **kwargs))
                    return None

            with patch.object(policy, "allocate_spill_file", new=retune), \
                    patch.object(policy, "reserve_spill", side_effect=AssertionError("unexpected local spill")), \
                    patch.object(pager, "_write_spill_page", side_effect=AssertionError("opened before both placements")), \
                    self.assertRaises(NeuralStateResourcePause):
                self._append(pager, children, sources)
            self.assertEqual(len(calls), 2)
            self.assertEqual(self._quota(case.ledger), before)
            self.assertEqual(self._prefix_state(pager, originals), prefix)
            self.assertEqual(self._cursor(children), cursors)
            self.assertEqual(self._paths(case), paths)
            self.assertFalse(pager.directory.exists())
            self.assertTrue(self._append(pager, children, sources))
            self._assert_bits(children, sources, 5)

    def test_final_selected_snapshot_checks_every_paid_lease_after_a_retune(self):
        case, pager, unit = self._fixture("selected-shared-final-snapshot", 4)
        with pager.activate():
            originals, children, sources = self._shared(case, pager, unit)
            before, prefix = self._quota(case.ledger), self._prefix_state(pager, originals)
            cursors, paths = self._cursor(children), self._paths(case)
            policy = pager.resource_policy
            pool = policy.device_resources._drive_pool
            snapshot = pool.fixed_extent_snapshot
            source_pool = pager._pages[originals[0].pages[0]].quota_lease.grant["pool_id"]
            counts = []

            @contextmanager
            def retuned(extents):
                counts.append(len(extents))
                owner = policy.shared_resource_owner_id
                with case.ledger._transaction() as db:
                    original, = db.execute("SELECT signature FROM drive_limits WHERE owner=? AND pool_id=?",
                        (owner, source_pool)).fetchone()
                    db.execute("UPDATE drive_limits SET signature=? WHERE owner=? AND pool_id=?",
                        ("fixture-retuned-allocation", owner, source_pool))
                try:
                    with snapshot(extents):
                        yield
                finally:
                    with case.ledger._transaction() as db:
                        db.execute("UPDATE drive_limits SET signature=? WHERE owner=? AND pool_id=?",
                            (original, owner, source_pool))

            with patch.object(pool, "fixed_extent_snapshot", new=retuned), \
                    self.assertRaisesRegex(NeuralStateResourcePause, "current selected-drive allocation"):
                self._append(pager, children, sources)
            self.assertEqual(counts, [4])
            self.assertEqual(self._quota(case.ledger), before)
            self.assertEqual(self._prefix_state(pager, originals), prefix)
            self.assertEqual(self._cursor(children), cursors)
            self.assertEqual(self._paths(case), paths)
            self.assertTrue(self._append(pager, children, sources))
            self._assert_bits(children, sources, 5)

    def test_ample_selected_headroom_declines_the_split_without_staging_any_leases(self):
        case, pager, unit = self._fixture("selected-shared-ample", 6)
        with pager.activate():
            originals, children, sources = self._shared(case, pager, unit)
            before, prefix = self._quota(case.ledger), self._prefix_state(pager, originals)
            cursors = self._cursor(children)
            with patch.object(case.ledger, "reserve_drive", side_effect=AssertionError("declined branch reserved a lease")):
                self.assertFalse(self._append(pager, children, sources))
            self.assertEqual(self._quota(case.ledger), before)
            self.assertEqual(self._prefix_state(pager, originals), prefix)
            self.assertEqual(self._cursor(children), cursors)

    @staticmethod
    def _attention(width, device):
        attention = CausalSelfAttention.__new__(CausalSelfAttention)
        torch.nn.Module.__init__(attention)
        attention.n_heads, attention.head_dim = 2, width // 2
        attention.dropout, attention.query_chunk_tokens, attention.key_chunk_tokens = 0.0, 2, 5
        attention.qkv, attention.output, attention.rotary = (
            shared_fixture._KnownQKV(), torch.nn.Identity(), RotaryEmbedding(attention.head_dim, 16))
        return attention.eval().to(device)

    def _compare_causal(self, device):
        rng = torch.random.get_rng_state().clone()
        mps_rng = torch.mps.get_rng_state() if device == "mps" else None
        results, transfers = [], []
        for shared, units in ((True, 4), (False, 6)):
            case, pager, unit = self._fixture(f"selected-causal-{device}-{units}", units, device=device)
            width = unit // 32  # B2, H2, 1024-byte rows at the measured 4 KiB unit.
            hidden = (torch.arange(2 * 5 * width, dtype=torch.float32).reshape(2, 5, width) / 4096 - 0.5).to(device)
            attention = self._attention(width, device)
            with pager.activate():
                prefix, parent = attention.forward_cached(hidden[:, :3])
                self.addCleanup(parent.close)
                child = _AttentionInferenceCache(parent.key.fork(), parent.value.fork())
                self.addCleanup(child.close)
                with (self._observe_transfers(pager) if device == "mps" else nullcontext(None)) as trace:
                    output, same = attention.forward_cached(hidden[:, 3:], child)
                self.assertIs(same, child)
                self.assertEqual(pager.status()["peakSpillBytes"], units * unit)
                self.assertFalse(pager.directory.exists())
                self.assertEqual((parent.key.length, parent.value.length), (3, 3))
                for original, seq in zip((parent.key, parent.value), (child.key, child.value)):
                    self.assertEqual(tuple(seq.ends), (3, 5) if shared else (5,))
                    self.assertEqual(seq.pages[0] == original.pages[0], shared)
                    for identifier in seq.pages:
                        self.assertIs(type(pager._pages[identifier].quota_lease), PlacedSpillLease)
                views = [prefix, output]
                for seq in (child.key, child.value):
                    for start, end in ((0, 5), (2, 4)):
                        views.append(seq.read(start, end, torch.device(device)))
                results.append([(tuple(view.shape), tuple(view.stride()), fixed_mps._raw(view)) for view in views])
                transfers.append(trace)
        for actual, expected in zip(*results):
            self.assertEqual(actual[:2], expected[:2])
            self.assertTrue(torch.equal(actual[2], expected[2]))
        self.assertEqual(transfers[0], transfers[1])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        if mps_rng is not None:
            self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))

    def test_actual_cpu_selected_causal_matches_larger_ordinary_split_pool(self):
        self._compare_causal("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires real MPS")
    def test_actual_mps_selected_causal_matches_larger_ordinary_split_pool(self):
        self._compare_causal("mps")


if __name__ == "__main__":
    unittest.main()
