"""Shared cold K/V suffix publication with real files/SQLite; no full brain."""
from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omni_core import AdaptiveBrain, OmniDecoder
from omni_core import exact_prefix_reuse
from omni_core.execution_state_codec import ExecutionStateReader, ExecutionStateWriter
from omni_core.model import CausalSelfAttention, RotaryEmbedding, _AttentionInferenceCache
from omni_core.offload import MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.paged_read_session import ReadSession
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionCancelled, WorkingAttentionPager


def _forbid_brain(*_args, **_kwargs):
    raise AssertionError("fixture must not construct a brain or decoder")


def _raw(tensor):
    return tensor.contiguous().view(torch.int32)


def _time_major(tensor):
    return tensor.movedim(-2, 0).contiguous().view(torch.uint8).numpy().tobytes()


class _KnownQKV(torch.nn.Module):
    def forward(self, hidden):
        return torch.cat((hidden, hidden * 0.125, hidden * -0.25), dim=-1)


@unittest.skipUnless(os.name == "posix" and sys.implementation.name == "cpython" and not hasattr(sys, "monitoring")
    and all(hasattr(os, name) for name in ("pread", "pwrite", "statvfs")),
    "the ordinary native pager lane requires real positional filesystem I/O")
class SharedColdKVAppendCases(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.no_grad())
        self.enterContext(patch.object(AdaptiveBrain, "__init__", side_effect=_forbid_brain))
        self.enterContext(patch.object(OmniDecoder, "__init__", side_effect=_forbid_brain))
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="shared-cold-kv-fixture-"))).resolve()
        self.unit = max(4096, int(os.statvfs(self.root).f_frsize))
        if self.unit > 65536 or self.unit % 32:
            self.skipTest("fixture requires an allocation unit divisible into float32/rotary rows")
        self.width = self.unit // 16

    def _pager(self, name, units):
        root = self.root / name
        root.mkdir()
        ledger = SharedResourceLedger(root / "quota.sqlite")
        cap = units * self.unit
        policy = ResourcePolicy(root, execution_device="cpu", shared_ledger=ledger,
            shared_storage_pool_bytes=cap, shared_resource_owner_id=name)
        pager = WorkingAttentionPager(root / "pages", resource_policy=policy,
            resident_budget_bytes=0, scratch_budget_bytes=cap, device_tile_budget_bytes=MIB,
            page_tokens=5)
        self.addCleanup(self._assert_drained, pager, ledger)
        self.addCleanup(pager.close)
        return pager, ledger

    @staticmethod
    def _rows(ledger):
        with ledger._transaction() as db:
            return db.execute("SELECT token,state,bytes,identity,path,held FROM leases "
                "WHERE kind='spill' ORDER BY token").fetchall()

    def _assert_drained(self, pager, ledger):
        self.assertEqual(self._rows(ledger), [])
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertEqual(pager.status()["logicalSpillBytes"], 0)

    def _inputs(self):
        # Distinct token and channel bits, including -0, subnormal, and NaN.
        words = torch.tensor([0, -0x80000000, 1, 0x7FC01234, 0x3F012345, -0x400001, -0x7FFFFF,
            0x3E400000], dtype=torch.int32)
        indices = (torch.arange(self.width)[None, :] + torch.arange(5)[:, None]) % len(words)
        bits = words[indices].reshape(1, 1, 5, self.width)
        return bits.view(torch.float32), bits.roll(3, dims=-1).flip(-2).view(torch.float32)

    def _shared_pair(self, pager, ledger, sources):
        originals, children = [], []
        for source in sources:
            seq = pager.sequence(source[..., :3, :], _fixed_tail=True)
            self.addCleanup(seq.close)
            originals.append(seq)
        for seq in originals:
            child = seq.fork()
            self.addCleanup(child.close)
            children.append(child)
            (identifier,) = seq.pages
            page = pager._pages[identifier]
            self.assertEqual(page.references, 2)
            self.assertIsNone(page.tensor)
            self.assertEqual(page.path.stat().st_blocks * 512, self.unit)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 2 * self.unit)
        return tuple(originals), tuple(children)

    @staticmethod
    def _cursor(seq):
        return tuple(seq.pages), tuple(seq.ends), seq.shape

    @staticmethod
    def _prefix_backing(pager, pair):
        result = []
        for seq in pair:
            page = pager._pages[seq.pages[0]]
            info = page.path.stat()
            result.append((page, (info.st_dev, info.st_ino), page.quota_lease, page.path.read_bytes(), page.digest))
        return tuple(result)

    def _assert_values(self, pair, sources, length):
        for seq, source in zip(pair, sources):
            self.assertEqual(seq.length, length)
            self.assertTrue(torch.equal(_raw(seq.read(0, length, torch.device("cpu"))), _raw(source[..., :length, :])))

    def _append(self, pager, pair, sources):
        return pager.append_shared_kv_pair(*pair, *(source[..., 3:, :] for source in sources))

    def test_paired_growth_keeps_both_shared_prefixes_and_pays_only_for_suffixes(self):
        pager, ledger = self._pager("shared-direct", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        original_cursors = tuple(self._cursor(seq) for seq in originals)
        original_backing = self._prefix_backing(pager, originals)
        original_rows = self._rows(ledger)
        rng = torch.random.get_rng_state().clone()

        self.assertTrue(self._append(pager, children, sources))
        self.assertEqual(tuple(self._cursor(seq) for seq in originals), original_cursors)
        self.assertEqual(self._prefix_backing(pager, originals), original_backing)
        self._assert_values(originals, sources, 3)
        self._assert_values(children, sources, 5)
        for original, child, source in zip(originals, children, sources):
            self.assertEqual((tuple(child.ends), len(child.pages)), ((3, 5), 2))
            self.assertEqual(child.pages[0], original.pages[0])
            self.assertEqual(pager._pages[child.pages[0]].references, 2)
            suffix = pager._pages[child.pages[1]]
            payload = _time_major(source[..., 3:, :])
            self.assertEqual((suffix.size, suffix.digest), (len(payload), sha256(payload).hexdigest()))
            self.assertEqual(suffix.path.stat().st_blocks * 512, self.unit)
            # One cross-boundary read catches a wrong second extent offset.
            self.assertTrue(torch.equal(_raw(child.read(2, 4, torch.device("cpu"))), _raw(source[..., 2:4, :])))
        self.assertEqual(len(self._rows(ledger)), 4)
        self.assertTrue(set(original_rows).issubset(self._rows(ledger)))
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 4 * self.unit)
        self.assertEqual(pager.status()["peakSpillBytes"], 4 * self.unit)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

        for seq in children: seq.close()
        self.assertEqual(self._rows(ledger), original_rows)
        self._assert_values(originals, sources, 3)

    def test_stop_with_both_real_suffix_files_never_publishes_either_cursor(self):
        pager, ledger = self._pager("shared-late-stop", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        backing = self._prefix_backing(pager, originals)
        old_ids = set(pager._pages)
        cursors = tuple(self._cursor(seq) for seq in (*originals, *children))
        charges = self._rows(ledger)
        expected_suffix = {sha256(_time_major(source[..., 3:, :])).hexdigest() for source in sources}
        stop = WorkingAttentionCancelled("stop after both new suffix files received their bytes")
        check = pager.check_cancelled
        observed = []

        def stop_after_staging():
            check()
            staged = tuple(page for identifier, page in pager._pages.items() if identifier not in old_ids)
            if not observed and len(staged) == 2 and all(page.path is not None for page in staged):
                self.assertEqual({page.digest for page in staged}, expected_suffix)
                self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)
                self.assertEqual(len(self._rows(ledger)), 4)
                observed.extend(page.path for page in staged)
                raise stop

        with patch.object(pager, "check_cancelled", new=stop_after_staging), \
                self.assertRaises(WorkingAttentionCancelled) as caught:
            self._append(pager, children, sources)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(observed), 2)
        self.assertFalse(any(path.exists() for path in observed))
        self.assertEqual(set(pager._pages), old_ids)
        self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)
        self.assertEqual(self._prefix_backing(pager, originals), backing)
        self.assertEqual(self._rows(ledger), charges)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 2 * self.unit)
        self._assert_values(children, sources, 3)
        self.assertTrue(self._append(pager, children, sources))
        self._assert_values(children, sources, 5)
        self._assert_values(originals, sources, 3)

    def test_full_pool_reclaims_unpublished_cold_suffixes_before_retrying(self):
        pager, ledger = self._pager("cold-suffix-reclaim", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        cursors = tuple(self._cursor(seq) for seq in (*originals, *children))
        backing = self._prefix_backing(pager, originals)
        old_ids = set(pager._pages)
        stop = WorkingAttentionCancelled("Stop after both unpublished cold suffixes were staged")
        cleanup = OSError("original cold suffix retirement refused")
        check, retire = pager.check_cancelled, pager._retire_page_backing
        orphans = {}

        def cancel_after_staging():
            check()
            if orphans:
                return
            staged = {key: page for key, page in pager._pages.items()
                if key not in old_ids and page.path is not None}
            if len(staged) == 2:
                orphans.update((key, page.path) for key, page in staged.items())
                raise stop

        def refuse_retirement(page):
            if page.identifier in orphans:
                raise cleanup
            return retire(page)

        with patch.object(pager, "check_cancelled", new=cancel_after_staging), \
                patch.object(pager, "_retire_page_backing", new=refuse_retirement), \
                self.assertRaises(WorkingAttentionCancelled) as interrupted:
            self._append(pager, children, sources)
        self.assertIs(interrupted.exception, stop)
        self.assertEqual(len(orphans), 2)
        self.assertEqual(set(pager._pages), old_ids | orphans.keys())
        self.assertTrue(all(path.is_file() for path in orphans.values()))
        self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 4 * self.unit)
        for identifier in orphans:
            with self.assertRaisesRegex(ValueError, "cannot retain"):
                pager.retain_page(identifier)

        # A RAM-only Best Work trial has no authority to reclaim these files
        # and retains the original spill-pool admission failure.
        trial = object.__new__(exact_prefix_reuse.ExactPrefixRequest)
        trial._ram_only = True
        active = exact_prefix_reuse._REQUEST.set(trial)
        try:
            with self.assertRaisesRegex(NeuralStateResourcePause, "spill pool is full"):
                pager._admit_write(self.unit)
        finally:
            exact_prefix_reuse._REQUEST.reset(active)
        self.assertTrue(all(path.is_file() for path in orphans.values()))
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 4 * self.unit)

        retry_stop = WorkingAttentionCancelled("Stop during the original orphan retirement retry")
        def stop_retry(page):
            if page.identifier in orphans:
                raise retry_stop
            return retire(page)
        with patch.object(pager, "_retire_page_backing", new=stop_retry), \
                self.assertRaises(WorkingAttentionCancelled) as retry:
            self._append(pager, children, sources)
        self.assertIs(retry.exception, retry_stop)
        self.assertTrue(all(path.is_file() for path in orphans.values()))
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 4 * self.unit)
        self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)

        # Even if a same-thread callback changes both current mirrors to
        # another paid backing, the original unpublished records are the
        # only authority for the pressure retry.
        rebound = []
        def rebind_after_eligibility():
            check()
            if not pager._cold_reclaim_active or rebound:
                return
            live = pager._pages[originals[0].pages[0]]
            for identifier in orphans:
                page = pager._pages[identifier]
                rebound.append((page, page.path, page.backing, page.quota_lease))
                page.path, page.backing, page.quota_lease = live.path, live.backing, live.quota_lease
        try:
            with patch.object(pager, "check_cancelled", new=rebind_after_eligibility), \
                    self.assertRaisesRegex(NeuralStateResourcePause, "spill pool is full"):
                self._append(pager, children, sources)
        finally:
            for page, path, owned, lease in rebound:
                page.path, page.backing, page.quota_lease = path, owned, lease
        self.assertEqual(len(rebound), 2)
        self.assertEqual(self._prefix_backing(pager, originals), backing)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 4 * self.unit)

        self.assertTrue(self._append(pager, children, sources))
        self.assertTrue(all(not path.exists() for path in orphans.values()))
        self.assertTrue(orphans.keys().isdisjoint(pager._pages))
        # The exception's older cleanup holder can acknowledge afterward.
        # It must not touch the new suffixes or spend the released charge again.
        interrupted.exception.activity_retirement_owner.close()
        self.assertEqual(self._prefix_backing(pager, originals), backing)
        self.assertEqual(tuple(self._cursor(seq) for seq in originals), cursors[:2])
        self._assert_values(originals, sources, 3)
        self._assert_values(children, sources, 5)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 4 * self.unit)

    def test_owned_split_tail_promotes_to_one_hot_page_without_changing_logical_bytes(self):
        pager, ledger = self._pager("live-cold-compaction", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        self.assertTrue(self._append(pager, children, sources))
        prior_files = [tuple(pager._pages[key].path for key in seq.pages) for seq in children]
        pager.resident_budget_bytes = 4 * self.unit
        self.assertFalse(children[0]._compact_owned_split_tail(0))  # A sibling still owns the prefix.
        for seq in originals: seq.close()
        first = children[0]
        shape = first.shape
        with closing(first._logical_page_groups()) as active:
            self.assertEqual(next(active), (0, 5, None))
            self.assertFalse(first._compact_owned_split_tail(0))
        with ReadSession((), activity_pagers=(pager,)):
            self.assertFalse(first._compact_owned_split_tail(0))
            self._assert_values((first,), sources, 5)
            self.assertFalse(first._compact_owned_split_tail(0))
        self.assertTrue(first._compact_owned_split_tail(0))
        self.assertEqual(first.shape, shape)
        self.assertEqual(tuple(first.ends), (5,))
        self.assertEqual(len(first.pages), 1)
        self.assertIsNotNone(pager._pages[first.pages[0]].tensor)
        self.assertFalse(any(path.exists() for path in prior_files[0]))
        self._assert_values(children, sources, 5)

        second = children[1]
        second.append(sources[1][..., :1, :])  # Ordinary next append runs the same rebuild.
        self.assertEqual(tuple(second.ends), (5, 6))
        cpu = torch.device("cpu")
        self.assertTrue(torch.equal(_raw(second.read(0, 6, cpu)), _raw(torch.cat(
            (sources[1], sources[1][..., :1, :]), dim=-2))))
        self.assertFalse(any(path.exists() for path in prior_files[1]))
        self.assertEqual(self._rows(ledger), [])
        self.assertEqual(pager.status()["logicalSpillBytes"], 0)

    def test_compaction_stop_before_publish_preserves_owned_files_and_live_cursor(self):
        pager, ledger = self._pager("live-cold-compaction-stop", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        self.assertTrue(self._append(pager, children, sources))
        for seq in originals: seq.close()
        pager.resident_budget_bytes = 4 * self.unit
        active = children[0]
        cursor, charges = self._cursor(active), self._rows(ledger)
        original_ids = set(pager._pages)
        stop = WorkingAttentionCancelled("Stop after staged compact bytes")
        original_check, original_save = pager.check_cancelled, pager.save_page
        staged = []

        def save(*args, **kwargs):
            identifier = original_save(*args, **kwargs)
            staged.append(identifier)
            return identifier

        def check():
            original_check()
            if staged: raise stop

        with patch.object(pager, "save_page", new=save), patch.object(pager, "check_cancelled", new=check), \
                self.assertRaises(WorkingAttentionCancelled) as caught:
            active._compact_owned_split_tail(0)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(staged), 1)
        self.assertEqual(set(pager._pages), original_ids)
        self.assertEqual(self._cursor(active), cursor)
        self.assertEqual(self._rows(ledger), charges)
        self._assert_values(children, sources, 5)

    def test_failed_compaction_release_keeps_exact_new_cursor_and_old_custody(self):
        pager, ledger = self._pager("live-cold-compaction-retry", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        self.assertTrue(self._append(pager, children, sources))
        for seq in originals: seq.close()
        pager.resident_budget_bytes = 4 * self.unit
        first = children[0]
        old = tuple(first.pages)
        original_release = pager.release_page
        refusal = OSError("original extent retirement needs an acknowledged retry")

        def release(identifier):
            if identifier == old[1]: raise refusal
            return original_release(identifier)

        with patch.object(pager, "release_page", new=release), self.assertRaises(OSError) as caught:
            first._compact_owned_split_tail(0)
        self.assertIs(caught.exception, refusal)
        self.assertIs(refusal.retirement_owner, first)
        self.assertEqual(first._unretired_staged, [old[1]])
        self.assertNotIn(old[0], pager._pages)
        self.assertIn(old[1], pager._pages)
        self.assertEqual(len(self._rows(ledger)), 3)
        self._assert_values(children, sources, 5)
        first.close()
        self.assertNotIn(old[1], pager._pages)
        self.assertEqual(len(self._rows(ledger)), 2)
        self._assert_values((children[1],), (sources[1],), 5)

    def test_pair_refuses_smaller_pool_without_spending_the_shared_prefix(self):
        pager, ledger = self._pager("shared-too-small", 3)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        charges = self._rows(ledger)
        cursors = tuple(self._cursor(seq) for seq in (*originals, *children))
        old_ids = set(pager._pages)
        try:
            self.assertFalse(self._append(pager, children, sources))
        except NeuralStateResourcePause:
            pass  # Same outcome whether preflight declines or actual admission refuses.
        self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)
        self.assertEqual(set(pager._pages), old_ids)
        self.assertEqual(self._rows(ledger), charges)
        self._assert_values(children, sources, 3)

    def test_cold_arena_rebuild_preserves_live_shared_pages_and_cursors(self):
        pager, ledger = self._pager("sparse-cold-arena", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        cursors = tuple(self._cursor(seq) for seq in (*originals, *children))
        backing = self._prefix_backing(pager, originals)
        charges = self._rows(ledger)
        retired = pager.save_page(torch.ones(1, 1, 1, self.width), retained_context=True)
        # Reproduce a tombstoned table without hundreds of irrelevant disk
        # allocations. Retirement below still unlinks a real charged page.
        pages = pager._pages
        for slot in range(512):
            pages[slot] = None
        for slot in range(512):
            del pages[slot]
        before = pages.__sizeof__()

        pager.release_page(retired)

        self.assertLess(pager._pages.__sizeof__(), before // 8)
        self.assertEqual(set(pager._pages), {identifier for seq in originals for identifier in seq.pages})
        self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)
        self.assertEqual(self._prefix_backing(pager, originals), backing)
        self.assertEqual(self._rows(ledger), charges)
        self._assert_values(originals, sources, 3)
        self._assert_values(children, sources, 3)

    def test_partial_page_and_mixed_fork_custody_leave_the_original_route_available(self):
        pager, ledger = self._pager("shared-declines", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        quota = self._rows(ledger)
        cursors = tuple(self._cursor(seq) for seq in children)
        original_files = self._prefix_backing(pager, children)
        with patch.object(pager, "save_page", side_effect=AssertionError("declined branch must not stage a page")):
            self.assertFalse(pager.append_shared_kv_pair(*children, *(source[..., 3:4, :] for source in sources)))
            originals[1].close()
            self.assertEqual(tuple(pager._pages[seq.pages[-1]].references for seq in children), (2, 1))
            self.assertFalse(self._append(pager, children, sources))
        self.assertEqual(tuple(self._cursor(seq) for seq in children), cursors)
        self.assertEqual(self._prefix_backing(pager, children), original_files)
        self.assertEqual(self._rows(ledger), quota)
        self._assert_values(children, sources, 3)

    def test_second_suffix_materialization_failure_retires_only_unpublished_work(self):
        pager, ledger = self._pager("shared-second-error", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        charges = self._rows(ledger)
        old_ids = set(pager._pages)
        cursors = tuple(self._cursor(seq) for seq in (*originals, *children))
        backing = self._prefix_backing(pager, originals)
        reserve = pager._reserve_page_spill
        fault = OSError("real suffix fixture declined the second spill before its reservation")
        calls, first_pages = [], []

        def decline_second(*args, **kwargs):
            calls.append(True)
            if len(calls) == 2:
                self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)
                self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 3 * self.unit)
                (page,) = (page for identifier, page in pager._pages.items()
                    if identifier not in old_ids and page.path is not None)
                self.assertTrue(page.path.exists())
                first_pages.append(page.path)
                raise fault
            return reserve(*args, **kwargs)

        with patch.object(pager, "_reserve_page_spill", new=decline_second), self.assertRaises(OSError) as caught:
            self._append(pager, children, sources)
        self.assertIs(caught.exception, fault)
        self.assertEqual(len(first_pages), 1)
        self.assertFalse(first_pages[0].exists())
        self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)
        self.assertEqual(set(pager._pages), old_ids)
        self.assertEqual(self._rows(ledger), charges)
        self.assertEqual(self._prefix_backing(pager, originals), backing)
        self.assertTrue(self._append(pager, children, sources))
        self._assert_values(children, sources, 5)

    def test_second_cursor_publication_failure_unwinds_both_logical_shapes(self):
        pager, ledger = self._pager("shared-second-publish-error", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        charges, backing = self._rows(ledger), self._prefix_backing(pager, originals)
        old_ids = set(pager._pages)
        fault = MemoryError("one-shot failure at the second cursor's end-list publication")
        published = []
        case = self

        class FailOnce(list):
            def append(self, value):
                super().append(value)
                if not published:
                    # The first logical cursor and the second end slot really
                    # changed before this fixture interruption.
                    case.assertEqual(children[0].length, 5)
                    case.assertEqual((value, len(children[1].pages)), (5, 2))
                    published.append(True)
                    raise fault

        children[1].ends = FailOnce(children[1].ends)
        cursors = tuple(self._cursor(seq) for seq in (*originals, *children))
        flags = tuple((seq._page_tokens, seq._has_split_layout) for seq in children)
        with self.assertRaises(MemoryError) as caught:
            self._append(pager, children, sources)
        self.assertIs(caught.exception, fault)
        self.assertEqual(published, [True])
        self.assertEqual(tuple(self._cursor(seq) for seq in (*originals, *children)), cursors)
        self.assertEqual(tuple((seq._page_tokens, seq._has_split_layout) for seq in children), flags)
        self.assertEqual(set(pager._pages), old_ids)
        self.assertEqual(self._rows(ledger), charges)
        self.assertEqual(self._prefix_backing(pager, originals), backing)
        self._assert_values(children, sources, 3)
        self.assertTrue(self._append(pager, children, sources))
        self._assert_values(children, sources, 5)

    def test_execution_resume_encodes_the_existing_merged_page_geometry(self):
        pager, ledger = self._pager("shared-resume-source", 4)
        resumed, resumed_ledger = self._pager("shared-resume-target", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        quota, backing = self._rows(ledger), self._prefix_backing(pager, originals)
        self.assertTrue(self._append(pager, children, sources))
        for seq in children: self.assertEqual(tuple(seq.ends), (3, 5))

        directory = self.root / "execution-image"
        directory.mkdir()
        writer = ExecutionStateWriter(directory)
        record = writer.encode(_AttentionInferenceCache(*children))
        self.assertEqual(record["kind"], "attention-cache")
        self.assertEqual(record["fields"]["kind"], "map")
        fields = dict(record["fields"]["entries"])
        self.assertEqual(set(fields), {"key", "value"})
        for item in fields.values():
            self.assertEqual(set(item), {"kind", "shape", "axis", "ends", "pageTokens", "pages"})
            self.assertEqual((item["kind"], item["ends"], item["pageTokens"], len(item["pages"])),
                ("paged-sequence", [5], 5, 1))
            self.assertEqual(writer.files[item["pages"][0]["file"]]["shape"], [5, 1, 1, self.width])
        reader = ExecutionStateReader(directory, writer.files, pager=resumed, device="cpu")
        self.addCleanup(reader.close)
        restored = reader.decode(record)
        self.assertIs(type(restored), _AttentionInferenceCache)
        for seq in (restored.key, restored.value):
            self.assertEqual((tuple(seq.ends), len(seq.pages)), ((5,), 1))
        self._assert_values((restored.key, restored.value), sources, 5)
        self.assertEqual(resumed_ledger.status()["physicalSpillUsageBytes"], 4 * self.unit)
        self.assertEqual(self._prefix_backing(pager, originals), backing)
        self.assertTrue(set(quota).issubset(self._rows(ledger)))
        self._assert_values(originals, sources, 3)

    def test_abundant_local_and_shared_pool_leave_ordinary_copy_selected(self):
        pager, ledger = self._pager("shared-live-pool", 6)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        before = tuple(self._cursor(seq) for seq in children)
        self.assertFalse(self._append(pager, children, sources))
        self.assertEqual(tuple(self._cursor(seq) for seq in children), before)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 2*self.unit)
        policy = pager.resource_policy
        policy.configure_shared_resources(owner_id=policy.shared_resource_owner_id, storage_pool_bytes=4*self.unit)
        self.assertEqual(pager.scratch_budget_bytes, 6*self.unit)
        self.assertTrue(self._append(pager, children, sources))
        self._assert_values(originals, sources, 3)
        self._assert_values(children, sources, 5)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 4*self.unit)

    def test_other_portable_codecs_stream_the_same_logical_time_major_page(self):
        from omni_core.persistent_prefix_reuse import _encode_value
        from omni_core.ultra_working_state import _encode

        pager, ledger = self._pager("shared-portable-codecs", 4)
        sources = self._inputs()
        originals, children = self._shared_pair(pager, ledger, sources)
        self.assertTrue(self._append(pager, children, sources))
        for cursor, source in zip(children, sources):
            tag, persisted = _encode_value(cursor, pager, 2048)
            self.assertEqual(tag, "sequence")
            expected = source.movedim(-2, 0).contiguous()
            payload = expected.view(torch.uint8).numpy().tobytes()
            for record in (persisted, _encode(cursor, 2048)):
                self.assertEqual(record["ends"], (5,))
                self.assertEqual(len(record["pages"]), 1)
                page = record["pages"][0]
                self.assertEqual(page["shape"], tuple(expected.shape))
                self.assertEqual(b"".join(page["data"]._chunks(2048)), payload)
        self._assert_values(originals, sources, 3)

    def _attention(self):
        attention = CausalSelfAttention.__new__(CausalSelfAttention)
        torch.nn.Module.__init__(attention)
        attention.n_heads, attention.head_dim = 1, self.width
        attention.dropout, attention.query_chunk_tokens, attention.key_chunk_tokens = 0.0, 2, 4
        attention.qkv = _KnownQKV()
        attention.output, attention.rotary = torch.nn.Identity(), RotaryEmbedding(self.width, 16)
        return attention.eval()

    def test_actual_causal_fork_matches_larger_ordinary_pool(self):
        hidden = torch.arange(5 * self.width, dtype=torch.float32).reshape(1, 5, self.width) / 4096 - 0.5
        rng = torch.random.get_rng_state().clone()
        results = []
        for fixed, units, label in ((True, 4, "fork-causal-fixed"), (False, 6, "fork-causal-raw")):
            pager, ledger = self._pager(label, units)
            attn = self._attention()

            def exercise():
                with pager.activate():
                    prefix, original = attn.forward_cached(hidden[:, :3])
                    self.addCleanup(original.close)
                    child = _AttentionInferenceCache(original.key.fork(), original.value.fork())
                    self.addCleanup(child.close)
                    self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 2 * self.unit)
                    prior = tuple(seq.read(0, 3, torch.device("cpu")) for seq in (original.key, original.value))
                    continued, returned = attn.forward_cached(hidden[:, 3:], child)
                    self.assertIs(returned, child)
                    for source, old, new in zip(prior, (original.key, original.value), (child.key, child.value)):
                        self.assertEqual((old.length, new.length), (3, 5))
                        self.assertTrue(torch.equal(_raw(old.read(0, 3, torch.device("cpu"))), _raw(source)))
                        if fixed:
                            self.assertEqual((tuple(new.ends), new.pages[0]), ((3, 5), old.pages[0]))
                        else:
                            self.assertEqual((tuple(new.ends), len(new.pages)), ((5,), 1))
                    data = tuple(seq.read(0, 5, torch.device("cpu")) for seq in (child.key, child.value))
                    return prefix, continued, *data

            if fixed:
                results.append(exercise())
            else:
                with patch.object(pager, "_supports_fixed_kv_tail", return_value=False), \
                        patch.object(pager, "append_shared_kv_pair", return_value=False):
                    results.append(exercise())
            self.assertEqual(pager.status()["peakSpillBytes"], units * self.unit)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        for actual, expected in zip(*results):
            self.assertTrue(torch.equal(_raw(actual), _raw(expected)))


if __name__ == "__main__": unittest.main()
