"""Direct CPU/Metal decode attention with actual cold pages and SQLite RAM custody."""
from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omni_core import cold_kv_pair as P, jsonl_span_runtime as J, offload as O, working_attention_paging as W
from omni_core.shared_resource_ledger import SharedResourceLedger


@contextmanager
def owned(fixed=False, device="cpu", *, selected=False, page_tokens=64, length=128, heads=2, width=32,
          split_tail=False, spill_budget_bytes=4 * O.MIB, tile_budget_bytes=8 * O.MIB):
    with TemporaryDirectory(prefix="cold-decode-kv-pair-test-") as temporary:
        root = Path(temporary).resolve()
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        settings = {"version": 1, "allocations": [
            {"deviceId": "ram:system", "enabled": True, "mode": "auto", "percent": 100, "autoIncrease": False},
            {"deviceId": "mps:0", "enabled": True, "mode": "manual", "percent": 90, "autoIncrease": False}],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []} if device == "mps" else None
        if selected:
            drive, backing = root / "selected", root / "selected" / ".omni-spill-paired-kv-fixture"
            backing.mkdir(parents=True)
            selected_stat, backing_stat = drive.stat(), backing.stat()
            with ledger._transaction() as db:
                db.execute("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)",
                    ("paired-kv-fixture", str(drive), str(backing), str(selected_stat.st_dev), str(selected_stat.st_ino),
                     str(backing_stat.st_dev), str(backing_stat.st_ino), "paired-kv-fixture-volume", 100))
                db.execute("INSERT INTO drive_access VALUES(?,?)", ("exact-paired-kv-test", "paired-kv-fixture"))
            settings["storageDirectories"] = [str(drive)]
            settings["allocations"].append({"deviceId": "storage:" + hashlib.sha256(str(drive).encode()).hexdigest()[:24],
                "enabled": True, "mode": "manual", "percent": 100, "autoIncrease": False})
        scratch, prefix = spill_budget_bytes, length
        if split_tail:
            unit = max(4096, os.statvfs(root).f_frsize)
            per = heads * width * 4
            suffix = unit // math.gcd(unit, per)
            if length % page_tokens or page_tokens % suffix or suffix >= page_tokens:
                raise unittest.SkipTest("fixture cannot place a complete shared page in two aligned extents")
            prefix = length - suffix
            scratch = 2 * length * per  # only the two original suffixes fit
            fixed = True
        policy = O.ResourcePolicy(root, disk_reserve_bytes=0, shared_resource_owner_id="exact-paired-kv-test",
            shared_ledger=ledger, shared_storage_pool_bytes=max(8 * O.MIB, spill_budget_bytes),
            execution_device=device, device_resource_settings=settings)
        pager = W.WorkingAttentionPager(root / "pages", resident_budget_bytes=0, scratch_budget_bytes=scratch,
            device_tile_budget_bytes=tile_budget_bytes, resource_policy=policy, page_tokens=page_tokens, compute_device=torch.device(device))
        g = torch.Generator().manual_seed(3529)
        k = v = None
        parents = []
        try:
            if split_tail:
                key = torch.randn((1, heads, length, width), generator=g)
                value = torch.randn((1, heads, length, width), generator=g)
                for source in (key, value):
                    parents.append(pager.sequence(source[..., :prefix, :], _fixed_tail=True))
                k = parents[0].fork()
                v = parents[1].fork()
                assert pager.append_shared_kv_pair(k, v, key[..., prefix:, :], value[..., prefix:, :])
                del key, value, source
            else:
                k = pager.sequence(torch.randn((1, heads, length, width), generator=g), _fixed_tail=fixed)
                v = pager.sequence(torch.randn((1, heads, length, width), generator=g), _fixed_tail=fixed)
            q = torch.randn((1, heads, 1, width), generator=g).to(device=device)
            yield pager, ledger, (q, k, v, length - 1, 1, 64, 0.0, 914, pager, True)
        finally:
            if k is not None:
                k.close()
            if v is not None:
                v.close()
            for parent in parents:
                parent.close()
            pager.close()
            with ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0


def bits(values):
    return tuple(value.detach().cpu().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes() for value in values)


@contextmanager
def owned_resident_tail(cold=7, tails=1, *, device="cpu", selected=False, final_tokens=16):
    # Actual ordinary append after host-budget recovery; older pages retain
    # their original spills and the newly appended fragments remain resident.
    with owned(page_tokens=16, length=cold * 16, heads=4, width=64, device=device, selected=selected) as (pager, ledger, args):
        query, key, value = args[:3]
        resident = 16 * (tails - 1) + final_tokens
        pager.resident_budget_bytes = 2 * resident * 4 * 64 * 4
        g = torch.Generator().manual_seed(573)
        for sequence in (key, value):
            sequence.append(torch.randn((1, 4, resident, 64), generator=g))
            assert [pager._pages[pid].tensor is not None for pid in sequence.pages] == [False] * cold + [True] * tails
        yield pager, ledger, (query, key, value)


@contextmanager
def owned_prefill_pair(device="cpu", *, selected=False):
    # A real continuation, not a decoder/brain: Q is the new query chunk and
    # the K/V cursors already contain the complete old+new causal frontier.
    heads, tokens = (8, 8) if selected else (4, 4)
    with owned(device=device, selected=selected, page_tokens=64, length=512, heads=heads, width=64,
               tile_budget_bytes=32 << 20) as (pager, ledger, original):
        query = torch.randn((1, heads, tokens, 64), generator=torch.Generator().manual_seed(4713)).to(device)
        key, value = original[1:3]
        assert W._tile_shape(query, 256, 256, False, pager) == (256, 256)
        yield pager, ledger, (query, key, value, 512 - tokens, 256, 256, 0., 914, pager, True)


@contextmanager
def deny_large_pair_in_native_ram_scope(ledger, amount):
    # Inject only a per-owner ceiling for this exact reserve call. Keep the
    # real ResourcePolicy, transaction and unpublished-denial handling.
    original, code = ledger._status, SharedResourceLedger.reserve.__code__
    denied = []
    def status(db, owner=None):
        result = original(db, owner)
        caller = sys._getframe(1)
        if caller.f_code is code and caller.f_locals.get("byte_count") == amount:
            denied.append(amount)
            return {**result, "ownerRamCeilingBytes": 0}
        return result
    with patch.object(ledger, "_status", status):
        yield denied


@contextmanager
def owned_smaller_prefill_pair(tile, device="cpu", *, selected=False, queries=None):
    heads, tokens, page, length = (8, 8, 64, 512) if selected else (4, 4, 16, 256)
    if queries is not None:
        tokens = queries
    budget = {32: 512 << 10, 64: 3 << 19, 128: 2 << 20}[tile] * (heads // 4)
    with owned(device=device, selected=selected, page_tokens=page, length=length, heads=heads, width=64,
               tile_budget_bytes=budget) as (pager, ledger, original):
        query = torch.randn((1, heads, tokens, 64), generator=torch.Generator().manual_seed(2145)).to(device)
        key, value = original[1:3]
        qk = W._tile_shape(query, 256, 256, False, pager)
        assert qk == (32 if tile == 32 else 64, tile), qk
        yield pager, ledger, page, (query, key, value, length - tokens, *qk, 0., 914, pager, True)


class ColdKVPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not P._qualified_runtime() or not J.initialize_at_worker_startup():
            raise unittest.SkipTest("qualified cold CPU pair runtime unavailable")

    @torch.no_grad()
    def test_paired_long_prefill_keeps_two_actual_query_tiles_and_owned_reads(self):
        places = (("cpu", 4, False), ("mps", 8, True)) if torch.backends.mps.is_available() else (("cpu", 4, False),)
        for device, heads, selected in places:
            with self.subTest(device=device), owned(device=device, selected=selected, heads=heads, width=64,
                    length=512, page_tokens=64, tile_budget_bytes=(heads << 20)) as (pager, ledger, original):
                _, key, value = original[:3]
                q = torch.randn((1, heads, 256, 64), generator=torch.Generator().manual_seed(1053)).to(device)
                qk = W._tile_shape(q, 256, 256, False, pager)
                self.assertEqual(qk, (128, 128))
                args = (q, key, value, 256, *qk, 0., 914, pager, True)
                frontier = tuple((s.length, tuple(s.pages), tuple(s.ends)) for s in (key, value))
                rng = torch.get_rng_state().clone()
                metal_rng = torch.mps.get_rng_state().clone() if selected else None
                budget = pager.device_tile_budget_bytes
                metrics = ("bytesRead", "pageReads", "bytesTransferred", "cancellationChecks")

                def run():
                    for page in pager._pages.values():
                        page.verified_stat = None
                    before = tuple(pager._metrics[name] for name in metrics)
                    tensors = W._attention_forward(*args)
                    return (bits(tensors), tuple((tensor.shape, tensor.stride(), tensor.dtype, tensor._version) for tensor in tensors),
                        tuple(pager._metrics[name] - original for name, original in zip(metrics, before)))

                with patch.object(W, "_PAIRED_KV_PREFILL_LARGE_QUERIES", frozenset()):
                    expected = run()
                retire, receipts = P._Pair.retire, []

                def observe(holder):
                    if holder.lease is not None:
                        with ledger._transaction() as db:
                            row = db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (holder.lease._lease.token,)).fetchone()
                        receipts.append((holder.used, holder.amount, row))
                    return retire(holder)

                with patch.object(P._Pair, "retire", observe):
                    self.assertEqual(run(), expected)
                side = 128 * heads * 64 * 4
                charge, state = (3 * side, "pending") if selected else (2 * side, "allocated")
                self.assertEqual(receipts, [(4, 3 * side, (charge, state))] * 7)  # 3 old+new key tiles, then 4
                self.assertEqual(tuple((s.length, tuple(s.pages), tuple(s.ends)) for s in (key, value)), frontier)
                self.assertEqual(pager.device_tile_budget_bytes, budget)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                if selected:
                    self.assertTrue(torch.equal(metal_rng, torch.mps.get_rng_state()))
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_paired_long_prefill_second_query_tile_keeps_original_late_stop(self):
        with owned(heads=4, width=64, length=512, page_tokens=64, tile_budget_bytes=4 << 20) as (pager, ledger, original):
            _, key, value = original[:3]
            q = torch.randn((1, 4, 256, 64), generator=torch.Generator().manual_seed(481))
            self.assertEqual(W._tile_shape(q, 256, 256, False, pager), (128, 128))
            args = (q, key, value, 256, 128, 128, 0., 914, pager, True)
            visits, receipts = [], []
            stop = InterruptedError("original first V payload Stop in the second query tile")
            original_read, retire = pager._read_activity_bytes, P._Pair.retire

            def read_then_stop(handle, count):
                info = os.fstat(handle.fileno())
                visits.append((info.st_dev, info.st_ino, count))
                if len(visits) == 15:  # 12 in first query, 2 K+first V in next query.
                    raise stop
                return original_read(handle, count)

            def observe(holder):
                if holder.lease is not None:
                    receipts.append(holder.used)
                return retire(holder)

            with patch.object(pager, "_read_activity_bytes", read_then_stop), patch.object(P._Pair, "retire", observe):
                with patch.object(W, "_PAIRED_KV_PREFILL_LARGE_QUERIES", frozenset()), self.assertRaises(InterruptedError) as literal:
                    W._attention_forward(*args)
                order = tuple(visits)
                visits.clear()
                with self.assertRaises(InterruptedError) as paired:
                    W._attention_forward(*args)
            self.assertIs(literal.exception, stop)
            self.assertIs(paired.exception, stop)
            self.assertEqual(tuple(visits), order)
            self.assertEqual(receipts, [4, 4, 4, 3])
            self.assertIsNone(pager._deferred_activity_readers)
            with ledger._transaction() as db:
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

            # The same live pages now select a different, unmeasured query
            # layout under the original smaller compute allowance.
            pager.device_tile_budget_bytes = 2 << 20
            self.assertEqual(W._tile_shape(q, 256, 256, False, pager), (64, 128))
            with patch.object(P, "maybe_read_pair", side_effect=AssertionError("unmeasured long layout borrowed a pair")):
                W._attention_forward(q, key, value, 256, 64, 128, 0., 914, pager, True)

    @torch.no_grad()
    def test_prefill_lower_budget_pairs_keep_original_tiles_and_selected_owner(self):
        places = ((64, "cpu", False), (128, "cpu", False))
        if torch.backends.mps.is_available():
            places += ((64, "mps", True), (128, "mps", True))
        for key_tile, device, selected in places:
            with self.subTest(key_tile=key_tile, device=device), owned_smaller_prefill_pair(
                    key_tile, device, selected=selected) as (pager, ledger, page_tokens, args):
                query, key, value = args[:3]
                budget = pager.device_tile_budget_bytes
                frontier = tuple((s.length, tuple(s.pages), tuple(s.ends)) for s in (key, value))
                rng = torch.get_rng_state().clone()
                metal_rng = torch.mps.get_rng_state().clone() if selected else None
                metrics = ("bytesRead", "pageReads", "bytesTransferred", "cancellationChecks")

                def run():
                    for page in pager._pages.values():
                        page.verified_stat = None
                    before = [pager._metrics[name] for name in metrics]
                    output = W._attention_forward(*args)
                    return (bits(output), tuple((tensor.shape, tensor.stride(), tensor._version) for tensor in output),
                        tuple(pager._metrics[name] - n for name, n in zip(metrics, before)))

                with patch.object(W, "_PAIRED_KV_PREFILL_SMALL_TILES", frozenset()):
                    literal = run()
                original, receipts = P._Pair.retire, []

                def observe(holder):
                    if holder.lease is not None:
                        with ledger._transaction() as db:
                            state = db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (holder.lease._lease.token,)).fetchone()
                        receipts.append((holder.used, holder.amount, state))
                    return original(holder)

                with patch.object(P._Pair, "retire", observe):
                    self.assertEqual(run(), literal)
                side = key_tile * query.shape[1] * query.shape[-1] * 4
                charge, state = (3 * side, "pending") if selected else (2 * side, "allocated")
                self.assertEqual(receipts, [(2 * (key_tile // page_tokens), 3 * side,
                    (charge, state))] * (key.length // key_tile))
                self.assertEqual((pager._metrics["largestKeyTileTokens"], pager.device_tile_budget_bytes), (key_tile, budget))
                self.assertEqual(tuple((s.length, tuple(s.pages), tuple(s.ends)) for s in (key, value)), frontier)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                if selected:
                    self.assertTrue(torch.equal(metal_rng, torch.mps.get_rng_state()))
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_prefill_lower_budget_retains_refusal_stop_and_unmeasured_32_key_path(self):
        from omni_core import exact_prefix_reuse
        with owned_smaller_prefill_pair(64) as (pager, ledger, _page, args):
            def read():
                return W._attention_forward(*args)

            with patch.object(W, "_PAIRED_KV_PREFILL_SMALL_TILES", frozenset()):
                expected = bits(read())
            paid = 3 * 64 * 4 * 64 * 4
            with deny_large_pair_in_native_ram_scope(ledger, paid) as denials, patch.object(
                    exact_prefix_reuse, "reclaim_optional_prefixes", side_effect=AssertionError("optional reclaim")):
                self.assertEqual(bits(read()), expected)
            self.assertEqual(denials, [paid] * 4)

            original, retire = pager._read_activity_bytes, P._Pair.retire
            visits, receipts = [], []
            stop = InterruptedError("original first V payload Stop at actual 64-key budget")

            def read_then_stop(handle, count):
                info = os.fstat(handle.fileno())
                visits.append((info.st_dev, info.st_ino, count))
                if len(visits) == 5:
                    raise stop
                return original(handle, count)

            def observe(holder):
                if holder.lease is not None:
                    receipts.append(holder.used)
                return retire(holder)

            with patch.object(pager, "_read_activity_bytes", read_then_stop), patch.object(P._Pair, "retire", observe):
                with patch.object(W, "_PAIRED_KV_PREFILL_SMALL_TILES", frozenset()), self.assertRaises(InterruptedError) as literal:
                    read()
                order = tuple(visits)
                visits.clear()
                with self.assertRaises(InterruptedError) as paired:
                    read()
            self.assertIs(literal.exception, stop)
            self.assertIs(paired.exception, stop)
            self.assertEqual(tuple(visits), order)
            self.assertEqual(receipts, [5])
            self.assertIsNone(pager._deferred_activity_readers)
            with ledger._transaction() as db:
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

        with owned_smaller_prefill_pair(32, queries=6) as (pager, _ledger, _page, args):
            with patch.object(P, "maybe_read_pair", side_effect=AssertionError("unmeasured tile loan")):
                W._attention_forward(*args)
            self.assertEqual(pager._metrics["largestKeyTileTokens"], 32)

    @torch.no_grad()
    def test_prefill_pair_uses_original_query_math_pages_and_grants(self):
        places = (("cpu", False), ("mps", True)) if torch.backends.mps.is_available() else (("cpu", False),)
        for device, selected in places:
            with self.subTest(device=device), owned_prefill_pair(device, selected=selected) as (pager, ledger, args):
                query, key, value = args[:3]
                rng = torch.get_rng_state().clone()
                metal_rng = torch.mps.get_rng_state().clone() if selected else None
                frontier = tuple((source.length, tuple(source.pages), tuple(source.ends)) for source in (key, value))
                metrics = ("bytesRead", "pageReads", "bytesTransferred", "cancellationChecks")

                def once():
                    for page in pager._pages.values():
                        page.verified_stat = None
                    before = [pager._metrics[name] for name in metrics]
                    output = W._attention_forward(*args)
                    return (bits(output), tuple((tensor.shape, tensor.stride(), tensor._version) for tensor in output),
                        tuple(pager._metrics[name] - previous for name, previous in zip(metrics, before)))

                with patch.object(W, "_PAIRED_KV_PREFILL", frozenset()):
                    expected = once()
                original, receipts = P._Pair.retire, []

                def observe(holder):
                    if holder.lease is not None:
                        with ledger._transaction() as db:
                            row = db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (holder.lease._lease.token,)).fetchone()
                        receipts.append((holder.used, holder.amount, row))
                    return original(holder)

                with patch.object(P._Pair, "retire", observe):
                    self.assertEqual(once(), expected)
                side = 256 * query.shape[1] * query.shape[-1] * 4
                charge, state = (3 * side, "pending") if selected else (2 * side, "allocated")
                self.assertEqual(receipts, [(8, 3 * side, (charge, state))] * 2)
                self.assertEqual(frontier, tuple((s.length, tuple(s.pages), tuple(s.ends)) for s in (key, value)))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                if selected:
                    self.assertTrue(torch.equal(metal_rng, torch.mps.get_rng_state()))
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_prefill_pair_denial_and_late_stop_keep_literal_read_order(self):
        from omni_core import exact_prefix_reuse
        with owned_prefill_pair() as (pager, ledger, args):
            def read():
                return W._attention_forward(*args)

            with patch.object(W, "_PAIRED_KV_PREFILL", frozenset()):
                expected = bits(read())
            paid = 3 * 256 * 4 * 64 * 4
            with deny_large_pair_in_native_ram_scope(ledger, paid) as denials, patch.object(
                    exact_prefix_reuse, "reclaim_optional_prefixes", side_effect=AssertionError("optional reclaim")):
                self.assertEqual(bits(read()), expected)
            self.assertEqual(denials, [paid, paid])

            original, retire = pager._read_activity_bytes, P._Pair.retire
            visits, receipts = [], []
            stop = InterruptedError("original third V prefill payload Stop")

            def stop_at_value(handle, count):
                info = os.fstat(handle.fileno())
                visits.append((info.st_dev, info.st_ino, count))
                if len(visits) == 7:
                    raise stop
                return original(handle, count)

            def observe(holder):
                if holder.lease is not None:
                    receipts.append(holder.used)
                return retire(holder)

            with patch.object(pager, "_read_activity_bytes", stop_at_value), patch.object(P._Pair, "retire", observe):
                with patch.object(W, "_PAIRED_KV_PREFILL", frozenset()), self.assertRaises(InterruptedError) as baseline:
                    read()
                order = tuple(visits)
                visits.clear()
                with self.assertRaises(InterruptedError) as optimized:
                    read()
            self.assertIs(baseline.exception, stop)
            self.assertIs(optimized.exception, stop)
            self.assertEqual(tuple(visits), order)
            self.assertEqual(receipts, [7])
            self.assertIsNone(pager._deferred_activity_readers)
            with ledger._transaction() as db:
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_prefill_pair_leaves_observed_or_entirely_warm_context_literal(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        with owned_prefill_pair() as (pager, ledger, args):
            class Observer(TorchDispatchMode):
                def __init__(self):
                    super().__init__()
                    self.calls = []

                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    self.calls.append(func._schema.name)
                    return func(*args, **(kwargs or {}))

            with patch.object(W, "_PAIRED_KV_PREFILL", frozenset()), Observer() as original:
                expected = W._attention_forward(*args)
            with patch.object(P, "maybe_read_pair", side_effect=AssertionError("unqualified prefill admission")):
                with Observer() as observed:
                    result = W._attention_forward(*args)
                self.assertEqual(bits(result), bits(expected))
                self.assertEqual(observed.calls, original.calls)
                for page in pager._pages.values():
                    self.assertIsNone(page.tensor)

                # The same pager still owns other cold files. That alone
                # must not open an optional pair for these independent hot K/V.
                q = args[0]
                size = 512 * 4 * 64 * 4
                pager.resident_budget_bytes = size * 8
                generator = torch.Generator().manual_seed(6301)
                hot_key = pager.sequence(torch.randn((1, 4, 512, 64), generator=generator))
                try:
                    hot_value = pager.sequence(torch.randn((1, 4, 512, 64), generator=generator))
                    try:
                        self.assertGreater(pager._spill_bytes, 0)
                        self.assertTrue(all(pager._pages[identifier].tensor is not None
                            for cursor in (hot_key, hot_value) for identifier in cursor.pages))
                        W._attention_forward(q, hot_key, hot_value, *args[3:])
                    finally:
                        hot_value.close()
                finally:
                    hot_key.close()
            with ledger._transaction() as db:
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_cold_window_keeps_mixed_cpu_resident_tails_literal_and_charges_assembled_results(self):
        for cold, tails, final in ((1, 1, 1), (1, 1, 16), (1, 2, 16), (7, 1, 16), (14, 2, 16)):
            with self.subTest(cold=cold, tails=tails, final=final), \
                    owned_resident_tail(cold, tails, final_tokens=final) as (pager, ledger, args):
                query, key, value = args
                def read():
                    return W._attention_forward(query, key, value, key.length - 1, 1, key.length, 0., 917, pager)
                names = ("cancellationChecks", "pageReads", "bytesRead", "bytesTransferred")
                frontier = tuple((tuple(seq.pages), tuple(seq.ends)) for seq in (key, value))
                rng = torch.get_rng_state().clone()
                cold_pages = [page for page in pager._pages.values() if page.tensor is None]
                for page in cold_pages:
                    page.verified_stat = None
                before = tuple(pager._metrics[n] for n in names)
                with patch.object(P, "_resident_extent", return_value=None):
                    expected = bits(read())
                baseline = tuple(pager._metrics[n] - n0 for n, n0 in zip(names, before))
                paid, retire = [], P._Pair.retire
                def observe(holder):
                    if holder.lease is not None:
                        with ledger._transaction() as db:
                            record = db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (holder.lease._lease.token,)).fetchone()
                        paid.append((holder.used, holder.amount, record))
                    return retire(holder)
                for page in cold_pages:
                    page.verified_stat = None
                before = tuple(pager._metrics[n] for n in names)
                with patch.object(P._Pair, "retire", observe):
                    self.assertEqual(bits(read()), expected)
                self.assertEqual(tuple(pager._metrics[n] - n0 for n, n0 in zip(names, before)), baseline)
                fragment, total = 16 * 4 * 64 * 4, 2 * key.length * 4 * 64 * 4
                self.assertEqual(paid, [(2 * (cold + tails), total + cold * fragment, (total, "allocated"))])
                self.assertEqual(tuple((tuple(seq.pages), tuple(seq.ends)) for seq in (key, value)), frontier)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_mixed_resident_copy_observes_original_late_stop_without_rereading_a_cold_page(self):
        for cold in (1, 7):
            with self.subTest(cold=cold):
                self._check_mixed_resident_copy_stop(cold)

    def _check_mixed_resident_copy_stop(self, cold):
        with owned_resident_tail(cold) as (pager, ledger, args):
            query, key, value = args
            def read():
                return W._attention_forward(query, key, value, key.length - 1, 1, key.length, 0., 917, pager)
            tail = pager._pages[value.pages[-1]].tensor.untyped_storage().data_ptr()
            check, payload, retire = pager.check_cancelled, pager._read_activity_bytes, P._Pair.retire
            trace, paid = [], []
            stop = W.WorkingAttentionCancelled("original last resident V copy Stop")
            copy_body = W.WorkingAttentionPager._copy.__code__
            def stop_on_original_copy():
                check()
                caller = sys._getframe(1)
                if caller.f_code is copy_body and caller.f_locals["tensor"].untyped_storage().data_ptr() == tail:
                    raise stop
            def record(handle, count):
                info = os.fstat(handle.fileno())
                trace.append((info.st_dev, info.st_ino, count))
                return payload(handle, count)
            def observe(holder):
                if holder.lease is not None:
                    paid.append(holder.used)
                return retire(holder)
            with patch.object(pager, "check_cancelled", stop_on_original_copy), \
                    patch.object(pager, "_read_activity_bytes", record), patch.object(P._Pair, "retire", observe):
                with patch.object(P, "_resident_extent", return_value=None), self.assertRaises(W.WorkingAttentionCancelled) as stock:
                    read()
                reference, trace[:] = tuple(trace), []
                with self.assertRaises(W.WorkingAttentionCancelled) as mixed:
                    read()
            self.assertIs(stock.exception, stop)
            self.assertIs(mixed.exception, stop)
            self.assertEqual(len(trace), 2 * cold)
            self.assertEqual(tuple(trace), reference)
            self.assertEqual(paid, [2 * (cold + 1)])
            with ledger._transaction() as db:
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires physical MPS")
    @torch.no_grad()
    def test_mixed_metal_window_keeps_original_uploads_and_only_cold_host_scratch(self):
        for cold, tails, selected in ((1, 1, False), (1, 2, False), (1, 1, True), (7, 1, False), (14, 2, True)):
            with self.subTest(cold=cold, tails=tails, selected=selected), \
                    owned_resident_tail(cold, tails, device="mps", selected=selected) as (pager, ledger, args):
                query, key, value = args
                self.assertTrue(all(pager._pages[identifier].tensor.device.type == "cpu"
                    for seq in (key, value) for identifier in seq.pages[cold:]))
                def read():
                    return W._attention_forward(query, key, value, key.length - 1, 1, key.length, 0., 917, pager)
                names = ("cancellationChecks", "pageReads", "bytesRead", "bytesTransferred")
                def counters():
                    return tuple(pager._metrics[name] for name in names)
                def clear_verified():
                    for page in pager._pages.values():
                        if page.tensor is None: page.verified_stat = None
                clear_verified()
                before = counters()
                with patch.object(P, "_resident_extent", return_value=None):
                    expected = bits(read())
                baseline = tuple(y - x for x, y in zip(before, counters()))
                cpu_rng, mps_rng = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
                recorded, receipts, upload, retire = [], [], P._Pair.upload_if_owned, P._Pair.retire
                def recording_upload(holder, tensor, device, count):
                    recorded.append((tensor.device.type, device.type, count))
                    return upload(holder, tensor, device, count)
                def recording_retirement(holder):
                    if holder.lease is not None:
                        with ledger._transaction() as db:
                            row = db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (holder.lease._lease.token,)).fetchone()
                        receipts.append((holder.used, holder.total, row))
                    return retire(holder)
                clear_verified()
                before = counters()
                with patch.object(P._Pair, "upload_if_owned", recording_upload), patch.object(P._Pair, "retire", recording_retirement):
                    self.assertEqual(bits(read()), expected)
                page = 16 * 4 * 64 * 4
                self.assertEqual(recorded, ([("cpu", "mps", page)] * cold + [("cpu", "mps", 0)] * tails) * 2)
                self.assertEqual(receipts, [(2 * (cold + tails), 0, (3 * cold * page, "pending"))])
                self.assertEqual(tuple(y - x for x, y in zip(before, counters())), baseline)
                self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
                self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires physical MPS")
    @torch.no_grad()
    def test_mixed_last_resident_metal_upload_retains_original_admission_and_stop(self):
        for interrupt in (False, True):
            with self.subTest(interrupt=interrupt), owned_resident_tail(device="mps") as (pager, ledger, args):
                query, key, value = args
                def read():
                    return W._attention_forward(query, key, value, key.length - 1, 1, key.length, 0., 917, pager)
                with patch.object(P, "_resident_extent", return_value=None):
                    expected = bits(read())
                manager = pager.resource_policy.device_resources
                entry, read_bytes, upload = manager._entry, pager._read_activity_bytes, P._Pair.upload_if_owned
                reads, denied = [], []
                at_last_tail = False
                stop = InterruptedError("original resident V MPS admission Stop")
                page_bytes = 16 * 4 * 64 * 4
                def counting_read(handle, count):
                    reads.append(count)
                    return read_bytes(handle, count)
                def at_upload(holder, tensor, device, count):
                    nonlocal at_last_tail
                    at_last_tail = count == 0 and holder.used == 16
                    try: return upload(holder, tensor, device, count)
                    finally: at_last_tail = False
                def refuse_once(execution_device, *args, **kwargs):
                    device, budget = entry(execution_device, *args, **kwargs)
                    if at_last_tail and torch.device(execution_device).type == "mps" and not denied:
                        with ledger._transaction() as db:
                            pending = db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending' AND bytes=?",
                                (3 * 7 * page_bytes,)).fetchone()[0]
                        if pending:
                            denied.append(True)
                            if interrupt: raise stop
                            device = {**device, "availableBytes": 0}
                    return device, budget
                before = pager._metrics["bytesTransferred"]
                with patch.object(manager, "_entry", refuse_once), patch.object(pager, "_read_activity_bytes", counting_read), \
                        patch.object(P._Pair, "upload_if_owned", at_upload):
                    if interrupt:
                        with self.assertRaises(InterruptedError) as actual:
                            read()
                        self.assertIs(actual.exception, stop)
                    else:
                        self.assertEqual(bits(read()), expected)
                self.assertEqual(denied, [True])
                self.assertEqual(reads, [page_bytes] * 14)
                self.assertEqual(pager._metrics["bytesTransferred"] - before, page_bytes * (15 if interrupt else 16))
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires physical MPS")
    @torch.no_grad()
    def test_mixed_metal_host_retry_keeps_resident_uploads_and_exact_output(self):
        for selected in (False, True):
            with self.subTest(selected=selected), owned_resident_tail(14, 2, device="mps", selected=selected) as (pager, ledger, args):
                query, key, value = args
                def read():
                    return W._attention_forward(query, key, value, key.length - 1, 1, key.length, 0., 917, pager)
                page_bytes = 16 * 4 * 64 * 4
                old, compact = 42 * page_bytes, 29 * page_bytes
                counts = ("cancellationChecks", "pageReads", "bytesRead", "bytesTransferred")
                def measured():
                    for page in pager._pages.values():
                        if page.tensor is None:
                            page.verified_stat = None
                    before = tuple(pager._metrics[n] for n in counts)
                    result = bits(read())
                    return result, tuple(pager._metrics[n] - b for n, b in zip(counts, before))
                with deny_large_pair_in_native_ram_scope(ledger, old) as denied, \
                        patch.object(P, "_compact_mps_host_amount", return_value=None):
                    expected = measured()
                self.assertEqual(denied, [old])
                paid, uploads = [], []
                retire, upload = P._Pair.retire, P._Pair.upload_if_owned
                def record_upload(holder, tensor, device, count):
                    uploads.append(count)
                    return upload(holder, tensor, device, count)
                def record_retirement(holder):
                    if holder.lease is not None:
                        with ledger._transaction() as db:
                            row = db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (holder.lease._lease.token,)).fetchone()
                        paid.append((holder.used, holder.total, row))
                    return retire(holder)
                rng = bits((torch.get_rng_state(), torch.mps.get_rng_state()))
                with deny_large_pair_in_native_ram_scope(ledger, old) as denied, \
                        patch.object(P._Pair, "retire", record_retirement), patch.object(P._Pair, "upload_if_owned", record_upload):
                    self.assertEqual(measured(), expected)
                self.assertEqual(denied, [old])
                self.assertEqual(uploads, ([page_bytes] * 14 + [0, 0]) * 2)
                self.assertEqual(paid, [(32, 0, (compact, "pending"))])
                self.assertEqual(bits((torch.get_rng_state(), torch.mps.get_rng_state())), rng)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires physical MPS")
    @torch.no_grad()
    def test_mixed_metal_host_retry_releases_to_literal_for_unqualified_tail(self):
        for late, dense in ((False, False), (True, False), (True, True)):
            with self.subTest(late=late, dense=dense), owned_resident_tail(14, 2, device="mps") as (pager, ledger, args):
                query, key, value = args
                def read():
                    return bits(W._attention_forward(query, key, value, key.length - 1, 1, key.length, 0., 917, pager))
                expected = read()
                final = pager._pages[value.pages[-1]]
                original = final.tensor
                replacement = original.clone() if dense else original.transpose(-1, -2).contiguous().transpose(-1, -2)
                self.assertEqual(replacement.is_contiguous(), dense)
                touch, retire = pager._touch, P._Pair.retire
                receipts = []
                page_bytes = 16 * 4 * 64 * 4
                old, compact = 42 * page_bytes, 29 * page_bytes
                def late_touch(page):
                    touch(page)
                    if late and page is final:
                        page.tensor = replacement
                def watch_retirement(holder):
                    if holder.lease is not None:
                        token = holder.lease._lease.token
                        retire(holder)
                        with ledger._transaction() as db:
                            row = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                        receipts.append((holder.used, row))
                    else:
                        retire(holder)
                if not late:
                    final.tensor = replacement
                try:
                    with deny_large_pair_in_native_ram_scope(ledger, old) as denied, \
                            patch.object(pager, "_touch", late_touch), patch.object(P._Pair, "retire", watch_retirement):
                        self.assertEqual(read(), expected)
                    self.assertEqual(denied, [old])
                    self.assertEqual(receipts, [(32, (compact, "allocated"))] if late else [])
                finally:
                    final.tensor = original

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires physical MPS")
    @torch.no_grad()
    def test_mixed_metal_host_retry_settles_before_a_replaced_tail_slicer(self):
        with owned_resident_tail(14, 2, device="mps") as (pager, ledger, args):
            query, key, value = args
            def read():
                return bits(W._attention_forward(query, key, value, key.length - 1, 1, key.length, 0., 917, pager))
            expected = read()
            final = pager._pages[value.pages[-1]]
            touch, retire, original = pager._touch, P._Pair.retire, torch.Tensor.__getitem__
            page_bytes = 16 * 4 * 64 * 4
            old, compact = 42 * page_bytes, 29 * page_bytes
            receipts, calls = [], []
            def watch(holder):
                token = None if holder.lease is None else holder.lease._lease.token
                retire(holder)
                if token is not None:
                    with ledger._transaction() as db:
                        receipts.append(db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone())
            def allocate_slice(tensor, index):
                if tensor is final.tensor:
                    override.stop()
                    self.assertEqual(receipts, [(compact, "allocated")])
                    calls.append(True)
                    return original(tensor, index).clone()
                return original(tensor, index)
            override = patch.object(torch.Tensor, "__getitem__", allocate_slice)
            def late_touch(page):
                touch(page)
                if page is final and not calls:
                    override.start()
            try:
                with deny_large_pair_in_native_ram_scope(ledger, old) as denied, \
                        patch.object(pager, "_touch", late_touch), patch.object(P._Pair, "retire", watch):
                    self.assertEqual(read(), expected)
                self.assertEqual(denied, [old])
                self.assertEqual(calls, [True])
            finally:
                override.stop()

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires physical MPS")
    @torch.no_grad()
    def test_compact_metal_host_retry_keeps_stop_and_retains_its_original_charge(self):
        with owned(device="mps", page_tokens=16, length=256, heads=4, width=64) as (pager, ledger, args):
            query, key, value = args[:3]
            page = 16 * 4 * 64 * 4
            old, compact = 3 * 16 * page, 33 * page
            stop = W.WorkingAttentionCancelled("original Stop with unfinished cold payload")
            read_code = W.WorkingAttentionPager._read_activity_bytes.__code__
            witnesses = []
            def stop_at_original_payload():
                if sys._getframe(2).f_code is read_code:
                    with ledger._transaction() as db:
                        witnesses.extend(db.execute("SELECT token FROM leases WHERE kind='ram' AND state='pending' AND bytes=?",
                            (compact,)).fetchall())
                    raise stop
                return False
            with deny_large_pair_in_native_ram_scope(ledger, old) as denied, pager.activate(stop_at_original_payload), \
                    self.assertRaises(W.WorkingAttentionCancelled) as received:
                W._attention_forward(query, key, value, 255, 1, 256, 0., 917, pager)
            self.assertIs(received.exception, stop)
            self.assertEqual(denied, [old])
            self.assertEqual(len(witnesses), 1)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", witnesses[0]).fetchone(),
                    (compact, "allocated"))
            stop.__traceback__ = None

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires physical MPS")
    @torch.no_grad()
    def test_compact_metal_late_payload_reader_gets_the_ordinary_fragment_grant(self):
        with owned(device="mps", page_tokens=16, length=256, heads=4, width=64) as (pager, ledger, args):
            query, key, value = args[:3]
            page = 16 * 4 * 64 * 4
            def read():
                return W._attention_forward(query, key, value, 255, 1, 256, 0., 917, pager)
            expected = bits(read())
            original, verify_code = pager._read_activity_bytes, W.WorkingAttentionPager._verified_page_file.__wrapped__.__code__
            installed, receipts = [], []
            def payload_reader(handle, count):
                with ledger._transaction() as db:
                    receipts.append(db.execute(
                        "SELECT count(*) FROM leases WHERE kind='ram' AND state='pending' AND bytes=?", (2 * count,)
                    ).fetchone()[0])
                return original(handle, count)
            def set_late_reader():
                if not installed and sys._getframe(2).f_code is verify_code:
                    pager._read_activity_bytes = payload_reader
                    installed.append(True)
                return False
            try:
                with deny_large_pair_in_native_ram_scope(ledger, 3 * 16 * page) as denied, pager.activate(set_late_reader):
                    self.assertEqual(bits(read()), expected)
            finally:
                if installed: del pager._read_activity_bytes
            self.assertEqual(denied, [3 * 16 * page])
            self.assertEqual(installed, [True])
            self.assertEqual(receipts, [1] * 32)

    @torch.no_grad()
    def test_shared_split_window_preserves_exact_values_and_one_host_promise(self):
        placements = [("cpu", False)]
        if torch.backends.mps.is_available():
            placements.extend((("mps", False), ("mps", True)))
        for device, selected in placements:
            with self.subTest(device=device, selected=selected), \
                    owned(device=device, selected=selected, split_tail=True) as (pager, ledger, args):
                query, key, value = args[:3]
                self.assertTrue(key._has_split_layout and value._has_split_layout)
                self.assertEqual((len(key.pages), len(value.pages)), (3, 3))
                frontier = (tuple(key.pages), tuple(value.pages), tuple(key.ends), tuple(value.ends))
                read = lambda: W.exact_causal_attention(query, key, value, position_offset=127,
                    query_chunk_tokens=1, key_chunk_tokens=128, pager=pager)
                with patch.object(P, "_split_fragment_plan", return_value=None):
                    reference = bits((read(),))
                paid, uploads, retire, upload = [], [], P._Pair.retire, P._Pair.upload_if_owned
                cpu_rng = torch.get_rng_state().clone()
                mps_rng = torch.mps.get_rng_state().clone() if device == "mps" else None

                def watch(holder):
                    if holder.split_fragments:
                        self.assertEqual([type(plan[0]) is tuple for plan in holder.plans], [False, True, False, True])
                        with ledger._transaction() as db:
                            grant = db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (holder.lease._lease.token,)).fetchone()
                        paid.append((holder.used, holder.amount, grant))
                    return retire(holder)

                def observe_upload(holder, tensor, target, size):
                    uploads.append((tensor.device.type, target.type, size))
                    return upload(holder, tensor, target, size)

                reads = pager._metrics["pageReads"]
                with patch.object(P._Pair, "retire", watch), patch.object(P._Pair, "upload_if_owned", observe_upload):
                    self.assertEqual(bits((read(),)), reference)
                record = (65536, "allocated") if device == "cpu" else (98304, "pending")
                self.assertEqual(paid, [(4, 98304, record)])
                self.assertEqual(uploads, [] if device == "cpu" else [("cpu", "mps", 16384)] * 4)
                self.assertEqual(pager._metrics["pageReads"] - reads, 6)
                self.assertEqual((tuple(key.pages), tuple(value.pages), tuple(key.ends), tuple(value.ends)), frontier)
                self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
                if mps_rng is not None:
                    self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))
                with ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_shared_split_delivers_original_stop_on_last_suffix(self):
        with owned(split_tail=True) as (pager, ledger, args):
            query, key, value = args[:3]
            read = lambda: W.exact_causal_attention(query, key, value, position_offset=127,
                query_chunk_tokens=1, key_chunk_tokens=128, pager=pager)
            last = pager._pages[value.pages[-1]]
            reader, origins = pager._verified_page_file, []
            stop = W.WorkingAttentionCancelled("original V suffix validation Stop")

            @contextmanager
            def stop_on_exit(page, **kwargs):
                origins.append(page.identifier)
                with reader(page, **kwargs) as handle:
                    yield handle
                if page is last:
                    raise stop

            with patch.object(pager, "_verified_page_file", stop_on_exit):
                with patch.object(P, "_split_fragment_plan", return_value=None), self.assertRaises(type(stop)) as stock:
                    read()
                reference = tuple(origins)
                origins.clear()
                with self.assertRaises(type(stop)) as pooled:
                    read()
            self.assertIs(stock.exception, stop)
            self.assertIs(pooled.exception, stop)
            self.assertEqual(tuple(origins), reference)
            self.assertEqual(reference, tuple(key.pages + value.pages))
            self.assertIsNone(pager._deferred_activity_readers)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_shared_split_keeps_file_count_cap_and_original_observed_signature(self):
        with owned(split_tail=True, length=512, heads=4, width=64) as (pager, _ledger, args):
            query, key, value = args[:3]
            self.assertEqual((len(key.pages), len(value.pages)), (9, 9))
            self.assertIsNone(P.maybe_read_pair(pager, key, value, 0, 512, query.device, query.dtype))
            expected = tuple(seq.read(0, 448, query.device) for seq in (key, value))
            self.assertEqual(bits(P.maybe_read_pair(pager, key, value, 0, 448, query.device, query.dtype)), bits(expected))

        with owned(split_tail=True) as (pager, _ledger, args):
            query, key, value = args[:3]
            stop_at = args[3]
            read = lambda: W.exact_causal_attention(query, key, value, position_offset=stop_at,
                query_chunk_tokens=1, key_chunk_tokens=128, pager=pager)
            reference = bits((read(),))
            original, observed = pager.read_split_page_range, []

            def existing_callback(first, second, start, end, device):
                observed.append((first, second))
                return original(first, second, start, end, device)

            with patch.object(pager, "read_split_page_range", existing_callback), patch.object(P._Pair, "claim",
                    side_effect=AssertionError("observed seam used a private grant")):
                self.assertEqual(bits((read(),)), reference)
            self.assertEqual(observed, [tuple(key.pages[-2:]), tuple(value.pages[-2:])])

    @torch.no_grad()
    def test_exact_actual_decode_with_ordinary_and_fixed_tail_pages(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed), owned(fixed) as (pager, ledger, args):
                before = torch.get_rng_state().clone()
                with patch.object(P, "maybe_read_pair", return_value=None):
                    stock = bits(W._attention_forward(*args))
                with patch.object(P, "maybe_read_pair", wraps=P.maybe_read_pair) as helper, patch.object(ledger,
                        "reserve", wraps=ledger.reserve) as admission:
                    self.assertEqual(bits(W._attention_forward(*args)), stock)
                self.assertEqual(helper.call_count, 2)
                ram = [row.args[2] for row in admission.call_args_list if row.args[1] == "ram"]
                self.assertEqual(ram.count(49152), 2)
                self.assertNotIn(32768, ram)
                self.assertTrue(torch.equal(torch.get_rng_state(), before))

    @torch.no_grad()
    def test_pair_capacity_decline_keeps_the_two_original_reads(self):
        with owned() as (pager, ledger, args):
            real, attempted = ledger.reserve, []
            with patch.object(P, "maybe_read_pair", return_value=None):
                stock = bits(W._attention_forward(*args))

            def limited(owner, kind, size, **options):
                if kind == "ram":
                    attempted.append(size)
                if kind == "ram" and size == 49152:
                    raise O.NeuralStateResourcePause("test pair cannot fit as one grant", {"memoryPressure": True})
                return real(owner, kind, size, **options)

            with patch.object(ledger, "reserve", limited):
                self.assertEqual(bits(W._attention_forward(*args)), stock)
            self.assertEqual(attempted.count(49152), 2)
            self.assertEqual(attempted.count(32768), 4)

    @torch.no_grad()
    def test_second_read_stop_keeps_the_original_failed_batch_retirement(self):
        with owned() as (pager, ledger, args):
            reserve, read = ledger.reserve, pager._read_activity_bytes
            stop, late = InterruptedError("stop during physical V read"), RuntimeError("lease release did not acknowledge")
            reads, releases = [], []

            def reserve_once(owner, kind, size, **options):
                lease = reserve(owner, kind, size, **options)
                if kind == "ram" and size == 49152:
                    finish = lease.release

                    def settle():
                        releases.append(1)
                        if len(releases) == 1:
                            raise late
                        return finish()

                    lease.release = settle
                return lease

            def stop_second(handle, count):
                reads.append(count)
                if len(reads) == 2:
                    raise stop
                return read(handle, count)

            with patch.object(ledger, "reserve", reserve_once), patch.object(pager, "_read_activity_bytes", stop_second):
                with self.assertRaises(InterruptedError) as raised:
                    W._attention_forward(*args)
            self.assertIs(raised.exception, stop)
            self.assertIs(stop.cleanup_error, late)
            self.assertIs(stop.retirement_owner, pager)
            self.assertEqual(reads, [16384, 16384])
            self.assertEqual(releases, [1])
            self.assertIsNotNone(pager._deferred_activity_readers.lease)

    @torch.no_grad()
    def test_mixed_host_charge_refusal_and_lost_ack_retry_the_exact_window(self):
        for issued in (False, True):
            with self.subTest(issued=issued), owned_resident_tail(1, 1) as (pager, ledger, args):
                q, key, value = args
                paid = 2 * key.length * 4 * 64 * 4
                commit, attempts = ledger.commit_ram, []
                stop = InterruptedError("Stop at the original mixed host charge")

                def interrupt(token, amount):
                    if amount == paid and not attempts:
                        attempts.append(token)
                        if issued:
                            commit(token, amount)
                        raise stop
                    return commit(token, amount)

                with patch.object(ledger, "commit_ram", interrupt), self.assertRaises(InterruptedError) as caught:
                    P.maybe_read_pair(pager, key, value, 0, key.length, q.device, q.dtype)
                self.assertIs(caught.exception, stop)
                self.assertEqual(len(attempts), 1)
                token = attempts[0]
                reader = pager._deferred_activity_readers
                self.assertIsNotNone(reader)
                self.assertIs(stop.retirement_owner, pager)
                self.assertEqual(reader.lease._lease.token, token)
                self.assertEqual(reader._closing_host_charge, paid)
                with ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT state,bytes FROM leases WHERE token=?", (token,)).fetchone(),
                        ("allocated", paid) if issued else ("pending", reader.amount))

                retried = []
                def observe(identity, amount):
                    if identity == token:
                        retried.append(amount)
                    return commit(identity, amount)

                with patch.object(ledger, "commit_ram", observe):
                    key.close(); value.close()
                    if issued:
                        unavailable = OSError("temporarily cannot reconcile the original RAM token")
                        with patch.object(ledger, "_transaction", side_effect=unavailable), self.assertRaises(OSError) as proof:
                            pager.close()
                        self.assertIs(proof.exception, unavailable)
                        self.assertIs(pager._deferred_activity_readers, reader)
                        self.assertEqual(reader._closing_host_charge, paid)
                        self.assertFalse(retried)
                    pager.close()
                self.assertEqual(retried, [] if issued else [paid])
                self.assertIsNone(pager._deferred_activity_readers)
                self.assertIsNone(reader.lease)
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT 1 FROM leases WHERE token=? AND state='pending'", (token,)).fetchall())

    @torch.no_grad()
    def test_original_first_stop_is_checked_before_paying_for_the_pair(self):
        with owned() as (pager, ledger, args):
            stop = InterruptedError("stop before any KV read grant")
            q, key, value = args[:3]
            with patch.object(pager, "check_cancelled", side_effect=stop), patch.object(ledger, "reserve",
                    wraps=ledger.reserve) as admission:
                with self.assertRaises(InterruptedError) as raised:
                    P.maybe_read_pair(pager, key, value, 0, 64, q.device, q.dtype)
            self.assertIs(raised.exception, stop)
            admission.assert_not_called()

    @torch.no_grad()
    def test_late_value_reader_uses_literal_arguments_without_repeating_key(self):
        with owned() as (pager, _ledger, args):
            q, key, value = args[:3]
            with patch.object(P, "maybe_read_pair", return_value=None):
                expected = bits(W._attention_forward(*args))
            actual_read, read_bytes = value.read, pager._read_activity_bytes
            calls, reads = [], []

            def only_original_arguments(start, end, device):
                calls.append((start, end))
                return actual_read(start, end, device)

            def change_value_after_first_read(handle, count):
                result = read_bytes(handle, count)
                reads.append(count)
                if len(reads) == 1:
                    value.read = only_original_arguments
                return result

            try:
                with patch.object(pager, "_read_activity_bytes", change_value_after_first_read):
                    self.assertEqual(bits(W._attention_forward(*args)), expected)
            finally:
                if "read" in vars(value):
                    del value.read
            self.assertEqual(reads, [16384] * 4)
            self.assertEqual(calls, [(0, 64), (64, 128)])

    @torch.no_grad()
    def test_changed_value_file_still_fails_its_original_digest_check(self):
        with owned() as (pager, _ledger, args):
            W._attention_forward(*args)
            page = pager._pages[args[2].pages[0]]
            with page.path.open("r+b") as file:
                different = bytes((file.read(1)[0] ^ 1,))
                file.seek(0)
                file.write(different)
            with patch.object(P, "maybe_read_pair", return_value=None), self.assertRaises(ValueError) as stock:
                W._attention_forward(*args)
            with self.assertRaises(ValueError) as paired:
                W._attention_forward(*args)
            self.assertIn("checksum", str(paired.exception))
            self.assertEqual(str(paired.exception), str(stock.exception))

    @torch.no_grad()
    def test_multifragment_public_decode_retains_original_assembly_and_bytes(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed), owned(fixed, page_tokens=32) as (pager, ledger, args):
                q, key, value = args[:3]
                read = lambda: W.exact_causal_attention(q, key, value, position_offset=127,
                    query_chunk_tokens=1, key_chunk_tokens=64, pager=pager)
                with patch.object(P, "_fragment_plan", return_value=None):
                    reference = bits((read(),))
                rng, records = torch.get_rng_state().clone(), []
                original = P._Pair.retire

                def witness(holder):
                    if holder.fragment_sources is not None:
                        token = holder.lease._lease.token
                        with ledger._transaction() as db:
                            row = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                        records.append((holder.used, holder.amount, row))
                    return original(holder)

                with patch.object(P._Pair, "retire", witness):
                    self.assertEqual(bits((read(),)), reference)
                self.assertEqual(records, [(4, 49152, (32768, "allocated"))] * 2)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_wide_cold_fragment_window_keeps_exact_contents_and_layout_caps(self):
        for page_tokens, fragments, fixed in ((27, 5, False), (22, 6, False), (19, 7, False),
                (16, 8, False), (16, 8, True), (12, 11, False), (8, 16, False), (7, 19, False),
                (7, 19, True), (4, 32, False), (4, 32, True), (3, 43, False)):
            with self.subTest(fragments=fragments, fixed=fixed), owned(fixed, page_tokens=page_tokens) as (pager, ledger, args):
                query, key, value = args[:3]
                self.assertEqual((len(key.pages), len(value.pages)), (fragments, fragments))
                read = lambda: W.exact_causal_attention(query, key, value, position_offset=127,
                    query_chunk_tokens=1, key_chunk_tokens=128, pager=pager)
                frontier = (tuple(key.pages), tuple(value.pages), tuple(key.ends), tuple(value.ends))
                rng = torch.get_rng_state().clone()
                with patch.object(P, "_WIDE_FRAGMENT_LIMIT", 4):
                    reference = bits((read(),))

                retired, original = [], P._Pair.retire
                def observe_release(holder):
                    if holder.fragment_sources is not None:
                        token = holder.lease._lease.token
                        with ledger._transaction() as db:
                            record = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                        retired.append((holder.used, holder.amount, record))
                    return original(holder)

                with patch.object(P._Pair, "retire", observe_release):
                    self.assertEqual(bits((read(),)), reference)
                # A fixed-tail-capable cursor can still hold entirely raw
                # pages; only a genuinely provisioned extent keeps the cap.
                ordinary = all(pager._pages[identifier].capacity is None for identifier in key.pages + value.pages)
                qualified = fragments <= 16 or ordinary and fragments <= 32
                self.assertEqual(retired, [(2 * fragments, 98304, (65536, "allocated"))] if qualified else [])
                if not qualified:
                    with patch.object(P, "_plan", wraps=P._plan) as planned:
                        self.assertIsNone(P._fragment_plan(key, 0, 128, pager, W, None))
                    self.assertEqual(planned.call_count, 8)
                self.assertEqual((tuple(key.pages), tuple(value.pages), tuple(key.ends), tuple(value.ends)), frontier)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                with ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_thirty_two_fragment_window_does_not_replay_late_value_stop(self):
        placements = (("cpu", False), ("mps", True)) if torch.backends.mps.is_available() else (("cpu", False),)
        for device, selected in placements:
            with self.subTest(device=device), owned(device=device, selected=selected, page_tokens=8,
                    length=256, heads=4, width=64) as (pager, ledger, args):
                query, key, value = args[:3]
                def read():
                    return W.exact_causal_attention(query, key, value, position_offset=255,
                        query_chunk_tokens=1, key_chunk_tokens=256, pager=pager)
                original, retire = pager._read_activity_bytes, P._Pair.retire
                calls, paid = [], []
                stop = InterruptedError("original 29th value fragment stop")
                def on_read(handle, count):
                    stat = os.fstat(handle.fileno())
                    calls.append((stat.st_dev, stat.st_ino, count))
                    if len(calls) == 61:
                        raise stop
                    return original(handle, count)
                def on_retire(holder):
                    if holder.fragment_sources is not None and holder.lease is not None:
                        paid.append(holder.used)
                    return retire(holder)
                with patch.object(pager, "_read_activity_bytes", on_read), patch.object(P._Pair, "retire", on_retire):
                    with patch.object(P, "_ORDINARY_FRAGMENT_LIMIT", 16), self.assertRaises(InterruptedError) as reference:
                        read()
                    expected = tuple(calls)
                    calls.clear()
                    with self.assertRaises(InterruptedError) as actual:
                        read()
                self.assertIs(reference.exception, stop)
                self.assertIs(actual.exception, stop)
                self.assertEqual(tuple(calls), expected)
                self.assertEqual(paid, [61])
                self.assertIsNone(pager._deferred_activity_readers)
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_wide_window_delivers_same_stop_without_replay_at_late_value_page(self):
        with owned(page_tokens=8) as (pager, ledger, args):
            query, key, value = args[:3]
            read = lambda: W.exact_causal_attention(query, key, value, position_offset=127,
                query_chunk_tokens=1, key_chunk_tokens=128, pager=pager)
            stock_read, retire = pager._read_activity_bytes, P._Pair.retire
            reads, paid = [], []
            stop = InterruptedError("original thirteenth V payload Stop")

            def stop_in_reader(handle, count):
                info = os.fstat(handle.fileno())
                reads.append((info.st_dev, info.st_ino, count))
                if len(reads) == 29:  # all sixteen K fragments, then the thirteenth V
                    raise stop
                return stock_read(handle, count)

            def witness(holder):
                if holder.fragment_sources is not None and holder.lease is not None:
                    paid.append(holder.used)
                return retire(holder)

            with patch.object(pager, "_read_activity_bytes", stop_in_reader), patch.object(P._Pair, "retire", witness):
                with patch.object(P, "_WIDE_FRAGMENT_LIMIT", 8), self.assertRaises(InterruptedError) as stock:
                    read()
                reference_reads = tuple(reads)
                reads.clear()
                with self.assertRaises(InterruptedError) as wider:
                    read()
            self.assertIs(stock.exception, stop)
            self.assertIs(wider.exception, stop)
            self.assertEqual(tuple(reads), reference_reads)
            self.assertEqual(paid, [29])
            self.assertIsNone(pager._deferred_activity_readers)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_wider_ordinary_window_does_not_raise_shared_split_file_cap(self):
        with owned(split_tail=True, page_tokens=32, length=256) as (pager, ledger, args):
            query, key, value = args[:3]
            self.assertEqual((len(key.pages), len(value.pages)), (9, 9))
            self.assertTrue(key._has_split_layout and value._has_split_layout)
            def read():
                return W.exact_causal_attention(query, key, value, position_offset=255,
                    query_chunk_tokens=1, key_chunk_tokens=256, pager=pager)
            with patch.object(P, "_split_fragment_plan", return_value=None):
                reference = bits((read(),))
            with patch.object(P._Pair, "retire", autospec=True, side_effect=P._Pair.retire) as paired:
                self.assertEqual(bits((read(),)), reference)
            paired.assert_not_called()
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_original_window_keeps_one_mebibyte_per_side_without_large_qualification(self):
        for page_tokens, width, qualified in ((32, 128, True), (32, 129, False), (8, 128, True), (8, 129, False)):
            with self.subTest(page_tokens=page_tokens, width=width), owned(page_tokens=page_tokens,
                    length=256, heads=8, width=width) as (pager, ledger, args):
                query, key, value = args[:3]
                read = lambda: W.exact_causal_attention(query, key, value, position_offset=255,
                    query_chunk_tokens=1, key_chunk_tokens=256, pager=pager)
                with patch.object(P, "_WIDE_FRAGMENT_LIMIT", 4):
                    reference = bits((read(),))
                seen, original = [], P._Pair.retire

                def record(holder):
                    if holder.fragment_sources is not None:
                        seen.append((holder.used, holder.amount))
                    return original(holder)

                with patch.object(P._Pair, "retire", record), patch.object(P, "_LARGE_ORDINARY_WINDOW_BYTES", O.MIB):
                    self.assertEqual(bits((read(),)), reference)
                self.assertEqual(seen, [(2 * 256 // page_tokens, 3 * O.MIB)] if qualified else [])
                with ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_large_ordinary_window_respects_existing_compute_limit_and_raw_layout(self):
        for heads, width, length, page_tokens, fixed, compute_mib, expect in (
                (32, 128, 256, 16, False, 32, True), (32, 129, 256, 16, False, 32, False),
                (16, 128, 256, 16, False, 7, False), (8, 64, 513, 32, True, 32, False)):
            with self.subTest(heads=heads, width=width, fixed=fixed, compute_mib=compute_mib), owned(fixed=fixed,
                    page_tokens=page_tokens, length=length, heads=heads, width=width,
                    tile_budget_bytes=compute_mib * O.MIB, spill_budget_bytes=24 * O.MIB) as (pager, _, args):
                _, key, _ = args[:3]
                if fixed:
                    self.assertIsNotNone(pager._pages[key.pages[-1]].capacity)
                plan = P._fragment_plan(key, 0, key.length, pager, W, None)
                self.assertEqual(plan is not None, expect)
                if expect:
                    self.assertEqual((len(plan), sum(part[3] for part in plan)), (16, 4 * O.MIB))
        # Even an otherwise eligible wide window must not start lending a
        # larger grant across original resident-tail accounting.
        with owned(page_tokens=16, length=240, heads=16, width=128,
                tile_budget_bytes=32 * O.MIB, spill_budget_bytes=24 * O.MIB) as (pager, _, args):
            _, key, value = args[:3]
            pager.resident_budget_bytes = 2 * 16 * 16 * 128 * 4
            for sequence in (key, value):
                sequence.append(torch.zeros((1, 16, 16, 128)))
                self.assertIsNotNone(pager._pages[sequence.pages[-1]].tensor)
                self.assertIsNone(P._fragment_plan(sequence, 0, sequence.length, pager, W, None, resident_tail=True))

    @torch.no_grad()
    def test_large_ordinary_window_falls_back_after_exact_native_grant_refusal(self):
        for page_tokens in (16, 256):
            with self.subTest(page_tokens=page_tokens), owned(page_tokens=page_tokens, length=256, heads=16,
                    width=128, tile_budget_bytes=32 * O.MIB, spill_budget_bytes=24 * O.MIB) as (pager, ledger, args):
                query, key, value = args[:3]
                metrics = ('pageReads', 'bytesRead', 'bytesTransferred', 'cancellationChecks')
                def read():
                    for page in pager._pages.values():
                        page.verified_stat = None
                    before = tuple(pager._metrics[name] for name in metrics)
                    result = W._attention_forward(query, key, value, 255, 1, 256, 0., 917, pager)
                    return bits(result), tuple(pager._metrics[name] - n for name,n in zip(metrics, before))
                with patch.object(P, '_LARGE_ORDINARY_WINDOW_BYTES', O.MIB):
                    literal = read()
                # Refuse exactly the optional aggregate allocation at the real
                # native quota transaction, never individual stock pages.
                amount = 6 * O.MIB
                with deny_large_pair_in_native_ram_scope(ledger, amount) as denied:
                    self.assertEqual(read(), literal)
                self.assertEqual(denied, [amount])
                self.assertIsNone(pager._deferred_activity_readers)
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_real_page_range_denial_does_not_reclaim_or_replay(self):
        from omni_core import exact_prefix_reuse
        with owned(page_tokens=32) as (pager, ledger, args):
            q, key, value = args[:3]
            reference = bits((key.read(0, 64, q.device), value.read(0, 64, q.device)))
            calls, reads = [], []
            recover, original_read = P._fragment_denial_or_recover, pager._read_activity_bytes
            ledger.set_ram_ceiling(0)

            def denied(holder, error, label):
                result = recover(holder, error, label)
                calls.append(result)
                ledger.set_ram_ceiling(None)
                return result

            def record(handle, count):
                reads.append(count)
                return original_read(handle, count)

            try:
                with patch.object(P, "_fragment_denial_or_recover", denied), patch.object(pager, "_read_activity_bytes", record), patch.object(
                        exact_prefix_reuse, "reclaim_optional_prefixes", side_effect=AssertionError("optional attempt cannot reclaim")):
                    result = P.maybe_read_pair(pager, key, value, 0, 64, q.device, q.dtype)
                    self.assertEqual(bits(result), reference)
            finally:
                ledger.set_ram_ceiling(None)
            self.assertEqual(calls, [True])
            self.assertEqual(reads, [8192] * 4)

    @torch.no_grad()
    def test_multifragment_reader_fallback_preserves_late_stop_without_replay(self):
        with owned(page_tokens=32) as (pager, ledger, args):
            q, key, value = args[:3]
            read_range, read_bytes, records, payloads = pager.read_page_range, pager._read_activity_bytes, [], []
            first_stop = InterruptedError("stop before first fragment grant")
            with patch.object(pager, "check_cancelled", side_effect=first_stop), patch.object(P._Pair, "claim",
                    side_effect=AssertionError("Stop should occur before attempting any paired grant")):
                with self.assertRaises(InterruptedError) as blocked:
                    P.maybe_read_pair(pager, key, value, 0, 64, q.device, q.dtype)
            self.assertIs(blocked.exception, first_stop)

            late_stop = InterruptedError("stop at later ordinary V fragment")

            def original_signature_only(identifier, start, end, *, device=None):
                records.append(identifier)
                if identifier == value.pages[0]:
                    raise late_stop
                return read_range(identifier, start, end, device=device)

            def change_after_read(handle, count):
                result = read_bytes(handle, count)
                payloads.append(count)
                if len(payloads) == 1:
                    pager.read_page_range = original_signature_only
                return result

            try:
                with patch.object(pager, "_read_activity_bytes", change_after_read), self.assertRaises(InterruptedError) as caught:
                    P.maybe_read_pair(pager, key, value, 0, 64, q.device, q.dtype)
            finally:
                if "read_page_range" in vars(pager):
                    del pager.read_page_range
            self.assertIs(caught.exception, late_stop)
            self.assertEqual(records, [key.pages[1], value.pages[0]])
            self.assertEqual(payloads, [8192] * 2)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_multifragment_lost_reserve_ack_retires_same_committed_token(self):
        with owned(page_tokens=32) as (pager, ledger, args):
            q, key, value = args[:3]
            transact, issued, reads = ledger._transaction, [], []
            stop = InterruptedError("lost acknowledgement after the real RAM grant committed")

            @contextmanager
            def lose_commit_ack():
                with transact() as db:
                    yield db
                    row = db.execute("SELECT token FROM leases WHERE kind='ram' AND state='pending' AND bytes=49152").fetchone()
                if row and not issued:
                    issued.append(row[0])
                    raise stop

            with patch.object(ledger, "_transaction", lose_commit_ack), patch.object(pager, "_read_activity_bytes",
                    side_effect=lambda *rest: reads.append(rest)), self.assertRaises(InterruptedError) as caught:
                P.maybe_read_pair(pager, key, value, 0, 64, q.device, q.dtype)
            self.assertIs(caught.exception, stop)
            self.assertEqual(len(issued), 1)
            self.assertEqual(reads, [])
            with ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (issued[0],)).fetchone())

    @torch.no_grad()
    def test_multifragment_unavailable_ack_proof_parks_exact_owner_until_retry(self):
        with owned(page_tokens=32) as (pager, ledger, args):
            q, key, value = args[:3]
            transact, issued = ledger._transaction, []
            stop = InterruptedError("lost real RAM grant acknowledgement")
            unavailable = OSError("original grant proof temporarily unavailable")

            @contextmanager
            def lose_commit_ack():
                with transact() as db:
                    yield db
                    row = db.execute("SELECT token FROM leases WHERE kind='ram' AND state='pending' AND bytes=49152").fetchone()
                if row and not issued:
                    issued.append(row[0])
                    raise stop

            with patch.object(ledger, "_transaction", lose_commit_ack), patch.object(P,
                    "_fragment_denial_or_recover", side_effect=unavailable), patch.object(pager, "_read_activity_bytes") as payload:
                with self.assertRaises(InterruptedError) as stopped:
                    P.maybe_read_pair(pager, key, value, 0, 64, q.device, q.dtype)
                payload.assert_not_called()
            self.assertIs(stopped.exception, stop)
            self.assertIs(stop.cleanup_error, unavailable)
            self.assertIs(stop.retirement_owner, pager)
            self.assertIs(pager._deferred_activity_readers._fragment_admission_error, stop)
            self.assertTrue(pager._deferred_activity_readers._fragment_admission_pending)
            self.assertEqual(len(issued), 1)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT state FROM leases WHERE token=?", (issued[0],)).fetchone(), ("pending",))
            key.close(); value.close(); pager.close()
            self.assertIsNone(pager._deferred_activity_readers)
            with ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (issued[0],)).fetchone())


    def _assert_exact_prefill_window(self, device, heads, width, queries, tile, length, page, budget, *, query_tile=None):
        if budget is None:
            required = W.attention_tile_bytes(1, heads, width, query_tile or 64, tile, 4)
            budget = (required + 16383) // 16384 * 16384
        with self.subTest(device=device, heads=heads, width=width, tile=tile), owned(device=device,
                heads=heads, width=width, length=length, page_tokens=page,
                tile_budget_bytes=budget, spill_budget_bytes=16 << 20) as (pager, ledger, args):
            _, key, value = args[:3]
            query = torch.randn((1, heads, queries, width), generator=torch.Generator().manual_seed(1404)).to(device)
            q_chunk, k_chunk = W._tile_shape(query, 256, 256, False, pager)
            if query_tile is None:
                self.assertGreaterEqual(q_chunk, queries)
            else:
                self.assertEqual(q_chunk, query_tile)
            self.assertEqual(k_chunk, tile)
            frontier = tuple((tuple(seq.pages), tuple(seq.ends), seq.length) for seq in (key, value))
            cpu_rng = torch.get_rng_state().clone()
            mps_rng = torch.mps.get_rng_state().clone() if device == "mps" else None
            gate_name = ("_PAIRED_KV_PREFILL_LARGE_QUERIES" if queries in (128, 256) else
                "_PAIRED_KV_PREFILL" if tile == 256 else "_PAIRED_KV_PREFILL_SMALL_TILES")
            gate = getattr(W, gate_name)
            names = ("pageReads", "bytesRead", "bytesTransferred", "cancellationChecks")

            def arm(enabled):
                for item in pager._pages.values():
                    item.verified_stat = None
                before = tuple(pager._metrics[name] for name in names)
                with patch.object(W, gate_name, gate if enabled else frozenset()):
                    result = W._attention_forward(query, key, value, length - queries, q_chunk, k_chunk, 0.0, 917, pager, True)
                counts = tuple(pager._metrics[name] - start for start, name in zip(before, names))
                return tuple((bits((item,)), item.shape, item.stride(), item._version) for item in result), counts

            expected = arm(False)
            retire, recorded = P._Pair.retire, []

            def observe(holder):
                if holder.lease is not None:
                    token = holder.lease._lease.token
                    with ledger._transaction() as db:
                        recorded.append((holder.used, holder.amount, token,
                            db.execute("SELECT state FROM leases WHERE token=?", (token,)).fetchone()))
                return retire(holder)

            with patch.object(P._Pair, "retire", observe):
                self.assertEqual(arm(True), expected)
            key_limits = [length - queries + min(start + q_chunk, queries) for start in range(0, queries, q_chunk)]
            self.assertEqual(len(recorded), sum(math.ceil(limit / tile) for limit in key_limits))
            for reads, amount, token, state in recorded:
                self.assertEqual(reads, 2 * tile // page)
                self.assertEqual(amount, 3 * tile * heads * width * 4)
                self.assertIn(state, (("allocated",), ("pending",)))
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT 1 FROM leases WHERE token=? AND state='pending'", (token,)).fetchall())
            self.assertEqual(frontier, tuple((tuple(seq.pages), tuple(seq.ends), seq.length) for seq in (key, value)))
            self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
            if mps_rng is not None:
                self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))

    @torch.no_grad()
    def test_sixteen_head_prefill_keeps_exact_wide_page_ownership_and_tensors(self):
        self._assert_exact_prefill_window("cpu", 16, 96, 32, 256, 256, 64, 64 << 20)
        if torch.backends.mps.is_available():
            self._assert_exact_prefill_window("mps", 16, 256, 32, 256, 256, 64, 64 << 20)

    @torch.no_grad()
    def test_narrow_prefill_pairs_keep_exact_wide_and_32_key_ownership(self):
        self._assert_exact_prefill_window("cpu", 4, 64, 4, 32, 128, 16, 512 << 10)
        self._assert_exact_prefill_window("cpu", 16, 128, 32, 64, 256, 32, None)
        if torch.backends.mps.is_available():
            self._assert_exact_prefill_window("mps", 16, 256, 32, 128, 256, 32, None)

    @torch.no_grad()
    def test_extended_sixteen_head_prefill_preserves_ordered_tiles_and_page_ownership(self):
        devices = ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",)
        for device in devices:
            for queries, q_tile, k_tile in ((16, 64, 64), (64, 128, 128),
                    (128, 128, 128), (128, 128, 256), (256, 128, 128)):
                self._assert_exact_prefill_window(device, 16, 64, queries, k_tile, 512, 32, None, query_tile=q_tile)


class MetalColdKVPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (torch.backends.mps.is_available() and P._qualified_runtime() and J.initialize_at_worker_startup()):
            raise unittest.SkipTest("qualified spilled Metal KV runtime unavailable")

    @torch.no_grad()
    def test_shared_seam_device_denial_retries_upload_without_reopening_either_extent(self):
        with owned(device="mps", split_tail=True) as (pager, ledger, args):
            query, key, value = args[:3]
            read = lambda: W.exact_causal_attention(query, key, value, position_offset=127,
                query_chunk_tokens=1, key_chunk_tokens=128, pager=pager)
            with patch.object(P, "_split_fragment_plan", return_value=None):
                expected = bits((read(),))
            manager = pager.resource_policy.device_resources
            original_entry, reader = manager._entry, pager._verified_page_file
            seen, denials = [], []

            @contextmanager
            def count_read(page, **kwargs):
                seen.append(page.identifier)
                with reader(page, **kwargs) as handle:
                    yield handle

            def deny_last(execution_device, *args, **kwargs):
                device, budget = original_entry(execution_device, *args, **kwargs)
                if torch.device(execution_device).type == "mps" and len(seen) == 6 and not denials:
                    with ledger._transaction() as db:
                        host = db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending' AND bytes=98304").fetchone()[0]
                    if host:
                        denials.append(True)
                        device = {**device, "availableBytes": 0}
                return device, budget

            transferred = pager._metrics["bytesTransferred"]
            with patch.object(manager, "_entry", deny_last), patch.object(pager, "_verified_page_file", count_read):
                self.assertEqual(bits((read(),)), expected)
            self.assertEqual(seen, key.pages + value.pages)
            self.assertEqual(denials, [True])
            self.assertEqual(pager._metrics["bytesTransferred"] - transferred, 65536)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_actual_uploads_and_cpu_gpu_rng_match_ordinary(self):
        for fixed, selected in ((False, False), (True, False), (True, True)):
            with self.subTest(fixed=fixed, selected=selected), owned(fixed, "mps", selected=selected) as (pager, ledger, args):
                if selected:
                    drive, = pager.resource_policy.device_resources.settings["storageDirectories"]
                    self.assertTrue(all(pager._pages[identifier].path.is_relative_to(drive)
                        and pager._pages[identifier].backing.placed_open is not None
                        for seq in args[1:3] for identifier in seq.pages))
                cpu_rng, mps_rng = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
                with patch.object(P, "maybe_read_pair", return_value=None):
                    expected = bits(W._attention_forward(*args))
                read_bytes, transferred = pager._metrics["bytesRead"], pager._metrics["bytesTransferred"]
                original, calls = P._Pair.upload_if_owned, []

                def watch(pair, tensor, device, count):
                    calls.append((tensor.device.type, device.type, count))
                    return original(pair, tensor, device, count)

                with patch.object(P._Pair, "upload_if_owned", watch), patch.object(ledger, "reserve", wraps=ledger.reserve) as ram:
                    self.assertEqual(bits(W._attention_forward(*args)), expected)
                self.assertEqual(calls, [("cpu", "mps", 16384)] * 4)
                self.assertEqual([entry.args[2] for entry in ram.call_args_list if entry.args[1] == "ram"].count(49152), 2)
                self.assertEqual(pager._metrics["bytesRead"] - read_bytes, 65536)
                self.assertEqual(pager._metrics["bytesTransferred"] - transferred, 65536)
                self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
                self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_rng))

    @torch.no_grad()
    def test_fragmented_metal_retains_each_original_upload_with_one_host_window(self):
        for page_tokens, fixed, selected in ((64, False, False), (32, False, False),
                (16, False, False), (16, True, True), (8, False, False), (8, False, True)):
            with self.subTest(page_tokens=page_tokens, fixed=fixed, selected=selected), \
                    owned(fixed, "mps", selected=selected, page_tokens=page_tokens) as (pager, ledger, args):
                query, key, value = args[:3]
                read = lambda: W.exact_causal_attention(query, key, value, position_offset=127,
                    query_chunk_tokens=1, key_chunk_tokens=128, pager=pager)
                with patch.object(P, "_fragment_plan", return_value=None):
                    reference = bits((read(),))
                rng = (torch.get_rng_state().clone(), torch.mps.get_rng_state().clone())
                observed, uploaded, retire, upload = [], [], P._Pair.retire, P._Pair.upload_if_owned

                def count_upload(holder, tensor, device, size):
                    uploaded.append((tensor.device.type, device.type, size))
                    return upload(holder, tensor, device, size)

                def record(holder):
                    if holder.fragment_sources is not None:
                        with ledger._transaction() as db:
                            row = db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (holder.lease._lease.token,)).fetchone()
                        observed.append((holder.used, holder.total, row))
                    return retire(holder)

                before = pager._metrics["bytesTransferred"]
                with patch.object(P._Pair, "retire", record), patch.object(P._Pair, "upload_if_owned", count_upload):
                    self.assertEqual(bits((read(),)), reference)
                count = 2 * (128 // page_tokens)
                self.assertEqual(observed, [(count, 0, (98304, "pending"))])
                self.assertEqual(uploaded, [("cpu", "mps", page_tokens * 256)] * count)
                self.assertEqual(pager._metrics["bytesTransferred"] - before, 65536)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng[0]))
                self.assertTrue(torch.equal(torch.mps.get_rng_state(), rng[1]))
                with ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_wide_metal_upload_retry_or_stop_never_replays_a_fragment(self):
        for page_tokens, interrupt in ((16, False), (16, True), (8, False), (8, True)):
            with self.subTest(page_tokens=page_tokens, interrupt=interrupt), \
                    owned(False, "mps", page_tokens=page_tokens) as (pager, ledger, args):
                query, key, value = args[:3]
                read = lambda: W.exact_causal_attention(query, key, value, position_offset=127,
                    query_chunk_tokens=1, key_chunk_tokens=128, pager=pager)
                with patch.object(P, "_fragment_plan", return_value=None):
                    reference = bits((read(),))
                manager = pager.resource_policy.device_resources
                real_entry, payload = manager._entry, pager._read_activity_bytes
                reads, blocked = [], []
                stop = InterruptedError("original wide V device-admission Stop")
                fragments, page_bytes = 128 // page_tokens, page_tokens * 256
                fault_at = 2 * fragments - 3

                def record_payload(handle, count):
                    reads.append(count)
                    return payload(handle, count)

                def deny_once(execution_device, *args, **kwargs):
                    device, budget = real_entry(execution_device, *args, **kwargs)
                    if torch.device(execution_device).type == "mps" and len(reads) == fault_at and not blocked:
                        with ledger._transaction() as db:
                            pending = db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending' AND bytes=98304").fetchone()[0]
                        if pending:
                            blocked.append(True)
                            if interrupt:
                                raise stop
                            device = {**device, "availableBytes": 0}
                    return device, budget

                before = pager._metrics["bytesTransferred"]
                with patch.object(manager, "_entry", deny_once), patch.object(pager, "_read_activity_bytes", record_payload):
                    if interrupt:
                        with self.assertRaises(InterruptedError) as received:
                            read()
                        self.assertIs(received.exception, stop)
                    else:
                        self.assertEqual(bits((read(),)), reference)
                self.assertEqual(blocked, [True])
                self.assertEqual(reads, [page_bytes] * (fault_at if interrupt else 2 * fragments))
                self.assertEqual(pager._metrics["bytesTransferred"] - before,
                    (fault_at - 1 if interrupt else 2 * fragments) * page_bytes)
                with ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_headroom_retry_drops_batch_without_repeating_reads_or_uploads(self):
        with owned(False, "mps") as (pager, ledger, args):
            with patch.object(P, "maybe_read_pair", return_value=None):
                expected = bits(W._attention_forward(*args))
            manager = pager.resource_policy.device_resources
            receive, read = manager._entry, pager._read_activity_bytes
            reads, refusals = [], []

            def watch(handle, count):
                reads.append(count)
                return read(handle, count)

            def bounded(execution_device, *rest, **kwargs):
                device, budget = receive(execution_device, *rest, **kwargs)
                if torch.device(execution_device).type == "mps" and len(reads) == 1 and not refusals:
                    with ledger._transaction() as db:
                        pending = db.execute("SELECT COUNT(*) FROM leases WHERE kind='ram' AND state='pending' AND bytes=49152").fetchone()[0]
                    if pending:
                        refusals.append(True)
                        device = {**device, "availableBytes": 0}
                return device, budget

            transferred = pager._metrics["bytesTransferred"]
            with patch.object(manager, "_entry", bounded), patch.object(pager, "_read_activity_bytes", watch):
                self.assertEqual(bits(W._attention_forward(*args)), expected)
            self.assertEqual(refusals, [True])
            self.assertEqual(reads, [16384] * 4)
            self.assertEqual(pager._metrics["bytesTransferred"] - transferred, 65536)

    @torch.no_grad()
    def test_original_stop_during_live_upload_admission_is_not_retried(self):
        with owned(False, "mps") as (pager, _ledger, args):
            manager = pager.resource_policy.device_resources
            entry, read = manager._entry, pager._read_activity_bytes
            reads, interrupted = [], []
            stop = InterruptedError("original Stop during MPS upload admission")

            def watch(handle, count):
                reads.append(count)
                return read(handle, count)

            def stopping(execution_device, *rest, **kwargs):
                if torch.device(execution_device).type == "mps" and reads:
                    interrupted.append(1)
                    raise stop
                return entry(execution_device, *rest, **kwargs)

            with patch.object(manager, "_entry", stopping), patch.object(pager, "_read_activity_bytes", watch):
                with self.assertRaises(InterruptedError) as raised:
                    W._attention_forward(*args)
            self.assertIs(raised.exception, stop)
            self.assertEqual(interrupted, [1])
            self.assertEqual(reads, [16384])
