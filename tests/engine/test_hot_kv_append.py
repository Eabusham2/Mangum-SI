"""Actual CPU hot append/attention with native policy and private SQLite."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omni_core import hot_kv_append as H, jsonl_span_runtime as J
from omni_core import offload as O, working_attention_paging as W
from omni_core.shared_resource_ledger import SharedResourceLedger


@contextmanager
def owned(*, previous=32, heads=4, page_tokens=64, resident_budget=O.MIB, tile_budget=O.MIB):
    with TemporaryDirectory(prefix="hot-append-decode-test-") as directory:
        root = Path(directory).resolve()
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        policy = O.ResourcePolicy(root, disk_reserve_bytes=O.GIB, ram_reserve_bytes=O.MIB,
            shared_resource_owner_id="hot-append-test", shared_ledger=ledger,
            shared_storage_pool_bytes=8 * O.MIB, execution_device="cpu")
        pager = W.WorkingAttentionPager(root / "pages", resident_budget_bytes=resident_budget,
            scratch_budget_bytes=4 * O.MIB, device_tile_budget_bytes=tile_budget,
            resource_policy=policy, page_tokens=page_tokens, compute_device=torch.device("cpu"))
        gen = torch.Generator().manual_seed(2355)
        initial = torch.randn((1, heads, previous, 64), generator=gen)
        incoming = torch.randn((1, heads, 1, 64), generator=gen)
        query = torch.randn((1, heads, 1, 64), generator=gen)
        cursor = pager.sequence(initial)
        try:
            yield pager, ledger, cursor, initial, incoming, query
        finally:
            cursor.close()
            pager.close()
            with ledger._transaction() as db:
                assert not db.execute("SELECT 1 FROM leases WHERE state='pending'").fetchall()


def bits(value):
    return value.detach().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()


class HotKVAppendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not H._qualified_runtime() or not J.initialize_at_worker_startup():
            raise unittest.SkipTest("needs the qualified M1/Torch RAM append path")

    @torch.no_grad()
    def test_hot_append_and_attention_keep_exact_cache_parent_and_rng(self):
        for previous, heads, tokens in ((32, 4, 64), (63, 8, 64), (127, 4, 64),
                (16, 4, 256), (64, 8, 256), (128, 4, 256), (1023, 8, 256)):
            budget = O.MIB if tokens == 64 else 8 * O.MIB
            with self.subTest(tokens=previous, heads=heads), owned(previous=previous, heads=heads, page_tokens=tokens,
                    resident_budget=budget, tile_budget=budget) as (pager, ledger, retained, initial, incoming, query):
                frozen, rng, seen = pager.content_signatures(retained.pages), torch.get_rng_state().clone(), []
                mark = H._HotTail.mark_allocated

                def inspect(holder, size):
                    token = holder.lease._lease.token
                    with ledger._transaction() as db:
                        capture = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                    seen.append((size, capture))
                    return mark(holder, size)

                def run(use):
                    key, val = retained.fork(), retained.fork()
                    try:
                        cm = (patch.object(H._HotTail, "mark_allocated", inspect) if use else
                            patch.object(W, "_open_hot_append_scratch", return_value=None))
                        with cm:
                            key.append(incoming); val.append(-incoming)
                            result = W._attention_forward(query, key, val, previous, 1, tokens, 0., 0, pager)
                        return tuple(map(bits, (*result, key.read(0, previous + 1, query.device),
                            val.read(0, previous + 1, query.device))))
                    finally:
                        key.close(); val.close()

                self.assertEqual(run(True), run(False))
                size = (previous % tokens + 1) * heads * 64 * 4
                self.assertEqual(seen, [(size, (4 * size, "pending"))] * 2)
                self.assertEqual(frozen, pager.content_signatures(retained.pages))
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_early_tail_and_large_unmeasured_page_leave_original_reservations(self):
        for previous in (15, 256):
            with self.subTest(previous=previous), owned(previous=previous, heads=8, page_tokens=512,
                    resident_budget=4 * O.MIB, tile_budget=4 * O.MIB) as (pager, _, cursor, initial, incoming, query):
                with patch.object(H, "maybe_scratch", side_effect=AssertionError("unqualified hot tail")):
                    cursor.append(incoming)
                self.assertEqual(bits(cursor.read(0, previous + 1, query.device)), bits(torch.cat((initial, incoming), dim=2)))

    @torch.no_grad()
    def test_real_coalesced_refusal_restores_the_two_stock_admissions(self):
        from omni_core import exact_prefix_reuse
        with owned() as (pager, ledger, cursor, initial, incoming, query):
            restored, recover, prepay = [], H._HotTail.recover, H._HotTail._prepay

            def tighten(holder):
                ledger.set_ram_ceiling(0)
                return prepay(holder)

            def observe(holder):
                result = recover(holder)
                restored.append(result)
                ledger.set_ram_ceiling(None)
                return result

            try:
                with patch.object(H._HotTail, "_prepay", tighten), patch.object(H._HotTail, "recover", observe), patch.object(exact_prefix_reuse,
                        "reclaim_optional_prefixes", side_effect=AssertionError("prepay must not reclaim")):
                    cursor.append(incoming)
            finally:
                ledger.set_ram_ceiling(None)
            self.assertEqual(restored, [True])
            self.assertEqual(bits(cursor.read(0, 33, query.device)), bits(torch.cat((initial, incoming), dim=2)))
            self.assertEqual(pager._spill_bytes, 0)

    @torch.no_grad()
    def test_late_pressure_drops_prepaid_page_before_considering_eviction(self):
        with owned() as (pager, ledger, cursor, initial, incoming, query):
            original, prepay, seen = pager._resource_status, H._HotTail._prepay, []

            def inject(holder):
                paid = prepay(holder)
                self.assertTrue(paid)
                token = holder.lease._lease.token

                def pressure(estimated=0):
                    status = original(estimated)
                    with ledger._transaction() as db:
                        pending = db.execute("SELECT bytes FROM leases WHERE token=?", (token,)).fetchone()[0]
                    if estimated == holder.size:
                        seen.append(pending)
                        status["memoryPressure"] = pending + estimated > holder.amount
                    return status

                pager._resource_status = pressure
                return paid

            try:
                with patch.object(H._HotTail, "_prepay", inject):
                    cursor.append(incoming)
            finally:
                if "_resource_status" in vars(pager):
                    del pager._resource_status
            size = 33 * 4 * 64 * 4
            self.assertEqual(seen, [4 * size, 3 * size])
            self.assertEqual(bits(cursor.read(0, 33, query.device)), bits(torch.cat((initial, incoming), dim=2)))
            self.assertEqual(pager._spill_bytes, 0)

    @torch.no_grad()
    def test_lost_combined_reserve_ack_leaves_original_hot_cache_and_retires_token(self):
        with owned() as (pager, ledger, cursor, initial, incoming, query):
            transact, tokens = ledger._transaction, []
            size = 33 * 4 * 64 * 4
            stop = InterruptedError("combined reserve committed before Stop")

            @contextmanager
            def lose_ack():
                with transact() as db:
                    yield db
                    row = db.execute("SELECT token FROM leases WHERE kind='ram' AND state='pending' AND bytes=?",
                        (4 * size,)).fetchone()
                if row is not None and not tokens:
                    tokens.append(row[0])
                    raise stop

            old_page = cursor.pages[-1]
            with patch.object(ledger, "_transaction", lose_ack), self.assertRaises(InterruptedError) as raised:
                cursor.append(incoming)
            self.assertIs(raised.exception, stop)
            self.assertEqual(len(tokens), 1)
            with transact() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (tokens[0],)).fetchone())
            self.assertEqual(cursor.pages, [old_page])
            self.assertEqual(bits(cursor.read(0, 32, query.device)), bits(initial))

    @torch.no_grad()
    def test_stop_keeps_the_exact_prepaid_release_for_pager_retry(self):
        with owned() as (pager, ledger, cursor, initial, incoming, query):
            prepay, release, tokens, calls = H._HotTail._prepay, ledger.release, [], []
            stop, unavailable = InterruptedError("append before hot page copy"), OSError("original grant held")

            def arm(holder):
                result = prepay(holder)
                self.assertTrue(result)
                tokens.append(holder.lease._lease.token)

                def cancel():
                    raise stop

                pager._cancelled = cancel
                return result

            def refuse(token):
                calls.append(token)
                if token in tokens:
                    raise unavailable
                return release(token)

            try:
                with patch.object(H._HotTail, "_prepay", arm), patch.object(ledger, "release", refuse), self.assertRaises(
                        InterruptedError) as raised:
                    cursor.append(incoming)
            finally:
                pager._cancelled = None
            self.assertIs(raised.exception, stop)
            self.assertIs(stop.cleanup_error, unavailable)
            self.assertIs(stop.retirement_owner, pager)
            self.assertEqual(tokens, calls)
            self.assertEqual(pager._deferred_activity_readers.lease._lease.token, tokens[0])
            self.assertEqual(bits(cursor.read(0, 32, query.device)), bits(initial))
            cursor.close()
            pager.close()
            with ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (tokens[0],)).fetchone())


class HotKVPairAppendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not H._qualified_runtime() or not J.initialize_at_worker_startup():
            raise unittest.SkipTest("needs the qualified M1/Torch RAM pair path")

    @torch.no_grad()
    def test_long_resident_pair_keeps_one_grant_and_exact_live_branches(self):
        for previous, heads in ((16, 4), (128, 4), (1023, 8)):
            with self.subTest(previous=previous, heads=heads), owned(previous=previous, heads=heads,
                    page_tokens=256, resident_budget=16 * O.MIB, tile_budget=8 * O.MIB) as (pager, ledger, parent, initial, incoming, query):
                value_parent = pager.sequence(-initial)
                key, value = parent.fork(), value_parent.fork()
                try:
                    seals = pager.content_signatures(parent.pages + value_parent.pages)
                    rng = torch.get_rng_state().clone()
                    seen, original = [], H._HotTail.mark_allocated

                    def observe(holder, exact):
                        token = holder.lease._lease.token
                        with ledger._transaction() as db:
                            lease = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                        seen.append((token, lease, exact))
                        return original(holder, exact)

                    with patch.object(H._HotTail, "mark_allocated", observe):
                        self.assertTrue(pager.append_hot_kv_pair(key, value, incoming, -incoming))
                    n = ((previous % 256) + 1) * heads * 64 * 4
                    self.assertEqual([item[1:] for item in seen], [((5 * n, "pending"), n), ((4 * n, "pending"), n)])
                    self.assertEqual(seen[0][0], seen[1][0])
                    self.assertEqual(bits(key.read(0, previous + 1, query.device)), bits(torch.cat((initial, incoming), dim=2)))
                    self.assertEqual(bits(value.read(0, previous + 1, query.device)), bits(-torch.cat((initial, incoming), dim=2)))
                    self.assertEqual(pager.content_signatures(parent.pages + value_parent.pages), seals)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    with ledger._transaction() as db:
                        self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE state='pending'").fetchone())
                finally:
                    key.close(); value.close(); value_parent.close()

    @torch.no_grad()
    def test_long_pair_rechecks_ram_ceiling_between_original_k_and_v(self):
        with owned(previous=128, heads=4, page_tokens=256, resident_budget=16 * O.MIB) as (
                pager, ledger, parent, initial, incoming, query):
            vp = pager.sequence(-initial)
            key, value = parent.fork(), vp.fork()
            original, pending, tightened = ledger._transaction, [], []
            size = 129 * 4 * 64 * 4

            @contextmanager
            def observe_partition():
                revoke = False
                with original() as db:
                    yield db
                    if not pending:
                        issued = db.execute("SELECT token FROM leases WHERE state='pending' AND kind='ram' AND bytes=?",
                            (5 * size,)).fetchone()
                        if issued is not None:
                            pending.append(issued[0])
                    elif not tightened:
                        row = db.execute("SELECT bytes,state FROM leases WHERE token=?", (pending[0],)).fetchone()
                        revoke = row == (4 * size, "pending")
                if revoke:
                    tightened.append(True)
                    ledger.set_ram_ceiling(0)

            try:
                with patch.object(ledger, "_transaction", observe_partition), self.assertRaises(O.NeuralStateResourcePause):
                    pager.append_hot_kv_pair(key, value, incoming, -incoming)
                self.assertEqual(tightened, [True])
                self.assertEqual((key.length, value.length), (129, 128))
                ledger.set_ram_ceiling(None)
                self.assertEqual(bits(key.read(0, 129, query.device)), bits(torch.cat((initial, incoming), dim=2)))
                self.assertEqual(bits(value.read(0, 128, query.device)), bits(-initial))
                with ledger._transaction() as db:
                    self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (pending[0],)).fetchone())
            finally:
                ledger.set_ram_ceiling(None)
                key.close(); value.close(); vp.close()

    @torch.no_grad()
    def test_real_cached_attention_shares_the_admission_without_aliasing(self):
        from omni_core import model as M
        with owned(previous=63, heads=8) as (pager, ledger, parent, initial, incoming, query):
            value_parent = pager.sequence(-initial)
            witnesses, original = [], H._HotTail.mark_allocated
            initial_proof = pager.content_signatures(parent.pages + value_parent.pages)

            def track(holder, size):
                token = holder.lease._lease.token
                with ledger._transaction() as db:
                    row = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                witnesses.append((token, row))
                return original(holder, size)

            attn = object.__new__(M.CausalSelfAttention)
            torch.nn.Module.__init__(attn)
            attn._project = lambda inputs, position: (query, incoming, -incoming)
            attn.n_heads, attn.head_dim, attn.query_chunk_tokens, attn.key_chunk_tokens = 8, 64, 1, 64
            attn.output = torch.nn.Identity()
            attn.dropout = 0.
            attn.eval()

            def run():
                cache = M._AttentionInferenceCache(parent.fork(), value_parent.fork())
                try:
                    output, returned = attn.forward_cached(torch.zeros((1, 1, 512)), cache)
                    self.assertIs(returned, cache)
                    return tuple(map(bits, (output, cache.key.read(0, 64, query.device), cache.value.read(0, 64, query.device))))
                finally:
                    cache.close()

            try:
                random = torch.get_rng_state().clone()
                with patch.object(H._HotTail, "mark_allocated", track):
                    separate = patch.object(H, "maybe_append_pair", return_value=False)
                    with separate:
                        expected = run()
                    self.assertNotEqual(witnesses[0][0], witnesses[1][0])
                    witnesses.clear()
                    self.assertEqual(expected, run())
                size = 64 * 8 * 64 * 4
                self.assertEqual([row for _, row in witnesses], [(5 * size, "pending"), (4 * size, "pending")])
                self.assertEqual(len({token for token, _ in witnesses}), 1)
                self.assertTrue(torch.equal(torch.get_rng_state(), random))
                self.assertEqual(pager.content_signatures(parent.pages + value_parent.pages), initial_proof)
            finally:
                value_parent.close()

    @torch.no_grad()
    def test_lost_partition_ack_aborts_k_before_publication_or_v_admission(self):
        with owned(previous=63, heads=8) as (pager, ledger, key, initial, incoming, query):
            val = pager.sequence(-initial)
            try:
                tokens, admissions, allocated = [], [], []
                native, transact = H._HotPair.prepay, ledger._transaction
                size = 64 * 8 * 64 * 4
                stop = InterruptedError("lost committed K materialization ACK")

                def started(pair, holder, hot):
                    result = native(pair, holder, hot)
                    admissions.append(holder.cursor)
                    if holder.cursor is key:
                        self.assertTrue(result)
                        tokens.append(holder.lease._lease.token)
                    return result

                @contextmanager
                def lost_after_commit():
                    with transact() as db:
                        yield db
                        prepared = None if not tokens else db.execute("SELECT bytes,state FROM leases WHERE token=?",
                            (tokens[0],)).fetchone()
                        committed = db.execute("SELECT token FROM leases WHERE state='allocated' AND bytes=?", (size,)).fetchall()
                    if prepared == (4 * size, "pending") and committed and not allocated:
                        allocated.extend(token for token, in committed)
                        raise stop

                old = key.pages[:], val.pages[:]
                with patch.object(H._HotPair, "prepay", started), patch.object(ledger, "_transaction", lost_after_commit), \
                        self.assertRaises(InterruptedError) as raised:
                    pager.append_hot_kv_pair(key, val, incoming, -incoming)
                self.assertIs(raised.exception, stop)
                self.assertEqual(admissions, [key])
                self.assertEqual((key.pages, val.pages), old)
                self.assertEqual(len(allocated), 1)
                with transact() as db:
                    self.assertEqual(db.execute("SELECT token FROM leases WHERE state='allocated' AND bytes=?", (size,)).fetchall(),
                        [(allocated[0],)])
                    self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (tokens[0],)).fetchone())
                self.assertEqual(bits(key.read(0, 63, query.device)), bits(initial))
                self.assertEqual(bits(val.read(0, 63, query.device)), bits(-initial))
            finally:
                val.close()

    @torch.no_grad()
    def test_fresh_v_ceiling_refusal_retires_only_unused_promise_before_stock(self):
        with owned(previous=63, heads=8) as (pager, ledger, key, initial, incoming, query):
            val = pager.sequence(-initial)
            try:
                prepay, settle, borrow = H._HotPair.prepay, H._HotPair.settle, H._HotTail.borrow
                attempts, grants, done = [], [], []

                def tighten(pair, grant, hot):
                    if grant.cursor is val:
                        ledger.set_ram_ceiling(0)
                    result = prepay(pair, grant, hot)
                    attempts.append((grant.cursor, result))
                    return result

                def restore(pair, error=None):
                    had_v = pair.lease is not None and pair.ready
                    previous = pair.lease._lease.token if had_v else None
                    settle(pair, error)
                    if had_v:
                        with ledger._transaction() as db:
                            self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (previous,)).fetchone())
                        done.append(previous)
                        ledger.set_ram_ceiling(None)

                def inspect(holder, size):
                    grants.append(holder.lease._lease.token)
                    return borrow(holder, size)

                try:
                    with patch.object(H._HotPair, "prepay", tighten), patch.object(H._HotPair, "settle", restore), \
                            patch.object(H._HotTail, "borrow", inspect):
                        self.assertTrue(pager.append_hot_kv_pair(key, val, incoming, -incoming))
                finally:
                    ledger.set_ram_ceiling(None)
                self.assertEqual(attempts, [(key, True), (val, False)])
                self.assertEqual(len(grants), 2)
                self.assertEqual(done, grants[:1])
                self.assertNotEqual(*grants)
                self.assertEqual(bits(key.read(0, 64, query.device)), bits(torch.cat((initial, incoming), dim=2)))
                self.assertEqual(bits(val.read(0, 64, query.device)), bits(-torch.cat((initial, incoming), dim=2)))
            finally:
                val.close()

    @torch.no_grad()
    def test_unsupported_head_count_and_short_tail_keep_original_appends(self):
        for heads, previous in ((2, 63), (8, 15)):
            with self.subTest(heads=heads, previous=previous), owned(heads=heads, previous=previous) as (
                    pager, ledger, key, initial, incoming, query):
                val = pager.sequence(-initial)
                try:
                    with patch.object(H, "maybe_append_pair", side_effect=AssertionError("unsupported pair guard should not run")):
                        self.assertFalse(pager.append_hot_kv_pair(key, val, incoming, -incoming))
                    self.assertEqual((key.length, val.length), (previous, previous))
                finally:
                    val.close()

    @torch.no_grad()
    def test_stop_after_k_publication_keeps_the_exact_unconsumed_v_token_for_retry(self):
        with owned(previous=63, heads=8) as (pager, ledger, key, initial, incoming, query):
            val = pager.sequence(-initial)
            try:
                prepay, release = H._HotPair.prepay, ledger.release
                attempts, tokens = [], []
                stop, lost = InterruptedError("value admission stopped"), OSError("unused value release failed")

                def refuse(token):
                    attempts.append(token)
                    raise lost

                def arm(pair, grant, hot):
                    if grant.cursor is val:
                        tokens.append(pair.lease._lease.token)
                        ledger.release = refuse
                        raise stop
                    return prepay(pair, grant, hot)

                try:
                    with patch.object(H._HotPair, "prepay", arm), self.assertRaises(InterruptedError) as raised:
                        pager.append_hot_kv_pair(key, val, incoming, -incoming)
                finally:
                    if "release" in vars(ledger):
                        del ledger.release
                self.assertIs(raised.exception, stop)
                self.assertIs(stop.cleanup_error, lost)
                self.assertIs(stop.retirement_owner, pager)
                self.assertEqual(attempts, tokens)
                self.assertEqual(pager._deferred_activity_readers.lease._lease.token, tokens[0])
                self.assertEqual(bits(key.read(0, 64, query.device)), bits(torch.cat((initial, incoming), dim=2)))
                self.assertEqual(bits(val.read(0, 63, query.device)), bits(-initial))
                key.close(); val.close(); pager.close()
                with ledger._transaction() as db:
                    self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (tokens[0],)).fetchone())
            finally:
                val.close()
