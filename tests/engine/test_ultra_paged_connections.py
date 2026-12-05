"""Bounded disk authority contracts; tiny raw packed fixtures, no neural runtime."""
from __future__ import annotations

import gc
import hashlib
import importlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_paged_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
C = importlib.import_module(PACKAGE + ".ultra_connections")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
acceleration_scope = importlib.import_module(PACKAGE + ".acceleration").acceleration_scope


class Ledger:
    def __init__(self):
        self.held, self.serial, self.calls = {}, 0, []
        self.fail_reserve, self.fail_release, self.probe = None, None, None

    def reserve(self, size, purpose):
        self.calls.append((size, purpose))
        if self.probe: self.probe(purpose)
        if self.fail_reserve and self.fail_reserve in purpose:
            self.fail_reserve = None; raise RuntimeError("fixture RAM refusal")
        token = self.serial; self.serial += 1
        self.held[token] = (size, purpose)
        return token

    def release(self, token):
        if token not in self.held: raise AssertionError("double release")
        if self.fail_release and self.fail_release in self.held[token][1]:
            self.fail_release = None; raise RuntimeError("fixture failure-atomic release refusal")
        del self.held[token]

    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


class PagedCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-packed-inert-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(self.root / "pages", "brain:fixture", page_bytes=32,
            cache_bytes=96, batch_pages=8, resources=self.ledger.hooks())
        self.readers = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        gc.collect()
        self.pool.retry_cleanup()
        for reader in self.readers: reader.close()
        self.pool.close()
        self.assertEqual(self.ledger.held, {})

    def keep(self, reader): self.readers.append(reader); return reader

    def fixture(self, rows=7, columns=39):
        count = rows * columns
        return C.UltraConnectionMatrix.from_values(rows, columns,
            ((i % 3) - 1 for i in range(count)), ((i % 26) + 1 for i in range(count)), (i % 16 for i in range(count)))

    def convert(self, resident): return self.keep(P.UltraPagedConnectionMatrix.from_resident(self.pool, resident))

    def test_fresh_nested_cache_parents_exist_before_first_native_page(self):
        parent = self.root / "engine" / "state" / "live-substrate-cache"
        first = parent / ("a" * 32) / "ultra-native"
        pool = P.UltraPagePool(first, "brain:retry", page_bytes=32, cache_bytes=96,
            resources=self.ledger.hooks())
        self.addCleanup(pool.close)
        kept = first / "unrelated.txt"
        kept.write_text("preserve prior attempt")
        second = parent / ("b" * 32) / "ultra-native"
        retry = P.UltraPagePool(second, "brain:retry", page_bytes=32, cache_bytes=96,
            resources=self.ledger.hooks())
        self.addCleanup(retry.close)
        self.assertTrue(first.is_dir())
        self.assertTrue(second.is_dir())
        self.assertEqual(kept.read_text(), "preserve prior attempt")
        self.assertEqual(tuple(second.iterdir()), ())
        if os.name == "posix":
            self.assertEqual(first.stat().st_mode & 0o777, 0o700)
            self.assertEqual(parent.stat().st_mode & 0o777, 0o700)

    @unittest.skipUnless(os.name == "posix", "needs owned directory descriptors")
    def test_cold_packed_batch_reads_share_proof_without_sharing_page_admission(self):
        resident = self.fixture()
        paged = self.convert(resident)
        stream = paged._streams["strengths"]
        pages = stream.pages[:3]
        self.assertTrue(all(page.batch is pages[0].batch for page in pages))
        self.pool.trim_cache(0)
        self.pool.cache_bytes = 32
        self.ledger.calls.clear()
        store = pages[0].batch.store
        with acceleration_scope(False), patch.object(P._Stream, "_read_held",
                side_effect=AssertionError("Acceleration Off entered grouped blob reads")):
            self.assertEqual(stream.read(16, 64), resident.strengths[16:80])
        self.pool.trim_cache(0)
        self.ledger.calls.clear()
        with patch.object(store, "_read_metadata", wraps=store._read_metadata) as meta:
            self.assertEqual(stream.read(16, 64), resident.strengths[16:80])
        self.assertEqual([call.args[1] for call in meta.call_args_list],
                         ["OWNER.json", "generation.json", "manifest.json"])
        self.assertEqual([size for size, purpose in self.ledger.calls if purpose == "Ultra bounded packed page read"],
                         [4 * 32 + 1024] * 3)
        self.assertEqual(list(self.pool._cache), [pages[-1].digest])
        self.pool.trim_cache(0)
        self.pool.cache_bytes = 96
        read = store._read_exact

        def changed_page(fd, count):
            data = read(fd, count)
            if hashlib.sha256(data).hexdigest() == pages[1].digest:
                return bytes((data[0] ^ 1,)) + data[1:]
            return data

        with patch.object(store, "_read_exact", side_effect=changed_page):
            with self.assertRaisesRegex(S.UltraStateError, "page changed before admission"):
                stream.read(16, 64)
        self.assertEqual(list(self.pool._cache), [pages[0].digest])

    @unittest.skipUnless(os.name == "posix", "needs owned directory descriptors")
    def test_held_batch_hint_is_priced_and_reused_at_demand_or_falls_back(self):
        size = 65536
        pool = P.UltraPagePool(self.root / "paired", "brain:fixture", page_bytes=size,
                               cache_bytes=size, batch_pages=2, resources=self.ledger.hooks())
        self.addCleanup(pool.close)
        payload = b"a" * size + b"b" * size
        with pool.transaction() as tx:
            writer = P._StreamWriter(tx)
            writer.write(payload)
            stream = writer.finish().resolved()
            pin = pool._pin(stream.pages, 4096)
            self.addCleanup(pin.close)
            tx.commit()
        last = stream.pages[1]
        store = last.batch.store
        hinted, read_fds, ticks = [], [], []
        for index, ahead in enumerate(P._PACKED_READ_ORDER):
            ticks.extend((index * 2000, index * 2000 + (600 if ahead else 1000)))
        read = store._read_exact

        def actual_read(fd, count):
            read_fds.append(fd)
            return read(fd, count)

        def hint(fd, count):
            self.assertEqual(os.fstat(fd).st_size, count)
            hinted.append(fd)

        with (patch.object(P, "_PACKED_READ_AHEAD", True),
              patch.object(P, "perf_counter_ns", side_effect=ticks),
              patch.object(store, "_read_exact", side_effect=actual_read),
              patch.object(S, "_advise_packed_page", side_effect=hint)):
            for ahead in P._PACKED_READ_ORDER:
                pool.trim_cache(0)
                self.ledger.calls.clear()
                read_fds.clear()
                self.assertEqual(stream.read(size // 2, size), payload[size // 2:3 * size // 2])
                self.assertEqual(len(read_fds), 2)
                if ahead:
                    self.assertEqual(read_fds[1], hinted[-1])
                self.assertEqual(sum(label == "Ultra bounded packed page read" for _, label in self.ledger.calls), 2)
                self.assertEqual(list(pool._cache), [last.digest])
        self.assertEqual(len(hinted), 4)
        self.assertIs(pool._packed_read_prices, True)
        pool.trim_cache(0)
        with (patch.object(P, "_PACKED_READ_AHEAD", True),
              patch.object(S, "_advise_packed_page", side_effect=OSError("fixture advice unavailable"))):
            self.assertEqual(stream.read(size // 2, size), payload[size // 2:3 * size // 2])
        self.assertEqual(list(pool._cache), [last.digest])
        self.assertIs(pool._packed_read_prices, False)

    def test_streaming_values_match_all_levels_and_byte_row_boundaries(self):
        original = self.fixture()
        paged = self.keep(P.UltraPagedConnectionMatrix.from_values(self.pool, original.rows, original.columns,
            (original.contact(row, col).sign for row in range(original.rows) for col in range(original.columns)),
            (original.contact(row, col).strength for row in range(original.rows) for col in range(original.columns)),
            (original.contact(row, col).resistance for row in range(original.rows) for col in range(original.columns))))
        self.assertIsInstance(paged, C.UltraConnectionMatrix)
        self.assertEqual(paged.identity(), original.identity())
        for row in range(original.rows):
            for col in range(original.columns): self.assertEqual(paged.contact(row, col), original.contact(row, col))
        self.assertEqual(paged.row_strides, original.row_strides)
        self.assertEqual(paged.packed_authoritative_bytes, original.packed_authoritative_bytes)
        self.assertEqual(paged.accounting()["rowPaddingBits"], original.accounting()["rowPaddingBits"])
        self.assertEqual(paged.resident_authoritative_bytes, 0)
        self.assertLessEqual(self.pool.cached_bytes, self.pool.cache_bytes)
        for role in ("signs", "strengths", "resistance"):
            with self.assertRaises(P.PagedAuthorityAccessError): getattr(paged, role)

    def test_forward_transpose_and_exact_resident_tiles_match_independent_contacts(self):
        original = self.fixture(3, 27).with_parallel_contact(1, 3, sign=1, strength=26).with_parallel_contact(1, 3, sign=-1, strength=7)
        paged = self.convert(original)
        inputs = [[i - 10 for i in range(27)], [2] * 27]
        self.assertEqual(paged.forward(inputs, tile_rows=2, tile_columns=9), original.forward(inputs))
        self.assertEqual(paged.input_gradient([[2, -3, 4]]), original.input_gradient([[2, -3, 4]]))
        tile = paged.resident_tile(1, 1, 1, 9)
        self.assertIs(type(tile), C.UltraConnectionMatrix)
        self.assertEqual(tile.shape, (1, 9))
        self.assertEqual(tile.contact(0, 2), C.UltraContact(0, 2, original.contact(1, 3).sign,
            original.contact(1, 3).strength, original.contact(1, 3).resistance))
        self.assertEqual(len(tile.parallel), 2)

    def test_local_updates_only_replace_touched_pages_and_old_graph_pin_is_stable(self):
        original = self.fixture(11, 79)
        paged = self.convert(original)
        reader = self.keep(paged.pin())
        updates = [C.UltraConnectionUpdate(4, 51, sign=1, strength=26, resistance=15)]
        changed = self.keep(paged.apply_local_updates(updates))
        expected = original.apply_local_updates(updates)
        self.assertEqual(changed.identity(), expected.identity())
        self.assertEqual(reader.identity(), original.identity())
        replaced, shared = 0, 0
        for role in P._ROLES:
            for before, after in zip(paged._streams[role].pages, changed._streams[role].pages):
                replaced += before is not after; shared += before is after
        self.assertLessEqual(replaced, 4)
        self.assertGreater(shared, 20)
        before_disk = self.pool.disk_bytes
        paged.close(); self.pool.collect()
        self.assertEqual(reader.contact(4, 51), original.contact(4, 51))
        self.assertEqual(self.pool.disk_bytes, before_disk)

    def test_parallel_append_delete_keeps_monotonic_independent_identities(self):
        paged, resident = self.convert(self.fixture(2, 3)), self.fixture(2, 3)
        for index in range(7):
            resident = resident.with_parallel_contact(1, 1, sign=1 if index % 2 else -1, strength=index + 1)
            paged = self.keep(paged.with_parallel_contact(1, 1, sign=1 if index % 2 else -1, strength=index + 1))
        resident, paged = resident.without_parallel_contact(2), self.keep(paged.without_parallel_contact(2))
        updates = [C.UltraConnectionUpdate(1, 1, strength=26, contact_id=5)]
        resident, paged = resident.apply_local_updates(updates), self.keep(paged.apply_local_updates(updates))
        resident = resident.with_parallel_contact(1, 1, sign=0, strength=13)
        paged = self.keep(paged.with_parallel_contact(1, 1, sign=0, strength=13))
        self.assertEqual(list(paged.parallel.iter_contacts()), list(resident.parallel.iter_contacts()))
        self.assertEqual(paged.parallel.next_id, 8)
        self.assertEqual(paged.identity(), resident.identity())
        with self.assertRaises(C.UltraConnectionError): paged.parallel.contact(2)
        self.assertEqual(paged.accounting()["parallelEndpointBytes"], 8 * 24)
        self.assertEqual(paged.accounting()["parallelTombstoneBits"], 11)

    def test_batch_append_streams_one_transaction_and_preserves_tombstone_slots(self):
        resident = self.fixture(2, 3).with_parallel_contacts(
            tuple(C.UltraContact(1, 1, 1, index + 1) for index in range(7)))
        paged = self.convert(resident)
        resident = resident.without_parallel_contact(2)
        paged = self.keep(paged.without_parallel_contact(2))
        records = tuple(C.UltraContact(index % 2, index % 3, index % 3 - 1,
            index % 26 + 1, index % 16) for index in range(41))
        with patch.object(P._Transaction, "commit", autospec=True, side_effect=P._Transaction.commit) as commit:
            result = self.keep(paged.with_parallel_contacts(iter(records)))
        self.assertEqual(commit.call_count, 1)
        self.assertEqual(result.identity(), resident.with_parallel_contacts(records).identity())
        self.assertEqual(result.parallel.slots, 48)
        self.assertEqual(result.parallel.next_id, 48)
        self.assertEqual(result.parallel.slot(7), 7)
        with self.assertRaises(C.UltraConnectionError): result.parallel.contact(2)
        for role in P._ROLES[:3]: self.assertIs(result._streams[role], paged._streams[role])
        self.assertIs(result._streams["parallel_endpoints"].pages[0], paged._streams["parallel_endpoints"].pages[0])
        self.assertIs(paged.with_parallel_contacts(()), paged)

    def test_batch_append_validates_all_records_before_disk_writes(self):
        matrix = self.convert(self.fixture())
        before = matrix.identity(), self.pool.disk_bytes, len(self.pool._batches)
        def broken():
            yield C.UltraContact(0, 0, 1)
            raise OSError("fixture stopped append source")
        for records, error in (((C.UltraContact(0, 0, 1), C.UltraContact(0, 0, 1, 27)), C.UltraConnectionError),
                ((C.UltraContact(0, 0, 1, contact_id=7),), C.UltraConnectionError),
                (broken(), OSError)):
            with self.assertRaises(error): matrix.with_parallel_contacts(records)
            self.assertEqual((matrix.identity(), self.pool.disk_bytes, len(self.pool._batches)), before)
        with patch.object(P, "MAX_LOCAL_UPDATES", 1), self.assertRaises(C.UltraConnectionError):
            matrix.with_parallel_contacts((C.UltraContact(0, 0, 1),) * 2)

    def test_batch_append_plan_admission_precedes_source_and_write_failure_is_atomic(self):
        matrix = self.convert(self.fixture())
        consumed = []
        def records():
            consumed.append(True)
            yield C.UltraContact(0, 0, 1)
        self.ledger.fail_reserve = "append record plan"
        with self.assertRaises(RuntimeError): matrix.with_parallel_contacts(records())
        self.assertEqual(consumed, [])
        before = matrix.identity(), self.pool.disk_bytes, len(self.pool._batches)
        original = S.UltraStateStore._write_blob
        def broken(store, *args):
            original(store, *args)
            raise OSError("fixture append write failure")
        with patch.object(S.UltraStateStore, "_write_blob", broken), self.assertRaises(OSError):
            matrix.with_parallel_contacts((C.UltraContact(0, 0, 1),) * 11)
        self.assertEqual((matrix.identity(), self.pool.disk_bytes, len(self.pool._batches)), before)

    def test_batch_append_plan_retirement_after_commit_preserves_result_owner(self):
        matrix = self.convert(self.fixture())
        self.ledger.fail_release = "append page table"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            matrix.with_parallel_contacts((C.UltraContact(0, 0, 1, 26),) * 3)
        error = raised.exception
        self.assertTrue(error.committed)
        result = self.keep(error.result_owner)
        self.assertIs(error.retirement_owner, self.pool)
        self.pool.retry_cleanup()
        self.assertEqual(len(result.parallel), 3)
        self.assertEqual(result.parallel.next_id, 3)
        self.assertEqual(len(matrix.parallel), 0)
        self.assertEqual(self.pool.pending_retirements, 0)

    def test_complete_update_validation_precedes_any_disk_write(self):
        paged = self.convert(self.fixture())
        before, disk, batches = paged.identity(), self.pool.disk_bytes, len(self.pool._batches)
        for updates in ([C.UltraConnectionUpdate(0, 0, strength=26), C.UltraConnectionUpdate(1, 2, strength=27)],
                        [C.UltraConnectionUpdate(0, 0, strength=26)] * 2,
                        [C.UltraConnectionUpdate(0, 0)], ["bad"]):
            with self.assertRaises(C.UltraConnectionError): paged.apply_local_updates(updates)
            self.assertEqual((paged.identity(), self.pool.disk_bytes, len(self.pool._batches)), (before, disk, batches))

    def test_eligibility_matches_resident_discrete_learning(self):
        resident = self.fixture(2, 9)
        paged = self.convert(resident)
        eligibility = [C.UltraEligibility(0, 0, 30), C.UltraEligibility(1, 4, -20)]
        changed = self.keep(paged.apply_eligibility(eligibility, outcome=1))
        self.assertEqual(changed.identity(), resident.apply_eligibility(eligibility, outcome=1).identity())

    def test_disk_refusal_and_ram_refusal_preserve_source_and_owned_files(self):
        paged = self.convert(self.fixture())
        expected, disk = paged.identity(), self.pool.disk_bytes
        self.ledger.fail_reserve = "immutable packed page metadata"
        with self.assertRaises(RuntimeError): paged.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=26)])
        self.assertEqual(paged.identity(), expected)
        self.assertEqual(self.pool.disk_bytes, disk)
        self.pool.max_disk_bytes = disk
        with self.assertRaises(T.UltraTemporalPause): paged.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=26)])
        self.assertEqual(paged.identity(), expected)

    def test_failed_batch_write_leaves_no_published_partial_generation(self):
        paged = self.convert(self.fixture())
        original = S.UltraStateStore._write_blob
        def broken(store, *arguments):
            original(store, *arguments); raise OSError("fixture after page write")
        before = {path.name for path in self.pool.root.iterdir()}
        with patch.object(S.UltraStateStore, "_write_blob", broken), self.assertRaises(OSError):
            paged.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=26)])
        self.assertEqual({path.name for path in self.pool.root.iterdir()}, before)

    def test_snapshot_is_closed_in_durable_store_and_retains_pages_after_reader_close(self):
        paged = self.convert(self.fixture(3, 27))
        expected, snapshot = paged.identity(), paged.snapshot()
        paged.close(); self.pool.collect()
        self.assertGreater(self.pool.disk_bytes, 0)
        with S.UltraStateStore(self.root / "checkpoint", "brain:fixture", chunk_bytes=32) as durable:
            durable.save(snapshot, 0)
            snapshot = None; gc.collect(); self.pool.collect()
            restored = self.keep(P.UltraPagedConnectionMatrix.from_snapshot(self.pool, durable.load(lazy=True)))
            self.assertEqual(restored.identity(), expected)

    def test_restore_rejects_reserved_codes_padding_closure_foreign_owner_and_digest(self):
        paged = self.convert(self.fixture(1, 3))
        def raw_snapshot():
            snapshot = paged.snapshot()
            for stream in snapshot["streams"].values():
                for page in stream["pages"]: page["blob"] = page["blob"].materialize()
            return snapshot
        for role, raw in (("signs", b"\x57"), ("signs", b"\x04"), ("strengths", b"\x1a\x00"),
                          ("strengths", b"\x00\x80"), ("resistance", b"\x00\xf0")):
            snapshot = raw_snapshot(); leaf = snapshot["streams"][role]["pages"][0]
            leaf["blob"], leaf["sha256"] = raw, hashlib.sha256(raw).hexdigest()
            with self.subTest(role=role, raw=raw), self.assertRaises(C.UltraConnectionError):
                P.UltraPagedConnectionMatrix.from_snapshot(self.pool, snapshot)
        for mutate in (lambda s: s.update(owner_scope="foreign"), lambda s: s["streams"]["signs"]["pages"].clear(),
                       lambda s: s["streams"]["signs"]["pages"][0].update(sha256="0" * 64),
                       lambda s: s.update(version=True), lambda s: s["parallel"].update(active=1)):
            snapshot = raw_snapshot(); mutate(snapshot)
            with self.assertRaises(C.UltraConnectionError): P.UltraPagedConnectionMatrix.from_snapshot(self.pool, snapshot)

    def test_payload_tamper_is_rejected_before_exposing_tile(self):
        paged = self.convert(self.fixture())
        self.pool.cache_bytes = 0
        # Drop existing clean cache before corrupting an owned immutable blob.
        for entry in self.pool._cache.values(): entry.lease.release()
        self.pool._cache.clear(); self.pool._cache_used = 0
        page = paged._streams["signs"].pages[0]
        path = page.blob.store.root / page.blob.pointer.generation / "blobs" / (page.digest + ".bin")
        path.write_bytes(b"x" * page.size)
        with self.assertRaises(S.UltraStateError): paged.contact(0, 0)

    def test_zero_width_huge_rows_do_not_iterate_or_allocate_model_bytes(self):
        matrix = self.keep(P.UltraPagedConnectionMatrix.from_values(self.pool, 10 ** 12, 0, []))
        self.assertEqual(matrix.packed_authoritative_bytes, 0)
        self.assertEqual(self.pool.disk_bytes, 0)
        self.assertEqual(matrix.row_strides, (0, 0, 0))

    def test_nested_cache_borrows_cannot_retire_the_outer_live_buffer(self):
        matrix = self.convert(self.fixture())
        first, second = matrix._streams["strengths"].pages[:2]
        self.pool.cache_bytes = 32
        with self.pool.borrow(first) as original:
            entry = self.pool._cache[first.digest]
            self.assertEqual(entry.borrows, 1)
            with self.pool.borrow(second):
                self.assertIs(self.pool._cache[first.digest], entry)
                self.assertEqual(entry.borrows, 1)
                self.assertEqual(len(original), first.size)
            self.assertEqual(entry.borrows, 1)
        self.assertEqual(entry.borrows, 0)

    def test_metadata_bound_refuses_before_any_source_materialization_or_files(self):
        self.pool.max_metadata_bytes = 4096
        touched = []
        def source():
            touched.append(True); yield 1
        with self.assertRaises(T.UltraTemporalPause):
            P.UltraPagedConnectionMatrix.from_values(self.pool, 1000, 1000, source())
        self.assertEqual(touched, [])
        self.assertEqual(list(self.pool.root.iterdir()), [])

    def test_resource_callback_cannot_reenter_mutation_close_collect_or_pin(self):
        matrix = self.convert(self.fixture())
        rejected = []
        def probe(purpose):
            if purpose != "Ultra immutable packed generation reader pin": return
            for action in (lambda: matrix.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=25)]),
                           self.pool.close, self.pool.collect, matrix.pin):
                try: action()
                except RuntimeError: rejected.append(True)
                else: raise AssertionError("resource callback reentered an authority mutation")
        self.ledger.probe = probe
        changed = self.keep(matrix.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=26)]))
        self.ledger.probe = None
        self.assertEqual(len(rejected), 4)
        self.assertEqual(changed.contact(0, 0).strength, 26)

    def test_post_commit_transfer_release_fault_returns_owned_result_and_retry(self):
        matrix = self.convert(self.fixture())
        self.ledger.fail_release = "transaction transfer scratch"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            matrix.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=26)])
        error = raised.exception
        self.assertTrue(error.committed)
        result = self.keep(error.result_owner)
        self.assertEqual(error.retirement_owner, self.pool)
        self.assertGreater(self.pool.pending_retirements, 0)
        self.pool.retry_cleanup()
        self.assertEqual(self.pool.pending_retirements, 0)
        self.assertEqual(result.contact(0, 0).strength, 26)
        self.assertEqual(matrix.contact(0, 0).strength, 1)

    def test_failed_pin_release_remains_charged_until_explicit_retry(self):
        matrix = self.convert(self.fixture())
        count = self.pool.pinned_readers
        self.ledger.fail_release = "generation reader pin"
        with self.assertRaises(T.UltraTemporalCleanupError): matrix.close()
        self.assertEqual(self.pool.pinned_readers, count)
        self.assertGreater(self.pool.pending_retirements, 0)
        self.pool.retry_cleanup()
        self.assertEqual(self.pool.pinned_readers, count - 1)
        with self.assertRaises(RuntimeError): matrix.contact(0, 0)

    def test_failed_batch_metadata_retirement_retains_cleanup_owner_and_retries(self):
        matrix = self.convert(self.fixture())
        before, expected = self.pool.disk_bytes, matrix.identity()
        original = S.UltraStateStore._write_blob
        def fail(store, *args):
            original(store, *args); raise OSError("fixture page write failure")
        self.ledger.fail_release = "immutable packed page metadata"
        with patch.object(S.UltraStateStore, "_write_blob", fail), self.assertRaises(T.UltraTemporalCleanupError) as raised:
            matrix.apply_local_updates([C.UltraConnectionUpdate(0, 0, strength=26)])
        self.assertFalse(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, self.pool)
        self.assertTrue(any("immutable packed page metadata" in purpose for _size, purpose in self.ledger.held.values()))
        self.pool.retry_cleanup()
        self.assertEqual(self.pool.disk_bytes, before)
        self.assertEqual(matrix.identity(), expected)

    def test_unknown_batch_file_refuses_collection_preserves_evidence_then_retries(self):
        matrix = self.convert(self.fixture())
        batch = matrix._streams["signs"].pages[0].batch
        intruder = batch.store.root / "external-evidence.txt"
        intruder.write_text("not owned by packed authority")
        matrix.close()
        with self.assertRaises(S.UltraStateError): self.pool.collect()
        self.assertEqual(intruder.read_text(), "not owned by packed authority")
        self.assertTrue((batch.store.root / "OWNER.json").exists())
        intruder.unlink()  # Test fixture explicitly removes its own addition.
        self.pool.retry_cleanup(); self.pool.collect()
        self.assertEqual(self.pool.disk_bytes, 0)

    def test_failed_transaction_keeps_every_unretired_batch_owned(self):
        module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        ledger = module.SharedResourceLedger(self.root / "multi-batch.sqlite")
        owner = "brain:fixture"
        ledger.register_owner(owner, 1024 * 1024)
        pool = P.UltraPagePool(self.root / "multi-batch-pages", owner, page_bytes=32, batch_pages=1,
            resources=self.ledger.hooks(), reserve_spill=lambda size, purpose: ledger.reserve(owner, "spill", size))
        self.addCleanup(pool.close)
        foreign = None
        try:
            with self.assertRaises(T.UltraTemporalCleanupError) as raised, pool.transaction() as tx:
                first = tx.resolve(tx.page(b"first packed page"))
                second = tx.resolve(tx.page(b"second packed page"))
                third = tx.resolve(tx.page(b"third packed page"))
                foreign = third.batch.store.root / "external-evidence.txt"
                foreign.write_text("not owned by packed authority")
                raise RuntimeError("abort before publishing the packed page table")
            self.assertFalse(raised.exception.committed)
            self.assertIs(raised.exception.retirement_owner, pool)
            self.assertIsInstance(raised.exception.__cause__, S.UltraStateError)
            self.assertEqual(foreign.read_text(), "not owned by packed authority")
            self.assertEqual(pool._pages, {})
            self.assertEqual(tuple(pool._retired_batches), (third.batch, second.batch, first.batch))
            self.assertEqual(pool.disk_bytes, first.batch.disk_bytes + second.batch.disk_bytes + third.batch.disk_bytes)
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
        finally:
            if foreign is not None: foreign.unlink(missing_ok=True)  # The fixture owns this addition.
        pool.retry_cleanup()
        self.assertEqual(pool.pending_retirements, 0)
        self.assertEqual(pool.disk_bytes, 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(list(pool.root.iterdir()), [])
        self.assertEqual(self.ledger.held, {})

    def test_byte_writer_keeps_exact_full_page_at_admission_stop(self):
        self.pool.batch_pages = 1
        initial = bytes(range(32))
        stop = InterruptedError("stop at packed batch admission")
        with self.pool.transaction() as tx:
            writer = P._StreamWriter(tx)
            writer.write(memoryview(initial)[:31])

            def stop_metadata(purpose):
                if purpose == "Ultra immutable packed page metadata":
                    self.assertEqual(bytes(writer.buffer), initial)
                    self.assertEqual(writer.length, len(initial))
                    self.assertEqual(writer.pages, [])
                    raise stop

            self.ledger.probe = stop_metadata
            try:
                with self.assertRaises(InterruptedError) as raised:
                    writer.write_byte(initial[-1])
            finally:
                self.ledger.probe = None
            self.assertIs(raised.exception, stop)
            self.assertEqual(list(self.pool.root.iterdir()), [])
            tx.flush()
            writer.write_byte(255)
            writer.finish()
            stream = writer.resolved()
            self.assertEqual(stream.read(30, 3), bytes((30, 31, 255)))
            self.assertEqual(stream.read(0, 33), initial + b"\xff")
            tx.commit()
        self.pool.collect()
        self.assertEqual(self.pool.disk_bytes, 0)
        self.assertEqual(self.ledger.held, {})

    def test_paged_pool_native_disk_hook_is_required_for_real_quota_accounting(self):
        module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        ledger = module.SharedResourceLedger(self.root / "native.sqlite")
        ledger.register_owner("brain:fixture", 1024 * 1024)
        pool = P.UltraPagePool(self.root / "native-pages", "brain:fixture", page_bytes=32, batch_pages=8,
            reserve_spill=lambda size, purpose: ledger.reserve("brain:fixture", "spill", size))
        matrix = P.UltraPagedConnectionMatrix.from_resident(pool, self.fixture(2, 7))
        native = ledger.status()
        self.assertEqual(native["pendingSpillBytes"], 0)
        self.assertEqual(native["physicalSpillUsageBytes"], pool.disk_bytes)
        self.assertGreater(pool.disk_bytes, 0)
        matrix.close(); pool.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__": unittest.main()
