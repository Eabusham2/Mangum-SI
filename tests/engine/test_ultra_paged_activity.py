"""Tiny raw integer activity/state fixtures; no model construction or training."""
from __future__ import annotations

from array import array
import gc
import hashlib
import importlib
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_activity_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
A = importlib.import_module(PACKAGE + ".ultra_paged_activity")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Ledger:
    def __init__(self):
        self.held, self.next, self.calls, self.probe = {}, 0, [], None
        self.deny, self.fail_release = None, None
    def reserve(self, size, purpose):
        self.calls.append((size, purpose))
        if self.probe: self.probe(purpose)
        if self.deny and self.deny in purpose:
            self.deny = None; raise RuntimeError("fixture RAM refusal")
        token = self.next; self.next += 1
        self.held[token] = (size, purpose)
        return token
    def release(self, token):
        if token not in self.held: raise AssertionError("double release")
        if self.fail_release and self.fail_release in self.held[token][1]:
            self.fail_release = None; raise RuntimeError("failure-atomic release refusal")
        del self.held[token]
    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


class ActivityCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-activity-inert-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(self.root / "pages", "brain:fixture", page_bytes=33, cache_bytes=99,
            batch_pages=8, resources=self.ledger.hooks())
        self.readers, self.candidates = [], []
        self.addCleanup(self.cleanup)
    def cleanup(self):
        gc.collect(); self.pool.retry_cleanup()
        for candidate in self.candidates: candidate.discard()
        for reader in self.readers: reader.close()
        self.pool.close()
        self.assertEqual(self.ledger.held, {})
    def keep(self, reader): self.readers.append(reader); return reader
    def candidate(self, source):
        result = source.candidate(); self.candidates.append(result); return result
    def zeros(self, dtype="int16", length=80, value_range=(-32767, 32767)):
        return self.keep(A.UltraPagedVector.zeros(self.pool, dtype=dtype, length=length, value_range=value_range))

    def test_all_integer_extrema_and_odd_byte_page_boundaries(self):
        values = [-32768, -32767, -1, 0, 1, 32767] * 12
        vector = self.keep(A.UltraPagedVector.from_values(self.pool, dtype="int16", length=len(values), values=values))
        self.assertEqual(vector.values(0, len(values)), tuple(values))
        self.assertEqual(vector.nbytes, 2 * len(values))
        self.assertEqual(b"".join(vector.iter_chunks()), b"".join(struct.pack("<h", value) for value in values))
        unsigned = self.keep(A.UltraPagedVector.from_values(self.pool, dtype="uint8", length=256, values=range(256)))
        self.assertEqual(unsigned.values(0, 256), tuple(range(256)))
        self.assertEqual(unsigned.inventory()["residentAuthorityBytes"], 0)
        self.assertEqual(unsigned.inventory()["packedBytes"], 256)

    def test_bounded_candidate_evicts_dirty_pages_and_preserves_old_readers(self):
        source = self.zeros(length=150)
        reader = self.keep(source.pin())
        candidate = self.candidate(source)
        expected = []
        for index in range(len(source)):
            value = index * 13 - 1000
            candidate[index] = value; expected.append(value)
            self.assertLessEqual(candidate.dirty_pages, 2)
        self.assertGreater(candidate.staged_pages, 5)
        self.assertEqual(source.values(0, 150), (0,) * 150)
        result = self.keep(candidate.commit())
        self.assertEqual(result.values(0, 150), tuple(expected))
        self.assertEqual(reader.values(0, 150), (0,) * 150)
        with self.assertRaises(RuntimeError): candidate[0]

    def test_cow_commit_shares_every_untouched_page_and_discard_changes_nothing(self):
        source = self.zeros(length=100)
        candidate = self.candidate(source); candidate[16] = 32767  # Straddles byte offset 32/33.
        result = self.keep(candidate.commit())
        changed = sum(a is not b for a, b in zip(source._stream.pages, result._stream.pages))
        self.assertEqual(changed, 2)
        self.assertEqual(result[16], 32767)
        again = self.candidate(result); again[17] = -32000; again.discard()
        self.assertEqual(result[17], 0)
        self.assertEqual(source[16], 0)

    def test_owner_ranges_reject_unrepresentable_credits_and_stability(self):
        credits = self.zeros()
        candidate = self.candidate(credits)
        for value in (-32768, 32768, 1.0, True, "1"):
            with self.subTest(value=value), self.assertRaises(ValueError): candidate[0] = value
        stability = self.zeros("uint8", 50, (0, 15))
        state = self.candidate(stability)
        for value in (-1, 16, 255):
            with self.assertRaises(ValueError): state[0] = value
        self.assertEqual(candidate[0], 0)
        self.assertEqual(state[0], 0)

    def test_invalid_lengths_values_and_full_iteration_are_rejected(self):
        for length, values in ((2, [1]), (1, [1, 2])):
            with self.assertRaises(A.UltraActivityError):
                A.UltraPagedVector.from_values(self.pool, dtype="int16", length=length, values=values)
        for dtype, value_range in (("float16", None), ("int16", (-40000, 0)), ("uint8", (0, True))):
            with self.assertRaises(ValueError): A.UltraPagedVector.zeros(self.pool, dtype=dtype, length=1, value_range=value_range)
        source = self.zeros()
        for operation in (lambda: list(source), lambda: array("h", source), lambda: source[-1], lambda: source[80],
                          lambda: source.values(0, 65537)):
            with self.assertRaises((TypeError, ValueError)): operation()
        self.assertEqual(source[0], 0)

    def test_ram_denial_before_loading_integer_leaves_candidate_and_source_unchanged(self):
        source = self.zeros()
        candidate = self.candidate(source)
        self.ledger.deny = "activity bounded dirty page"
        with self.assertRaises(RuntimeError): candidate[16] = 12
        self.assertEqual(candidate[16], 0)
        self.assertEqual(source[16], 0)
        candidate[16] = 12
        self.assertEqual(candidate[16], 12)

    def test_disk_denial_during_eviction_keeps_all_previous_candidate_values(self):
        source = self.zeros(length=100)
        candidate = self.candidate(source); candidate[0] = 1; candidate[17] = 2
        before = self.pool.disk_bytes
        self.pool.max_disk_bytes = before
        with self.assertRaises(T.UltraTemporalPause): candidate[34] = 3
        self.assertEqual((candidate[0], candidate[17], candidate[34]), (1, 2, 0))
        self.assertEqual(source.values(0, 100), (0,) * 100)
        self.assertEqual(self.pool.disk_bytes, before)
        self.pool.max_disk_bytes = 1 << 30
        candidate[34] = 3
        result = self.keep(candidate.commit())
        self.assertEqual((result[0], result[17], result[34]), (1, 2, 3))

    def test_declared_sparse_index_budget_pauses_without_dropping_dirty_values(self):
        source = self.zeros(length=250)
        self.pool.max_metadata_bytes = 8192
        candidate = self.candidate(source)
        with self.assertRaises(T.UltraTemporalPause):
            for index in range(0, 250, 17): candidate[index] = index + 1
            candidate.commit()
        self.assertLessEqual(candidate.staged_pages, 8)
        self.assertLessEqual(candidate.dirty_pages, 2)
        self.assertEqual(source.values(0, 250), (0,) * 250)
        self.assertEqual(candidate[0], 1)
        self.pool.max_metadata_bytes = 16384
        result = self.keep(candidate.commit())
        self.assertEqual(result[0], 1)

    def test_callback_cannot_reenter_the_candidate_before_admission(self):
        source = self.zeros()
        candidate, rejected = self.candidate(source), []
        def probe(purpose):
            if "activity bounded dirty page" not in purpose: return
            for operation in (lambda: candidate.__setitem__(1, 7), candidate.commit, candidate.discard):
                try: operation()
                except RuntimeError: rejected.append(True)
                else: raise AssertionError("callback reentered active candidate")
        self.ledger.probe = probe
        candidate[0] = 11
        self.ledger.probe = None
        self.assertEqual(len(rejected), 3)
        self.assertEqual((candidate[0], candidate[1]), (11, 0))

    def test_dirty_buffer_release_fault_retains_charge_and_unwritten_target(self):
        source = self.zeros(length=100)
        candidate = self.candidate(source); candidate[0] = 1; candidate[17] = 2
        self.ledger.fail_release = "activity bounded dirty page"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised: candidate[34] = 3
        self.assertFalse(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, candidate)
        self.assertEqual((candidate[0], candidate[17], candidate[34]), (1, 2, 0))
        self.assertTrue(candidate._retired)
        candidate.retry_cleanup(); candidate[34] = 3
        result = self.keep(candidate.commit())
        self.assertEqual(result[34], 3)

    def test_post_commit_cleanup_fault_returns_pinned_result_without_duplicate_learning(self):
        source = self.zeros()
        candidate = self.candidate(source); candidate[0] = 19
        self.ledger.fail_release = "activity candidate metadata"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised: candidate.commit()
        self.assertTrue(raised.exception.committed)
        result = self.keep(raised.exception.result_owner)
        self.assertIs(raised.exception.retirement_owner, candidate)
        candidate.retry_cleanup()
        self.assertEqual(result[0], 19)
        self.assertEqual(source[0], 0)
        with self.assertRaises(RuntimeError): candidate.commit()

    def test_abandoned_candidate_cleanup_fault_stays_reachable_for_pool_retry(self):
        source = self.zeros()
        candidate = source.candidate(); candidate[0] = 7
        self.ledger.fail_release = "activity bounded dirty page"
        del candidate; gc.collect()
        self.assertGreater(self.pool.pending_retirements, 0)
        self.pool.retry_cleanup()
        self.assertEqual(self.pool.pending_retirements, 0)
        self.assertFalse(any("activity bounded dirty page" in purpose for _size, purpose in self.ledger.held.values()))
        self.assertEqual(source[0], 0)

    def test_snapshot_and_host_byte_source_keep_independent_readers_until_saved(self):
        source = self.zeros(length=60)
        candidate = self.candidate(source); candidate[16] = -32767
        result = self.keep(candidate.commit())
        snapshot, leaf = result.snapshot(), result.byte_source(chunk_bytes=16)
        result.close(); self.pool.collect()
        with S.UltraStateStore(self.root / "checkpoint", "brain:fixture", chunk_bytes=16) as store:
            store.save({"vector": snapshot, "bytes": leaf}, 0)
            restored = self.keep(A.UltraPagedVector.from_snapshot(self.pool, store.load(lazy=True)["vector"],
                dtype="int16", value_range=(-32767, 32767)))
            self.assertEqual(restored[16], -32767)
            self.assertEqual(store.load(lazy=False)["bytes"], b"".join(restored.iter_chunks()))
        snapshot = leaf = None; gc.collect()

    def test_restore_requires_exact_range_dtype_endian_and_canonical_values(self):
        source = self.zeros(length=20)
        def raw():
            snapshot = source.snapshot()
            for page in snapshot["pages"]: page["blob"] = page["blob"].materialize()
            return snapshot
        for change in (lambda s: s.update(dtype="uint8"), lambda s: s.update(value_range=(-32768, 32767)),
                       lambda s: s.update(endianness="big"), lambda s: s.update(version=True),
                       lambda s: s.update(owner_scope="foreign"), lambda s: s["pages"].pop(),
                       lambda s: s["pages"][0].update(sha256="0" * 64)):
            snapshot = raw(); change(snapshot)
            with self.assertRaises(ValueError): A.UltraPagedVector.from_snapshot(self.pool, snapshot, dtype="int16", value_range=(-32767, 32767))
        snapshot = raw(); first = snapshot["pages"][0]
        first["blob"] = struct.pack("<h", -32768) + first["blob"][2:]
        first["sha256"] = hashlib.sha256(first["blob"]).hexdigest()
        with self.assertRaises(ValueError): A.UltraPagedVector.from_snapshot(self.pool, snapshot, dtype="int16", value_range=(-32767, 32767))

    def test_empty_and_metadata_refused_vectors_never_materialize_inputs(self):
        empty = self.keep(A.UltraPagedVector.zeros(self.pool, dtype="int16", length=0))
        self.assertEqual((len(empty), empty.nbytes), (0, 0))
        self.pool.max_metadata_bytes = 4096
        used = []
        def source(): used.append(True); yield 1
        with self.assertRaises(T.UltraTemporalPause):
            A.UltraPagedVector.from_values(self.pool, dtype="int16", length=10 ** 8, values=source())
        self.assertEqual(used, [])

    def test_integer_page_transitions_use_actual_native_ledger_file_accounting(self):
        module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        ledger = module.SharedResourceLedger(self.root / "native.sqlite")
        ledger.register_owner("brain:fixture", 1024 * 1024)
        pool = P.UltraPagePool(self.root / "native-pages", "brain:fixture", page_bytes=33,
            reserve_spill=lambda size, purpose: ledger.reserve("brain:fixture", "spill", size))
        source = A.UltraPagedVector.zeros(pool, dtype="uint8", length=120, value_range=(0, 15))
        candidate = source.candidate(); candidate[0] = 15; candidate[50] = 13; candidate[100] = 7
        result = candidate.commit()
        self.assertEqual((result[0], result[50], result[100]), (15, 13, 7))
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], pool.disk_bytes)
        self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
        source.close(); result.close(); pool.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_resize_shares_complete_old_pages_and_handles_odd_int16_tail_boundaries(self):
        values = [index - 50 for index in range(52)]
        source = self.keep(A.UltraPagedVector.from_values(self.pool, dtype="int16", length=52,
            values=values, value_range=(-32767, 32767)))
        grown = self.keep(source.resized(90, fill=-32767))
        self.assertEqual(grown.values(0, 90), tuple(values + [-32767] * 38))
        for before, after in zip(source._stream.pages[:-1], grown._stream.pages): self.assertIs(before, after)
        shrunk = self.keep(grown.resized(17, fill=0))
        self.assertEqual(shrunk.values(0, 17), tuple(values[:17]))
        self.assertIs(shrunk._stream.pages[0], grown._stream.pages[0])
        source.close(); grown.close(); self.pool.collect()
        self.assertEqual(shrunk[16], values[16])

    def test_resize_range_pressure_and_same_length_keep_independent_readers(self):
        source = self.zeros("uint8", 37, (0, 15))
        same = self.keep(source.resized(37)); self.assertIsNot(same, source)
        before = self.pool.disk_bytes
        with self.assertRaises(ValueError): source.resized(40, fill=16)
        self.assertEqual(self.pool.disk_bytes, before)
        self.pool.max_disk_bytes = before
        with self.assertRaises(T.UltraTemporalPause): source.resized(70, fill=15)
        self.assertEqual(source.values(0, 37), (0,) * 37)
        self.pool.max_disk_bytes = 1 << 30
        source.close(); self.assertEqual(same[0], 0)


if __name__ == "__main__": unittest.main()
