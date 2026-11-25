"""Real owned Store2 files and quota; no brain, decoder or model loading."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from omni_core import checkpoint_read_ahead as ahead
from omni_core.acceleration import acceleration_scope
from omni_core.offload import MIB, ResourcePolicy
from omni_core.ultra_host_resources import UltraHostResources
from omni_core.ultra_state_store import UltraStateError, UltraStateStore


class CheckpointAccelerationPolicyTests(unittest.TestCase):
    def test_acceleration_off_never_probes_eligible_checkpoint_read_ahead(self):
        with acceleration_scope(False), patch.object(ahead, "_quiet",
                side_effect=AssertionError("Acceleration Off configured a positional reader")):
            with ahead.checkpoint_read_ahead(None, None, 40 * MIB, MIB, permitted=True) as reader:
                self.assertIsNone(reader)


@unittest.skipUnless(ahead._QUALIFIED_RUNTIME and hasattr(os, "preadv"), "requires the qualified Darwin positional reader")
class CheckpointReadAheadTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="omni-checkpoint-ahead-"))).resolve()
        self.policy = ResourcePolicy(self.root, execution_device="cpu", disk_reserve_bytes=0, hardware_tier="ultra-workstation",
            shared_resource_owner_id="checkpoint-positional-reader", shared_storage_pool_bytes=64 * MIB)
        self.store = self.enterContext(UltraStateStore(self.root / "store", "brain:inert-checkpoint", reserve=self.policy.reserve_ram,
            chunk_bytes=MIB, payload_budget_bytes=64 * MIB))
        self.raw = bytes(range(256)) * (40 * MIB // 256)
        self.pointer = self.store.save({"weights": self.raw}, 0)
        self.digest = hashlib.sha256(self.raw).hexdigest()
        self.blob = self.store.root / self.pointer.generation / "blobs" / (self.digest + ".bin")

    def _native(self):
        return patch.object(sys, "frozen", True, create=True)

    def test_stock_verification_is_still_authoritative_and_workers_join(self):
        literal = self.store.load(self.pointer)["weights"]
        calls, used, readers, source_thread = [], [], [], threading.get_ident()
        implementation = ahead._Reader._read_next
        consumer = ahead._Reader.take
        def observe(reader, start, count, slot):
            calls.append((threading.get_ident(), start, count))
            readers.append(reader)
            return implementation(reader, start, count, slot)
        def observe_take(reader, start, count):
            value = consumer(reader, start, count)
            if value is not None:
                used.append(start)
            return value
        with self._native(), patch.object(ahead._Reader, "_read_next", observe), \
                patch.object(ahead._Reader, "take", observe_take):
            warmed = self.store.load(self.pointer)["weights"]
        self.assertEqual((literal.sha256, literal.chunk_hashes), (warmed.sha256, warmed.chunk_hashes))
        self.assertTrue(calls)
        self.assertEqual(used, list(range(MIB, len(self.raw), MIB)))
        self.assertTrue(all(thread != source_thread and 0 < start < len(self.raw) and 0 < count <= MIB
            for thread, start, count in calls))
        self.assertTrue(all(r.executor is None and r.descriptor is None and r.lease is None for r in readers))
        self.assertIsNone(self.store._checkpoint_read_ahead_pending)

    def test_late_source_change_discards_staged_bytes_before_publication(self):
        taken = []
        consumer = ahead._Reader.take
        def change_after_positional_read(reader, start, count):
            value = consumer(reader, start, count)
            if value is not None and not taken:
                taken.append(start)
                with self.blob.open("r+b") as stream:
                    stream.seek(start + 8)
                    stream.write(b"X")
            return value
        with self._native(), patch.object(ahead._Reader, "take", change_after_positional_read):
            with self.assertRaisesRegex(UltraStateError, "digest or trailing length"):
                self.store.load(self.pointer)
        self.assertEqual(taken, [MIB])
        self.assertIsNone(self.store._checkpoint_read_ahead_pending)

    def test_native_ultra_host_groups_reads_without_changing_64k_page_hashes(self):
        self.store.chunk_bytes = 65536
        host = UltraHostResources(self.policy)
        self.addCleanup(host.close)
        self.store.reserve = host.reserve_ram
        literal = self.store.load(self.pointer)["weights"]
        groups = []
        implementation = ahead._Reader._read_next
        def observe(reader, start, count, slot):
            groups.append((start, count))
            return implementation(reader, start, count, slot)
        with self._native(), patch.object(ahead._Reader, "_read_next", observe):
            warmed = self.store.load(self.pointer)["weights"]
        self.assertEqual(warmed.chunk_hashes, literal.chunk_hashes)
        self.assertEqual(len(warmed.chunk_hashes), len(self.raw) // 65536)
        self.assertEqual(groups[0], (65536, MIB))
        self.assertEqual(len(groups), len(self.raw) // MIB)
        self.assertEqual(groups[-1][0] + groups[-1][1], len(self.raw))

    def test_original_stop_joins_reader_and_keeps_its_exception(self):
        stop = InterruptedError("original issuer interrupted after starting read-ahead")
        publisher, readers = ahead._Reader.offer, []
        def stop_after_offer(reader, start):
            publisher(reader, start)
            readers.append(reader)
            raise stop
        with self._native(), patch.object(ahead._Reader, "offer", stop_after_offer):
            with self.assertRaises(InterruptedError) as caught:
                self.store.load(self.pointer)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(readers), 1)
        self.assertIsNone(readers[0].executor)
        self.assertIsNone(readers[0].lease)
        self.assertIsNone(self.store._checkpoint_read_ahead_pending)

    def test_lost_ledger_ack_keeps_original_stop_and_exact_grant_for_cleanup(self):
        ledger = self.policy.shared_ledger
        transaction, release = ledger._transaction, ledger.release
        stop = InterruptedError("Stop after the optional RAM grant committed")
        cleanup = OSError("optional RAM release acknowledgement failed")
        tokens = []

        def pending_ram(db):
            return {row[0] for row in db.execute("SELECT token FROM leases WHERE kind='ram' AND state='pending'")}

        @contextmanager
        def lost_grant_ack():
            new = set()
            with transaction() as db:
                reader = getattr(self.store, "_checkpoint_read_ahead_pending", None)
                watch = reader is not None and reader.active and reader.lease is None and not tokens
                before = pending_ram(db) if watch else set()
                yield db
                if watch:
                    new = pending_ram(db) - before
            if new:
                self.assertEqual(len(new), 1)
                tokens.extend(new)
                raise stop

        def refused_release(token):
            if tokens and token == tokens[0]:
                raise cleanup
            return release(token)

        literal = self.store.load(self.pointer)["weights"]
        with transaction() as db:
            before = pending_ram(db)
        with self._native(), patch.object(ledger, "_transaction", lost_grant_ack), \
                patch.object(ledger, "release", refused_release):
            with self.assertRaises(InterruptedError) as caught:
                self.store.load(self.pointer)
        self.assertIs(caught.exception, stop)
        self.assertIs(stop.checkpoint_read_ahead_cleanup_error, cleanup)
        reader = self.store._checkpoint_read_ahead_pending
        self.assertIs(stop.retirement_owner, reader)
        self.assertEqual(reader.lease.token, tokens[0])
        self.assertIsNone(reader.executor)
        with transaction() as db:
            self.assertEqual(pending_ram(db), before | set(tokens))
        with self._native():
            retried = self.store.load(self.pointer)["weights"]
        self.assertEqual(retried.chunk_hashes, literal.chunk_hashes)
        self.assertIsNone(self.store._checkpoint_read_ahead_pending)
        with transaction() as db:
            self.assertEqual(pending_ram(db), before)

    def test_optional_read_failure_does_not_replace_literal_checksum_or_tamper_error(self):
        literal = self.store.load(self.pointer)["weights"]
        called = []
        def fail(reader, start, count, slot):
            called.append((start, count))
            raise OSError("optional positional reader unavailable")
        with self._native(), patch.object(ahead._Reader, "_read_next", fail):
            self.assertEqual(self.store.load(self.pointer)["weights"].chunk_hashes, literal.chunk_hashes)
            self.assertTrue(called)
            with self.blob.open("r+b") as handle:
                handle.seek(17 * MIB + 4)
                handle.write(b"X")
            with self.assertRaisesRegex(UltraStateError, "digest or trailing length"):
                self.store.load(self.pointer)
        self.assertIsNone(self.store._checkpoint_read_ahead_pending)

    def test_composed_source_reuses_positional_reads_with_original_descriptor_receipts(self):
        from omni_core import jsonl_span_runtime
        from omni_core.ultra_verified_store_source import UltraVerifiedStoreSource

        self.assertTrue(jsonl_span_runtime.initialize_at_worker_startup())
        host = UltraHostResources(self.policy)
        self.addCleanup(host.close)
        self.store.reserve = host.reserve_ram
        take = ahead._Reader.take
        for width in (65536, MIB):
            with self.subTest(width=width):
                self.store.chunk_bytes = width
                used = []

                def observe(reader, start, count):
                    value = take(reader, start, count)
                    if value is not None: used.append(start)
                    return value

                def verify():
                    with UltraVerifiedStoreSource(self.store, resources=host.hooks(), retain=None) as source:
                        value = self.store.load(self.pointer, _verified_source=source)["weights"]
                        source.validate()
                        actual = hashlib.sha256()
                        for block in source.byte_source(value, width).iter_chunks(): actual.update(block)
                        self.assertEqual(actual.hexdigest(), self.digest)
                        return value.chunk_hashes, dict(source._guard.records)

                original = verify()
                with self._native(), patch.object(ahead._Reader, "take", observe):
                    self.assertEqual(verify(), original)
                self.assertEqual(used, list(range(width, len(self.raw), width)))
                self.assertIsNone(self.store._checkpoint_read_ahead_pending)

    def test_composed_optional_pressure_never_reclaims_or_changes_source_receipt(self):
        from omni_core import exact_prefix_reuse, jsonl_span_runtime
        from omni_core.ultra_verified_store_source import UltraVerifiedStoreSource

        self.assertTrue(jsonl_span_runtime.initialize_at_worker_startup())
        host = UltraHostResources(self.policy)
        self.addCleanup(host.close)
        self.store.reserve = host.reserve_ram
        original_status = self.policy.status
        refused = []

        def status(*args, **kwargs):
            result = original_status(*args, **kwargs)
            pending = getattr(self.store, "_checkpoint_read_ahead_pending", None)
            if pending is not None and pending.active:
                refused.append(pending)
                return {**result, "memoryPressure": True}
            return result

        with UltraVerifiedStoreSource(self.store, resources=host.hooks(), retain=None) as source:
            expected = self.store.load(self.pointer, _verified_source=source)["weights"].chunk_hashes
        with self._native(), patch.object(self.policy, "status", status), \
                patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                    side_effect=AssertionError("optional composed reader tried to reclaim")), \
                UltraVerifiedStoreSource(self.store, resources=host.hooks(), retain=None) as source:
            value = self.store.load(self.pointer, _verified_source=source)["weights"]
            source.validate()
            self.assertEqual(value.chunk_hashes, expected)
        self.assertEqual(len(refused), 1)
        self.assertIsNone(refused[0].lease)
        self.assertIsNone(self.store._checkpoint_read_ahead_pending)

    def test_unqualified_composed_source_keeps_original_type_refusal(self):
        from omni_core import jsonl_span_runtime
        from omni_core.ultra_verified_store_source import UltraVerifiedStoreSource

        class CustomProof(UltraVerifiedStoreSource):
            pass

        self.assertTrue(jsonl_span_runtime.initialize_at_worker_startup())
        host = UltraHostResources(self.policy)
        self.addCleanup(host.close)
        self.store.reserve = host.reserve_ram
        with self._native(), patch.object(ahead._Reader, "start",
                side_effect=AssertionError("custom source entered optional read-ahead")), \
                CustomProof(self.store, resources=host.hooks(), retain=None) as source:
            with self.assertRaisesRegex(UltraStateError, "exact active typed source guard"):
                self.store.load(self.pointer, _verified_source=source)
        self.assertIsNone(getattr(self.store, "_checkpoint_read_ahead_pending", None))

    def test_composed_source_never_records_mutated_or_stopped_read_ahead_bytes(self):
        from omni_core import jsonl_span_runtime
        from omni_core.ultra_verified_store_source import UltraVerifiedStoreSource

        self.assertTrue(jsonl_span_runtime.initialize_at_worker_startup())
        host = UltraHostResources(self.policy)
        self.addCleanup(host.close)
        self.store.reserve = host.reserve_ram
        offer, take = ahead._Reader.offer, ahead._Reader.take
        original = InterruptedError("composed verification stopped after its original page")
        mutated = []

        def stop(reader, start):
            offer(reader, start)
            raise original

        def change(reader, start, count):
            value = take(reader, start, count)
            if value is not None and not mutated:
                mutated.append(start)
                with self.blob.open("r+b") as stream:
                    stream.seek(start + 8)
                    stream.write(b"X")
            return value

        with self._native(), patch.object(ahead._Reader, "offer", stop), \
                UltraVerifiedStoreSource(self.store, resources=host.hooks(), retain=None) as source:
            with self.assertRaises(InterruptedError) as caught:
                self.store.load(self.pointer, _verified_source=source)
            self.assertIs(caught.exception, original)
            self.assertEqual(source._verified, {})
            self.assertIsNone(self.store._checkpoint_read_ahead_pending)
        with self._native(), patch.object(ahead._Reader, "take", change), \
                UltraVerifiedStoreSource(self.store, resources=host.hooks(), retain=None) as source:
            with self.assertRaisesRegex(UltraStateError, "digest or trailing length"):
                self.store.load(self.pointer, _verified_source=source)
            self.assertEqual(source._verified, {})
        self.assertEqual(mutated, [MIB])
        self.assertIsNone(self.store._checkpoint_read_ahead_pending)
