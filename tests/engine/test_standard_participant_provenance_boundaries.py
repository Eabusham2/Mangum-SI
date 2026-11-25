"""DRAFT dependency boundaries; NOT a successful Load/participant fixture.

No full Brain/Decoder ctor, generation, sampler or neural training is used.
Actual ledger/adoption-index DATA is tested separately from the private LIVE
issuer. No fake successful-load ACK, private key, Source or compute grant is
constructed to make the data controls reach a live participant branch.
"""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omni_core import brain as B
from omni_core import model as M
from omni_core import connected_execution_owner as O
from omni_core import standard_connected_learning as L
from omni_core.connected_runtime import _adopt_conversations, _readonly
from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.offload import ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


class StandardParticipantProvenanceBoundaryCases(unittest.TestCase):
    def setUp(self):
        self.stack, self.root, self.retain_scratch = ExitStack(), None, False
        self.addCleanup(self.cleanup_fixture)  # partial setup has actual cleanup custody
        self.stack.enter_context(patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("full Brain ctor forbidden")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("full Decoder ctor forbidden")))
        self.root = Path(tempfile.mkdtemp(prefix="standard-provenance-data-"))
        print(json.dumps({"fixturePath": str(self.root), "pid": os.getpid(), "scope": "original ledger/index DATA; no LIVE/model grant"}), flush=True)
        self.quota = SharedResourceLedger(self.root / "quota.sqlite3")
        self.owner = "standard-provenance-data-" + self.root.name
        self.quota.register_owner(self.owner, 64 * 1024**2, 1024**3)
        self.quota.set_ram_ceiling(1024**3)  # selected COOPERATIVE promise, not a fake OS reading
        self.policy = ResourcePolicy(self.root, shared_ledger=self.quota,
            shared_resource_owner_id=self.owner, shared_storage_pool_bytes=64 * 1024**2,
            ram_reserve_bytes=1024**2, disk_reserve_bytes=1024**3,
            execution_device="cpu", include_accelerator_memory=False)
        # ONLY this disposable test policy changes the adaptive 20 GiB floor.
        # All statfs/RAM/ledger/provider readings remain the actual production
        # implementations; configured_disk_reserve alone is maxed with 20 GiB.
        self.policy._adaptive_disk_reserve = lambda _actual_total: 1024**3
        info = os.statvfs(self.root)
        self.assertGreater(info.f_bavail * info.f_frsize, 1024**3)  # REAL fixture floor, not fake free capacity
        self.policy.require_disk(1024**2, "Standard participant DATA-only boundary fixture")

    def cleanup_fixture(self):
        result = None if self._outcome is None else self._outcome.result
        if result is not None and any(test is self for test, _error in (*result.failures, *result.errors)):
            self.retain_scratch = True
        try:
            self.stack.close()
            if self.root is not None and hasattr(self, "quota"):
                with sqlite3.connect(self.quota.path) as ledger:
                    rows = ledger.execute("SELECT kind,state,COUNT(*),SUM(bytes) FROM leases GROUP BY kind,state").fetchall()
                self.assertFalse(any(kind == "ram" and state == "pending" and count for kind, state, count, _bytes in rows))
                print(json.dumps({"fixturePath": str(self.root), "sqliteAndLeaseCleanupAck": True,
                    "quotaRows": rows, "retainedForFailure": self.retain_scratch,
                    "diskFreeBytes": os.statvfs(self.root).f_bavail * os.statvfs(self.root).f_frsize}), flush=True)
        except BaseException:
            self.retain_scratch = True
            if self.root is not None:
                print(json.dumps({"fixturePath": str(self.root), "sqliteAndLeaseCleanupAck": False,
                    "retainedForFailure": True}), flush=True)
            raise
        finally:
            if self.root is not None and not self.retain_scratch: shutil.rmtree(self.root)

    def ledger(self, author):
        folder = self.root / author / "engine"
        folder.mkdir(parents=True, exist_ok=True)
        value = NeuralConversationLedger(folder / "conversation.sqlite3", author)
        self.stack.callback(value.close)
        return value

    def adopt(self, author, sources):
        """The REAL index writer with inert DATA inputs, not a model merge."""
        ledger = self.ledger(author)
        path = ledger.path.parent / "connected-runtime.sqlite3"
        connection = sqlite3.connect(path)
        self.stack.callback(connection.close)
        connection.execute("PRAGMA cache_size=-128")
        shell = SimpleNamespace(brain_id=author, storage_path=self.root, conversation=ledger)
        declarations = [SimpleNamespace(parent_id=name, engine_relative_path=name + "/engine") for name, _ledger in sources]
        metadata = {name: {"conversation": value.summary()} for name, value in sources}
        with self.policy.reserve_ram(2 * 1024**2, "actual original ledger/adoption-index DATA primitive"):
            _adopt_conversations(shell, declarations, metadata, connection, None)
        connection.commit()
        return ledger, connection

    def limits(self):
        total = sum(path.stat().st_blocks * 512 for path in self.root.rglob("*") if path.is_file())
        self.assertLess(total, 64 * 1024**2)
        rss = int(subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(os.getpid())],
            check=True, capture_output=True, text=True).stdout.strip()) * 1024
        self.assertLess(rss, 1024**3)
        status = self.policy.status(fresh_memory_sample=True)
        print(json.dumps({"fixturePath": str(self.root), "physicalScratchBytes": total, "actualRssBytes": rss,
            "observedRssGuardBytes": 1024**3, "selectedCooperativeBytes": 1024**3,
            "actualDiskFreeBytes": status["diskFreeBytes"], "fixtureDiskReserveBytes": status["diskReserveBytes"],
            "ramAdmissionVerified": status["ramAdmissionVerified"]}), flush=True)

    def test_actual_loader_return_ack_cannot_be_called_by_manual_root_or_unissued_instance(self):
        root = object.__new__(B.AdaptiveBrain)  # NO fields/modules: not a smuggled assembled Brain
        with self.assertRaisesRegex(ValueError, "actual successful loader return"):
            O.acknowledge_standard_participant_load(root, {"brain_id": "data-only"})
        forged = object.__new__(O.StandardLoadedParticipantAcknowledgement)
        with self.assertRaises(ValueError): forged.require()
        self.assertIsNone(root.__dict__.get("_standard_participant_load_acknowledgement"))
        self.limits()

    def test_closed_backend_union_refuses_saved_data_and_unissued_standard_membership(self):
        root = object.__new__(B.AdaptiveBrain)
        for value in ({"format": L.ORIGINAL_EVIDENCE_REFERENCE, "version": 1},
                {"cas_receipt": {"selected": True}}, object.__new__(L.StandardInheritedSelectedParticipant)):
            with self.assertRaises(TypeError): O.require_selected_participant(root, value)
        self.assertEqual(root.__dict__, {})
        self.limits()

    def test_real_original_saved_prefix_accepts_later_rows_but_rejects_wrong_author_or_saved_hash(self):
        source = self.ledger("original")
        source.append("message", ({"id": "observed", "role": "human", "content": "original DATA"},))
        head = source.summary()
        source.append("trace", ({"id": "later", "kind": "unselected-tail-DATA"},))
        with self.policy.reserve_ram(512 * 1024, "bounded original ledger prefix DATA"), _readonly(source.path) as reading:
            L._verify_original_prefix(reading, "original", head)
            with self.assertRaises(ValueError): L._verify_original_prefix(reading, "foreign", head)
            with self.assertRaises(ValueError): L._verify_original_prefix(reading, "original", {**head, "headSha256": "0" * 64})
        self.assertTrue(L._head_covers(source, head, source.entry_reference("message", "observed")))
        self.assertFalse(L._head_covers(source, head, source.entry_reference("trace", "later")))
        self.assertEqual(source.summary()["headSequence"], head["headSequence"] + 1)  # no tail/history clear
        self.limits()

    def test_real_index_rows_keep_original_authors_payloads_and_reject_row_hash_substitution(self):
        source = self.ledger("original")
        payload = {"id": "source-trace", "brainId": "original", "kind": "data-only-original"}
        source.append("trace", (payload,))
        reference, source_before = source.entry_reference("trace", payload["id"]), source.integrity()
        target, index = self.adopt("first", [("original", source)])
        row = L._index_row(index, parent="original", kind="trace", original=payload["id"])
        L._require_index_row(row, reference, payload["id"])
        raw, digest = index.execute("SELECT payload_json,source_payload_sha256 FROM conversation_payloads WHERE target_id=?", (row[2],)).fetchone()
        self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(), reference["sourceDigest"])
        self.assertEqual(digest, reference["sourceDigest"])
        self.assertEqual(target.payload_by_id("trace", row[2]), L._mapped_original(payload, row[2], "first"))
        with index:
            index.execute("UPDATE conversation_sources SET source_row_sha256=? WHERE parent_id=?", ("f" * 64, "original"))
        with self.assertRaises(ValueError):
            L._require_index_row(L._index_row(index, parent="original", kind="trace", original=payload["id"]), reference, payload["id"])
        self.assertEqual(source.integrity(), source_before)
        with self.assertRaises(TypeError): O.require_selected_participant(object(), reference)  # DATA is not LIVE
        self.limits()

    def test_two_real_index_hops_preserve_each_original_prefix_without_issuing_live_membership(self):
        original = self.ledger("original")
        original.append("trace", ({"id": "source-trace", "kind": "immutable-original-DATA"},))
        first, first_index = self.adopt("first", [("original", original)])
        source_ref = original.entry_reference("trace", "source-trace")
        first_row = L._index_row(first_index, parent="original", kind="trace", original="source-trace")
        L._require_index_row(first_row, source_ref, "source-trace")
        second, second_index = self.adopt("second", [("first", first)])
        first_ref = first.entry_reference("trace", first_row[2])
        second_row = L._index_row(second_index, parent="first", kind="trace", original=first_row[2])
        L._require_index_row(second_row, first_ref, first_row[2])
        with _readonly(original.path) as one, _readonly(first.path) as two:
            L._verify_original_prefix(one, "original", original.summary())
            L._verify_original_prefix(two, "first", first.summary())
        self.assertEqual(first.payload_by_id("trace", first_row[2])["mergeOriginal"]["id"], "source-trace")
        self.assertEqual(second.payload_by_id("trace", second_row[2])["mergeOriginal"]["id"], first_row[2])
        with self.assertRaises(TypeError): O.require_selected_participant(object(), {"rows": [first_row, second_row]})
        self.limits()
