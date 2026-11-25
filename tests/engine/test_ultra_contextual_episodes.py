"""Actual tiny Ultra memory/ledger and source adapters, never an app brain."""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

import test_ultra_native_construction as fixture

P = fixture.PACKAGE
U = importlib.import_module(P + ".ultra_substrate")
E = importlib.import_module(P + ".ultra_contextual_episodes")
H = importlib.import_module(P + ".ultra_temporal")
L = importlib.import_module(P + ".conversation_ledger")
B = importlib.import_module(P + ".brain")
S = importlib.import_module(P + ".ultra_state_store")
PG = importlib.import_module(P + ".ultra_substrate_paging")


class Allocation:
    def __init__(self, ledger, size): self.ledger, self.size = ledger, size
    def release(self):
        if self.size:
            self.ledger.held -= self.size
            self.size = 0


class Charges:
    def __init__(self): self.held, self.denied, self.callback = 0, None, None
    def reserve(self, size, purpose):
        if self.callback: self.callback(purpose)
        if self.denied and self.denied in purpose:
            self.denied = None
            raise RuntimeError("actual fixture allocation refused")
        self.held += size
        return Allocation(self, size)


class ContextualEpisodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-contextual-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.owners = Path(self.temp.name), []
        self.addCleanup(self.cleanup)
        self.charges = Charges()
        self.memory = self.owner()
        self.content = torch.arange(-8., 8.)
        self.source = self.memory.learn_vector(self.content, fingerprint="actual-content-row", kind="fixture",
            source="fixture", source_label="fixture source")

    def owner(self):
        result = U.UltraNeuralSubstrate(16, 19, owner_id="fixture:episode-memory",
            resources=H.ResourceHooks(self.charges.reserve))
        self.owners.append(result)
        return result

    def cleanup(self):
        for owner in reversed(self.owners):
            owner.retry_cleanup(); owner.close()
        self.assertEqual(self.charges.held, 0)

    def evidence(self, **changes):
        value = dict(source_ref="message:observed-one", source_digest=hashlib.sha256(b"observed bytes").hexdigest(),
            context_id="attention:0", stream_id="conversation:fixture", sequence=1,
            recorded_at="2026-10-26T18:00:00Z", source_assembly_id=self.source["assembly_id"],
            source_check=lambda *_args: True)
        value.update(changes)
        return value

    def admit(self, **changes): return self.memory.learn_contextual_episode(**self.evidence(**changes))

    def test_real_packed_content_context_and_episode_remain_interconnected(self):
        original = self.memory.neuron_vectors.row_payload(self.source["assembly_id"])
        result = self.admit()
        record = self.memory.assembly_by_id[result["assemblyId"]]
        self.assertEqual(set(record["child_assembly_ids"]),
            {self.source["assembly_id"], result["contextAssemblyId"]})
        self.assertEqual(record["ultra_episode"]["sourceRef"], "message:observed-one")
        self.assertNotIn("source_text", record)
        self.assertEqual(self.memory.neuron_vectors.row_payload(self.source["assembly_id"]), original)
        self.assertTrue(any(item["source_id"] == result["assemblyId"]
            and item["target_id"] == self.source["assembly_id"] for item in self.memory.synapses.values()))
        with self.assertRaises(TypeError): record["ultra_episode"]["sequence"] = 99

    def test_exact_retry_is_idempotent_but_conflicting_source_cannot_overwrite(self):
        first = self.admit()
        before = list(self.memory.iter_learned_chunks())
        second = self.admit()
        self.assertEqual(first["assemblyId"], second["assemblyId"])
        self.assertTrue(second["duplicate"])
        self.assertEqual(list(self.memory.iter_learned_chunks()), before)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.admit(source_digest="1" * 64)

    def test_equal_content_in_distinct_contexts_has_distinct_bound_neural_rows(self):
        first = self.admit()
        second = self.admit(context_id="attention:1", source_ref="message:observed-two", sequence=2)
        self.assertNotEqual(first["assemblyId"], second["assemblyId"])
        self.assertNotEqual(self.memory.neuron_vectors.row_payload(first["assemblyId"]),
            self.memory.neuron_vectors.row_payload(second["assemblyId"]))
        self.assertEqual(len([item for item in self.memory.assemblies if item.get("ultra_episode")]), 2)

    def test_partial_cue_reaches_actual_native_completion_without_reading_source_text(self):
        first = self.admit()
        query = self.content.clone(); query[:8] = 0
        with patch.object(self.memory, "recall_vector", wraps=self.memory.recall_vector) as native:
            vector, hits = self.memory.recall_contextual_episode(query, context_id="attention:0", record_activity=False)
        self.assertEqual(native.call_count, 1)
        self.assertEqual(vector.numel(), 16)
        self.assertTrue(torch.isfinite(vector).all())
        self.assertTrue(any(item.get("id", item.get("assembly_id")) == first["assemblyId"] for item in hits))
        self.assertNotIn("source_check", native.call_args.kwargs)

    def test_unknown_context_keeps_actual_native_recall_interface(self):
        with patch.object(self.memory, "recall_vector", return_value=(self.content, [])) as native:
            result = self.memory.recall_contextual_episode(self.content, context_id="not-yet-observed")
        self.assertIs(result[0], self.content)
        self.assertIs(native.call_args.args[0], self.content)

    def test_invalid_or_unavailable_sources_cannot_allocate_or_mutate(self):
        before = list(self.memory.iter_learned_chunks())
        for changes in ({"source_check": lambda *_: False}, {"source_digest": "bad"},
                {"sequence": True}, {"recorded_at": "2026-10-26T18:00:00"}, {"source_assembly_id": "absent"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError): self.admit(**changes)
            self.assertEqual(list(self.memory.iter_learned_chunks()), before)

    def test_resolver_cannot_reenter_mutation_and_initial_workspace_denial_is_retryable(self):
        def forbidden(*_args):
            with self.assertRaisesRegex(RuntimeError, "reentered"):
                self.memory.learn_vector(self.content, fingerprint="reentered", kind="bad", source="bad")
            return True
        self.charges.denied = "contextual episode source/cue"
        before = list(self.memory.iter_learned_chunks())
        with self.assertRaisesRegex(RuntimeError, "allocation refused"):
            self.admit(source_check=forbidden)
        self.assertEqual(list(self.memory.iter_learned_chunks()), before)
        self.assertFalse(getattr(self.memory, "_ultra_episode_recovery_required", False))
        self.assertFalse(self.admit()["duplicate"])

    def test_partial_native_write_requires_explicit_recovery_not_a_fake_completed_retry(self):
        with patch.object(self.memory, "_edit_assembly_by_id", side_effect=RuntimeError("publication fault")):
            with self.assertRaisesRegex(RuntimeError, "publication fault"): self.admit()
        with self.assertRaisesRegex(RuntimeError, "last committed source boundary"): self.admit()
        with self.assertRaisesRegex(RuntimeError, "last committed source boundary"):
            self.memory.recall_contextual_episode(self.content, context_id="attention:0")
        with self.assertRaisesRegex(RuntimeError, "last committed source boundary"):
            self.memory.learn_vector(self.content, fingerprint="later-input", kind="fixture", source="fixture")
        store = S.UltraStateStore((self.root / "must-not-save-partial").resolve(), self.memory.owner_id, chunk_bytes=128)
        self.addCleanup(store.close)
        with self.assertRaisesRegex(RuntimeError, "last committed source boundary"):
            self.memory.save(store, 1)

    def test_actual_source_adapter_authenticates_ledger_and_learns_only_once(self):
        ledger = L.NeuralConversationLedger(self.root / "conversation.sqlite3", "fixture-brain")
        self.addCleanup(ledger.close)
        message = dict(id="actual-message", role="human", content="an actual accepted fixture input", turn_id="actual-turn",
            created_at="2026-10-26T18:00:00Z", attention_epoch=3)
        ledger.append("message", [message])
        brain = types.SimpleNamespace(brain_id="fixture-brain", config=types.SimpleNamespace(hardware_tier="ultra-workstation"),
            memory=self.memory, conversation=ledger)
        accepted = dict(humanMessageId="actual-message", turnId="actual-turn", attentionEpoch=3,
            inputSha256=hashlib.sha256(message["content"].encode()).hexdigest())
        first = B.AdaptiveBrain._learn_ultra_accepted_episode(brain, accepted, self.source)
        second = B.AdaptiveBrain._learn_ultra_accepted_episode(brain, accepted, self.source)
        self.assertTrue(second["duplicate"])
        self.assertEqual(first["assemblyId"], second["assemblyId"])
        with self.assertRaisesRegex(ValueError, "exact accepted"):
            B.AdaptiveBrain._learn_ultra_accepted_episode(brain, dict(accepted, inputSha256="0" * 64), self.source)
        brain.config.hardware_tier = "workstation"
        self.assertIsNone(B.AdaptiveBrain._learn_ultra_accepted_episode(brain, {}, {}))

    def test_entry_reference_uses_real_order_and_detects_selected_row_corruption(self):
        ledger = L.NeuralConversationLedger(self.root / "source.sqlite3", "fixture-brain")
        self.addCleanup(ledger.close)
        ledger.append("message", [dict(id="first", content="one"), dict(id="second", content="two")])
        a, b = (ledger.entry_reference("message", name) for name in ("first", "second"))
        self.assertEqual((a["sequence"], b["sequence"]), (1, 2))
        self.assertNotIn("content", a)
        ledger.connection.execute("UPDATE entries SET attention_epoch=9 WHERE entry_key='message:first'")
        with self.assertRaisesRegex(ValueError, "source row checksum"):
            ledger.entry_reference("message", "first")

    def test_real_paged_metadata_and_store_roundtrip_preserve_episode_bindings(self):
        admitted = self.admit()
        PG.migrate_ultra_substrate_to_paged(self.memory, self.root / "working")
        record = self.memory.assembly_by_id[admitted["assemblyId"]]
        self.assertEqual(record["ultra_episode"]["contextId"], "attention:0")
        self.assertTrue(self.admit()["duplicate"])
        second = self.admit(context_id="attention:1", source_ref="message:observed-two", sequence=2)
        store = S.UltraStateStore((self.root / "store").resolve(), self.memory.owner_id, chunk_bytes=128)
        self.addCleanup(store.close)
        pointer = self.memory.save(store, 1)
        restored = U.UltraNeuralSubstrate.load(store, pointer,
            resources=H.ResourceHooks(self.charges.reserve), paged_cache_parent=self.root / "restored")
        self.owners.append(restored)
        self.assertEqual(dict(restored.assembly_by_id[second["assemblyId"]]["ultra_episode"]),
            dict(self.memory.assembly_by_id[second["assemblyId"]]["ultra_episode"]))
        self.assertTrue(restored.learn_contextual_episode(**self.evidence())["duplicate"])


if __name__ == "__main__": unittest.main()
