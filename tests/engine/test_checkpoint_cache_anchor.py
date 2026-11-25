"""Metadata-only checkpoint identity checks; no Brain/model construction."""
from __future__ import annotations

import ast
import copy
import gc
import importlib.util
from pathlib import Path
import pickle
import threading
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("_test_checkpoint_cache_anchor", ROOT / "engine/omni_core/checkpoint_cache_anchor.py")
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)


class Lease:
    def __init__(self): self.released, self.failures = False, 0
    def release(self):
        if self.failures:
            self.failures -= 1
            raise OSError("inert release acknowledgement")
        self.released = True


class Policy:
    def __init__(self): self.leases, self.refuse = [], False
    def reserve_ram(self, size, _label):
        if self.refuse: raise MemoryError("inert optional metadata admission")
        assert size == A._ENVELOPE
        lease = Lease(); self.leases.append(lease); return lease


class BrainMetadata:
    def __init__(self):
        self.resource_policy = Policy()
        self.brain_id = "inert:checkpoint-cache-owner"
        self.mutable_state_manifest = {"activeGeneration": "a" * 32, "contentSha256": "a" * 64}
        self.memory = SimpleNamespace(persistence_manifest={"generation": "memory-one"})
        self.decoder = SimpleNamespace()
        self.signature = ("inert-learned-epoch", 4, (False, 0.0))
        self.decoder._generation_signature = lambda _bias, *, learned_only: self.signature if learned_only else None


class CheckpointAnchorCases(unittest.TestCase):
    def setUp(self): self.brain = BrainMetadata()
    def tearDown(self):
        A.retire_checkpoint_anchor(self.brain); A._reap()
        self.assertTrue(all(lease.released for lease in self.brain.resource_policy.leases))
    def issue(self):
        self.assertTrue(A.note_verified_checkpoint_load(self.brain))
        value = A.current_checkpoint_anchor(self.brain)
        self.assertIsNotNone(value)
        return value
    def test_issued_identity_is_private_and_matching_json_is_not_authority(self):
        value = self.issue()
        data = A.checkpoint_anchor_binding(self.brain, value)
        self.assertEqual(data["brainId"], self.brain.brain_id)
        self.assertIsNone(A.checkpoint_anchor_binding(self.brain, dict(data)))
        data["brainId"] = "tampered-copy"
        self.assertEqual(A.checkpoint_anchor_binding(self.brain, value)["brainId"], self.brain.brain_id)
        with self.assertRaises(TypeError): pickle.dumps(value)
        self.assertIsNone(copy.deepcopy(value))
        with self.assertRaises(TypeError): A._Candidate(object(), self.brain, (), None)
    def test_learning_and_same_weight_decoder_replacement_retire_identity(self):
        first = self.issue()
        self.brain.signature = ("inert-learned-epoch", 5, (False, 0.0))
        self.assertIsNone(A.current_checkpoint_anchor(self.brain)); self.assertTrue(first.closed)
        second = self.issue()
        self.brain.decoder = SimpleNamespace(_generation_signature=lambda *_args, **_kw: self.brain.signature)
        self.assertIsNone(A.current_checkpoint_anchor(self.brain)); self.assertTrue(second.closed)
    def test_committed_pointer_and_identity_changes_retire_identity(self):
        for change in (lambda: self.brain.mutable_state_manifest.update(activeGeneration="b" * 32),
                       lambda: self.brain.memory.persistence_manifest.update(generation="memory-two"),
                       lambda: setattr(self.brain, "brain_id", "inert:replacement")):
            value = self.issue(); change()
            self.assertIsNone(A.current_checkpoint_anchor(self.brain)); self.assertTrue(value.closed)
    def test_publication_captures_before_tail_and_is_single_use(self):
        candidate = A.prepare_checkpoint_anchor(self.brain)
        self.brain.mutable_state_manifest["activeGeneration"] = "b" * 32
        self.assertTrue(A.commit_checkpoint_anchor(self.brain, candidate))
        self.assertFalse(A.commit_checkpoint_anchor(self.brain, candidate))
        self.assertTrue(candidate.closed)
        value = A.current_checkpoint_anchor(self.brain)
        self.brain.signature = ("observer-tail-edited-weights", 1)
        self.assertIsNone(A.current_checkpoint_anchor(self.brain)); self.assertTrue(value.closed)
        candidate = A.prepare_checkpoint_anchor(self.brain)
        self.brain.signature = ("edited-during-publication", 2)
        self.assertFalse(A.commit_checkpoint_anchor(self.brain, candidate))
        self.assertTrue(candidate.closed)
    def test_optional_refusal_unknown_epoch_and_oversize_pointer_are_misses(self):
        self.brain.resource_policy.refuse = True
        self.assertIsNone(A.prepare_checkpoint_anchor(self.brain))
        self.assertFalse(A.note_verified_checkpoint_load(self.brain))
        self.brain.resource_policy.refuse = False
        for value in (None, object(), ("oversized", "x" * A._ENVELOPE)):
            self.brain.signature = value
            self.assertFalse(A.note_verified_checkpoint_load(self.brain))
        self.brain.signature = ("valid", 1)
        self.brain.mutable_state_manifest["extra"] = "x" * 65537
        self.assertFalse(A.note_verified_checkpoint_load(self.brain))
    def test_float_bit_types_and_non_basic_boolean_state_are_not_erased(self):
        for before, after in ((0.0, -0.0), (True, 1), ((1,), [1])):
            self.brain.signature = ("state", before); self.issue()
            self.brain.signature = ("state", after)
            self.assertIsNone(A.current_checkpoint_anchor(self.brain))
    def test_basic_named_training_field_only_is_operational(self):
        owner = ("decoder.owner", 1, 2, 3, 4, 5, 6, True, (("sign", "a" * 64),))
        signature = ("basic-cpu-radix3-generation-v1", 1, 2, 3, 4, 5, 6, (owner,), ())
        self.brain.signature = signature; value = self.issue()
        changed = (*owner[:7], False, owner[8])
        self.brain.signature = (*signature[:7], (changed,), signature[8])
        self.assertIs(A.current_checkpoint_anchor(self.brain), value)
        changed = (*changed[:6], 7, *changed[7:])
        self.brain.signature = (*signature[:7], (changed,), signature[8])
        self.assertIsNone(A.current_checkpoint_anchor(self.brain))
    def test_ultra_nested_complete_component_pointer_is_supported(self):
        self.brain.mutable_state_manifest = {"format": "omni-ultra-neural-component", "version": 1,
            "pointer": {"generation": "b" * 32, "owner": "brain:inert", "revision": 2, "manifestSha256": "d" * 64}}
        self.brain.ultra_state_manifest = {"generation": "c" * 32}
        self.issue()
        self.brain.mutable_state_manifest["pointer"]["revision"] += 1
        self.assertIsNone(A.current_checkpoint_anchor(self.brain))
    def test_ultra_named_training_field_only_is_operational(self):
        signature = ("ultra-packed26-owner-v2", "owner-one", 1, 2, 3, 4, 5, 1.0, .01, .1, True)
        self.brain.signature = (signature,); value = self.issue()
        self.brain.signature = ((*signature[:10], False),)
        self.assertIs(A.current_checkpoint_anchor(self.brain), value)
        self.brain.signature = ((*signature[:3], 4, *signature[4:10], False),)
        self.assertIsNone(A.current_checkpoint_anchor(self.brain))
    def test_thread_transfer_and_release_retry_do_not_reissue_capability(self):
        value = self.issue(); value.lease.failures = 1
        results = []
        thread = threading.Thread(target=lambda: results.append(A.current_checkpoint_anchor(self.brain)))
        thread.start(); thread.join()
        self.assertEqual(results, [None]); self.assertTrue(value.closed)
        self.assertEqual(len(A._RETIRED), 1)
        A._reap(); self.assertEqual(A._RETIRED, [])
    def test_reentrant_newer_identity_survives_old_stale_check(self):
        old = self.issue()
        original = self.brain.decoder._generation_signature
        armed = [True]
        def reentrant(*args, **kwargs):
            if armed[0]:
                armed[0] = False
                self.brain.signature = ("newer-live-epoch", 2)
                self.assertTrue(A.note_verified_checkpoint_load(self.brain))
            return original(*args, **kwargs)
        self.brain.decoder._generation_signature = reentrant
        self.assertIsNone(A.current_checkpoint_anchor(self.brain))
        self.assertTrue(old.closed)
        self.assertIsNotNone(A.current_checkpoint_anchor(self.brain))
    def test_owner_collection_releases_metadata_without_retaining_brain(self):
        brain = BrainMetadata()
        # The fixture's closure must not itself retain its owner.
        brain.decoder._generation_signature = lambda *_args, **_kw: ("independent", 1)
        policy = brain.resource_policy
        self.assertTrue(A.note_verified_checkpoint_load(brain))
        del brain; gc.collect()
        self.assertTrue(all(lease.released for lease in policy.leases))
    def test_real_load_save_source_issuance_is_at_completed_boundaries(self):
        tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
        brain = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        save = next(node for node in brain.body if isinstance(node, ast.FunctionDef) and node.name == "save")
        text = ast.get_source_segment((ROOT / "engine/omni_core/brain.py").read_text(), save)
        self.assertLess(text.index("prepare_basic_brain_publication(self)"), text.index("prepare_checkpoint_anchor(self)"))
        self.assertLess(text.index("commit_checkpoint_anchor(self, checkpoint_candidate)"), text.index("notify_root_metadata_publication(self)"))
        self.assertLess(text.index("prepare_checkpoint_anchor(self)"), text.index("self._save_checkpoint_impl("))
        self.assertIn("checkpoint_candidate.close()", text)
        ultra = (ROOT / "engine/omni_core/ultra_complete_state.py").read_text()
        self.assertIn("plan.finish()\n        from .checkpoint_cache_anchor import note_verified_checkpoint_load\n        note_verified_checkpoint_load(brain)", ultra)


if __name__ == "__main__": unittest.main()
