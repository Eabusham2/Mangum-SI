"""Actual host methods + tiny native components, without a model/brain ctor.

The save facade records only the test's brain.json head. These tests prove the
typed refinement/rollback integration, not a complete brain/package archive.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

import test_ultra_native_refinement as F

PACKAGE = F.F.PACKAGE
H = importlib.import_module(PACKAGE + ".ultra_refinement_host")
B = importlib.import_module(PACKAGE + ".brain")
M = importlib.import_module(PACKAGE + ".model")
L = importlib.import_module(PACKAGE + ".liquid")
CL = importlib.import_module(PACKAGE + ".conversation_ledger")
BT = importlib.import_module(PACKAGE + ".tokenizer")


class Spill:
    def __init__(self): self.path, self.released = None, False
    def bind_path(self, path): self.path = path
    def commit(self, *, path): self.path = path
    def release(self): self.released = True


class RefinementHeadSchemaCases(unittest.TestCase):
    def head(self):
        owner, region = "retained-native-owner", "cortex:original"
        receipt = {"format": "omni-ultra-native-connectivity-refinement", "version": 1,
            "regionId": region, "reason": "redundancy", "currentProjectionAlgebraicallyEquivalent": True,
            "bitwiseRoundoffEquivalentForAllInputsProven": False, "empiricallyProbed": [],
            "algebraicallyProtected": [], "removedContacts": [["I", "II", 7]], "removedLogicalContacts": 1,
            "physicalDiskSpaceReclaimed": False, "allPossibleKnowledgeProven": False,
            "futureLearningEquivalent": False, "ageOrUseFrequencyEvidence": False,
            "allSixRolesChecked": False, "recoveryStateRetained": True}
        pointers = [H.StatePointer(owner, "gen-" + str(index) * 32, index, "a" * 64).record() for index in range(3)]
        return {"format": H.FORMAT, "version": 2, "brainId": "merged", "regionId": region,
            "regionAddress": ['["left","région"]', region], "ownerScope": owner,
            "operationId": "ea700c20-755b-4aef-a6df-5db0a662e202", "status": "promoted",
            "evidence": pointers[0], "before": pointers[1], "after": pointers[2],
            "beforeSha256": "b" * 64, "afterSha256": "c" * 64, "receipt": receipt}

    def test_qualified_recovery_namespace_preserves_original_ids_and_exact_utf8_address(self):
        head = self.head()
        self.assertEqual(H.validate_refinement_head(head), head)
        expected = "ultra-refinement/" + hashlib.sha256(json.dumps(head["regionAddress"],
            ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(H.refinement_store_path(head), expected)
        self.assertEqual(H.refinement_store_path(head["regionAddress"]), expected)
        other = copy.deepcopy(head); other["regionAddress"][0] = "right"
        self.assertNotEqual(H.refinement_store_path(other), expected)
        legacy = {key: value for key, value in head.items() if key != "regionAddress"}; legacy["version"] = 1
        self.assertEqual(H.refinement_store_path(legacy), "ultra-refinement")

    def test_foreign_original_owner_and_undeclared_schema_fields_are_refused(self):
        for field, value in (("regionAddress", ["left", "control:other"]), ("path", "../../outside")):
            head = self.head(); head[field] = value
            with self.assertRaises(ValueError): H.validate_refinement_head(head)
        head = self.head(); head["version"] = 1
        with self.assertRaises(ValueError): H.validate_refinement_head(head)


class RefinementHostCases(unittest.TestCase):
    setUpClass = F.NativeRefinementCases.setUpClass
    setUp = F.NativeRefinementCases.setUp
    cleanup = F.NativeRefinementCases.cleanup
    backend = F.NativeRefinementCases.backend
    build = F.NativeRefinementCases.build
    pool = F.NativeRefinementCases.pool
    contacts = F.NativeRefinementCases.contacts

    def actual(self, *, paged=False):
        pool = None
        if paged:
            pool = F.F.base.P.UltraPagePool(Path(self.temp.name).resolve() / "host-pages", "brain:fixture",
                page_bytes=4096, cache_bytes=12288, resources=self.ledger.hooks())
            self.pools.append(pool)
        backend = self.backend(page_pool=pool, auxiliary_budget_bytes=65536)
        def source():
            root = nn.Module()
            decoder = object.__new__(M.OmniDecoder); nn.Module.__init__(decoder)
            decoder.config = SimpleNamespace(max_seq_len=12, d_model=2, d_ff=4, vocab_size=259,
                gradient_checkpointing=False, n_layers=0)
            decoder.native_core_pager = None
            decoder.embedding = M.PackedAdaptiveTernaryEmbedding(259, 2)
            decoder.global_workspace = M.GlobalWorkspace(2, 1, iterations=1)
            decoder.workspace_strength, decoder.memory_strength = M.PackedAdaptiveTernaryScalar(.12), M.PackedAdaptiveTernaryScalar(.15)
            decoder.memory_projection = M.PackedAdaptiveBitLinear(2, 2)
            decoder.final_norm = M.RMSNorm(2)
            decoder.language_head, decoder.action_policy = M.PackedAdaptiveBitLinear(2, 259), M.PackedAdaptiveBitLinear(2, 2)
            decoder.blocks, decoder.experts, decoder.expert_prototypes = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            decoder._ultra_cortical_region = backend.construct_cortical_region(2)
            root.decoder = decoder
            root.memory_bridge, root.idea_adapter = M.PackedAdaptiveBitLinear(2, 2), M.PackedAdaptiveBitLinear(2, 2)
            root.liquid = L.LiquidController(2)
            return root
        result = self.build(backend, source)
        brain = object.__new__(B.AdaptiveBrain)
        brain.brain_id, brain.engine_path = "fixture:refinement", Path(self.temp.name).resolve()
        for name in ("decoder", "memory_bridge", "idea_adapter", "liquid"): setattr(brain, name, getattr(result.module, name))
        brain.config, brain.device = brain.decoder.config, torch.device("cpu")
        brain.tokenizer = BT.ByteTokenizer()
        brain.liquid_state = torch.zeros(1, 2)
        brain._runtime_training_max_seq_len = 12
        brain._idea_model_vector = lambda value: value.reshape(1, 2)
        brain.memory = SimpleNamespace(vector_for_text=lambda _text: torch.tensor([.2, .3]))
        brain.resource_policy = SimpleNamespace(reserve_spill=lambda _size, _purpose: Spill())
        brain.conversation = CL.NeuralConversationLedger(brain.engine_path / "conversation.sqlite3", brain.brain_id)
        self.addCleanup(brain.conversation.close)
        brain.conversation.append("message", ({"id": "human1", "role": "human", "content": "hi", "created_at": "now"},))
        brain.current_context, brain.recent_token_context = {"source": "untouched"}, [1, 2, 3]
        brain.training_sources, brain.completed_chat_slow_learning = [], ["completed-job"]
        brain.pending_chat_slow_learning = [{"jobId": "next-job", "humanMessageId": "human1", "replayCursor": {"targetOffset": 1}}]
        brain.ingestion_checkpoints, brain.distributed_training_seal, brain.ultra_refinement_head = {}, None, None
        def save():
            path = brain.engine_path / "brain.json"
            path.write_text(json.dumps({"ultra_refinement_head": brain.ultra_refinement_head}), encoding="utf-8")
        brain.save = save
        region = brain.decoder._ultra_cortical_region
        owner = region.projections["I_II"].owner
        # A genuinely zero base projection makes exact floating cancellation
        # transparent, without relaxing the production retained-probe check.
        state = owner.get_extra_state()
        matrix = F.F.base.P.UltraPagedConnectionMatrix.from_values(pool, 2, 2, (0, 0, 0, 0)) if paged else F.F.base.C.UltraConnectionMatrix.from_values(2, 2, (0, 0, 0, 0))
        try:
            changed = dict(state); changed["matrix"] = matrix.snapshot()
            if paged: changed["eligibility_binding"] = F.PG.binding(matrix)
            owner.set_extra_state(changed)
        finally:
            F.R.release_snapshot_readers((state, changed["matrix"]))
            if paged: matrix.close()
        self.contacts(region)
        return brain, result

    def test_actual_host_promotes_then_recovers_same_native_authority_and_retained_context(self):
        brain, result = self.actual()
        region = brain.decoder._ultra_cortical_region
        owner_ids, context, jobs = tuple(map(id, result.owners)), copy.deepcopy(brain.current_context), copy.deepcopy(brain.pending_chat_slow_learning)
        with F.R.captured_region(region, brain.brain_id) as (_state, before): pass
        epoch = result.registry_domain.mutation_revision
        receipt = brain.refine_ultra_connectivity()
        self.assertTrue(receipt["refined"])
        self.assertEqual(result.registry_domain.mutation_revision, epoch + 1)
        self.assertEqual(tuple(map(id, result.owners)), owner_ids)
        self.assertEqual(len(region.projections["I_II"].owner.matrix.parallel), 0)
        self.assertEqual(brain.current_context, context); self.assertEqual(brain.pending_chat_slow_learning, jobs)
        self.assertTrue(receipt["head"]["receipt"]["allSixRolesChecked"])
        self.assertEqual(json.loads((brain.engine_path / "brain.json").read_text())["ultra_refinement_head"], receipt["head"])
        self.assertTrue(brain.undo_ultra_refinement()["reverted"])
        with F.R.captured_region(region, brain.brain_id) as (_state, restored): pass
        self.assertEqual(restored, before)
        self.assertEqual(result.registry_domain.mutation_revision, epoch + 2)

    def test_save_failure_recovers_before_state_and_postcommit_failure_keeps_promotion(self):
        brain, _result = self.actual()
        region = brain.decoder._ultra_cortical_region
        original = brain.save
        brain.save = lambda: (_ for _ in ()).throw(OSError("before durable head"))
        with self.assertRaises(OSError): brain.refine_ultra_connectivity()
        self.assertIsNone(brain.ultra_refinement_head)
        self.assertEqual(len(region.projections["I_II"].owner.matrix.parallel), 2)
        def saved_then_error(): original(); raise OSError("after durable head")
        brain.save = saved_then_error
        result = brain.refine_ultra_connectivity()
        self.assertTrue(result["refined"]); self.assertIn("postCommitFinalizationError", result)
        self.assertEqual(len(region.projections["I_II"].owner.matrix.parallel), 0)

    def test_completed_source_receipts_are_algebraic_not_falsely_replayed(self):
        brain, _result = self.actual()
        digest, coverage = hashlib.sha256(b"not retained dataset").hexdigest(), {"complete": True, "records": 3}
        completion = {"format": "omni-completed-ingestion", "formatVersion": 1,
            "sourceId": "dataset", "contentHash": digest, "coverage": coverage}
        brain.training_sources = [{"id": "dataset", "content_hash": digest, "raw_text_retained": False,
            "coverage": coverage, "completionReceipt": completion}]
        result = brain.refine_ultra_connectivity()
        receipt = result["head"]["receipt"]
        self.assertEqual(receipt["algebraicallyProtected"][0]["sourceId"], "ingestion:dataset")
        self.assertEqual(len(receipt["empiricallyProbed"]), 1)
        self.assertFalse(receipt["futureLearningEquivalent"])

    def test_actual_paged_host_keeps_same_pool_and_permanent_contact_slots_through_recovery(self):
        brain, result = self.actual(paged=True)
        region = brain.decoder._ultra_cortical_region
        owner = region.projections["I_II"].owner
        pool, slots, next_id = owner.paged_state_pool, owner.matrix.parallel.slots, owner.matrix.parallel.next_id
        receipt = brain.refine_ultra_connectivity()
        self.assertTrue(receipt["refined"])
        self.assertIs(owner.paged_state_pool, pool)
        self.assertEqual(owner.matrix.parallel.slots, slots)
        self.assertEqual(owner.matrix.parallel.next_id, next_id)
        self.assertEqual(owner._credit_binding, F.PG.binding(owner.matrix))
        brain.undo_ultra_refinement()
        self.assertEqual(len(owner.matrix.parallel), 2)
        self.assertEqual(owner.matrix.parallel.next_id, next_id)

    def test_publication_admission_callback_cannot_hide_new_control_state_or_drop_it(self):
        brain, _result = self.actual()
        region = brain.decoder._ultra_cortical_region
        def mutate(purpose):
            if "publication staging" in purpose:
                self.ledger.probe = None
                values = region.control_owner.codes["II"][next(iter(region.control_owner.codes["II"]))]
                values[0] = values[0] + 1 if values[0] < 26 else values[0] - 1
        self.ledger.probe = mutate
        with self.assertRaisesRegex(ValueError, "newer neural work"): brain.refine_ultra_connectivity()
        self.assertIsNone(brain.ultra_refinement_head)
        self.assertEqual(len(region.projections["I_II"].owner.matrix.parallel), 2)

    def test_resource_callback_cannot_reenter_refinement_or_recovery(self):
        brain, _result = self.actual()
        observed = []
        def reenter(purpose):
            if "discovery metadata" not in purpose: return
            self.ledger.probe = None
            for operation in (brain.refine_ultra_connectivity, brain.undo_ultra_refinement, brain.retry_ultra_refinement_cleanup):
                with self.assertRaisesRegex(ValueError, "recursively"):
                    operation()
                observed.append(operation.__name__)
        self.ledger.probe = reenter
        self.assertTrue(brain.refine_ultra_connectivity()["refined"])
        self.assertEqual(len(observed), 3)

    def test_committed_cleanup_failure_retains_exact_old_owners_then_finishes_same_head_on_retry(self):
        brain, _result = self.actual()
        def fail_old_release(purpose):
            if "publication staging" in purpose:
                self.ledger.probe = None
                self.ledger.fail_release = "Ultra Torch packed authority and integer eligibility"
        self.ledger.probe = fail_old_release
        with self.assertRaises(F.R.UltraNativeRefinementCleanupError) as failed:
            brain.refine_ultra_connectivity()
        self.assertTrue(failed.exception.committed)
        head = copy.deepcopy(brain.ultra_refinement_head)
        self.assertEqual(len(brain.decoder._ultra_cortical_region.projections["I_II"].owner.matrix.parallel), 0)
        self.assertEqual(len(brain.__dict__["_ultra_refinement_cleanup"]), 1)
        self.assertEqual(brain.retry_ultra_refinement_cleanup()["pendingRetirements"], 0)
        self.assertEqual(brain.ultra_refinement_head, head)
        self.assertEqual(json.loads((brain.engine_path / "brain.json").read_text())["ultra_refinement_head"], head)

    def test_refused_candidate_admission_and_changed_source_never_promote_or_erase_new_input(self):
        brain, _result = self.actual()
        before = dict(self.ledger.held)
        self.ledger.deny = "complete native refinement candidate admission"
        with self.assertRaises(RuntimeError): brain.refine_ultra_connectivity()
        self.assertEqual(self.ledger.held, before)
        original = brain._evaluate_experience
        def append_source(text, vector):
            result = original(text, vector)
            brain.conversation.append("message", ({"id": "human2", "role": "human", "content": "new input", "created_at": "later"},))
            return result
        brain._evaluate_experience = append_source
        with self.assertRaisesRegex(ValueError, "dependency|coverage"):
            brain.refine_ultra_connectivity()
        self.assertIsNone(brain.ultra_refinement_head)
        self.assertEqual(brain.conversation.payload_by_id("message", "human2")["content"], "new input")
        self.assertEqual(len(brain.decoder._ultra_cortical_region.projections["I_II"].owner.matrix.parallel), 2)

    def test_active_source_dependency_and_newer_learned_work_refuse_without_dropping_input(self):
        brain, result = self.actual()
        brain.ingestion_checkpoints = {"original-source": {"windowOffset": 4, "transactionId": "tx"}}
        retained = copy.deepcopy(brain.ingestion_checkpoints)
        with self.assertRaises(H._pause("fixture", "fixture").__class__): brain.refine_ultra_connectivity()
        self.assertEqual(brain.ingestion_checkpoints, retained)
        brain.ingestion_checkpoints = {}
        brain.refine_ultra_connectivity()
        region = brain.decoder._ultra_cortical_region
        values = region.control_owner.codes["II"][next(iter(region.control_owner.codes["II"]))]
        values[0] = values[0] + 1 if values[0] < 26 else values[0] - 1
        with self.assertRaisesRegex(ValueError, "newer neural work"): brain.undo_ultra_refinement()
        self.assertEqual(len(region.projections["I_II"].owner.matrix.parallel), 0)


if __name__ == "__main__": unittest.main()
