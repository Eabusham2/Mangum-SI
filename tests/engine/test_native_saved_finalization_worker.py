"""Retained canonical tiny native source for actual Worker finalizer resume.

No full Brain/Decoder constructor, generation, training or effect is allowed.
The explicitly numeric output is test input, not generated language evidence.
Only the preflight runs before the coordinated source-copy/consumer approval.
"""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as N, offload as O
from omni_core import activity_clock as AC, chat_continuation as CC
from omni_core import config as CONFIG, conversation_ledger as CL
from omni_core import liquid as L, memory_lifecycle as ML, optimizers as OPT
from omni_core import native_projection_construction as NC, persistence as PER
from omni_core import recent_token_activity as REC, shared_resource_ledger as LEDGER
from omni_core import spiking as S, tokenizer as TOK, vsa as V
from omni_core import chat_finalization as CF, chat_output_custody as Q
from omni_core import execution_checkpoint as EC, ultra_complete_state as COMPLETE
from omni_core import ultra_native_brain_host as HOST, ultra_working_continuation as WORKING
from omni_core import ultra_private_parent as PRIVATE
import worker as WM


def tiny_config():
    cfg = SimpleNamespace(name="Retained numeric finalizer", seed=17, hardware_tier="ultra-workstation",
        d_model=1, idea_dim=1, d_ff=2, n_layers=0, n_heads=1, dropout=0., vocab_size=261,
        max_seq_len=16, gradient_checkpointing=False, vsa_dim=16, router_neurons=2,
        working_memory_slots=8, modality_channels=1, image_size=8, audio_samples=16,
        video_frames=2, membrane_leak=.9, firing_threshold=1., stdp_learning_rate=.01,
        stdp_tau_pre=20., stdp_tau_post=20., stdp_a_plus=.01, stdp_a_minus=.012,
        metaplasticity=False, metaplasticity_rate=0., slow_stability_strength=0., liquid_mode="cfc", liquid_steps=1)
    for name, value in vars(CONFIG.OmniConfig()).items():
        if not hasattr(cfg, name): setattr(cfg, name, value)
    cfg.online_learning, cfg.online_steps, cfg.learn_from_own_messages = False, 0, False
    cfg.best_work_enabled, cfg.liquid_dynamics, cfg.spiking_dynamics, cfg.memory_injection = False, True, True, True
    cfg.to_dict = lambda: {name: value for name, value in vars(cfg).items() if name != "to_dict"}
    return cfg


def native_source(host, cfg):
    """Only real named tiny native components, never a second full decoder."""
    root, width = torch.nn.Module(), cfg.d_model
    decoder = object.__new__(N.OmniDecoder)
    torch.nn.Module.__init__(decoder)
    decoder.config, decoder.native_core_pager = cfg, None
    decoder.embedding = N.PackedAdaptiveTernaryEmbedding(cfg.vocab_size, width)
    decoder.global_workspace = N.GlobalWorkspace(width, 8, iterations=1)
    decoder.workspace_strength, decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.12), N.PackedAdaptiveTernaryScalar(.15)
    decoder.memory_projection = N.PackedAdaptiveBitLinear(width, width)
    decoder.final_norm, decoder.language_head = N.RMSNorm(width), N.PackedAdaptiveBitLinear(width, cfg.vocab_size)
    decoder.action_policy = N.PackedAdaptiveBitLinear(width, len(N.ACTION_KINDS))
    decoder.internal_action_policy = N.PackedAdaptiveBitLinear(width, len(N.ACTION_KINDS))
    decoder.tool_route_head, decoder.action_argument_head = N.ToolRouteHead(width), N.ActionArgumentHead(width)
    decoder.blocks, decoder.experts, decoder.expert_prototypes = (torch.nn.ModuleList() for _ in range(3))
    decoder._ultra_cortical_region = host.backend.construct_cortical_region(width)
    root.decoder, root.memory_bridge = decoder, N.PackedAdaptiveBitLinear(cfg.vsa_dim, width)
    root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(width, width * 2), torch.nn.SiLU(),
        N.PackedAdaptiveBitLinear(width * 2, width))
    root.router = S.AssociativeSpikingRouter(width, cfg.router_neurons)
    root.liquid = L.LiquidController(width)
    root.modalities = torch.nn.Module()
    root.modalities.projection = N.PackedAdaptiveBitLinear(width, width)
    root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (cfg.vsa_dim,), {"seed": cfg.seed})
    return root


class NativeSavedFinalizationWorkerCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        for owner in (B.AdaptiveBrain, N.OmniDecoder):
            self.stack.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden")))
        base = os.environ.get("OMNI_NUMERIC_FINALIZATION_EVIDENCE")
        self.retained = bool(base)
        if base:
            base = Path(base).resolve()
            if Path("/Users/eyadabushama/.codex") not in base.parents:
                raise ValueError("retained numeric evidence must be explicitly under .codex")
            base.mkdir(parents=True, exist_ok=True)
            self.root = Path(tempfile.mkdtemp(prefix="numeric-native-finalizer.", dir=base)).resolve()
        else:
            self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="numeric-native-finalizer-preflight-"))).resolve()
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.ledger = LEDGER.SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", execution_device="cpu",
            ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="numeric-saved-finalizer", shared_storage_pool_bytes=64 * O.MIB,
            shared_ledger=self.ledger)
        # The test-only floor is explicit on ONE instance. All measurements
        # are actual OS readings; the production class/default is unchanged.
        self.policy._adaptive_disk_reserve = lambda _total: O.GIB
        cfg = tiny_config()
        brain = self.brain = object.__new__(B.AdaptiveBrain)
        brain.brain_id, brain.config, brain.device = "numeric-saved-finalizer", cfg, torch.device("cpu")
        brain.storage_path, brain.engine_path, brain.resource_policy = self.root, self.root / "engine", self.policy
        brain.engine_path.mkdir()
        brain._live_paging_cache_directory = brain.engine_path / ".native-cache"
        brain._live_paging_cache_directory.mkdir()
        host = self.host = HOST.UltraNativeBrainHost(self.policy, brain._live_paging_cache_directory / "pages",
            brain.brain_id, seed=cfg.seed, cpu_hot_bytes=O.MIB,
            envelopes={"metadata_budget_bytes": 2 * O.MIB, "auxiliary_budget_bytes": O.MIB})
        self.stack.callback(host.close)
        root = host.build(lambda: native_source(host, cfg))
        brain._ultra_native_host, brain.memory = host, root.memory
        for name in HOST.MODULE_NAMES: setattr(brain, name, getattr(root, name))
        brain._connected_regions = brain._connected_graph_states = None
        brain.connected_runtime_adoption = brain.connected_executions = None
        brain.connected_pending_ingestions = []
        brain.liquid_state = torch.zeros(1, cfg.idea_dim)
        brain.working_memory, brain.workspace_items, brain.slow_anchors, brain.slow_importance = [], [], {}, {}
        brain.memory_lifecycle, brain.recent_token_activity = ML.OrganicMemoryLifecycle(), REC.RecentTokenActivity()
        brain.recent_token_context = []
        brain.created_at = brain.updated_at = "2026-10-29T00:00:00+00:00"
        brain.current_context = {"tokenCount": 0, "tokenHash": "", "sensorySlots": 0, "updatedAt": brain.created_at}
        brain.fresh_attention_boundary, brain._fresh_attention_paged_clear_pending = None, False
        brain._optimizer, brain._optimizer_offloaded, brain._optimizer_scratch_pointer = OPT.PackedOnlyOptimizer(), False, None
        brain._starter_action_language_cache = brain._starter_action_internal_cache = brain._starter_action_target_cache = None
        brain.tokenizer, brain.activity_clock = TOK.ByteTokenizer(), AC.ActivityClock(12.5, paused=True)
        brain.last_activity_decay, brain.last_idle_cycle_at, brain.last_idle_visible_action_at = 12.5, 0., 0.
        brain.growth_pause = brain.resource_pause = None
        brain.novelty_streak, brain._paged_substrate_required, brain._paged_vector_cache = 0, False, None
        brain.ingestion_checkpoints, brain.ingestion_joint_generation = {}, None
        brain.mutable_state_manifest = brain.distributed_training_seal = None
        brain.training_sources, brain.completed_ingestions, brain.completed_chat_turns = [], [], []
        brain.pending_chat_slow_learning, brain.completed_chat_slow_learning, brain.accepted_chat_inputs = [], [], []
        brain.app_observation_frontier = brain.sparse_transfer_head = brain.ultra_refinement_head = None
        brain.installed_modality_packs, brain.supplementary_capability_receipts = [], {}
        brain.ground_up_training_manifest = brain.geometry_holdout_registration = brain.packed_ternary_manifest = None
        brain.counters = {name: 0 for name in ("experiences", "training_steps", "consolidation_cycles", "inference_count",
            "plasticity_events", "snapshots", "metaplastic_updates", "workspace_evictions", "workspace_rehearsals",
            "context_token_evictions", "context_token_cooling_evictions", "idle_cognition_cycles", "action_retention_checks",
            "action_retention_replays", "action_retention_failures")}
        brain.modality_training = {name: 0 for name in ("vision", "image", "audio", "audio_speech_pairs", "video")}
        brain.replay = O.DurableReplayBuffer(brain.engine_path / "state/replay.sqlite3", self.policy)
        brain.paged_working_memory = O.PagedWorkingMemory(brain.engine_path / "state/working-memory.sqlite3", self.policy)
        brain.paged_working_memory.bind_activity_clock(lambda: brain._owned_activity_clock().now(), checkpoint_wall_at=12345.)
        brain.paged_working_memory_recovery = {"committedPages": 0, "rolledBackPages": 0,
            "scratchReset": False, "learningReadable": False}
        brain.messages, brain.traces = [], []
        brain.events = PER.EventLog(brain.engine_path / "events.sqlite3", brain.brain_id)
        brain.conversation = CL.NeuralConversationLedger(brain.engine_path / "conversation.sqlite3", brain.brain_id)
        self.stack.callback(brain.events.close); self.stack.callback(brain.conversation.close)
        # Presentation-only endpoints do not replace a source/receipt/Store
        # verifier or finisher. The actual Brain metadata method is retained.
        brain.metrics, brain.runtime_card = lambda: {}, lambda: {}
        self.cursors, self.readers, self.scopes = [], [], []
        self.owner = None
        self.stack.callback(self.close_complete)
        self.stack.callback(self.close_sources)

    def close_complete(self):
        owner = self.brain.__dict__.get("_ultra_complete_state_owner")
        if owner is not None: owner.close()

    def close_sources(self):
        for cursor in reversed(self.cursors): cursor.close()
        for reader in reversed(self.readers): reader.close()
        for scope in reversed(self.scopes):
            if scope.active and scope.custodian is not None:
                # Fixture-owned disposal after all assertions, NOT a claim
                # that Main received/persisted/acknowledged this body.
                scope.custodian.retire()
            elif scope.active and scope.result is None:
                scope.pressure = False
                if scope.permit is not None: scope.permit.active = False
                scope.permit = None
                scope.leave()

    def preflight(self):
        brain = self.brain
        metadata = brain._metadata()
        COMPLETE.validate_retained_host_metadata(metadata, config=brain.config, human_id=brain.tokenizer.human_id)
        self.assertEqual(brain.config.vocab_size, brain.tokenizer.vocab_size)
        self.assertEqual(brain.liquid_state.shape, (1, brain.config.idea_dim))
        self.assertEqual(len(brain.decoder.blocks), brain.config.n_layers)
        self.assertEqual(brain.replay.checkpoint()["count"], 0)
        self.assertEqual(brain.paged_working_memory.checkpoint()["count"], 0)
        self.assertEqual(brain.memory_lifecycle.afterimage_vectors, [])
        self.assertEqual(brain.memory_lifecycle.afterimage_items, [])
        self.assertEqual(brain.working_memory, [])
        self.assertEqual(brain.workspace_items, [])
        self.assertIsNone(self.policy.reading_provider)
        self.assertEqual(self.policy._adaptive_disk_reserve(O.GIB * 100), O.GIB)
        self.assertFalse((brain.engine_path / "brain.json").exists())
        self.assertFalse((brain.engine_path / ".execution").exists())
        self.require_fixture_resources()
        return metadata

    def require_fixture_resources(self):
        # Actual measured test safeguards, not fabricated capacity or a
        # production policy change. Torch itself needs more than64MiB RSS;
        # the separate retained fixture data pool is exactly64MiB.
        self.assertLessEqual(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 768 * O.MIB)
        physical = sum(path.stat().st_blocks * 512 for path in self.root.rglob("*") if path.is_file())
        self.assertLessEqual(physical, 64 * O.MIB)

    def numeric_context(self):
        brain, clean, turn = self.brain, "a", "numeric-saved-turn"
        cue = brain.memory.vector_for_text(clean)
        experience = brain._preview_chat_experience(clean, cue, [])
        experience["memory_settling"] = {"afterimageId": "numeric-input:" + turn, "previouslyAdmittedInput": True}
        prompt_list, _history = brain._prompt_with_recent_context(clean)
        with self.policy.reserve_ram(8192, "retained numeric finalizer context") as held:
            prompt = torch.tensor([prompt_list], dtype=torch.int64)
            generated = torch.cat((prompt, torch.tensor([[68]], dtype=torch.int64)), dim=1)
            held.mark_allocated(prompt.numel() * prompt.element_size() + generated.numel() * generated.element_size())
        brain.decoder.eval(); brain.decoder.last_generation_stop_reason = "token-budget"
        before, journal = brain.parameter_checksum(), brain._parameter_copy()
        self.stack.callback(journal.close)
        human = {"id": "numeric-human", "role": "human", "content": clean, "turn_id": turn,
            "created_at": "2026-10-29T00:00:00Z", "attention_epoch": 0, "input_accepted_before_reply": True}
        self.prior_ledger_head = dict(brain.conversation.summary())
        brain.messages.append(human); brain.conversation.append("message", [human])
        admitted = {"turnId": turn, "inputSha256": hashlib.sha256(clean.encode()).hexdigest(),
            "humanMessageId": human["id"], "afterimageId": experience["memory_settling"]["afterimageId"],
            "attentionEpoch": 0, "createdAt": human["created_at"], "committed": True}
        brain.accepted_chat_inputs = [admitted]
        values = dict(action_scores={"say": 1.}, action_state={}, admitted_human_message=human, admitted_input=admitted,
            before_checksum=before, before_parameters=journal, best_work_trace={}, candidates=[], clean=clean, cue=cue,
            decision_prediction_loss=0., decoder_training_before_generation=False, defer_slow_learning=False,
            entropies=[.5], experience=experience, expert_route=[], generated=generated,
            generation_budget={"source": "caller-limit", "stateCeilingTokens": None, "callerCeilingTokens": 1,
                "explicitConstraint": True, "stateLengthHead": None}, generation_started_at=time.perf_counter(),
            generation_tokens=1, input_sha256=admitted["inputSha256"], internal_action_logits=torch.zeros(1, 8),
            language_action_logits=torch.zeros(1, 8), native_ponder_trace={"activated": False, "stop_reason": "not-selected"},
            normalized_tools=[], pending_current_context={"tokenCount": len(prompt_list)}, ponder_activity_passes=0,
            ponder_activity_vector=None, ponder_factors={}, ponder_steps=0, prior_replay=None, private_generation_steered=False,
            prompt_ids=prompt, prompt_token_hash=brain._token_sequence_hash(prompt_list), proposed_actions=[], recall_audit={},
            recalled=[], recalled_vector=cue, recent_prompt_tokens=[], response_boundary_checksum=before, seed=17,
            selected_branch=0, single_pass_generation=True, temporary_input_audit=None, tool_model=None,
            transactional_generation=True, turn_id=turn, working_memory_used=0, working_model=None, ultra_working_source=None)
        return CC.final_context(values)

    def request_worker(self):
        worker = object.__new__(WM.Worker)
        worker.worker_role, worker.brains = "neural", {self.brain.brain_id: self.brain}
        worker._active_request_lock, worker._steering_lock = threading.RLock(), threading.RLock()
        worker._active_request = ("chat", "numeric-source-original")
        worker._chat_steering, worker._cooperative_cancel = {}, threading.Event()
        self.notifications = []
        worker.notify = lambda *args, **kwargs: self.notifications.append((args, kwargs))
        return worker

    def save_numeric_source(self):
        context, worker = self.numeric_context(), self.request_worker()
        scope = Q.issue_chat_output_request(worker, self.brain, "numeric-source-original",
            turn_id=context["turn_id"], input_sha256=context["input_sha256"])
        self.scopes.append(scope)
        scope.prepare_source_reader()
        cursor = CF.capture_chat_finalization_cursor(self.brain, context)
        self.cursors.append(cursor)
        publication = cursor.restore_origin_record()
        reserve = self.policy.reserve_ram
        def refuse_materialization(size, purpose, *args, **kwargs):
            if purpose == "ordinary full-output predecode materialization":
                raise O.NeuralStateResourcePause("numeric source awaits durable finalization", {"paused": True})
            return reserve(size, purpose, *args, **kwargs)
        with patch.object(self.policy, "reserve_ram", refuse_materialization), self.assertRaises(Q.ChatOutputMaterializationPending):
            with Q.chat_output_materialization(self.brain, context, finalization_cursor=cursor):
                self.fail("the numeric source cannot materialize before checkpoint")
        worker_state = {"brainId": self.brain.brain_id, "turnId": context["turn_id"],
            "lastStreamSequence": publication["lastStreamSequence"], "publishedText": publication["publishedText"],
            "actions": [], "inbox": None, "priorLedgerHead": self.prior_ledger_head}
        store = EC.ExecutionCheckpointStore(self.brain.engine_path, self.brain.brain_id, policy=self.policy)
        saved = store.save(self.brain, context, cursor, phase=CF.PHASE, worker_state=worker_state,
            journal=context["before_parameters"], continuation=cursor.continuation())
        self.assertTrue(cursor._closed); self.assertFalse(scope.active)
        self.assertEqual(self.brain.counters["inference_count"], 0)
        self.assertEqual(self.brain.completed_chat_turns, [])
        return worker, context, publication, store, saved

    def retain_selected_source(self, publication, saved):
        destination = self.root / "immutable-selected"
        selected = PRIVATE.stage_private_parent_source(self.brain.engine_path, destination,
            "numeric-single-original", policy=self.policy)
        try:
            selected.validate()
            expected = {"publication9": publication, "checkpointId": saved["checkpointId"],
                "rootMetadataSha256": selected.metadata_sha256,
                "hostManifestSha256": selected.metadata["ultra_state"]["pointer"]["manifestSha256"],
                "capsuleSha256": hashlib.sha256(COMPLETE.canonical(saved)).hexdigest()}
            # The live compatibility declaration contains tuple executor rows;
            # JSON parses the identical wire rows as lists. Compare the exact
            # committed protocol bytes, not Python's container representation.
            self.assertEqual(COMPLETE.canonical(selected.metadata["ultra_execution"]), COMPLETE.canonical(saved))
        finally: selected.close()
        proof = PRIVATE._open_immutable_parent_source(destination / "engine", "numeric-retained-proof", policy=self.policy)
        try:
            files = {relative: {"bytes": size, "sha256": digest}
                for relative, _physical, size, digest in proof.snapshot_files()}
            proof.validate()
        finally: proof.close()
        PER.atomic_write_json(self.root / "expected9.json", expected)
        PER.atomic_write_json(self.root / "selected-files.json", files)
        self.require_fixture_resources()
        print("NUMERIC_AUTHENTIC_SOURCE " + json.dumps({"brainDirectory": str(destination),
            "expectedFile": str(self.root / "expected9.json"), **expected}), flush=True)
        return destination, expected, files

    def assert_selected_unchanged(self, directory, files):
        with self.policy.reserve_ram(65536, "numeric immutable-source assertion scratch"):
            for relative, expected in files.items():
                identity, digest = PRIVATE._file(directory / "engine" / relative, expected=expected["sha256"])
                self.assertEqual(identity[2], expected["bytes"])
                self.assertEqual(digest, expected["sha256"])

    def test_retained_canonical_host_preflight_has_no_checkpoint_or_model_execution(self):
        self.preflight()
        context = self.numeric_context()
        self.assertEqual(context["generated"].shape[1] - context["prompt_ids"].shape[1], 1)
        self.assertIs(type(self.brain), B.AdaptiveBrain)
        self.assertIs(type(self.brain.decoder), N.OmniDecoder)
        self.assertEqual(self.brain.counters["training_steps"], 0)
        self.assertEqual(self.brain.counters["inference_count"], 0)
        self.assertFalse((self.brain.engine_path / "brain.json").exists())
        self.assertFalse((self.brain.engine_path / ".execution").exists())
        print("NUMERIC_CANONICAL_PREFLIGHT " + json.dumps({"root": str(self.root), "generationExecuted": False,
            "completePublicationExecuted": False, "retained": self.retained}), flush=True)

    @unittest.skipUnless(os.environ.get("OMNI_NUMERIC_FINALIZATION_QUALIFIER") == "1",
        "one new retained-source/actual-Worker qualifier requires explicit coordinated approval")
    def test_new_saved_numeric_source_restores_through_actual_worker_same_finisher_and_real_parent_body_ledger(self):
        self.assertTrue(self.retained, "never discard the authentic selected source at fixture teardown")
        self.preflight()
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read forbidden")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG restore forbidden")), \
                patch.object(N.OmniDecoder, "generate", side_effect=AssertionError("numeric qualifier cannot sample")), \
                patch.object(B.AdaptiveBrain, "chat", side_effect=AssertionError("numeric qualifier cannot readmit input")), \
                patch.object(B.AdaptiveBrain, "learn_experience", side_effect=AssertionError("numeric qualifier cannot train")), \
                patch.object(B.AdaptiveBrain, "_optimize_experience", side_effect=AssertionError("numeric qualifier cannot optimize")), \
                patch.object(B.AdaptiveBrain, "_optimize_dialogue_pair", side_effect=AssertionError("numeric qualifier cannot train dialogue")):
            worker, original_context, publication, store, saved = self.save_numeric_source()
            directory, expected, files = self.retain_selected_source(publication, saved)
            initial_parent = self.brain.ultra_state_manifest
            original_tokens = original_context["generated"].clone()
            manifest, payload, reader = store.restore(self.brain, saved["checkpointId"])
            cursor = payload["cursor"]
            self.readers.append(reader); self.cursors.append(cursor)
            self.assertIs(type(cursor), CF.NativeChatFinalizationCursor)
            self.assertEqual(cursor.restore_origin_record(), publication)
            prepared_reader, restored_owner = cursor.verified_source_reader(), cursor._source_owner
            self.assertTrue(torch.equal(payload["context"]["generated"], original_tokens))
            self.require_fixture_resources()
            new_raw = "numeric-new-resume"
            worker._active_request = ("resume_chat", new_raw)
            steering = WM.ChatSteeringState(self.brain.brain_id, publication["turnId"], request_id=new_raw, claimed=True)
            worker._chat_steering[(self.brain.brain_id, publication["turnId"])] = steering
            params = {"brainId": self.brain.brain_id, "storagePath": str(self.brain.storage_path),
                "checkpointId": saved["checkpointId"], "streamId": publication["turnId"],
                "toolSchemas": [], "pendingObservations": []}
            with patch.object(worker, "_get", side_effect=AssertionError("actual finalizer entry must not Load/get a replacement")), \
                    patch.object(self.brain, "_preview_chat_experience", side_effect=AssertionError("no repeated input cognition")), \
                    patch.object(Q, "issue_chat_output_request", side_effect=AssertionError("must not reissue original request")):
                result = WM.Worker._chat(worker, params, new_raw, resume_payload=payload, resume_manifest=manifest)
            scope = Q.chat_output_finalization_origin(self.brain)
            self.scopes.append(scope)
            self.assertIs(scope._restored_source_cursor, cursor)
            self.assertIs(prepared_reader.scope, restored_owner)
            self.assertEqual((scope.request_id, scope.method), (publication["originalRequestId"], publication["originalMethod"]))
            self.assertEqual((scope.transport_request_id, scope.transport_method), (new_raw, "resume_chat"))
            self.assertEqual(scope.publication_frontier(), {**publication,
                "lastStreamSequence": publication["lastStreamSequence"] + 1})
            self.assertTrue(result["turnCommitted"])
            self.assertFalse(result["noReply"])
            self.assertEqual(result["actions"], [])
            self.assertEqual(result["text"], self.brain.tokenizer.decode(original_tokens[0, original_context["prompt_ids"].shape[1]:].tolist()).strip())
            self.assertEqual(self.brain.counters["inference_count"], 1)
            self.assertEqual(self.brain.counters["training_steps"], 0)
            self.assertEqual(len(self.brain.completed_chat_turns), 1)
            self.assertEqual(len(self.brain.messages), 2)
            self.assertNotEqual(self.brain.ultra_state_manifest, initial_parent)
            metadata = PER.read_json(self.brain.engine_path / "brain.json")
            COMPLETE.validate_parent(metadata, self.brain.brain_id)
            receipt = result["turnReceipt"]
            self.assertIn(receipt, metadata["completed_chat_turns"])
            self.assertEqual(self.brain.conversation.payload_by_id("message", receipt["brainMessageId"]), result["message"])
            self.assertEqual(self.brain.conversation.payload_by_id("trace", receipt["traceId"]), result["trace"])
            owner = scope.custodian
            self.assertIsNotNone(owner)
            self.assertIs(owner.result, result)
            self.assertEqual(owner.target, result["chatDelivery"])
            self.assertEqual(owner.target["originalRequestId"], publication["originalRequestId"])
            self.assertEqual(owner.target["originalMethod"], publication["originalMethod"])
            self.assertEqual(owner.target["parentSha256"], hashlib.sha256((self.brain.engine_path / "brain.json").read_bytes()).hexdigest())
            self.assertIsNone(scope.source_reader)
            self.assertTrue(cursor._closed)
            self.assertTrue(all(args[0] in {"chat-phase", "brain-mutated"} for args, _values in self.notifications))
            self.assert_selected_unchanged(directory, files)
            self.require_fixture_resources()
            PER.atomic_write_json(self.root / "RESULT.json", {"status": "passed", "expectedSource": expected,
                "sourceBrainDirectory": str(directory), "mutableBrainDirectory": str(self.root),
                "actualWorkerChat": True, "sameOwnerRestore": True, "generationExecuted": False,
                "trainingExecuted": False, "externalEffectExecuted": False, "fullConstructorsExecuted": False,
                "hostDeliveryAcknowledged": False, "turnReceipt": receipt,
                "newParent": metadata["ultra_state"], "chatDelivery": owner.target})
            print("NUMERIC_WORKER_FINALIZATION_PASSED " + str(self.root), flush=True)


if __name__ == "__main__": unittest.main()
