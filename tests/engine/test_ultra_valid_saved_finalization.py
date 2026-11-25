"""NEW warm Single finalizer over the actual valid native source factory.

The completed one-token sample is explicit numeric fixture input. Real default
own-speech steps=0 observation performs fast/local learning, not optimizer or
corpus training. No full Brain/Decoder ctor, sampler, cold Load or Main delivery
is exercised. The selected source is retained BEFORE the actual Worker resume.
"""
from contextlib import ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import random
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch
import numpy as np

import test_native_saved_finalization_worker as N
from test_ultra_source_initialization import valid_config
from test_ultra_real_source_factory import global_rng_signature


GO = os.environ.get("OMNI_VALID_SAVED_FINALIZER_GO") == "1"
BASE = os.environ.get("OMNI_VALID_SAVED_FINALIZER_EVIDENCE")
Numeric = N.NativeSavedFinalizationWorkerCases


class ValidWarmSavedFinalizationCases(unittest.TestCase):
    numeric_context = Numeric.numeric_context
    save_numeric_source = Numeric.save_numeric_source
    retain_selected_source = Numeric.retain_selected_source
    assert_selected_unchanged = Numeric.assert_selected_unchanged
    require_fixture_resources = Numeric.require_fixture_resources

    def setUp(self):
        torch.set_num_threads(1)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(N.B.AdaptiveBrain, "__init__", side_effect=AssertionError("full Brain ctor forbidden")))
        self.stack.enter_context(patch.object(N.N.OmniDecoder, "__init__", side_effect=AssertionError("full Decoder ctor forbidden")))
        self.stack.enter_context(patch.object(N.N.OmniDecoder, "generate", side_effect=AssertionError("no new sampler")))
        base = Path(BASE or "/Users/eyadabushama/.codex/evidence").resolve()
        if Path("/Users/eyadabushama/.codex") not in base.parents:
            raise ValueError("valid finalizer fixture must stay in its owned .codex evidence")
        base.mkdir(exist_ok=True, parents=True)
        self.root = Path(tempfile.mkdtemp(prefix="valid-warm-finalizer.", dir=base)).resolve()
        self.retained = True
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.ledger = N.LEDGER.SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = N.O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", execution_device="cpu",
            ram_reserve_bytes=N.O.MIB, disk_reserve_bytes=N.O.GIB,
            shared_resource_owner_id="numeric-valid-finalizer", shared_storage_pool_bytes=64 * N.O.MIB,
            shared_ledger=self.ledger)
        self.policy._adaptive_disk_reserve = lambda _total: N.O.GIB  # this ONE fixture; actual OS/statfs readings
        self.config = valid_config(); self.config.seed, self.config.device = 17, "cpu"
        self.config.storage_pool_bytes = 64 * N.O.MIB
        self.assertTrue(self.config.learn_from_own_messages)
        self.host, self.worker = None, None
        self.cursors, self.readers, self.scopes = [], [], []
        self.fast_observations = []
        self.initialize_shell()
        self.stack.callback(self.cleanup_neural_owners)

    def initialize_shell(self):
        brain = self.brain = object.__new__(N.B.AdaptiveBrain)
        cfg = self.config
        brain.brain_id, brain.config, brain.device = "numeric-valid-finalizer", cfg, torch.device("cpu")
        brain.device_backend = "cpu"
        brain.storage_path, brain.engine_path, brain.resource_policy = self.root, self.root / "engine", self.policy
        brain.engine_path.mkdir()
        brain._live_paging_cache_directory = brain.engine_path / "state/live-substrate-cache" / "owned-valid-component"
        brain._live_paging_cache_directory.mkdir(parents=True)
        brain._connected_regions = brain._connected_graph_states = brain._regional_execution = None
        brain._decoder_execution = brain._cached_decoder_execution = brain._native_operation_auto = None
        brain._decoder_execution_session = "numeric-valid-decoder-session"
        brain._cached_decoder_execution_session = "numeric-valid-cache-session"
        brain._native_operation_auto_session = "numeric-valid-auto-session"
        brain.connected_runtime_adoption = brain.connected_executions = None
        brain.connected_pending_ingestions = []
        brain.state_store = N.B.MutableStateStore(brain.engine_path / "state", brain.brain_id, self.policy)
        brain.mutable_state_manifest = None
        brain._substrate_gc_status = {"completed": False, "reason": "no committed checkpoint yet",
            "generationsRetained": 0, "generationsRemoved": 0, "blobsRemoved": 0, "bytesReclaimed": 0}
        brain._runtime_train_batch_size = max(1, cfg.train_batch_size)
        brain._runtime_training_max_seq_len = max(8, cfg.max_seq_len)
        brain._allocator_oom_count, brain._last_pressure_scratch_at = 0, 0.
        brain.hot_state_residency = N.B.HotStateResidencyPlanner()
        brain._native_residency_baseline_bytes = max(0, int(self.policy.status().get("processMemoryBytes") or 0))
        brain._native_backend_residency = {"requestedBackend": "cpu", "actualBackend": "cpu", "cpuFallback": False,
            "projectionStorage": "ultra26-shared-owned-page-pool", "alternateModelLoaded": False}
        brain.liquid_state = torch.zeros(1, cfg.idea_dim)
        brain.working_memory, brain.workspace_items, brain.slow_anchors, brain.slow_importance = [], [], {}, {}
        brain.memory_lifecycle, brain.recent_token_activity = N.ML.OrganicMemoryLifecycle(), N.REC.RecentTokenActivity()
        brain.recent_token_context = []
        brain.created_at = brain.updated_at = "2026-10-31T00:00:00+00:00"
        brain.current_context = {"tokenCount": 0, "tokenHash": "", "sensorySlots": 0, "updatedAt": brain.created_at}
        brain.fresh_attention_boundary, brain._fresh_attention_paged_clear_pending = None, False
        brain._optimizer, brain._optimizer_offloaded, brain._optimizer_scratch_pointer = N.OPT.PackedOnlyOptimizer(), False, None
        brain._starter_action_language_cache = brain._starter_action_internal_cache = brain._starter_action_target_cache = None
        brain._starter_records_visited, brain._ground_up_action_origin_verified = 0, False
        brain.tokenizer, brain.activity_clock = N.TOK.ByteTokenizer(), N.AC.ActivityClock(12.5, paused=True)
        brain.last_activity_decay, brain.last_idle_cycle_at, brain.last_idle_visible_action_at = 12.5, 0., 0.
        brain.growth_pause = brain.resource_pause = None
        brain.novelty_streak, brain._paged_substrate_required, brain._paged_vector_cache = 0, False, None
        brain._verified_paged_rebuild = None
        brain._joint_artifact_cache = N.B.VerifiedArtifactCache()
        brain._ingestion_checkpoint_records = N.B.INGESTION_CHECKPOINT_RECORDS
        brain.ingestion_checkpoints, brain.ingestion_joint_generation = {}, None
        brain.distributed_training_seal = None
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
        brain.replay = N.O.DurableReplayBuffer(brain.engine_path / "state/replay.sqlite3", self.policy)
        brain.paged_working_memory = N.O.PagedWorkingMemory(brain.engine_path / "state/working-memory.sqlite3", self.policy)
        brain.paged_working_memory.bind_activity_clock(lambda: brain._owned_activity_clock().now(), checkpoint_wall_at=12345.)
        brain.paged_working_memory_recovery = {"committedPages": 0, "rolledBackPages": 0,
            "scratchReset": False, "learningReadable": False}
        brain.messages, brain.traces = [], []
        brain.events = N.PER.EventLog(brain.engine_path / "events.sqlite3", brain.brain_id)
        brain.conversation = N.CL.NeuralConversationLedger(brain.engine_path / "conversation.sqlite3", brain.brain_id)
        self.stack.callback(brain.events.close); self.stack.callback(brain.conversation.close)
        # These two presentation endpoints issue no ownership/restore/commit
        # permission. All actual metadata, state/Store and finisher methods run.
        brain.metrics, brain.runtime_card = lambda: {}, lambda: {}

    def cleanup_sources(self):
        while self.cursors:
            self.cursors[-1].close(); self.cursors.pop()
        while self.readers:
            self.readers[-1].close(); self.readers.pop()
        while self.scopes:
            scope = self.scopes[-1]
            if scope.active and scope.custodian is not None:
                scope.custodian.retire()  # fixture disposal, NOT a Main delivery ACK
            elif scope.active and scope.result is None:
                scope.pressure = False
                if scope.permit is not None: scope.permit.active = False
                scope.permit = None; scope.leave()
            self.scopes.pop()

    def cleanup_neural_owners(self):
        self.cleanup_sources()
        owner = self.brain.__dict__.get("_ultra_complete_state_owner")
        if owner is not None: owner.close()
        if self.host is not None: self.host.close()
        pager = self.brain.__dict__.get("working_attention_pager")
        if pager is not None: pager.close()
        if self.worker is not None: self.worker._release_owner_lease(self.brain.brain_id)

    def request_worker(self):
        worker = self.worker = Numeric.request_worker(self)
        worker._brain_leases, worker._brain_lease_guard = {}, threading.RLock()
        worker._ever_loaded_brains = {self.brain.brain_id}
        worker.initialize_native_mcp_sampling()
        worker._owner_lease(self.brain.brain_id, self.root)
        return worker

    def build_source(self):
        brain, cfg = self.brain, self.config
        self.host, root = N.HOST.construct_unpublished_brain_host(cfg, self.policy,
            brain._live_paging_cache_directory, brain.brain_id, cpu_hot_bytes=N.O.MIB,
            budget_provider=brain._native_core_budget_for_device, growth_guard=brain._allow_substrate_growth)
        brain._ultra_native_host, brain.memory = self.host, root.memory
        brain.core_pager, brain.router_state_pager = self.host.core_pager, self.host.router_pager
        for name in N.HOST.MODULE_NAMES: setattr(brain, name, getattr(root, name))
        brain._configure_working_attention_resources()
        self.assertEqual(len(self.host.result.owners), 148)
        self.assertTrue(cfg.learn_from_own_messages)
        self.assertFalse(cfg.online_learning)
        self.assertEqual(cfg.online_steps, 0)
        Numeric.preflight(self)
        self.require_fixture_resources()

    def test_pure_shell_and_config_contract_without_native_source_or_checkpoint(self):
        from omni_core.ultra_source_initialization import _normalized_source_record
        _normalized_source_record(self.config)
        expected_lists = ("working_memory", "workspace_items", "training_sources", "completed_ingestions",
            "completed_chat_turns", "pending_chat_slow_learning", "completed_chat_slow_learning", "accepted_chat_inputs",
            "installed_modality_packs", "recent_token_context", "messages", "traces")
        for name in expected_lists: self.assertIs(type(getattr(self.brain, name)), list, name)
        self.assertIs(type(self.brain.hot_state_residency), N.B.HotStateResidencyPlanner)
        self.assertIs(type(self.brain.state_store), N.B.MutableStateStore)
        self.assertIs(type(self.brain.state_store.last_recovery), dict)
        self.assertIs(type(self.brain.state_store.last_gc), dict)
        self.assertTrue(self.config.learn_from_own_messages)
        self.assertIsNone(self.host)
        self.assertFalse((self.brain.engine_path / "brain.json").exists())
        self.assertFalse((self.brain.engine_path / ".execution").exists())
        self.require_fixture_resources()
        print("VALID_WARM_SHELL_PREFLIGHT " + str(self.root), flush=True)

    @unittest.skipUnless(GO, "one reviewed frozen WARM saved-finalizer component only")
    def test_new_valid_single_checkpoint_resumes_via_real_worker_and_same_fast_finisher(self):
        self.build_source()
        before_rng = global_rng_signature()
        real_fast = N.B.AdaptiveBrain.learn_experience
        def fast_only(brain, text, *args, **kwargs):
            if args or type(kwargs.get("steps")) is not int or kwargs["steps"] != 0:
                raise AssertionError("positive/implicit-step learning is forbidden in this numeric fixture")
            self.fast_observations.append({"source": kwargs.get("source"), "steps": 0,
                "textSha256": hashlib.sha256(text.encode()).hexdigest()})
            return real_fast(brain, text, **kwargs)
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("no process RNG read in saved finalization")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("no process RNG restoration")), \
                patch.object(torch, "manual_seed", side_effect=AssertionError("no global reseeding")), \
                patch.object(random, "setstate", side_effect=AssertionError("no Python global RNG restoration")), \
                patch.object(np.random, "set_state", side_effect=AssertionError("no NumPy global RNG restoration")), \
                patch.object(N.B.AdaptiveBrain, "learn_experience", new=fast_only), \
                patch.object(N.B.AdaptiveBrain, "_optimize_experience", side_effect=AssertionError("no optimizer training")), \
                patch.object(N.B.AdaptiveBrain, "_optimize_dialogue_pair", side_effect=AssertionError("no optimizer dialogue training")), \
                patch.object(N.B.AdaptiveBrain, "chat", side_effect=AssertionError("no new input/sampler chat")):
            worker, original_context, publication, store, saved = self.save_numeric_source()
            # Ensure pending source owners close before the original helper's
            # journal callback on exceptional fixture unwind, too.
            self.stack.callback(self.cleanup_sources)
            selected, expected, files = self.retain_selected_source(publication, saved)
            initial_parent = copy.deepcopy(self.brain.ultra_state_manifest)
            self.assertEqual(self.fast_observations, [])
            new_raw = "numeric-valid-resume"
            worker._active_request = ("resume_chat", new_raw)
            params = {"brainId": self.brain.brain_id, "storagePath": str(self.root),
                "checkpointId": saved["checkpointId"], "streamId": publication["turnId"],
                "toolSchemas": [], "pendingObservations": []}
            result = worker.resume_chat(params, new_raw)
            scope = N.Q.chat_output_finalization_origin(self.brain)
            self.scopes.append(scope)
            cursor = scope._restored_source_cursor
            self.assertIs(type(cursor), N.CF.NativeChatFinalizationCursor)
            self.assertTrue(cursor._closed)
            self.assertEqual((scope.request_id, scope.method), (publication["originalRequestId"], publication["originalMethod"]))
            self.assertEqual((scope.transport_request_id, scope.transport_method), (new_raw, "resume_chat"))
            self.assertEqual(scope.publication_frontier(), {**publication,
                "lastStreamSequence": publication["lastStreamSequence"] + 1})
            self.assertEqual(self.fast_observations, [{"source": "self", "steps": 0,
                "textSha256": hashlib.sha256(b"A").hexdigest()}])
            self.assertEqual(self.brain.counters["experiences"], 1)
            self.assertEqual(self.brain.counters["training_steps"], 0)
            self.assertEqual(self.brain.counters["inference_count"], 1)
            self.assertEqual(len(self.brain.completed_chat_turns), 1)
            self.assertEqual(len(self.brain.messages), 2)
            self.assertEqual(result["text"], "A")
            self.assertTrue(result["turnCommitted"])
            self.assertFalse(result["noReply"])
            self.assertEqual(result["actions"], [])
            self.assertEqual(store.current(saved["checkpointId"])["status"], "completed")
            self.assertEqual(worker._chat_steering, {})
            self.assertNotEqual(self.brain.ultra_state_manifest, initial_parent)
            metadata = N.PER.read_json(self.brain.engine_path / "brain.json")
            N.COMPLETE.validate_parent(metadata, self.brain.brain_id)
            receipt = result["turnReceipt"]
            self.assertIn(receipt, metadata["completed_chat_turns"])
            self.assertEqual(self.brain.conversation.payload_by_id("message", receipt["brainMessageId"]), result["message"])
            self.assertEqual(self.brain.conversation.payload_by_id("trace", receipt["traceId"]), result["trace"])
            owner = scope.custodian
            self.assertIs(owner.result, result)
            self.assertEqual(owner.target, result["chatDelivery"])
            self.assertEqual(owner.target["parentSha256"], hashlib.sha256((self.brain.engine_path / "brain.json").read_bytes()).hexdigest())
            self.assertIsNone(scope.source_reader)
            self.assertTrue(all(args[0] in {"chat-phase", "brain-mutated"} for args, _values in self.notifications))
            self.assert_selected_unchanged(selected, files)
            self.require_fixture_resources()
            N.PER.atomic_write_json(self.root / "RESULT.json", {"scope": "WARM numeric Single finalization + real fast self-observation",
                "sourceBrainDirectory": str(selected), "expectedSource": expected,
                "actualWorkerResume": True, "actualStoreRestore": True, "sameLoadedHost": True,
                "freshCompleteReconstructionProved": False, "fastObservations": self.fast_observations,
                "samplerOrPositiveStepTrainingExecuted": False, "fullConstructorsExecuted": False,
                "hostDeliveryAcknowledged": False, "turnReceipt": receipt,
                "newParent": metadata["ultra_state"], "chatDelivery": owner.target,
                "peakProcessRssBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        self.assertEqual(global_rng_signature(), before_rng)
        print("VALID_WARM_SAVED_FINALIZATION_PASSED " + str(self.root), flush=True)
