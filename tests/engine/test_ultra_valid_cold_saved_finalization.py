"""ONE consumer-only cold Single reconstruction from authentic LPwiOt bytes.

No new source checkpoint is produced. The six-root factory and all restore,
Store/Worker/finisher/body authorities are real. Only a constructor-free host
shell and unrelated presentation telemetry are fixture scaffolding. Original
LPwiOt files and its code-version-specific capsule are never changed/resealed.
"""
from contextlib import ExitStack
import ast
import copy
from dataclasses import fields
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import resource
import tempfile
import textwrap
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_native_saved_finalization_worker as N
import test_ultra_valid_saved_finalization as _fixture_ultra_valid_saved_finalization
from test_ultra_real_source_factory import global_rng_signature
from omni_core import config as C
from omni_core import ultra_private_restore as RESTORE
from omni_core import ultra_native_neural_state as NEURAL
from omni_core.ultra_native_rollback import _stream_paged_leaves
from omni_core.ultra_source_initialization import _normalized_source_record
from omni_core.ultra_state_store import UltraStateStore
from omni_core.ultra_host_resources import UltraHostResources


GO = os.environ.get("OMNI_VALID_COLD_FINALIZER_GO") == "1"
BASE = os.environ.get("OMNI_VALID_COLD_FINALIZER_EVIDENCE")
SOURCE = os.environ.get("OMNI_VALID_COLD_FINALIZER_SOURCE")
SOURCE_SHA = "359cdc1aacb5e341bde20852d49f09c522536e8c7a22413f2d368749a4d4d91d"
SOURCE_CHECKSUM = "bd34c3891fa87e1c191842c6451953a48e61f6c2a2fefb1a5e3f6761a1684f03"
GROWTH_SHA = "2ec21778d7ec931a32a99bae8b2f255bd23a3f1f9a0fee4c3790af628910b976"
CONSTRUCTOR_SHA = "960a141e0b38012b4b3a3362e8597e9c908f639ab7fdaa1490d3c83b4d8b8d16"


def sha(value):
    return hashlib.sha256(value).hexdigest()


def tree_sha(value):
    return sha(N.COMPLETE.canonical(value))


@unittest.skipUnless(SOURCE, "explicit authentic LPwiOt selected source required")
class ValidColdSavedFinalizationCases(unittest.TestCase):
    cleanup_sources = _fixture_ultra_valid_saved_finalization.ValidWarmSavedFinalizationCases.cleanup_sources
    cleanup_neural_owners = _fixture_ultra_valid_saved_finalization.ValidWarmSavedFinalizationCases.cleanup_neural_owners
    request_worker = _fixture_ultra_valid_saved_finalization.ValidWarmSavedFinalizationCases.request_worker

    def setUp(self):
        torch.set_num_threads(1)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        for owner in (N.B.AdaptiveBrain, N.N.OmniDecoder):
            self.stack.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden")))
        for name in ("create", "load", "chat"):
            self.stack.enter_context(patch.object(N.B.AdaptiveBrain, name,
                side_effect=AssertionError("no public creation/load/new input")))
        self.stack.enter_context(patch.object(N.N.OmniDecoder, "generate", side_effect=AssertionError("no sampler")))
        self.stack.enter_context(patch.object(N.COMPLETE, "load_complete_brain",
            side_effect=AssertionError("public loader wrapper forbidden; exact private restore only")))
        base = Path(BASE or "/Users/eyadabushama/.codex/evidence").resolve()
        if Path("/Users/eyadabushama/.codex") not in base.parents:
            raise ValueError("cold fixture requires its explicitly owned evidence path")
        base.mkdir(exist_ok=True, parents=True)
        self.container = Path(tempfile.mkdtemp(prefix="valid-cold-consumer.", dir=base)).resolve()
        self.root = self.container / "restored"
        self.source = Path(SOURCE).resolve(strict=True)
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.ledger = N.LEDGER.SharedResourceLedger(self.container / "quota.sqlite3")
        self.policy = N.O.ResourcePolicy(self.container, hardware_tier="ultra-workstation", execution_device="cpu",
            ram_reserve_bytes=N.O.MIB, disk_reserve_bytes=N.O.GIB,
            shared_resource_owner_id="numeric-valid-finalizer", shared_storage_pool_bytes=64 * N.O.MIB,
            shared_ledger=self.ledger)
        self.policy._adaptive_disk_reserve = lambda _total: N.O.GIB  # this fixture only; actual OS/statfs
        self.host = self.worker = None
        self.cursors, self.readers, self.scopes = [], [], []
        self.fast_observations = []
        self.original = N.PRIVATE._open_immutable_parent_source(self.source / "engine",
            "valid-cold-selected-original", policy=self.policy)
        self.stack.callback(self.original.close)
        self.expected = N.PER.read_json(self.source.parent / "expected9.json")
        self.files = N.PER.read_json(self.source.parent / "selected-files.json")
        self.assertEqual(self.original.metadata_sha256, SOURCE_SHA)
        self.assertEqual(self.expected["rootMetadataSha256"], SOURCE_SHA)
        self.assert_original()
        stage = N.PRIVATE.stage_private_parent_source(self.source / "engine", self.root,
            "valid-cold-private-target", policy=self.policy)
        self.stack.callback(stage.close)
        stage.validate()
        self.assertEqual(stage.metadata_sha256, SOURCE_SHA)
        stage.close()  # Staging permission is not live runtime/restore authority.
        self.metadata = N.PER.read_json(self.root / "engine/brain.json")
        self.pointer, self.body = N.COMPLETE.validate_parent(self.metadata, "numeric-valid-finalizer")
        raw = self.body["config"]
        self.assertLessEqual(set(raw), {value.name for value in fields(C.OmniConfig)})
        self.config = C.OmniConfig(**copy.deepcopy(raw))
        _normalized_source_record(self.config)  # SAME complete common validation, not public readiness.
        self.assertEqual(N.COMPLETE.canonical(self.config.to_dict()), N.COMPLETE.canonical(raw))
        self.verification = UltraHostResources(self.policy)
        self.stack.callback(self.verification.close)
        self.verified_store = UltraStateStore(self.root / "engine/ultra-state/host", self.pointer.owner_scope,
            metadata_budget_bytes=8 * N.O.MIB, payload_budget_bytes=(1 << 53) - 1, chunk_bytes=65536,
            max_depth=128, max_nodes=1000000, reserve=self.verification.reserve_ram,
            reserve_spill=self.verification.reserve_spill)
        self.stack.callback(self.verified_store.close)
        self.state = self.verified_store.load(self.pointer, lazy=True)
        self.assertEqual(self.state["metadata"], self.body)
        self.assertEqual((self.state["brainId"], self.state["revision"]), (self.body["brain_id"], self.pointer.revision))
        self.assertEqual(self.state["binding"]["parameterChecksum"], SOURCE_CHECKSUM)
        self.assertIsNone(self.state["acceptedWorking"])
        neural = self.state["neural"]
        self.neural_manifest = N.PER.read_json(self.root / "engine/ultra-state/neural" / neural["generation"] / "manifest.json")
        self.assertEqual(tree_sha(self.neural_manifest), neural["manifestSha256"])
        self.initialize_existing_shell()
        self.stack.callback(self.cleanup_neural_owners)
        self.require_resources()

    def initialize_existing_shell(self):
        brain = self.brain = object.__new__(N.B.AdaptiveBrain)
        cfg = self.config
        brain.brain_id, brain.config, brain.device = "numeric-valid-finalizer", cfg, torch.device("cpu")
        brain.device_backend = "cpu"
        brain.storage_path, brain.engine_path, brain.resource_policy = self.root, self.root / "engine", self.policy
        brain.engine_path.mkdir(exist_ok=True)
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

    def assert_original(self):
        actual = {relative: {"bytes": size, "sha256": digest}
            for relative, _physical, size, digest in self.original.snapshot_files()}
        self.assertEqual(actual, self.files)
        self.original.validate()

    def require_resources(self):
        physical = sum(path.stat().st_blocks * 512 for path in self.container.rglob("*") if path.is_file())
        self.assertLessEqual(physical, 64 * N.O.MIB)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self.assertLessEqual(peak, 768 * N.O.MIB)
        reading = os.statvfs(self.container)
        free = reading.f_bavail * reading.f_frsize
        self.assertGreater(free, N.O.GIB)
        self.assertIsNone(self.policy.reading_provider)
        return {"physicalTargetBytes": physical, "peakProcessRssBytes": peak, "actualStatfsFreeBytes": free,
            "storagePoolBytes": 64 * N.O.MIB, "fixtureDiskFloorBytes": N.O.GIB}

    def shell_audit(self):
        expected = ast.parse(textwrap.dedent(inspect.getsource(_fixture_ultra_valid_saved_finalization.ValidWarmSavedFinalizationCases.initialize_shell))).body[0]
        actual = ast.parse(textwrap.dedent(inspect.getsource(type(self).initialize_existing_shell))).body[0]
        expected.name = actual.name
        calls = [node for node in ast.walk(expected) if isinstance(node, ast.Call)
            and ast.unparse(node.func) == "brain.engine_path.mkdir"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].keywords, [])
        calls[0].keywords.append(ast.keyword(arg="exist_ok", value=ast.Constant(True)))
        self.assertEqual(ast.dump(expected, include_attributes=False), ast.dump(actual, include_attributes=False))
        self.assertEqual(self.body["brain_id"], self.brain.brain_id)
        self.assertEqual((self.config.d_model, self.config.n_heads, self.config.n_layers, self.config.vsa_dim), (2, 1, 1, 32))
        self.assertEqual(self.brain.conversation.summary(), self.body["conversation"])
        self.assertEqual(self.brain.replay.checkpoint()["count"], 0)
        self.assertEqual(self.brain.paged_working_memory.checkpoint()["count"], 0)
        self.assertIsNone(self.host)
        self.assertFalse((self.brain._live_paging_cache_directory / "ultra-native").exists())
        self.assertEqual(sha((self.brain.engine_path / "brain.json").read_bytes()), SOURCE_SHA)

    def test_pure_existing_engine_shell_and_authenticated_restore_preflight(self):
        self.shell_audit()
        self.assert_original()
        N.PER.atomic_write_json(self.container / "PREFLIGHT.json", {"source": str(self.source),
            "sourceRootSha256": SOURCE_SHA, "selectedFiles": len(self.files), "expected": self.expected,
            "sourceChecksum": SOURCE_CHECKSUM, "acceptedWorking": None,
            "factoryExecuted": False, "cursorDecoded": False, "newSourcePublished": False,
            "limits": self.require_resources()})
        print("VALID_COLD_PREFLIGHT " + str(self.container), flush=True)

    def restore_fresh_components(self):
        brain = self.brain
        plan = RESTORE.verified_restore_plan(brain_id=brain.brain_id, engine_path=brain.engine_path,
            config=brain.config, pointer=self.pointer, native_identity=self.body["nativeIdentity"])
        self.host, root = plan.construct_for(brain)  # REAL factory/shared initializer; no endpoint patched.
        brain._ultra_native_host = self.host
        for name in N.HOST.MODULE_NAMES: setattr(brain, name, getattr(root, name))
        brain.memory = root.memory
        brain.core_pager, brain.router_state_pager = self.host.core_pager, self.host.router_pager
        brain._configure_working_attention_resources()
        self.assertEqual(len(N.HOST.MODULE_NAMES), 6)
        self.assertEqual(len(self.host.result.owners), 148)
        roots = {name: getattr(root, name) for name in N.HOST.MODULE_NAMES}
        fresh = tuple((value, value.matrix, value._epoch) for value in self.host.result.owners)
        original_memory = root.memory
        from omni_core.ultra_native_growth import restore_growth_history
        from omni_core.ultra_native_router_geometry import restore_router_geometry
        restore_growth_history(brain.decoder, self.body["ultra_growth_history"], restore_plan=plan)
        restore_router_geometry(brain, self.body.get("ultra_router_geometry"), restore_plan=plan)
        owner = N.COMPLETE.owned_complete_state(brain)
        restored = N.COMPLETE.restore_complete_components(brain, self.state, plan=plan, owner=owner)
        self.assertEqual(tuple(self.host.result.owners), tuple(value for value, _matrix, _epoch in fresh))
        for value, matrix, epoch in fresh:
            self.assertIsNot(value.matrix, matrix)
            self.assertEqual(value._epoch, epoch + 1)
        for name, value in roots.items(): self.assertIs(getattr(brain, name), value)
        self.assertIsNot(brain.memory, original_memory)
        self.assertTrue(original_memory._closed)
        self.assertIs(root.memory, brain.memory)
        self.assertEqual(self.host.result.substrate_owners, (brain.memory,))
        self.assertEqual(restored["parameterChecksum"], SOURCE_CHECKSUM)
        self.assertEqual(brain.parameter_checksum(), SOURCE_CHECKSUM)
        self.assertEqual(sha(self.host.result.registry_domain.generator.get_state().numpy().tobytes()), GROWTH_SHA)
        self.assertEqual(sha(self.host.backend.private_rng_state().numpy().tobytes()), CONSTRUCTOR_SHA)
        self.assertEqual(self.host.backend.committed_counter, 151)
        self.assertEqual(brain.current_context, self.body["current_context"])
        self.assertEqual(brain.accepted_chat_inputs, self.body["accepted_chat_inputs"])
        self.assertEqual(brain.conversation.summary(), self.body["conversation"])
        self.assertEqual(brain.activity_clock.snapshot(), self.body["activity_clock"])
        self.assertIsNone(brain.__dict__.get("_ultra_working_continuation"))
        # Real snapshot/read fences, real closed serializer, no Store.save or
        # new checkpoint. Compare every owner/control/activity leaf hash.
        with owner.neural.save_boundary() as boundary:
            snapshot = NEURAL._stream_capture(boundary._closure, owner.neural_store.owner_scope,
                boundary._capabilities, owner.neural_store.chunk_bytes, boundary._progress["partial"])
            encoded, _sources, _nodes, _bytes = owner.neural_store._encode(
                _stream_paged_leaves(snapshot, owner.neural_store.chunk_bytes))
            boundary.validate()
            self.assertEqual(encoded, self.neural_manifest["tree"])
            self.owner_tree_sha = tree_sha(encoded)
        brain.ultra_state_manifest = copy.deepcopy(self.metadata["ultra_state"])
        owner.neural_store.recover_current(self.state["neural"])
        owner.memory_store.recover_current(self.state["memory"])
        owner.host_store.recover_current(self.pointer)
        plan.finish()
        with self.assertRaises(RESTORE.UltraPrivateRestoreError): plan._require_live(self.host)
        self.assert_original()
        N.PER.atomic_write_json(self.container / "RESTORED.json", {"freshRoots": 6, "freshOwners": 148,
            "payloadsSwapped": True, "freshMemoryRetired": True, "sourceChecksum": SOURCE_CHECKSUM,
            "neuralEncodedTreeSha256": self.owner_tree_sha, "acceptedWorking": None,
            "richRecurrentActivityClaimed": False, "limits": self.require_resources()})
        print("VALID_COLD_COMPONENTS_RESTORED " + str(self.container), flush=True)

    @unittest.skipUnless(GO, "one reviewed consumer-only cold component needs explicit GO")
    def test_existing_source_cold_reconstruction_then_real_worker_same_finisher_and_body(self):
        self.shell_audit()
        before_rng = global_rng_signature()
        real_fast = N.B.AdaptiveBrain.learn_experience
        def fast_only(brain, text, *args, **kwargs):
            if args or type(kwargs.get("steps")) is not int or kwargs["steps"] != 0:
                raise AssertionError("no positive or implicit-step training")
            self.fast_observations.append({"source": kwargs.get("source"), "steps": 0, "textSha256": sha(text.encode())})
            return real_fast(brain, text, **kwargs)
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("no process RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("no process RNG restore")), \
                patch.object(torch, "manual_seed", side_effect=AssertionError("no global reseeding")), \
                patch.object(random, "setstate", side_effect=AssertionError("no Python global RNG restore")), \
                patch.object(np.random, "set_state", side_effect=AssertionError("no NumPy global RNG restore")), \
                patch.object(N.B.AdaptiveBrain, "learn_experience", new=fast_only), \
                patch.object(N.B.AdaptiveBrain, "_optimize_experience", side_effect=AssertionError("no optimizer training")), \
                patch.object(N.B.AdaptiveBrain, "_optimize_dialogue_pair", side_effect=AssertionError("no optimizer dialogue training")):
            self.restore_fresh_components()
            worker = self.request_worker()
            checkpoint, original = self.expected["checkpointId"], self.expected["publication9"]
            new_raw = "numeric-valid-cold-resume"
            worker._active_request = ("resume_chat", new_raw)
            result = worker.resume_chat({"brainId": self.brain.brain_id, "storagePath": str(self.root),
                "checkpointId": checkpoint, "streamId": original["turnId"], "toolSchemas": [], "pendingObservations": []}, new_raw)
            scope = N.Q.chat_output_finalization_origin(self.brain)
            self.scopes.append(scope)
            self.assertTrue(scope._restored_source_cursor._closed)
            self.assertEqual((scope.request_id, scope.method), (original["originalRequestId"], original["originalMethod"]))
            self.assertEqual((scope.transport_request_id, scope.transport_method), (new_raw, "resume_chat"))
            self.assertEqual(scope.publication_frontier(), {**original, "lastStreamSequence": original["lastStreamSequence"] + 1})
            self.assertEqual(self.fast_observations, [{"source": "self", "steps": 0, "textSha256": sha(b"A")}])
            self.assertEqual((self.brain.counters["experiences"], self.brain.counters["inference_count"], self.brain.counters["training_steps"]), (1, 1, 0))
            self.assertEqual((result["text"], result["turnCommitted"], result["actions"]), ("A", True, []))
            self.assertEqual((len(self.brain.completed_chat_turns), len(self.brain.messages)), (1, 2))
            store = N.EC.ExecutionCheckpointStore(self.brain.engine_path, self.brain.brain_id, policy=self.policy)
            self.assertEqual(store.current(checkpoint)["status"], "completed")
            metadata = N.PER.read_json(self.brain.engine_path / "brain.json")
            N.COMPLETE.validate_parent(metadata, self.brain.brain_id)
            self.assertEqual(metadata["ultra_state"]["pointer"]["revision"], self.pointer.revision + 1)
            receipt = result["turnReceipt"]
            self.assertIn(receipt, metadata["completed_chat_turns"])
            for kind, field, identifier in (("message", "message", "brainMessageId"), ("trace", "trace", "traceId")):
                self.assertEqual(self.brain.conversation.payload_by_id(kind, receipt[identifier]), result[field])
            self.assertIs(scope.custodian.result, result)
            self.assertEqual(scope.custodian.target, result["chatDelivery"])
            self.assertEqual(result["chatDelivery"]["parentSha256"], sha((self.brain.engine_path / "brain.json").read_bytes()))
            self.assertIsNone(scope.source_reader)
            self.assertEqual(worker._chat_steering, {})
            self.assert_original()
            N.PER.atomic_write_json(self.container / "RESULT.json", {"scope": "COLD consumer-only numeric Single Complete reconstruction/finalization",
                "sourceBrainDirectory": str(self.source), "expectedSource": self.expected,
                "freshCompleteReconstructionProved": True, "sameWarmHostReused": False,
                "freshRoots": 6, "freshOwners": 148, "sourceChecksum": SOURCE_CHECKSUM,
                "neuralEncodedTreeSha256": self.owner_tree_sha, "acceptedWorking": None,
                "richRecurrentActivityClaimed": False, "actualStoreRestore": True, "actualWorkerResume": True,
                "fastObservations": self.fast_observations, "newSourceCheckpointProduced": False,
                "samplerOrPositiveStepTrainingExecuted": False, "fullConstructorsExecuted": False,
                "hostDeliveryAcknowledged": False, "turnReceipt": receipt, "newParent": metadata["ultra_state"],
                "chatDelivery": result["chatDelivery"], "limits": self.require_resources()})
        self.assertEqual(global_rng_signature(), before_rng)
        print("VALID_COLD_SAVED_FINALIZATION_PASSED " + str(self.container), flush=True)
