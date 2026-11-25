"""Global-CAS composition over real tiny native owners, not an app brain."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import test_ultra_sqlite_state as sql_fixture

PACKAGE = sql_fixture.activity.PACKAGE
C = importlib.import_module(PACKAGE + ".ultra_complete_state")
H = importlib.import_module(PACKAGE + ".ultra_native_brain_host")
N = importlib.import_module(PACKAGE + ".model")
S = importlib.import_module(PACKAGE + ".spiking")
V = importlib.import_module(PACKAGE + ".vsa")
NC = importlib.import_module(PACKAGE + ".native_projection_construction")
F = importlib.import_module(PACKAGE + ".ultra_native_fingerprint")
RECENT = importlib.import_module(PACKAGE + ".recent_token_activity")
CLOCK = importlib.import_module(PACKAGE + ".activity_clock")
CONVERSATION = importlib.import_module(PACKAGE + ".conversation_ledger")


class CompleteStateCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.fixture = sql_fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.policy = self.fixture.root, self.fixture.policy
        self.policy.execution_device = "cpu"
        self.engine = self.root / "engine"; self.engine.mkdir()
        self.host = H.UltraNativeBrainHost(self.policy, self.root / "native-pages", "brain-fixture",
            seed=7, cpu_hot_bytes=65536,
            envelopes={"metadata_budget_bytes": 2 * 1024 * 1024, "auxiliary_budget_bytes": 65536})
        self.addCleanup(self.host.close)
        root = self.host.build(self.source)
        activity_brain, _unused = sql_fixture.activity.ActivityCases.fixture(self)
        self.brain = activity_brain
        brain = self.brain
        brain.brain_id, brain.engine_path, brain.storage_path = "brain-fixture", self.engine, self.root
        brain._ultra_native_host, brain.resource_policy = self.host, self.policy
        for name in H.MODULE_NAMES: setattr(brain, name, getattr(root, name))
        brain.memory = root.memory
        brain.memory.neurons["original-neuron"] = {"id": "original-neuron", "activation": .2,
            "exposures": 1}
        brain.memory.neuron_vectors["original-neuron"] = torch.ones(16)
        brain.config = SimpleNamespace(hardware_tier="ultra-workstation", max_seq_len=128, vocab_size=4, router_neurons=2,
            to_dict=lambda: {"hardware_tier": "ultra-workstation", "max_seq_len": 128})
        brain.replay, brain.paged_working_memory = self.fixture.replay, self.fixture.working
        self.fixture.prepare()
        brain.conversation = CONVERSATION.NeuralConversationLedger(self.engine / "conversation.sqlite3", brain.brain_id)
        self.addCleanup(brain.conversation.close)
        brain.messages, brain.traces = [], []
        brain.current_context = {"tokenCount": 2, "tokenHash": "original-context"}
        brain.recent_token_context = [1, 2]
        brain.recent_token_activity = RECENT.RecentTokenActivity([{"tokenCount": 2, "afterimageId": "original-episode"}])
        brain.activity_clock = CLOCK.ActivityClock(12.5, paused=True)
        brain._owned_activity_clock = lambda: brain.activity_clock
        brain._drain_packed_stability_events = lambda: 0
        brain.parameter_checksum = lambda: F.ultra_native_checksum((*[getattr(brain, name) for name in H.MODULE_NAMES], brain.memory), reserve=self.policy.reserve_ram)
        brain.ingestion_checkpoints, brain.ingestion_joint_generation = {}, None
        brain.mutable_state_manifest = None
        brain._fresh_attention_paged_clear_pending = False
        brain.resource_pause = None
        brain.counters = {"training_steps": 0, "inference_count": 0, "metaplastic_updates": 0}
        brain._metadata = self.metadata
        self.owner = C.UltraCompleteState(brain)
        brain.__dict__["_ultra_complete_state_owner"] = self.owner
        self.addCleanup(self.owner.close)

    def source(self, host=None):
        host = self.host if host is None else host
        root = torch.nn.Module()
        root.decoder = N.OmniDecoder.__new__(N.OmniDecoder)
        torch.nn.Module.__init__(root.decoder)
        root.decoder.config = SimpleNamespace(d_model=2, d_ff=4, n_heads=1, max_seq_len=32, dropout=0.)
        root.decoder.blocks = torch.nn.ModuleList()
        root.decoder.experts = torch.nn.ModuleList()
        root.decoder.embedding = N.PackedAdaptiveTernaryEmbedding(4, 2)
        root.decoder.projection = N.PackedAdaptiveBitLinear(2, 2)
        root.decoder._ultra_cortical_region = host.backend.construct_cortical_region(2)
        root.memory_bridge = N.PackedAdaptiveBitLinear(2, 2)
        root.idea_adapter = N.PackedAdaptiveBitLinear(2, 2)
        root.router = S.AssociativeSpikingRouter(2, 2)
        root.liquid = torch.nn.Sequential(N.PackedAdaptiveBitLinear(2, 2))
        root.modalities = torch.nn.Sequential(N.PackedAdaptiveBitLinear(2, 2))
        root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (16,), {"seed": 7})
        return root

    def metadata(self):
        brain = self.brain
        return {"schema_version": 1, "release_format": "stable-1.0", "format": "omni-cortex-engine",
            "brain_id": brain.brain_id, "config": brain.config.to_dict(), "updated_at": brain.updated_at,
            "mutable_state": brain.mutable_state_manifest,
            "substrate": {"persistence": brain.memory.persistence_manifest},
            "conversation": brain.conversation.summary(), "current_context": brain.current_context,
            "recent_token_context": brain.recent_token_context,
            "recent_token_activity": brain.recent_token_activity.metadata(brain.recent_token_context),
            "activity_clock": brain.activity_clock.snapshot(), "ingestion_checkpoints": brain.ingestion_checkpoints,
            "ingestion_joint_generation": brain.ingestion_joint_generation,
            "attention_overlay": brain.memory.attention_overlay_metadata(),
            "counters": brain.counters, "files": {"core": "core.safetensors"}}

    def accepted_working(self, *, paged=False):
        W = importlib.import_module(PACKAGE + ".ultra_working_continuation")
        R = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")
        brain = self.brain
        if paged:
            P = importlib.import_module(PACKAGE + ".working_attention_paging")
            pager = P.WorkingAttentionPager(self.root / "accepted-readouts", resident_budget_bytes=0,
                scratch_budget_bytes=2 * 1024 * 1024, device_tile_budget_bytes=65536,
                resource_policy=self.policy, page_tokens=2)
            self.addCleanup(pager.close)
            brain.decoder._working_pager = lambda: pager
        owner = W.working_owner(brain)
        owner.replace_recent((("original-episode", ((1, "a" * 64), (2, "b" * 64))),))
        activity = R.UltraGenerationActivity(brain.decoder, invocation_id="working:" + brain.brain_id)
        owner.activity = activity
        region = brain.decoder._ultra_cortical_region
        cursor = region.new_cursor(activity.invocation_id, 1, dtype=torch.float32, device="cpu")
        session = R._Session(cursor, 1)
        activity.sessions[region.owner_id] = session
        session.history = R._Readouts(region, brain.decoder)
        with R.execution_read(brain.decoder, kind="prefill"), torch.no_grad():
            step = region.step(cursor, torch.tensor([[.25, -.5]]), token_index=0)
            try: session.history.append("g:0", step.output)
            finally: step.close()
        return owner

    def test_global_parent_closes_actual_neural_memory_host_rows_and_never_reads_legacy_archives_or_rng(self):
        committed = []
        with patch.object(torch, "save", side_effect=AssertionError("Torch pickle")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG")):
            receipt = self.owner.save_checkpoint(commit_callback=lambda: committed.append(True))
        self.assertEqual(committed, [True])
        self.assertTrue(receipt["committed"])
        metadata = json.loads((self.engine / "brain.json").read_text())
        pointer, body = C.validate_parent(metadata, self.brain.brain_id)
        state = self.owner.host_store.load(pointer, lazy=True)
        self.assertEqual(state["metadata"], body)
        self.assertEqual(state["metadata"]["current_context"], self.brain.current_context)
        self.assertEqual(state["replay"]["count"], 2)
        self.assertEqual(state["working"]["count"], 1)
        self.assertEqual(state["activity"]["lifecycle"]["afterimage_items"][0]["id"], "original-episode")
        self.assertFalse((self.engine / "core.safetensors").exists())
        self.assertFalse((self.engine / "plasticity.safetensors").exists())
        self.assertNotIn("core", metadata["files"])
        self.assertEqual(self.host.result.module.memory, self.brain.memory)

    def test_failed_global_publication_keeps_previous_parent_even_if_child_current_advanced(self):
        self.owner.save_checkpoint()
        before = (self.engine / "brain.json").read_bytes()
        old = C.validate_parent(json.loads(before))[0]
        original = self.owner._publish
        def fail_after_components(metadata, validate, head, committed):
            self.assertGreater(self.owner.neural_store.current_pointer().revision, old.revision)
            raise OSError("fixture global replacement refused")
        with patch.object(self.owner, "_publish", fail_after_components):
            with self.assertRaisesRegex(OSError, "global replacement"): self.owner.save_checkpoint()
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)
        self.assertEqual(self.owner.host_store.load(old, lazy=True)["revision"], old.revision)
        self.assertGreater(self.owner.host_store.current_pointer().revision, old.revision)
        self.owner.save_checkpoint()

    def test_final_cas_rejects_changed_real_host_state_after_child_publication(self):
        self.owner.save_checkpoint()
        before = (self.engine / "brain.json").read_bytes()
        original = self.owner._publish
        def mutate(metadata, validate, head, committed):
            self.brain.current_context["tokenCount"] = 99
            return original(metadata, validate, head, committed)
        with patch.object(self.owner, "_publish", mutate):
            with self.assertRaises(C.UltraCompleteStateError): self.owner.save_checkpoint()
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)

    def test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers(self):
        self.owner.save_checkpoint()
        metadata = json.loads((self.engine / "brain.json").read_text())
        metadata["current_context"]["tokenCount"] = 10
        with self.assertRaises(C.UltraCompleteStateError): C.validate_parent(metadata)

    def test_exact_components_restore_into_constructor_owned_private_forest_with_real_registry_adoption(self):
        accepted = self.accepted_working()
        self.owner.save_checkpoint()
        metadata = json.loads((self.engine / "brain.json").read_text())
        pointer, _body = C.validate_parent(metadata)
        state = self.owner.host_store.load(pointer, lazy=True)
        native_brain = importlib.import_module(PACKAGE + ".brain").AdaptiveBrain
        descriptors = {name: value for name, value in vars(native_brain).items()
            if isinstance(value, (classmethod, staticmethod))}
        Shell = type("ConstructorFreeUltraHost", (SimpleNamespace,), descriptors)
        target = Shell(**{name: value for name, value in vars(self.brain).items()
            if name not in {"_ultra_working_continuation", "_ultra_complete_state_owner"}})
        target.tokenizer = SimpleNamespace(human_id=3)
        target._attention_epoch = lambda: 0
        target._live_paging_cache_directory = self.root / "private-restore-cache"
        target._live_paging_cache_directory.mkdir()
        target._allow_substrate_growth = lambda _size: True
        target._native_core_budget_for_device = lambda _status: {"liveCoreHotBytes": 65536}
        target._owned_activity_clock = lambda: target.activity_clock
        target.config = SimpleNamespace(hardware_tier="ultra-workstation", max_seq_len=128, vocab_size=4)
        private = H.UltraNativeBrainHost(self.policy, self.root / "restored-pages", "brain-fixture", seed=7,
            cpu_hot_bytes=65536, envelopes={"metadata_budget_bytes": 2 * 1024 * 1024, "auxiliary_budget_bytes": 65536})
        self.addCleanup(private.close)
        private_root = private.build(lambda: self.source(private))
        private_module = importlib.import_module(PACKAGE + ".ultra_private_restore")
        plan = private_module.verified_restore_plan(brain_id=target.brain_id, engine_path=self.engine,
            config=target.config, pointer=pointer)
        with patch.object(private_module, "construct_unpublished_brain_host", return_value=(private, private_root)):
            host, root = plan.construct_for(target)
        target._ultra_native_host = host
        for name in H.MODULE_NAMES: setattr(target, name, getattr(root, name))
        target.memory = root.memory
        old = root.memory
        target.parameter_checksum = lambda: F.ultra_native_checksum((*[getattr(target, name) for name in H.MODULE_NAMES], target.memory), reserve=self.policy.reserve_ram)
        restored = C.UltraCompleteState(target)
        target.__dict__["_ultra_complete_state_owner"] = restored
        self.addCleanup(restored.close)
        C.restore_complete_components(target, state, plan=plan, owner=restored)
        self.assertIsNot(target.memory, old)
        self.assertTrue(old._closed)
        self.assertIs(host.result.module.memory, target.memory)
        self.assertEqual(host.result.substrate_owners, (target.memory,))
        host.result.registry_domain._current()
        self.assertEqual(target.parameter_checksum(), state["binding"]["parameterChecksum"])
        self.assertEqual(target.current_context, metadata["current_context"])
        self.assertEqual(target.working_memory[1].tolist(), [4., 5., 6.])
        self.assertEqual(target.memory_lifecycle.afterimage_items[0]["id"], "original-episode")
        restored_working = target._ultra_working_continuation
        self.assertIsNot(restored_working, accepted)
        self.assertIs(restored_working.root(), target.decoder)
        self.assertEqual(restored_working.recent_spans, accepted.recent_spans)
        region_id = target.decoder._ultra_cortical_region.owner_id
        self.assertEqual(restored_working.activity.sessions[region_id].cursor.next_index, 1)
        self.assertTrue(torch.equal(restored_working.activity.sessions[region_id].cursor.states["V"]["activity"],
            accepted.activity.sessions[region_id].cursor.states["V"]["activity"]))
        self.assertTrue(torch.equal(host.result.registry_domain.generator.get_state(), self.host.result.registry_domain.generator.get_state()))
        plan.finish()
        with self.assertRaises(private_module.UltraPrivateRestoreError): plan.adopt_memory(host, old)

    def test_actual_empty_frontier_capsule_co_commits_with_parent_and_recovers_without_active_pointer(self):
        # Real native cursor/activity codec and real checkpoint composition;
        # zero sampled tokens, no decoder invocation or trained behavior.
        E = importlib.import_module(PACKAGE + ".execution_checkpoint")
        G = importlib.import_module(PACKAGE + ".generation_cursor")
        R = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")
        D = importlib.import_module(PACKAGE + ".parameter_diagnostics")
        brain = self.brain
        brain.device = torch.device("cpu")
        brain._attention_epoch = lambda: 0
        brain.save = lambda: self.owner.save_checkpoint()
        private = torch.Generator(device="cpu"); private.manual_seed(71)
        cursor = G.NativeGenerationCursor(torch.tensor([[1, 2]]), 2, None, None, [], private.get_state(),
            None, 2, 2, 4, {"context_capacity": 8}, {})
        cursor.ultra_activity = R.UltraGenerationActivity(brain.decoder)
        self.addCleanup(cursor.close)
        # The real declared four-module metric now observes its exact native
        # packed26 owners; it is not a whole-brain six-root+memory metric.
        journal = D.ParameterDeltaJournal([(name, getattr(brain, name)) for name in D.ParameterDeltaJournal.scope["modules"]],
            directory=self.root / "diagnostics", reserve_ram=lambda _size: True,
            reserve_disk=self.policy.require_disk, resource_policy=self.policy)
        self.addCleanup(journal.close)
        text = "fixture input"
        context = {"turn_id": "turn-1", "input_sha256": C.hashlib.sha256(text.encode()).hexdigest(),
            "clean": text, "admitted_input": {"inputSha256": C.hashlib.sha256(text.encode()).hexdigest()}}
        worker = {"brainId": brain.brain_id, "turnId": "turn-1", "lastStreamSequence": 0,
            "publishedText": "", "actions": []}
        store = E.ExecutionCheckpointStore(self.engine, brain.brain_id, policy=self.policy)
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG mutation")):
            saved = store.save(brain, context, cursor, phase="single-pass", worker_state=worker,
                journal=journal, continuation={"format": "omni-visible-chat-continuation", "version": 1})
        self.assertEqual(saved["version"], 3)
        self.assertTrue(saved["ultraNative"])
        self.assertNotIn("neuralFiles", saved)
        self.assertNotIn("globalRng", [entry[0] for entry in saved["payload"]["entries"]])
        metadata = json.loads((self.engine / "brain.json").read_text())
        self.assertEqual(metadata["ultra_execution"]["checkpointId"], saved["checkpointId"])
        connected = importlib.import_module(PACKAGE + ".connected_execution")
        native_files = connected._verify_files(self.engine, saved, require_supported=False)
        self.assertIn("state/OWNER.json", native_files)
        self.assertNotIn("controls.safetensors", native_files)
        (self.engine / ".execution" / "active.json").unlink()
        recovered = store.current(saved["checkpointId"])
        self.assertEqual(recovered["binding"], saved["binding"])
        self.assertEqual(recovered["payload"], saved["payload"])
        inventory = list(connected.execution_checkpoint_snapshot_entries(self.engine,
            expected_id=saved["checkpointId"], brain_id=brain.brain_id))
        self.assertTrue(any(name.endswith("diagnostic/state/LOCK") for name, _path, _sha in inventory))
        self.assertFalse(any(name == ".execution/active.json" for name, _path, _sha in inventory))

    def test_actual_lost_post_global_ack_keeps_suspension_fate_and_clock_paused(self):
        # Reuse the exact component/cursor fixture, failing only AFTER the
        # authoritative replacement rather than forging an exception flag.
        original = self.owner._publish
        def lose_ack(metadata, validate, head, committed):
            original(metadata, validate, head, committed)
            raise OSError("fixture lost post-global publication ACK")
        self.brain.activity_clock.resume()
        with patch.object(self.owner, "_publish", lose_ack):
            with self.assertRaises(C.UltraCompleteCleanupError) as raised:
                self.test_actual_empty_frontier_capsule_co_commits_with_parent_and_recovers_without_active_pointer()
        self.assertTrue(raised.exception.committed)
        self.assertTrue(self.owner._committed)
        self.assertTrue(self.brain.activity_clock.paused)
        metadata = json.loads((self.engine / "brain.json").read_text())
        C.validate_parent(metadata, self.brain.brain_id)
        store = importlib.import_module(PACKAGE + ".execution_checkpoint").ExecutionCheckpointStore(
            self.engine, self.brain.brain_id, policy=self.policy)
        recovered = store.current(metadata["ultra_execution"]["checkpointId"])
        self.assertEqual(recovered["binding"], metadata["ultra_execution"]["binding"])
        self.assertNotIn("_ultra_pending_execution_publication", self.brain.__dict__)


if __name__ == "__main__": unittest.main()
