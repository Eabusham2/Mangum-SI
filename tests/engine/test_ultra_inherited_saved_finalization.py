"""One opt-in real saved inherited reply/CAS boundary over tiny native owners.

Full AdaptiveBrain/OmniDecoder constructors remain actively forbidden. Source
chat, its typed cursor, private parent restore methods, runtime adoption,
accepted working state and Complete publication are real. Metrics/card are
inert presentation endpoints; this is not a full-app/model-quality/device test.
Only this new case may run in a coordinated stable-source evidence window.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import test_ultra_inherited_finalization as body


F, P = body.components, body.P
C = F.single.C
X = importlib.import_module(P + ".ultra_connected_execution")
Q = importlib.import_module(P + ".connected_execution")
RT = importlib.import_module(P + ".connected_runtime")
INHERITED = importlib.import_module(P + ".ultra_inherited_execution")
E = importlib.import_module(P + ".execution_checkpoint")
MEM = importlib.import_module(P + ".memory_lifecycle")
WP = importlib.import_module(P + ".working_attention_paging")


@unittest.skipUnless(os.environ.get("OMNI_ULTRA_FINALIZATION_EVIDENCE"),
    "new exact-source tiny component qualifier requires an explicit retained evidence directory")
class SavedNativeInheritedFinalization(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ["OMNI_ULTRA_FINALIZATION_EVIDENCE"]).resolve()
        allowed = Path("/Users/eyadabushama/.codex").resolve()
        if allowed not in base.parents:
            raise ValueError("retained native qualifier evidence must be explicitly under .codex")
        base.mkdir(parents=True, exist_ok=True)
        self.evidence = Path(tempfile.mkdtemp(prefix="omni-ultra-inherited-finalization.", dir=base))
        self.body = body.UltraInheritedFinalizationBody(
            methodName="test_actual_native_generated_bytes_finalize_into_same_accepted_owner_and_exact_turn_receipt")
        with patch.object(F.single.sql_fixture.tempfile, "TemporaryDirectory",
                return_value=SimpleNamespace(name=str(self.evidence), cleanup=lambda: None)):
            self.body.setUp()
        self.addCleanup(self.body.doCleanups)
        self.case, self.session = self.body.case, None
        self.addCleanup(self.close_session)
        self.original_shell = self.case.shell
        self.case.shell = self.numeric_shell
        self.original_source = F.native_source
        self.source_patch = patch.object(F, "native_source", self.chat_source)
        self.source_patch.start(); self.addCleanup(self.source_patch.stop)
        self.status("prepared", generationExecuted=False, externalEffectExecuted=False)

    def status(self, status, **values):
        body.PER.atomic_write_json(self.evidence / "STATUS.json", {"status": status,
            "case": self._testMethodName, "test": str(Path(__file__).resolve()),
            "brainConstructorsForbidden": True, **values})

    def close_session(self):
        if self.session is not None and not self.session.closed:
            self.session.close()

    def chat_source(self, host, cfg):
        root = self.original_source(host, cfg)
        root.modalities.ultra_regional = body.REGIONAL.UltraRegionalHeads(cfg.idea_dim, cfg.modality_channels,
            F.single.N.ACTION_KINDS, backend=host.backend)
        return root

    def numeric_shell(self, storage, brain_id, cfg):
        # A fresh declared-width test host, not resetting an existing source.
        # The older file-only helper intentionally has unrelated three-wide
        # replay/activity rows, which cannot qualify real numeric adoption.
        brain = self.original_shell(storage, brain_id, cfg)
        for name, value in vars(body.CONFIG.OmniConfig()).items():
            if not hasattr(cfg, name): setattr(cfg, name, value)
        cfg.online_learning, cfg.online_steps, cfg.learn_from_own_messages = False, 0, False
        cfg.best_work_enabled, cfg.liquid_dynamics, cfg.spiking_dynamics = False, True, True
        brain.device, brain.tokenizer = torch.device("cpu"), body.K.ByteTokenizer()
        brain.memory_lifecycle = MEM.OrganicMemoryLifecycle()
        brain.working_memory, brain.workspace_items = [], []
        brain._starter_action_language_cache = brain._starter_action_internal_cache = brain._starter_action_target_cache = None
        brain.recent_token_context, brain.recent_token_activity = [], body.REC.RecentTokenActivity()
        brain.current_context, brain.fresh_attention_boundary = {"tokenCount": 0}, None
        brain.pending_chat_slow_learning, brain.completed_chat_slow_learning, brain.accepted_chat_inputs = [], [], []
        brain.training_sources, brain.completed_ingestions = [], []
        brain.modality_training, brain.installed_modality_packs = {}, []
        brain.created_at = brain.updated_at = "2026-10-29T00:00:00Z"
        brain.novelty_streak, brain.growth_pause = 0, None
        brain.replay = F.O.DurableReplayBuffer(brain.engine_path / "state" / "replay.sqlite3", self.case.policy)
        brain.paged_working_memory = F.O.PagedWorkingMemory(brain.engine_path / "state" / "working-memory.sqlite3", self.case.policy)
        brain.paged_working_memory.bind_activity_clock(lambda: brain._owned_activity_clock().now(), checkpoint_wall_at=12345.)
        brain.events = body.PER.EventLog(brain.engine_path / "events.sqlite3", brain_id)
        self.addCleanup(brain.events.close)
        brain.working_attention_pager = WP.WorkingAttentionPager(brain._live_paging_cache_directory / "attention",
            resident_budget_bytes=65536, scratch_budget_bytes=2 * F.O.MIB,
            device_tile_budget_bytes=65536, resource_policy=self.case.policy)
        self.addCleanup(brain.working_attention_pager.close)
        brain.metrics, brain.runtime_card = lambda: {}, lambda: {}
        brain._metadata = lambda: self.metadata(brain)
        brain.save = lambda: C.owned_complete_state(brain).save_checkpoint()
        return brain

    def preflight(self, brain):
        # Match real constructor host shapes and the actual strict loader
        # before another expensive source/capsule is ever produced. Geometry
        # stays the explicitly tiny operator fixture, not a valid full app tier.
        self.assertEqual(brain.config.hardware_tier, "ultra-workstation")
        self.assertIn(brain.config.liquid_mode, {"cfc", "ltc"})
        self.assertEqual(brain.config.vocab_size, brain.tokenizer.vocab_size)
        self.assertEqual(brain.config.idea_dim, brain.config.d_model)
        self.assertEqual(brain.decoder.embedding.owner.matrix.columns, brain.config.d_model)
        self.assertEqual(len(brain.decoder.blocks), brain.config.n_layers)
        C.validate_retained_host_metadata(self.metadata(brain), config=brain.config, human_id=brain.tokenizer.human_id)
        brain._validated_completed_chat_turns(brain.completed_chat_turns)
        brain._validated_completed_ingestions(brain.completed_ingestions)
        brain._validated_ingestion_checkpoints(brain.ingestion_checkpoints)
        brain._validated_fresh_attention_boundary(brain.fresh_attention_boundary)
        for name in ("_starter_action_language_cache", "_starter_action_internal_cache", "_starter_action_target_cache"):
            self.assertIsNone(getattr(brain, name))
        self.assertEqual(len(brain.working_memory), len(brain.workspace_items))
        for vector in brain.working_memory: self.assertEqual(vector.numel(), brain.config.idea_dim)
        for receipt in brain.accepted_chat_inputs:
            self.assertIs(receipt["committed"], True)
            self.assertIs(type(receipt["attentionEpoch"]), int)
            self.assertIs(type(receipt["createdAt"]), str)
            for name in ("turnId", "humanMessageId", "afterimageId", "inputSha256"):
                self.assertIs(type(receipt[name]), str)
        print("NATIVE_FINALIZATION_HOST_PREFLIGHT=" + brain.brain_id, flush=True)

    def metadata(self, brain):
        value = self.case.metadata(brain)
        for name in ("created_at", "training_sources", "accepted_chat_inputs", "completed_chat_turns",
                "pending_chat_slow_learning", "completed_chat_slow_learning", "fresh_attention_boundary",
                "modality_training", "installed_modality_packs"):
            if hasattr(brain, name): value[name] = getattr(brain, name)
        value["memory_lifecycle"] = {"cycle": brain.memory_lifecycle.cycle}
        return value

    def test_real_chat_capsule_runtime_adoption_resume_and_final_complete_cas_preserve_source_and_single_receipt(self):
        try:
            self.actual_boundary()
        except BaseException as error:
            self.status("failed", generationExecuted=True, externalEffectExecuted=False,
                errorType=type(error).__name__, error=str(error))
            raise

    def test_host_defaults_preflight_before_any_generation_or_complete_publication(self):
        brain, initial, _generated, _owner = self.body.fixture(initial_generation=False, with_chat_heads=False)
        brain.current_context = {"tokenCount": 0}
        brain.accepted_chat_inputs = [dict(initial["admitted_input"], committed=True,
            createdAt="2026-10-29T00:00:00Z")]
        self.preflight(brain)
        self.assertFalse((brain.engine_path / "brain.json").exists())
        self.status("host-preflight-passed", generationExecuted=False, completePublicationExecuted=False,
            externalEffectExecuted=False)

    def actual_boundary(self):
        # The existing helper initializes an explicit real packed visible-byte
        # operator fixture. It does not execute its earlier successful tests.
        original, initial, _generated, _working = self.body.fixture(initial_generation=False, with_chat_heads=False)
        original.current_context = {"tokenCount": 0}
        original.accepted_chat_inputs = [dict(initial["admitted_input"], committed=True,
            createdAt="2026-10-29T00:00:00Z")]
        self.preflight(original)
        emitted, paused = [], []
        worker = {"brainId": original.brain_id, "turnId": initial["turn_id"],
            "lastStreamSequence": 0, "publishedText": "", "actions": [], "inbox": None}
        def stream(kind, value):
            if kind == "token":
                emitted.append(value["delta"])
                worker["publishedText"] += value["delta"]
                worker["lastStreamSequence"] += 1
            elif kind == "action":
                action = value.get("action", value)
                if action.get("kind") in {"tool", "imagine"}:
                    raise AssertionError("this reply qualifier cannot dispatch an external or imagination effect")
                worker["actions"].append(action)
                worker["lastStreamSequence"] += 1
        def suspend(context, cursor, continuation):
            self.assertGreater(int(cursor.generated.shape[1]) - cursor.input_length, 0)
            store = E.ExecutionCheckpointStore(original.engine_path, original.brain_id, policy=self.case.policy)
            saved = store.save(original, context, cursor, phase=continuation["phase"], worker_state=worker,
                journal=context["before_parameters"], continuation=continuation)
            paused.append(saved)
            return {"suspended": True, "turnCommitted": False, "resume": saved["frontier"]}
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG restore")):
            result = body.B.AdaptiveBrain.chat(original, "a", max_new_tokens=2, seed=17,
                tool_schemas=[], turn_id=initial["turn_id"], cancel_check=lambda: False,
                stream_callback=stream, suspension_check=lambda: bool(emitted), suspend_callback=suspend)
            self.assertTrue(result["suspended"])
            self.assertEqual(len(paused), 1)
            self.assertEqual(len(original.completed_chat_turns), 0)
            original_bytes = (original.engine_path / "brain.json").read_bytes()
            self.status("original-capsule-committed", generationExecuted=True, externalEffectExecuted=False,
                originalEngine=str(original.engine_path), prefix=worker["publishedText"])
            print("NATIVE_FINALIZATION_ORIGINAL=" + str(original.engine_path), flush=True)

            right = self.case.fresh(self.case.root / "other-parent", "other-parent")
            right.save()
            root = self.case.shell(self.case.root / "joined", "joined", F.config(2))
            sources, snapshots = [], []
            with patch.object(C, "load_complete_brain", self.case.private_component_loader):
                for region, parent in (("left", original), ("right", right)):
                    source = F.PP.stage_connected_parent_source(parent.engine_path, root.engine_path, region, policy=self.case.policy)
                    self.case.sources.append(source); source.restore(); sources.append(source)
                    snapshots.append(F.B.UltraParentSnapshot(parent.brain_id, region,
                        source.source_engine.relative_to(root.storage_path).as_posix(),
                        hashlib.sha256(region.encode()).hexdigest(), source.metadata_sha256,
                        source.metadata["config"], source.brain.parameter_checksum()))
            host, joined, wrapper = F.B.construct_connected_source_forest(root, tuple(sources), bridge_owner_id=root.brain_id)
            self.case.attach(root, host, joined); root._connected_regions = wrapper
            adopted = RT.adopt_connected_runtime(root, tuple(snapshots), _ultra_sources=tuple(sources))
            self.assertEqual(adopted["counts"]["pendingExecutions"], 1)
            INHERITED.issue_inherited_execution_delegations(root, tuple(sources))
            F.PP.adopt_private_parent_shells(host, tuple(sources))
            C.owned_complete_state(root).save_checkpoint()
            root_pointer_before = json.loads((root.engine_path / "brain.json").read_text())["ultra_state"]
            selected = Q.ConnectedExecutionQueue(root).next_pending()
            self.assertEqual(selected["publishedText"], worker["publishedText"])
            before_inference = root.counters.get("inference_count", 0)
            actual_child = sources[0].brain
            actual_owners = tuple(actual_child._ultra_native_host.result.owners)
            self.status("root-adoption-committed", generationExecuted=True, externalEffectExecuted=False,
                originalEngine=str(original.engine_path), rootEngine=str(root.engine_path))
            print("NATIVE_FINALIZATION_ROOT=" + str(root.engine_path), flush=True)

            self.session = Q.ConnectedExecutionQueue(root).prepare(selected["id"])
            self.assertIs(type(self.session), X.UltraInheritedExecutionSession)
            self.assertIs(self.session.brain, actual_child)
            self.assertEqual(tuple(actual_child._ultra_native_host.result.owners), actual_owners)
            completed = self.session.run(cancel_check=lambda: False)
            self.assertTrue(completed["turnCommitted"])
            self.assertFalse(completed["noReply"])
            self.assertEqual(root.counters["inference_count"], before_inference + 1)
            self.assertEqual(Q.connected_execution_status(root)["pending"], 0)
            self.session.close()

            metadata = json.loads((root.engine_path / "brain.json").read_text())
            C.validate_parent(metadata, root.brain_id)
            self.assertNotEqual(metadata["ultra_state"], root_pointer_before)
            entry = metadata["connected_executions"]["entries"][0]
            self.assertEqual(entry["status"], "complete")
            path = root.storage_path / entry["completion"]["resultPath"]
            self.assertEqual(Q.file_digest(path), entry["completion"]["sha256"])
            receipt = completed["turnReceipt"]
            self.assertEqual(sum(value["turnId"] == selected["rootTurnId"] for value in root.completed_chat_turns), 1)
            self.assertEqual(root.conversation.payload_by_id("message", receipt["brainMessageId"])["content"], completed["text"])
            self.assertEqual((original.engine_path / "brain.json").read_bytes(), original_bytes)
            with Q.ConnectedExecutionQueue(root).prepare(selected["id"]) as duplicate:
                acknowledged = duplicate.run()
            self.assertTrue(acknowledged["idempotentCompletion"])
            self.assertEqual(acknowledged["actions"], [])
            self.assertEqual(root.counters["inference_count"], before_inference + 1)
            self.status("passed", generationExecuted=True, externalEffectExecuted=False,
                originalEngine=str(original.engine_path), rootEngine=str(root.engine_path),
                rootExecutionId=entry["id"], rootParent=metadata["ultra_state"], prefix=worker["publishedText"])
            print("RETAINED_NATIVE_FINALIZATION_FIXTURE=" + str(self.evidence), flush=True)


if __name__ == "__main__": unittest.main()
