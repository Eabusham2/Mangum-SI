"""Actual native inherited bind+resuspend, without decoding a model reply.

All reused fixtures/setup/helpers were inspected. Full Brain/OmniDecoder
constructors are actively forbidden. Only an empty typed frontier and genuine
native component factories/checkpoints execute; no train/quiz/corpus work.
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
import test_ultra_connected_execution_files as files


F, P = files.fixture, files.P
X = importlib.import_module(P + ".ultra_connected_execution")
T = importlib.import_module(P + ".ultra_connected_transaction")
W = importlib.import_module(P + ".working_attention_paging")
K = importlib.import_module(P + ".tokenizer")


class NativeInheritedSessionCases(unittest.TestCase):
    def setUp(self):
        self.producer = files.NativeConnectedExecutionFilesCases(methodName="test_actual_capsules_complete_parent_and_result_files_close_without_legacy_archives_or_global_rng")
        retained = os.environ.get("OMNI_ULTRA_NATIVE_SESSION_EVIDENCE")
        self.evidence = None
        if retained:
            parent = Path(retained).resolve()
            allowed = Path("/Users/eyadabushama/.codex").resolve()
            if allowed not in parent.parents: raise ValueError("retained constructor-free fixture must be explicitly under .codex")
            parent.mkdir(parents=True, exist_ok=True)
            self.evidence = Path(tempfile.mkdtemp(prefix="omni-ultra-native-session-evidence.", dir=parent))
            with patch.object(F.single.sql_fixture.tempfile, "TemporaryDirectory",
                    return_value=SimpleNamespace(name=str(self.evidence), cleanup=lambda: None)):
                self.producer.setUp()
        else: self.producer.setUp()
        self.addCleanup(self.producer.doCleanups)
        self.case = self.producer.fixture
        self.session = None
        self.addCleanup(self.close_session)

    def close_session(self):
        if self.session is not None and not self.session.closed: self.session.close()

    def joined(self):
        case = self.case
        original = case.fresh(case.root / "original-left", "original-left")
        store, context, cursor, worker, journal = self.producer.capsule(original)
        saved = store.save(original, context, cursor, phase="single-pass", worker_state=worker,
            journal=journal, continuation={"format": "omni-visible-chat-continuation", "version": 1, "phase": "single-pass"})
        cursor.close()
        right = case.fresh(case.root / "original-right", "original-right")
        F.single.C.owned_complete_state(right).save_checkpoint()
        brain = case.shell(case.root / "joined", "joined", F.config(2))
        sources = []
        with patch.object(F.single.C, "load_complete_brain", case.private_component_loader):
            for region, parent in (("left", original), ("right", right)):
                source = F.PP.stage_connected_parent_source(parent.engine_path, brain.engine_path, region, policy=case.policy)
                case.sources.append(source); source.restore(); sources.append(source)
        host, root, wrapper = F.B.construct_connected_source_forest(brain, tuple(sources), bridge_owner_id=brain.brain_id)
        case.attach(brain, host, root); brain._connected_regions = wrapper
        F.PP.adopt_private_parent_shells(host, tuple(sources))
        entry = dict(id="a" * 64, rootTurnId="root-historical-turn", parentId=original.brain_id,
            regionPath=["left"], sourceEnginePath=sources[0].original_engine.relative_to(brain.storage_path).as_posix(),
            sourceCheckpointId=saved["checkpointId"], sourceManifestSha256=files.Q._digest(saved), sourceBindingId=saved["bindingId"],
            originalTurnId="original-turn", historyParentId=original.brain_id, historyHumanMessageId="original-human",
            rootHumanMessageId="mapped-human", status="suspended", backend="cpu", lineage=[], workerStateSha256=files.Q._digest(saved["worker"]))
        brain.connected_executions = files.Q.validated_connected_executions(dict(format=files.Q.FORMAT, formatVersion=1, entries=[entry]))
        F.single.C.owned_complete_state(brain)
        for current, _host in T.actual_live_hosts(brain):
            current.device, current.tokenizer = torch.device("cpu"), K.ByteTokenizer()
            current.novelty_streak, current.growth_pause = 0, None
            current.working_attention_pager = W.WorkingAttentionPager(current._live_paging_cache_directory / "attention",
                resident_budget_bytes=65536, scratch_budget_bytes=2 * files.fixture.O.MIB,
                device_tile_budget_bytes=65536, resource_policy=current.resource_policy)
            self.addCleanup(current.working_attention_pager.close)
        return brain, sources[0], original

    def test_real_queue_matches_same_original_owner_and_group_resuspends_private_rng_without_legacy_runtime(self):
        brain, source, original = self.joined()
        before = (original.engine_path / "brain.json").read_bytes()
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG reset")):
            self.session = files.Q.ConnectedExecutionQueue(brain).prepare()
            session = self.session
            self.assertIs(type(session), X.UltraInheritedExecutionSession)
            self.assertIs(session.brain, source.brain)
            self.assertTrue(all(domain.execution_status()["exclusiveKind"] is None for domain in session.source_snapshot.domains))
            receipt = session.resuspend(session.payload["context"], session.payload["cursor"],
                session.payload["continuation"], session.worker_state)
            self.assertTrue(receipt["suspended"])
            self.assertFalse(receipt["turnCommitted"])
            self.assertTrue(session._committed)
            session.close()
        metadata = json.loads((brain.engine_path / "brain.json").read_text())
        entry = metadata["connected_executions"]["entries"][0]
        self.assertEqual(entry["ultraNativeResume"]["version"], 3)
        self.assertEqual(entry["ultraNativeResume"]["actionAliases"], [])
        self.assertEqual(entry["ultraNativeResume"]["effectOutbox"], [])
        self.assertNotIn("runtimeFiles", entry)
        selected = brain.storage_path / entry["resumeEnginePath"]
        selected_metadata = json.loads((selected / "brain.json").read_text())
        self.assertEqual(entry["ultraNativeResume"]["currentParent"], selected_metadata["ultra_state"])
        self.assertEqual(entry["ultraNativeResume"]["currentMetadataSha256"], hashlib.sha256((selected / "brain.json").read_bytes()).hexdigest())
        self.assertEqual((original.engine_path / "brain.json").read_bytes(), before)
        if self.evidence is not None:
            importlib.import_module(P + ".persistence").atomic_write_json(self.evidence / "STATUS.json", {
                "fixture": "constructor-free actual native components and empty frontier", "status": "passed",
                "rootEngine": str(brain.engine_path), "test": str(Path(__file__).resolve()),
                "case": self._testMethodName, "generationExecuted": False, "brainConstructorsForbidden": True})
            print("RETAINED_NATIVE_SESSION_FIXTURE=" + str(self.evidence), flush=True)

    def test_actual_pre_tool_checkpoint_seals_ledger_alias_stream_position_before_inert_delivery_and_rebinds_same_owner(self):
        brain, source, original = self.joined()
        initial_bytes = (original.engine_path / "brain.json").read_bytes()
        actions = importlib.import_module(P + ".native_action_protocol")
        observations = importlib.import_module(P + ".chat_tool_observation")
        emitted = []
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG reset")):
            self.session = files.Q.ConnectedExecutionQueue(brain).prepare()
            session = self.session
            with session.invocation():
                ledger = actions.NativeActionEmissionLedger(session.original_turn_id)
                selected = ledger.register({"kind": "tool", "toolId": "system.clock", "action": "now", "arguments": {}},
                    step=0, phase="mid-generation")
                # A real local metadata transition, not a claimed training
                # step: later CURRENT differs from the already-adopted birth
                # frontier while the native source objects remain unchanged.
                with session.source_snapshot.mutation():
                    session.source_snapshot.participant(session.brain).require(session.brain)
                    session.brain.counters["fixture_observed_events"] = 1
                self.assertEqual(session.owner.before_counters.get("fixture_observed_events", 0), 0)
                event = {"actionId": selected["actionId"], "action": selected}
                mapped = session.outward_event("action", event)
                self.assertTrue(session.effect_is_deferred("action", event))
                self.assertEqual(emitted, [])
                inbox = observations.ChatToolObservationInbox(session.brain.brain_id, session.original_turn_id,
                    lambda size: not self.case.policy.status(estimated_ram_bytes=size)["memoryPressure"],
                    reserve_parse=self.case.policy.reserve_ram, observation_authority=session)
                self.addCleanup(inbox.close)
                inbox.register(selected["actionId"], selected)
                continuation = {**session.payload["continuation"], "ledger": ledger.suspension_state()}
                worker = {**session.worker_state, "actions": [selected], "inbox": inbox.suspension_state()}
                receipt = session.resuspend(session.payload["context"], session.payload["cursor"], continuation, worker)
                self.assertTrue(receipt["suspended"])
                self.assertEqual(emitted, [])
                committed = json.loads((brain.engine_path / "brain.json").read_text())["connected_executions"]["entries"][0]
                proof = committed["ultraNativeResume"]
                self.assertEqual(proof["version"], 3)
                sequence = worker["lastStreamSequence"] + 1
                self.assertEqual(proof["effectOutbox"], [{"sourceActionId": selected["actionId"], "streamSequence": sequence}])
                self.assertEqual(proof["streamSequenceFloor"], sequence)
                actual_source = session.brain
                session.rebind_checkpointed_effects()
                self.assertIs(session.brain, actual_source)
                self.assertIs(session.brain, source.brain)
                self.assertEqual(session.brain.counters["fixture_observed_events"], 1)
                self.assertEqual(session.owner.before_counters.get("fixture_observed_events", 0), 0)
                self.assertEqual(session.next_stream_sequence(sequence), sequence + 1)
                def deliver(kind, raw, key):
                    self.assertFalse(session.effect_is_deferred(kind, raw))
                    self.assertTrue(all(domain.execution_status()["exclusiveKind"] is None for domain in session.source_snapshot.domains))
                    self.assertEqual(session.effect_stream_sequence(key, kind, raw), sequence)
                    emitted.append(session.release_effect_event(key, kind, raw))
                session.release_checkpointed_effects(deliver)
                self.assertEqual(emitted, [mapped])
            with patch.object(self.case.policy, "reserve_ram", side_effect=AssertionError("late recovery RAM admission")), \
                    patch.object(self.case.policy, "reserve_spill", side_effect=AssertionError("late recovery disk admission")):
                session.close()
            # A fresh independent session must also select ORIGINAL, not use
            # CURRENT=1 as its adoption zero. No tool is re-delivered here.
            self.session = files.Q.ConnectedExecutionQueue(brain).prepare()
            self.assertEqual(self.session.brain.counters["fixture_observed_events"], 1)
            self.assertEqual(self.session.owner.before_counters.get("fixture_observed_events", 0), 0)
            self.session.close()
        self.assertEqual((original.engine_path / "brain.json").read_bytes(), initial_bytes)
        self.assertNotIn("_connected_execution_active", brain.__dict__)
        if self.evidence is not None:
            importlib.import_module(P + ".persistence").atomic_write_json(self.evidence / "STATUS.json", {
                "fixture": "constructor-free actual native pre-tool capsule/CAS/rebind with inert delivery", "status": "passed",
                "rootEngine": str(brain.engine_path), "test": str(Path(__file__).resolve()), "case": self._testMethodName,
                "generationExecuted": False, "externalToolExecuted": False, "brainConstructorsForbidden": True})
            print("RETAINED_NATIVE_PRE_EFFECT_FIXTURE=" + str(self.evidence), flush=True)

    def test_inherited_selected_spawn_rebind_copies_committed_root_without_adopting_paused_reply(self):
        brain, _source, original = self.joined()
        actions = importlib.import_module(P + ".native_action_protocol")
        observations = importlib.import_module(P + ".chat_tool_observation")
        boundary = importlib.import_module(P + ".best_work_boundary")
        rebind = importlib.import_module(P + ".ultra_parent_rebind")
        native_files = importlib.import_module(P + ".ultra_connected_execution_files")
        original_head = (original.engine_path / "brain.json").read_bytes()
        self.session = files.Q.ConnectedExecutionQueue(brain).prepare()
        session = self.session
        with session.invocation():
            ledger = actions.NativeActionEmissionLedger(session.original_turn_id)
            selected = ledger.register({"kind": "agent", "toolId": "agent.fork", "action": "spawn",
                "arguments": {"objective": "Constructor-free receipt boundary"}}, step=0, phase="mid-generation")
            with boundary.best_work_deferred_handoff_scope(True):
                self.assertTrue(boundary.best_work_waits_for_action(selected))
            event = {"actionId": selected["actionId"], "action": selected}
            root_action = session.outward_event("action", event)["actionId"]
            self.assertTrue(session.effect_is_deferred("action", event))
            inbox = observations.ChatToolObservationInbox(session.brain.brain_id, session.original_turn_id,
                lambda _bytes: True, observation_authority=session)
            self.addCleanup(inbox.close)
            inbox.register(selected["actionId"], selected)
            continuation = {**session.payload["continuation"], "ledger": ledger.suspension_state()}
            worker = {**session.worker_state, "actions": [selected], "inbox": inbox.suspension_state()}
            receipt = session.resuspend(session.payload["context"], session.payload["cursor"], continuation, worker)
            self.assertTrue(receipt["suspended"])
            session.rebind_checkpointed_effects()
            delivered = []
            def deliver(kind, raw, key):
                delivered.append(session.release_effect_event(key, kind, raw))
            session.release_checkpointed_effects(deliver)  # Generic replay cannot publish a deferred action.
            self.assertEqual(delivered, [])
            session.release_checkpointed_effects(deliver, best_work_action_id=selected["actionId"])
            self.assertEqual([value["actionId"] for value in delivered], [root_action])
        session.close()
        head_path = brain.engine_path / "brain.json"
        parent_before = head_path.read_bytes()
        parent = json.loads(parent_before)
        paused = parent["connected_executions"]["entries"][0]
        self.assertEqual(paused["ultraNativeResume"]["version"], 4)
        selected_leaf = brain.storage_path / paused["resumeEnginePath"]
        leaf_cursor = (selected_leaf / ".execution/active.json").read_bytes()
        target = self.case.root / "spawned-child-engine"
        proof = paused["resumeCheckpointId"], paused["rootTurnId"], root_action, paused["id"]
        copy = rebind.stage_rebound_complete_parent(brain.engine_path, target, "spawned-child", policy=self.case.policy,
            agent_fork=proof)
        child = json.loads((target / "brain.json").read_text())
        self.assertEqual(child["brain_id"], "spawned-child")
        self.assertEqual(child["mutable_state"], parent["mutable_state"])
        self.assertEqual(child["substrate"], parent["substrate"])
        self.assertEqual(files.Q.validated_connected_executions(child.get("connected_executions"))["entries"], [])
        self.assertFalse((target / ".execution/active.json").exists())
        self.assertFalse(any(row["path"].startswith(".execution/") for row in copy["files"]))
        self.assertEqual(head_path.read_bytes(), parent_before)
        self.assertEqual((selected_leaf / ".execution/active.json").read_bytes(), leaf_cursor)
        self.assertEqual((original.engine_path / "brain.json").read_bytes(), original_head)
        native_files.validate_native_resume(paused["ultraNativeResume"], paused["parentId"])


if __name__ == "__main__": unittest.main()
