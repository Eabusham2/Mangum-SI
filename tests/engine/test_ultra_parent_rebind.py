"""Actual immutable native-parent staging, no brain/model constructor."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import test_ultra_complete_state as fixture

PACKAGE = fixture.PACKAGE
R = importlib.import_module(PACKAGE + ".ultra_parent_rebind")
I = importlib.import_module(PACKAGE + ".ultra_identity_rebind")
P = importlib.import_module(PACKAGE + ".ultra_native_identity")


class ParentRebindCases(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.brain, self.owner = self.fixture.root, self.fixture.brain, self.fixture.owner
        self.fixture.accepted_working()
        self.owner.save_checkpoint()

    def destination(self, name="new-runtime"):
        storage = self.root / name; storage.mkdir()
        return storage / "engine"

    def test_actual_native_identity_stage_keeps_learned_pointers_and_source_authorship_without_model(self):
        destination = self.destination()
        original = (self.fixture.engine / "brain.json").read_bytes()
        with patch.object(fixture.H.UltraNativeBrainHost, "__init__", side_effect=AssertionError("model host constructor")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG")):
            receipt = R.stage_rebound_complete_parent(self.fixture.engine, destination, "new-runtime", policy=self.fixture.policy,
                new_brain_name="Original connections, new name")
        self.assertEqual((self.fixture.engine / "brain.json").read_bytes(), original)
        before, after = json.loads(original), json.loads((destination / "brain.json").read_text())
        pointer, body = fixture.C.validate_parent(after, "new-runtime")
        self.assertEqual(receipt["parent"], pointer.record())
        self.assertEqual(after["mutable_state"], before["mutable_state"])
        self.assertEqual(after["substrate"], before["substrate"])
        self.assertEqual(after["nativeIdentity"], before["nativeIdentity"])
        self.assertEqual(after["name"], "Original connections, new name")
        self.assertEqual(after["config"]["name"], "Original connections, new name")
        self.assertEqual(P.native_namespace(after["nativeIdentity"]), self.fixture.host.pool.owner_scope)
        lineage = I.validate_rebind(body["runtimeIdentityRebind"], brain_id="new-runtime")
        self.assertEqual(lineage["records"][-1]["sourceBrainId"], self.brain.brain_id)
        self.assertFalse(receipt["modelConstructed"])
        S = importlib.import_module(PACKAGE + ".ultra_state_store")
        store = S.UltraStateStore(destination / "ultra-state/host", pointer.owner_scope,
            payload_budget_bytes=10**9, chunk_bytes=65536, max_depth=128, max_nodes=1000000)
        self.addCleanup(store.close)
        state = store.load(pointer, lazy=True)
        self.assertEqual(state["metadata"], body)
        I.validate_child_revision(body, parent_revision=state["revision"],
            neural=fixture.C.component_pointer(body["mutable_state"], fixture.C.NEURAL_COMPONENT),
            memory=fixture.C.component_pointer(body["substrate"]["persistence"], fixture.C.MEMORY_COMPONENT))
        working = R._encoded_map(state["acceptedWorking"]["tree"])
        self.assertEqual(working["ownerId"], "working:new-runtime")
        self.assertEqual(working["recentSpans"], R._encoded_map(self.owner.host_store.load(lazy=True)["acceptedWorking"]["tree"])["recentSpans"])
        ledger = fixture.CONVERSATION.NeuralConversationLedger(destination / "conversation.sqlite3", "new-runtime")
        self.addCleanup(ledger.close)
        self.assertEqual(ledger.integrity(), self.brain.conversation.summary())
        self.assertTrue(all((destination / row["path"]).is_file() for row in receipt["files"]))
        self.restore_staged_components(destination, after, state, pointer)
        with self.assertRaises(FileExistsError): R.stage_rebound_complete_parent(self.fixture.engine, destination, "new-runtime", policy=self.fixture.policy)

    def restore_staged_components(self, destination, metadata, state, pointer):
        Brain = importlib.import_module(PACKAGE + ".brain").AdaptiveBrain
        descriptors = {name: value for name, value in vars(Brain).items() if isinstance(value, (classmethod, staticmethod))}
        Shell = type("ConstructorFreeReboundHost", (SimpleNamespace,), descriptors)
        target = Shell(**{name: value for name, value in vars(self.brain).items()
            if name not in {"_ultra_working_continuation", "_ultra_runtime_identity_custody"}})
        target.brain_id, target.engine_path, target.storage_path = "new-runtime", destination, destination.parent
        target.tokenizer, target._attention_epoch = SimpleNamespace(human_id=3), lambda: 0
        target._live_paging_cache_directory = destination.parent / "private-live-pages"
        target._live_paging_cache_directory.mkdir()
        target._allow_substrate_growth = lambda _size: True
        target._native_core_budget_for_device = lambda _status: {"liveCoreHotBytes": 65536}
        target._owned_activity_clock = lambda: target.activity_clock
        target.replay = fixture.sql_fixture.O.DurableReplayBuffer(destination / "state/replay.sqlite3", self.fixture.policy)
        target.paged_working_memory = fixture.sql_fixture.O.PagedWorkingMemory(destination / "state/working.sqlite3", self.fixture.policy)
        target.conversation = fixture.CONVERSATION.NeuralConversationLedger(destination / "conversation.sqlite3", "new-runtime")
        self.addCleanup(target.conversation.close)
        private = fixture.H.UltraNativeBrainHost(self.fixture.policy, destination.parent / "restored-native-pages", self.brain.brain_id,
            seed=7, cpu_hot_bytes=65536, envelopes={"metadata_budget_bytes": 2 * 1024 * 1024, "auxiliary_budget_bytes": 65536})
        self.addCleanup(private.close)
        root = private.build(lambda: self.fixture.source(private))
        helper = importlib.import_module(PACKAGE + ".ultra_private_restore")
        plan = helper.verified_restore_plan(brain_id=target.brain_id, engine_path=destination,
            config=target.config, pointer=pointer, native_identity=metadata["nativeIdentity"])
        arguments = []
        def construct(*args, **_kwargs):
            arguments.append(args[3]); return private, root
        with patch.object(helper, "construct_unpublished_brain_host", construct):
            host, restored = plan.construct_for(target)
        self.assertEqual(arguments, [self.brain.brain_id])
        self.assertEqual(host.native_identity_owner, self.brain.brain_id)
        target._ultra_native_host = host
        for name in fixture.H.MODULE_NAMES: setattr(target, name, getattr(restored, name))
        target.memory = restored.memory
        target.parameter_checksum = lambda: fixture.F.ultra_native_checksum(
            (*[getattr(target, name) for name in fixture.H.MODULE_NAMES], target.memory), reserve=self.fixture.policy.reserve_ram)
        owner = fixture.C.UltraCompleteState(target)
        self.addCleanup(owner.close)
        fixture.C.restore_complete_components(target, state, plan=plan, owner=owner)
        self.assertEqual(target.parameter_checksum(), self.brain.parameter_checksum())
        self.assertEqual(target._ultra_working_continuation.owner_id, "working:new-runtime")
        self.assertEqual(target._ultra_working_continuation.recent_spans, self.brain._ultra_working_continuation.recent_spans)
        self.assertEqual(target._ultra_runtime_identity_rebind, metadata["runtimeIdentityRebind"])
        plan.finish()

    def test_older_child_revision_without_exact_rebind_receipt_is_refused(self):
        metadata = json.loads((self.fixture.engine / "brain.json").read_text())
        first = fixture.C.component_pointer(metadata["mutable_state"], fixture.C.NEURAL_COMPONENT)
        second = fixture.C.component_pointer(metadata["substrate"]["persistence"], fixture.C.MEMORY_COMPONENT)
        with self.assertRaisesRegex(ValueError, "receipt"):
            I.validate_child_revision(metadata, parent_revision=first.revision + 1, neural=first, memory=second)
        source_pointer = fixture.C.validate_parent(metadata)[0]
        body = dict(metadata, brain_id="new-runtime")
        body["runtimeIdentityRebind"] = I.append_rebind({key: item for key, item in metadata.items() if key != "ultra_state"}, source_pointer, "new-runtime")
        with self.assertRaisesRegex(ValueError, "retained"):
            I.validate_child_revision(body, parent_revision=first.revision + 2, neural=first, memory=second)

    def test_suspended_native_cursor_rekeys_only_typed_runtime_owners_and_keeps_original_receipts(self):
        E = importlib.import_module(PACKAGE + ".execution_checkpoint")
        G = importlib.import_module(PACKAGE + ".generation_cursor")
        N = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")
        D = importlib.import_module(PACKAGE + ".parameter_diagnostics")
        O = importlib.import_module(PACKAGE + ".chat_tool_observation")
        C = importlib.import_module(PACKAGE + ".connected_execution")
        brain = self.brain
        brain.device = torch.device("cpu"); brain._attention_epoch = lambda: 0
        brain.save = lambda: self.owner.save_checkpoint()
        private = torch.Generator(device="cpu"); private.manual_seed(71)
        cursor = G.NativeGenerationCursor(torch.tensor([[1, 2]]), 2, None, None, [], private.get_state(),
            None, 2, 2, 4, {"context_capacity": 8}, {})
        cursor.ultra_activity = N.UltraGenerationActivity(brain.decoder)
        self.addCleanup(cursor.close)
        journal = D.ParameterDeltaJournal([(name, getattr(brain, name)) for name in D.ParameterDeltaJournal.scope["modules"]],
            directory=self.root / "diagnostics", reserve_ram=lambda _size: True,
            reserve_disk=self.fixture.policy.require_disk, resource_policy=self.fixture.policy)
        self.addCleanup(journal.close)
        text = "Do not rename user words brain-fixture or these source names"
        brain.messages = [{"id": "user-source", "role": "user", "content": text, "brainId": brain.brain_id,
            "created_at": "2026-01-01T00:00:00+00:00", "attention_epoch": 0}]
        inbox = O.ChatToolObservationInbox(brain.brain_id, "turn-1", lambda _size: True)
        self.addCleanup(inbox.close)
        action = "b" * 32
        inbox.register(action, {"kind": "tool", "toolId": "math.calculator", "action": "evaluate"})
        spawn_id = "d" * 32
        spawn = {"kind": "agent", "toolId": "agent.fork", "action": "spawn", "actionId": spawn_id,
                 "bestWorkDeferredResult": True, "arguments": {"objective": "Inspect the fixture"}}
        inbox.expected[spawn_id] = ("agent.fork", "spawn")
        inbox.awaiting.add(spawn_id)
        payload = '{"outputPresent":true,"output":4}'
        observation = {"format": O.FORMAT, "brainId": brain.brain_id, "turnId": "turn-1", "neuralActionId": action,
            "actionEventId": "fixture-event", "executionId": "fixture-execution", "toolId": "math.calculator",
            "action": "evaluate", "completedAt": "2026-01-01T00:00:00+00:00", "payloadJson": payload,
            "payloadSha256": R.hashlib.sha256(payload.encode()).hexdigest()}
        names = ("format", "brainId", "turnId", "neuralActionId", "actionEventId", "executionId", "toolId", "action", "completedAt", "payloadSha256")
        observation["observationId"] = R.hashlib.sha256("\0".join(observation[name] for name in names).encode()).hexdigest()
        self.assertTrue(inbox.offer(observation)["accepted"])
        context = {"turn_id": "turn-1", "input_sha256": R.hashlib.sha256(text.encode()).hexdigest(),
            "clean": text, "admitted_input": {"inputSha256": R.hashlib.sha256(text.encode()).hexdigest()},
            "observations": [{"observationId": observation["observationId"]}]}
        worker = {"brainId": brain.brain_id, "turnId": "turn-1", "lastStreamSequence": 0,
            "publishedText": "", "actions": [spawn], "inbox": inbox.suspension_state()}
        original = E.ExecutionCheckpointStore(self.fixture.engine, brain.brain_id, policy=self.fixture.policy).save(
            brain, context, cursor, phase="single-pass", worker_state=worker, journal=journal,
            continuation={"format": "omni-visible-chat-continuation", "version": 1})
        paused_parent = (self.fixture.engine / "brain.json").read_bytes()
        paused_selector = (self.fixture.engine / ".execution/active.json").read_bytes()
        paused_updated = brain.updated_at
        with self.assertRaisesRegex(fixture.C.UltraCompleteStateError, "cannot silently discard|retire its published cursor"):
            self.owner.save_checkpoint()
        self.assertEqual((self.fixture.engine / "brain.json").read_bytes(), paused_parent)
        self.assertEqual(brain.updated_at, paused_updated)
        agent = self.destination("new-native-agent")
        boundary = original["checkpointId"], "turn-1", spawn_id
        with self.assertRaisesRegex(ValueError, "selected pending Spawn"):
            R.stage_rebound_complete_parent(self.fixture.engine, agent, "new-native-agent", policy=self.fixture.policy,
                agent_fork=(boundary[0], boundary[1], "e" * 32))
        self.assertFalse(agent.exists())
        stage = R.stage_rebound_complete_parent(self.fixture.engine, agent, "new-native-agent", policy=self.fixture.policy,
            agent_fork=boundary)
        self.assertEqual((self.fixture.engine / "brain.json").read_bytes(), paused_parent)
        self.assertIsNone(E.ExecutionCheckpointStore(agent, "new-native-agent", policy=self.fixture.policy).current())
        self.assertFalse(any(row["path"].startswith(".execution/") for row in stage["files"]))
        committed = json.loads((agent / "brain.json").read_text())
        self.assertNotIn("ultra_execution", committed)
        parent = json.loads(paused_parent)
        self.assertEqual(committed["mutable_state"], parent["mutable_state"])
        self.assertEqual(committed["substrate"], parent["substrate"])
        self.assertEqual((self.fixture.engine / ".execution/active.json").read_bytes(), paused_selector)
        self.assertEqual(R.canonical(E.ExecutionCheckpointStore(self.fixture.engine, brain.brain_id,
            policy=self.fixture.policy).current()), R.canonical(original))
        destination = self.destination("new-suspended")
        result = R.stage_rebound_complete_parent(self.fixture.engine, destination, "new-suspended", policy=self.fixture.policy)
        current = E.ExecutionCheckpointStore(destination, "new-suspended", policy=self.fixture.policy).current()
        self.assertEqual(current["presentation"]["input"], text)
        self.assertNotEqual(current["bindingId"], original["bindingId"])
        self.assertEqual(current["neuralState"], original["neuralState"])
        C._verify_files(destination, current, require_supported=False)
        tree = R._encoded_map(current["payload"])
        self.assertEqual(R._encoded_map(tree["privateRngOwner"])["brainId"], "new-suspended")
        self.assertEqual(current["worker"]["inbox"]["brainId"], "new-suspended")
        next_id = current["worker"]["inbox"]["seen"][0]
        self.assertNotEqual(next_id, observation["observationId"])
        self.assertEqual(current["worker"]["inbox"]["pending"][0]["payloadJson"], payload)
        evidence = [row for row in result["files"] if row["path"].startswith("origin/ultra-runtime-identities/")]
        self.assertEqual(len(evidence), 1)
        proof = json.loads((destination / evidence[0]["path"]).read_text())
        self.assertEqual(R.canonical(proof["manifest"]), R.canonical(original))
        self.assertEqual(proof["manifestSha256"], R._digest(original))
        self.assertEqual(proof["manifest"]["worker"]["inbox"]["seen"], [observation["observationId"]])
        provenance = importlib.import_module(PACKAGE + ".ultra_identity_provenance")
        saved = json.loads((destination / "brain.json").read_text())
        self.assertEqual(saved[provenance.FIELD]["proofs"], [provenance.proof_reference(proof)])
        # A second runtime copy keeps the first original author proof and adds
        # one exact source proof; it does not walk/copy arbitrary origin files.
        ignored = destination / "origin/ultra-runtime-identities" / ("e" * 64 + ".json")
        ignored.write_text("unreferenced data is not an original-execution proof")
        third = self.destination("third-suspended")
        streamed = R.stage_rebound_complete_parent(destination, third, "third-suspended", policy=self.fixture.policy, stream_receipt=True)
        self.assertEqual(streamed["version"], 2); self.assertNotIn("files", streamed)
        descriptor = streamed["fileManifest"]
        lines = (third / descriptor["path"]).read_bytes()
        self.assertEqual(R.hashlib.sha256(lines).hexdigest(), descriptor["sha256"])
        inventory = [json.loads(line) for line in lines.splitlines()]
        self.assertEqual(len(inventory), descriptor["entries"])
        self.assertEqual([item["path"] for item in inventory], sorted(item["path"] for item in inventory))
        self.assertNotIn(descriptor["path"], [item["path"] for item in inventory])
        saved_third = json.loads((third / "brain.json").read_text())
        self.assertEqual(len(saved_third[provenance.FIELD]["proofs"]), 2)
        self.assertEqual((third / evidence[0]["path"]).read_bytes(), (destination / evidence[0]["path"]).read_bytes())
        self.assertFalse((third / "origin/ultra-runtime-identities" / ignored.name).exists())
        ledger = fixture.CONVERSATION.NeuralConversationLedger(destination / "conversation.sqlite3", "new-suspended")
        self.addCleanup(ledger.close)
        self.assertEqual(ledger.payload_by_id("message", "user-source"), brain.messages[0])


if __name__ == "__main__": unittest.main()
