"""Pre-tool boundary/control regressions; no complete checkpoint is faked.

Actual action ledgers, callback bodies and tiny packed operators execute.
The outbox tests exercise its local admission/publication state machine, not
an authenticated root CAS or generated reply; those require the separate real
native component producer. No full brain/decoder constructor is called.
"""
from __future__ import annotations

import copy
from contextlib import nullcontext
import hashlib
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import test_ultra_inherited_session_lifetime as lifetime


X = lifetime.X
A = importlib.import_module("omni_core.native_action_protocol")
B = importlib.import_module("omni_core.brain")
H = importlib.import_module("omni_core.ultra_temporal")
U = importlib.import_module("omni_core.ultra_torch")
M = importlib.import_module("omni_core.ultra_connections")
V = importlib.import_module("omni_core.ultra_connected_execution_files")
S = importlib.import_module("omni_core.ultra_state_store")


class _Token:
    def __init__(self, budget): self.budget, self.released = budget, False
    def release(self):
        if not self.released:
            if self.budget.release_callback is not None: self.budget.release_callback()
            self.released = True
            self.budget.live -= 1


class _Budget:
    def __init__(self): self.live, self.calls, self.callback, self.release_callback = 0, [], None, None
    def reserve(self, amount, purpose):
        self.calls.append((amount, purpose))
        if self.callback is not None: self.callback()
        self.live += 1
        return _Token(self)


class NativeEffectBoundary(unittest.TestCase):
    def fixture(self):
        root, brain, session = lifetime.NativeSessionLifetime.fixture(self)
        root.brain_id = "root"
        session.original_turn_id, session.root_turn_id = "original-turn", "root-turn"
        session.prior_action_ids, session.new_actions, session.aliases, session.source_actions = set(), set(), {}, {}
        session._effect_release_key = object()
        session.source_snapshot = SimpleNamespace(protocol_admission=nullcontext, closed=True)
        budget = _Budget()
        hooks = H.ResourceHooks(budget.reserve)
        root._ultra_native_host = SimpleNamespace(resources=SimpleNamespace(hooks=lambda: hooks))
        guard = patch.object(X, "actual_inherited_source", return_value=session.source)
        guard.start(); self.addCleanup(guard.stop)
        self.addCleanup(lambda: None if session.closed else session.close())
        ledger = A.NativeActionEmissionLedger(session.original_turn_id)
        action = ledger.register({"kind": "tool", "toolId": "system.clock", "action": "now",
            "arguments": {"brainId": "literal-user-operand"}}, step=0, phase="mid-generation")
        event = {"actionId": action["actionId"], "action": action}
        return root, brain, session, budget, ledger, event

    @staticmethod
    def mark_local_state_sealed(session, event):
        # Deliberately only a state-machine precondition, not a fake disk CAS.
        session.manifest = {"worker": {"actions": [copy.deepcopy(event["action"]) ]}}
        session._effect_manifest = X._digest(session.manifest)
        session._effect_sequences[event["actionId"]] = 1
        session._stream_sequence_floor = 1

    def test_tool_is_admitted_before_copy_and_not_published_without_sealed_frontier(self):
        _root, _brain, session, budget, _ledger, event = self.fixture()
        def reenter():
            self.assertTrue(session._effect_phase)
            with self.assertRaisesRegex(RuntimeError, "active|recursively"):
                session.close()
            with self.assertRaisesRegex(RuntimeError, "recursively"):
                session.outward_event("action", event)
        budget.callback = reenter
        mapped = session.outward_event("action", event)
        self.assertTrue(session.effect_is_deferred("action", event))
        self.assertTrue(session.effect_checkpoint_pending)
        self.assertEqual(budget.live, 1)
        self.assertEqual(mapped["action"]["arguments"], event["action"]["arguments"])
        delivered = []
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            session.release_checkpointed_effects(lambda *parts: delivered.append(parts))
        self.assertEqual(delivered, [])

    def test_only_exact_sealed_event_and_private_release_key_can_publish_same_effect(self):
        root, _brain, session, budget, _ledger, event = self.fixture()
        mapped = session.outward_event("action", event)
        self.mark_local_state_sealed(session, event)
        with self.assertRaisesRegex(ValueError, "exact"):
            session.release_effect_event(object(), "action", event)
        delivered = []
        def emit(kind, raw, key):
            self.assertFalse(session.effect_is_deferred(kind, raw))
            delivered.append(session.release_effect_event(key, kind, raw))
            with self.assertRaisesRegex(RuntimeError, "recursively"):
                session.outward_event(kind, raw)
        session.release_checkpointed_effects(emit)
        self.assertEqual(delivered, [mapped])
        self.assertEqual(mapped["actionId"], X._digest(["inherited-new-effect-1", root.brain_id,
            session.entry["id"], event["actionId"]])[:32])
        self.assertEqual(session.aliases[event["actionId"]]["rootBrainId"], root.brain_id)
        self.assertFalse(session.effect_checkpoint_pending)
        self.assertEqual(budget.live, 0)

    def test_marked_helper_uses_existing_pre_effect_outbox_not_an_unguarded_publish(self):
        _root, _brain, session, budget, ledger, _event = self.fixture()
        action = ledger.register({"kind": "agent", "toolId": "agent.fork", "action": "start",
            "arguments": {"backend": "helper", "objective": "Fixture"}}, step=0, phase="mid-generation")
        from omni_core.best_work_boundary import SelectedEffectBoundary
        SelectedEffectBoundary(action).check(action)
        event = {"actionId": action["actionId"], "action": action}
        mapped = session.outward_event("action", event)
        self.assertTrue(session.effect_is_deferred("action", event))
        self.assertTrue(mapped["action"]["bestWorkInlineResult"])
        self.assertEqual(budget.live, 1)
        self.mark_local_state_sealed(session, event)
        delivered = []
        session.release_checkpointed_effects(lambda kind, raw, key: delivered.append(session.release_effect_event(key, kind, raw)))
        self.assertEqual(delivered, [mapped])
        self.assertEqual(budget.live, 0)

    def test_deferred_spawn_release_requires_its_sealed_wait_and_only_issues_that_row(self):
        from omni_core.best_work_boundary import SelectedEffectBoundary, best_work_deferred_handoff_scope
        from omni_core.chat_tool_observation import ChatToolObservationInbox
        _root, _brain, session, budget, ledger, ordinary = self.fixture()
        session.outward_event("action", ordinary)
        action = ledger.register({"kind": "agent", "toolId": "agent.fork", "action": "spawn",
            "arguments": {"objective": "Fixture"}}, step=0, phase="mid-generation")
        with best_work_deferred_handoff_scope(True):
            SelectedEffectBoundary(action).check(action)
        identifier = action["actionId"]
        event = {"actionId": identifier, "action": action}
        mapped = session.outward_event("action", event)
        self.assertTrue(mapped["action"]["bestWorkDeferredResult"])
        self.assertTrue(session.effect_is_deferred("action", event))
        inbox = ChatToolObservationInbox("source", session.original_turn_id, lambda _: True)
        self.addCleanup(inbox.close)
        inbox.register(identifier, action)
        session.manifest = {"worker": {"actions": [ordinary["action"], action], "inbox": inbox.suspension_state()}}
        session._effect_manifest = X._digest(session.manifest)
        session._effect_sequences = {ordinary["actionId"]: 1, identifier: 2}
        session._stream_sequence_floor = 2
        delivered = []
        def emit(kind, raw, key):
            delivered.append(session.release_effect_event(key, kind, raw))
        with self.assertRaisesRegex(ValueError, "original sealed Spawn"):
            session.release_checkpointed_effects(emit, best_work_action_id=ordinary["actionId"])
        session.release_checkpointed_effects(emit, best_work_action_id=identifier)
        self.assertEqual(delivered, [mapped])
        self.assertEqual(list(session._effect_events), [ordinary["actionId"]])
        self.assertEqual(budget.live, 2)
        with self.assertRaisesRegex(ValueError, "original sealed Spawn"):
            session.release_checkpointed_effects(emit, best_work_action_id=identifier)
        session.release_checkpointed_effects(emit)
        self.assertEqual([row["actionId"] for row in delivered], [mapped["actionId"], session.action_id(ordinary["actionId"])])
        self.assertEqual(budget.live, 0)

    def test_quota_refusal_never_issues_alias_or_effect_and_keeps_phase_retryable(self):
        _root, _brain, session, budget, _ledger, event = self.fixture()
        def refused(): raise H.UltraTemporalPause("injected outbox quota refusal")
        budget.callback = refused
        with self.assertRaisesRegex(H.UltraTemporalPause, "quota"):
            session.outward_event("action", event)
        self.assertEqual(session.aliases, {})
        self.assertEqual(session.source_actions, {})
        self.assertFalse(session.effect_checkpoint_pending)
        self.assertFalse(session._effect_phase)
        self.assertEqual(budget.live, 0)

    def test_delivery_failure_retains_exact_event_instead_of_inventing_a_new_identity(self):
        _root, _brain, session, budget, _ledger, event = self.fixture()
        mapped = session.outward_event("action", event)
        self.mark_local_state_sealed(session, event)
        def failed_delivery(kind, raw, key):
            self.assertEqual(session.release_effect_event(key, kind, raw), mapped)
            raise OSError("injected transport uncertainty")
        with self.assertRaisesRegex(OSError, "uncertainty"):
            session.release_checkpointed_effects(failed_delivery)
        self.assertEqual(session._effect_events[event["actionId"]][1], event)
        self.assertEqual(budget.live, 1)
        self.assertEqual(session.action_id(event["actionId"]), mapped["actionId"])
        self.assertFalse(session._effect_releasing)

    def test_retirement_retry_does_not_release_tool_event_a_second_time(self):
        _root, _brain, session, budget, _ledger, event = self.fixture()
        session.outward_event("action", event)
        self.mark_local_state_sealed(session, event)
        delivered = []
        def bad_release(): raise OSError("injected outbox retirement failure")
        budget.release_callback = bad_release
        with self.assertRaisesRegex(OSError, "retirement"):
            session.release_checkpointed_effects(lambda kind, raw, key: delivered.append(session.release_effect_event(key, kind, raw)))
        self.assertEqual(len(delivered), 1)
        self.assertFalse(session.effect_checkpoint_pending)
        self.assertEqual(budget.live, 1)
        budget.release_callback = None
        session.close()
        self.assertEqual(budget.live, 0)
        self.assertEqual(len(delivered), 1)

    def test_inline_imagination_refuses_without_an_actual_selected_invocation(self):
        _root, _brain, session, budget, ledger, _event = self.fixture()
        action = ledger.register({"kind": "imagine", "arguments": {"modality": "image"}}, step=0, phase="mid-generation")
        with self.assertRaisesRegex((B.NeuralStateResourcePause, RuntimeError), "durable artifact|actual selected invocation"):
            session.outward_event("action", {"actionId": action["actionId"], "action": action})
        self.assertEqual(session.aliases, {})
        self.assertEqual(budget.calls, [])

    def test_selected_activity_mask_preserves_user_control_check_not_forced_effect_wait(self):
        _root, _brain, session, _budget, _ledger, event = self.fixture()
        session.outward_event("action", event)
        self.assertTrue(session.effect_suspension_requested)
        with session.finish_selected_activity_before_effect_checkpoint():
            self.assertTrue(session.effect_checkpoint_pending)
            self.assertFalse(session.effect_suspension_requested)
        self.assertTrue(session.effect_suspension_requested)

    def test_convenience_run_withholds_tool_and_requests_real_suspension_without_a_worker_bridge(self):
        _root, brain, session, _budget, _ledger, event = self.fixture()
        observed, delivered = [], []
        def inert_resume(_payload, **options):
            # Only the real wrapper/control contract executes. This sentinel
            # deliberately does not pretend to checkpoint or generate a reply.
            observed.append(options["suspension_check"]())
            options["stream_callback"]("action", event)
            observed.append(options["suspension_check"]())
            return "inert-wrapper-return"
        brain.resume_chat = inert_resume
        self.assertEqual(session.run(stream_callback=lambda *parts: delivered.append(parts)), "inert-wrapper-return")
        self.assertEqual(observed, [False, True])
        self.assertEqual(delivered, [])
        self.assertTrue(session.effect_checkpoint_pending)
        self.assertIsNone(session._effect_manifest)

    def test_actual_activity_callback_keeps_exact_directive_without_reselecting_after_resume(self):
        _root, brain, session, _budget, ledger, event = self.fixture()
        session.outward_event("action", event)
        matrix = M.UltraConnectionMatrix.from_values(8, 1, [0] * 8, [1] * 8)
        first = U.UltraTorchMatrixOwner("effect-language", matrix)
        second = U.UltraTorchMatrixOwner("effect-internal", matrix)
        self.addCleanup(first.close); self.addCleanup(second.close)
        brain.config = SimpleNamespace(hardware_tier="ultra-workstation", vocab_size=261)
        brain.decoder = SimpleNamespace(action_policy=U.UltraPackedLinear(first), internal_action_policy=U.UltraPackedLinear(second))
        brain._select_structured_actions = lambda *_args, **_kwargs: ({}, [])
        options = dict(schemas=[], input_text="", assembly_ids=[], organic_state={}, action_cue=torch.zeros(1, 1),
            ledger=ledger, seed=17)
        callback = B.AdaptiveBrain._generation_activity_callback(brain, **options)
        with self.assertRaises(B.NativeActivitySuspended): callback(torch.zeros(1, 1), 0, 0.)
        state = callback.suspension_state()
        self.assertEqual(state["nativeEffectDirective"], {"stop": False})
        restored = B.AdaptiveBrain._generation_activity_callback(brain, **options, continuation_state=state)
        def must_not_reselect(*_args, **_kwargs): raise AssertionError("activity was selected twice")
        brain._select_structured_actions = must_not_reselect
        self.assertEqual(restored(torch.ones(1, 1), 0, 0.), {"stop": False})
        self.assertNotIn("nativeEffectDirective", restored.suspension_state())

    def test_selected_spawn_wait_uses_normal_speech_rewind_not_pre_result_sample_resume(self):
        from omni_core.best_work_boundary import SelectedEffectBoundary, best_work_deferred_handoff_scope
        _root, brain, session, _budget, ledger, _event = self.fixture()
        action = ledger.register({"kind": "agent", "toolId": "agent.fork", "action": "spawn",
            "arguments": {"objective": "Fixture"}}, step=0, phase="mid-generation")
        selected = SelectedEffectBoundary(action)
        with best_work_deferred_handoff_scope(True):
            selected.check(action)
        session.outward_event("action", {"actionId": action["actionId"], "action": action})
        brain.config = SimpleNamespace(hardware_tier="ultra-workstation", vocab_size=261)
        brain.decoder = SimpleNamespace(action_policy=lambda hidden: hidden, internal_action_policy=lambda hidden: hidden)
        brain._select_structured_actions = lambda *_args, **_kwargs: ({}, [])
        callback = B.AdaptiveBrain._generation_activity_callback(brain, schemas=[], input_text="", assembly_ids=[],
            organic_state={}, action_cue=torch.zeros(1, 1), ledger=ledger, seed=17, selected_effect_boundary=selected)
        self.assertTrue(session.effect_checkpoint_pending)
        self.assertEqual(callback(torch.zeros(1, 1), 0, 0.), {"stop": False})
        self.assertEqual(callback.peek_best_work_wait(), action["actionId"])
        self.assertNotIn("nativeEffectDirective", callback.suspension_state())


class NativeEffectProof(unittest.TestCase):
    def fixture(self, proposal=None):
        ledger = A.NativeActionEmissionLedger("source-turn")
        action = ledger.register(proposal or {"kind": "tool", "toolId": "system.clock", "action": "now", "arguments": {}},
            step=0, phase="mid-generation")
        # Only closed scalar protocol metadata is encoded; no files/tensors,
        # model, parent state or successful CAS is simulated here.
        writer = lifetime.R.ExecutionStateWriter("unused-metadata-only")
        manifest = {"brainId": "source", "frontier": {"turnId": "source-turn"},
            "worker": {"actions": [action], "lastStreamSequence": 4, "inbox": {"receipts": {}}},
            "payload": writer.encode({"continuation": {"ledger": ledger.suspension_state()}})}
        pointer = S.StatePointer("brain-ultra-complete:" + hashlib.sha256(b"source").hexdigest(),
            "gen-" + "a" * 32, 1, "b" * 64).record()
        alias = {"sourceActionId": action["actionId"], "rootActionId": X.inherited_action_id("root", "c" * 64, action["actionId"]),
            "rootBrainId": "root", "rootTurnId": "root-turn", "rootExecutionId": "c" * 64}
        proof = {"format": "omni-ultra-connected-resume-source", "version": 3,
            "currentParent": {"format": "omni-ultra-complete-brain-state", "version": 1, "pointer": pointer, "metadataSha256": "d" * 64},
            "currentMetadataSha256": "e" * 64, "bindingId": "f" * 64, "actionAliases": [alias],
            "effectOutbox": [{"sourceActionId": action["actionId"], "streamSequence": 7}], "streamSequenceFloor": 8}
        return proof, manifest, {"worker": {"actions": []}}, action

    def test_v3_binds_exact_unresolved_raw_ledger_action_and_issued_sequence(self):
        proof, manifest, original, _action = self.fixture()
        V.validate_alias_receipts(proof, manifest, original, executing=True)
        self.assertEqual(lifetime.X._digest(proof), lifetime.X._digest(copy.deepcopy(proof)))

    def test_v3_rejects_unknown_duplicate_boolean_or_reused_stream_rows(self):
        proof, manifest, original, action = self.fixture()
        for change in (lambda p: p.update(effectOutbox=[]),
                lambda p: p["effectOutbox"].append(copy.deepcopy(p["effectOutbox"][0])),
                lambda p: p["effectOutbox"][0].update(streamSequence=True),
                lambda p: p["effectOutbox"][0].update(sourceActionId="0" * 32),
                lambda p: p.update(streamSequenceFloor=3)):
            with self.subTest(change=change):
                changed = copy.deepcopy(proof); change(changed)
                with self.assertRaises(ValueError): V.validate_alias_receipts(changed, manifest, original, executing=True)
        observed = copy.deepcopy(manifest)
        observed["worker"]["inbox"]["receipts"]["receipt"] = {"neuralActionId": action["actionId"]}
        with self.assertRaisesRegex(ValueError, "outbox"):
            V.validate_alias_receipts(proof, observed, original, executing=True)

    def test_terminal_ack_retires_row_but_keeps_preissued_stream_floor(self):
        proof, manifest, original, action = self.fixture()
        manifest["worker"]["inbox"]["receipts"]["receipt"] = {"neuralActionId": action["actionId"]}
        proof["effectOutbox"] = []
        V.validate_alias_receipts(proof, manifest, original, executing=True)
        _root, _brain, session = lifetime.NativeSessionLifetime.fixture(self)
        session._stream_sequence_floor = proof["streamSequenceFloor"]
        self.assertEqual(session.next_stream_sequence(manifest["worker"]["lastStreamSequence"] + 1), 9)

    def test_v4_helper_return_route_and_no_result_settlement_stay_bound_to_encoded_action(self):
        proof, manifest, original, action = self.fixture({"kind": "agent", "toolId": "agent.fork", "action": "start",
            "bestWorkInlineResult": True, "arguments": {"backend": "helper", "objective": "Fixture"}})
        proof.update(version=4, imaginationChoices=[], imaginationIntents=[])
        identifier = action["actionId"]
        saved_inbox = manifest["worker"]["inbox"]
        saved_inbox.update(expected={identifier: ["agent.fork", "start"]}, awaiting=[identifier])
        V.validate_alias_receipts(proof, manifest, original, executing=True)
        with self.assertRaisesRegex(ValueError, "outbox"):
            V.validate_alias_receipts({**proof, "effectOutbox": []}, manifest, original, executing=True)
        saved_inbox["awaiting"] = []
        proof["effectOutbox"] = []
        V.validate_alias_receipts(proof, manifest, original, executing=True)
        action["arguments"]["backend"] = "native"
        with self.assertRaisesRegex(ValueError, "encoded Best Work return route"):
            V.validate_alias_receipts(proof, manifest, original, executing=True)

    def test_v4_spawn_outbox_binds_deferred_marker_and_retires_on_settlement(self):
        self.assert_v4_fork_outbox("spawn", {"objective": "Fixture"})

    def test_v4_selected_candidate_receipt_cannot_change_neural_recipe(self):
        for recipe, other in (("practice", "nap"), ("nap", "practice")):
            with self.subTest(recipe=recipe):
                args = {"objective": "Fixture", "candidateKind": "neural", recipe: True}
                proof, manifest, original, action = self.fixture({"kind": "evolve", "toolId": "source.self-modify",
                    "action": "propose", "bestWorkInlineResult": True, "arguments": args})
                proof.update(version=4, imaginationChoices=[], imaginationIntents=[])
                V.validate_alias_receipts(proof, manifest, original, executing=True)
                action["arguments"] = {"objective": "Fixture", "candidateKind": "neural", other: True}
                with self.assertRaisesRegex(ValueError, "selected candidate recipe"):
                    V.validate_alias_receipts(proof, manifest, original, executing=True)

    def test_v4_start_outbox_binds_exact_batch_operands(self):
        self.assert_v4_fork_outbox("start", {"objective": "Fixture", "workers": 2, "bestWorkEnabled": False})

    def assert_v4_fork_outbox(self, operation, args):
        proof, manifest, original, action = self.fixture({"kind": "agent", "toolId": "agent.fork", "action": operation,
            "bestWorkDeferredResult": True, "arguments": args})
        identifier = action["actionId"]
        inbox = manifest["worker"]["inbox"]
        inbox.update(expected={identifier: ["agent.fork", operation]}, awaiting=[identifier])
        with self.assertRaisesRegex(ValueError, "sealed v4 outbox"):
            V.validate_alias_receipts(proof, manifest, original, executing=True)
        proof.update(version=4, imaginationChoices=[], imaginationIntents=[])
        V.validate_alias_receipts(proof, manifest, original, executing=True)
        action.pop("bestWorkDeferredResult")
        with self.assertRaisesRegex(ValueError, "encoded Best Work return route"):
            V.validate_alias_receipts(proof, manifest, original, executing=True)
        action["bestWorkDeferredResult"] = True
        if operation == "start":
            for key, value in {"workers": 3, "bestWorkEnabled": True, "objective": "Changed objective"}.items():
                with self.subTest(key=key):
                    original_args = action["arguments"]
                    action["arguments"] = {**original_args, key: value}
                    with self.assertRaisesRegex(ValueError, "selected Start operands"):
                        V.validate_alias_receipts(proof, manifest, original, executing=True)
                    action["arguments"] = original_args
        inbox["awaiting"] = []
        proof["effectOutbox"] = []
        V.validate_alias_receipts(proof, manifest, original, executing=True)

    def test_historical_v2_is_archival_not_unresolved_tool_dispatch_authority(self):
        proof, manifest, original, action = self.fixture()
        proof.update(version=2); proof.pop("effectOutbox"); proof.pop("streamSequenceFloor")
        V.validate_alias_receipts(proof, manifest, original)
        with self.assertRaisesRegex(ValueError, "v3 outbox"):
            V.validate_alias_receipts(proof, manifest, original, executing=True)
        manifest["worker"]["inbox"]["receipts"]["receipt"] = {"neuralActionId": action["actionId"]}
        V.validate_alias_receipts(proof, manifest, original, executing=True)

    def test_empty_v2_archive_without_inbox_keeps_file_only_stop_custody(self):
        proof, manifest, original, _action = self.fixture()
        proof.update(version=2, actionAliases=[]); proof.pop("effectOutbox"); proof.pop("streamSequenceFloor")
        manifest["worker"].update(actions=[], inbox=None)
        V.validate_alias_receipts(proof, manifest, original)
        V.validate_alias_receipts(proof, manifest, original, executing=True)


if __name__ == "__main__": unittest.main()
