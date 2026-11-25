"""Actual inbox/callback protocol; inert arithmetic markers, no model ctor."""
from contextlib import nullcontext
import copy
import hashlib
import importlib
import json
from types import SimpleNamespace
import unittest
import uuid

from .test_ultra_torch_cortex import PACKAGE, torch

T = importlib.import_module(PACKAGE + ".ultra_tool_timing")
O = importlib.import_module(PACKAGE + ".chat_tool_observation")
B = importlib.import_module(PACKAGE + ".brain")
I = importlib.import_module(PACKAGE + ".ultra_inherited_tool_timing")


def observation(*, timed=True, output="actual result"):
    execution = str(uuid.uuid4())
    value = {"format": O.FORMAT, "brainId": "brain", "turnId": "turn", "neuralActionId": "a" * 32,
        "actionEventId": "event", "executionId": execution, "toolId": "fixture.digital", "action": "observe",
        "completedAt": "1990-01-01T00:00:00Z", "payloadJson": json.dumps({"output": output, "outputPresent": True},
            sort_keys=True, ensure_ascii=False, separators=(",", ":"))}
    value["payloadSha256"] = hashlib.sha256(value["payloadJson"].encode()).hexdigest()
    parts = [value[name] for name in ("format", "brainId", "turnId", "neuralActionId", "actionEventId",
        "executionId", "toolId", "action", "completedAt", "payloadSha256")]
    if timed:
        value["ultraTiming"] = {"format": T.FORMAT, "version": 1, "brainId": "brain", "executionId": execution,
            "clockId": "11111111-1111-4111-8111-111111111111", "dispatchMicros": 1000,
            "completedMicros": 5_001_000, "elapsedMicros": 5_000_000}
        parts.append(T.tool_timing_canonical(value["ultraTiming"]))
    value["observationId"] = hashlib.sha256("\0".join(parts).encode()).hexdigest()
    return value


class UltraToolTimingTests(unittest.TestCase):
    def inbox(self):
        inbox = O.ChatToolObservationInbox("brain", "turn", lambda _size: True)
        inbox.register("a" * 32, {"kind": "tool", "toolId": "fixture.digital", "action": "observe"})
        self.addCleanup(inbox.close)
        return inbox

    def test_optional_interval_is_bound_and_survives_actual_pending_and_consumed_suspension(self):
        value, inbox = observation(output={"spatialObservation": {"frame": "fixture-app", "position": [.1, .2, 0., 0.]}}), self.inbox()
        self.assertTrue(inbox.offer(value)["accepted"])
        state = inbox.suspension_state()
        restored = O.ChatToolObservationInbox.from_suspension_state(state, "brain", "turn", lambda _size: True)
        self.addCleanup(restored.close)
        retained = restored.drain()[0]
        self.assertEqual(retained["ultraTiming"], value["ultraTiming"])
        self.assertEqual(retained.observed_spatial[0], "fixture-app")
        retained.release()
        consumed = restored.suspension_state()
        copied = O.ChatToolObservationInbox.from_suspension_state(consumed, "brain", "turn", lambda _size: True)
        self.addCleanup(copied.close)
        self.assertTrue(copied.offer(value)["duplicate"])
        corrupt = copy.deepcopy(value); corrupt["ultraTiming"]["elapsedMicros"] += 1
        with self.assertRaises(ValueError): self.inbox().offer(corrupt)

    def brain(self, tier):
        calls, chunks = [], []
        def vector(text):
            chunks.append(text)
            return torch.full((1, 4), float(len(text)))
        def liquid(cue, *, state, elapsed):
            calls.append(elapsed)
            return state + cue, {"retention": torch.full((1, 1), .5)}
        brain = SimpleNamespace(brain_id="brain", config=SimpleNamespace(hardware_tier=tier, liquid_dynamics=True),
            liquid_state=torch.zeros((1, 4)), memory=SimpleNamespace(vector_for_text=vector), liquid=liquid,
            idea_adapter=lambda value: value, _idea_model_vector=lambda value: value,
            resource_policy=SimpleNamespace(reserve_ram=lambda *_args: nullcontext()))
        return brain, calls, chunks

    def test_actual_callback_keeps_every_chunk_as_internal_work_and_applies_physical_time_once(self):
        value, inbox = observation(output="actual " * 6500), self.inbox()
        inbox.offer(value)
        brain, calls, chunks = self.brain("ultra-workstation")
        callback = B.AdaptiveBrain._generation_observation_callback(brain, inbox)
        result = callback(torch.zeros((1, 4)), 0)
        self.assertEqual("".join(chunks), value["payloadJson"])
        self.assertGreater(len(chunks), 1)
        self.assertEqual(calls, [1.] * len(chunks) + [5.])
        receipt = result["observationBindings"][0]
        self.assertEqual(receipt["ultraTiming"], value["ultraTiming"])
        self.assertEqual(receipt["ultraTimeDomains"], {"externalElapsedMicros": 5_000_000,
            "internalEncodingSteps": len(chunks), "encodingCyclesArePhysicalSeconds": False})

    def test_ordinary_callback_retains_its_original_fixed_cycle_path_and_wire_schema(self):
        value, inbox = observation(timed=False, output="actual " * 6500), self.inbox()
        inbox.offer(value)
        brain, calls, chunks = self.brain("personal")
        result = B.AdaptiveBrain._generation_observation_callback(brain, inbox)(torch.zeros((1, 4)), 0)
        self.assertEqual(calls, [1.] * len(chunks))
        self.assertNotIn("ultraTiming", result["observationBindings"][0])
        self.assertNotIn("ultraTimeDomains", result["observationBindings"][0])

    def test_ultra_missing_or_counterfeit_timing_refuses_before_any_liquid_activity(self):
        value, inbox = observation(timed=False), self.inbox()
        inbox.offer(value)
        brain, calls, _chunks = self.brain("ultra-workstation")
        with self.assertRaises(ValueError): B.AdaptiveBrain._generation_observation_callback(brain, inbox)(None, 0)
        self.assertEqual(calls, [])

    def test_foreign_receipt_is_not_reauthored_or_authorized_by_boolean_callback_or_serialized_claim(self):
        value = observation()
        value["ultraTiming"]["brainId"] = "original-root"
        value["observationId"] = I.observation_identity(value)
        original = copy.deepcopy(value["ultraTiming"])
        with self.assertRaises(I.UltraInheritedTimingAuthorityUnavailable):
            I.validate_observation_timing(value, brain_id="brain", turn_id="turn")
        for authority in (True, lambda *_args, **_kwargs: ("original-root", value["executionId"]),
                {"originalAuthor": "original-root"}):
            with self.assertRaises(ValueError):
                I.validate_observation_timing(value, brain_id="brain", turn_id="turn", authority=authority)
        self.assertEqual(value["ultraTiming"], original)
        with self.assertRaises(ValueError): self.inbox().offer(value)


if __name__ == "__main__": unittest.main()
