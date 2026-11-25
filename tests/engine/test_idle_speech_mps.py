"""Actual tiny native MPS idle capsule/parent/readback, no model constructors.

The idle cognition source is an explicit inert boundary, not a claimed idle
pass or language-quality proof. Real native owners, allocator, Store2 parent,
cursor activity, selected-file reader and next cortical GPU step are exercised.
"""
import importlib
from unittest.mock import patch
import unittest

import torch
import test_ultra_device_complete_publication as F


I = importlib.import_module(F.P + ".idle_speech")
CLOCK = importlib.import_module(F.P + ".activity_clock")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class NativeIdleDeviceCases(unittest.TestCase):
    setUp = F.CompletePublicationDeviceCases.setUp
    placed = F.CompletePublicationDeviceCases.placed

    def test_actual_idle_native_parent_and_selected_gpu_source_restore_without_chat_substitution(self):
        brain, owner, host, adapter = self.placed()
        brain.save = lambda: owner.save_checkpoint()
        brain.working_attention_pager = None
        brain._attention_epoch = lambda: 0
        clock = CLOCK.ActivityClock(12.5, paused=True, clock=lambda: 100)
        brain._owned_activity_clock = lambda: clock
        region = brain.decoder._ultra_cortical_region
        with adapter.activity(), torch.no_grad():
            activity = F.R.UltraGenerationActivity(brain.decoder, invocation_id="idle-native-gpu")
            cortical = region.new_cursor(activity.invocation_id, 1, dtype=torch.float32, device=brain.device)
            history = F.R._Readouts(region, brain.decoder)
            value = adapter.allocator.from_cpu(torch.tensor([[.25, -.5]]), device=brain.device, purpose="actual idle cortical source")
            step = region.step(cortical, value, token_index=0)
            try: history.append("g:0", step.output)
            finally: step.close()
            activity.sessions[region.owner_id] = F.R._Session(cortical, frontier=1, history=history)
            generated = adapter.allocator.from_cpu(torch.tensor([[1, 2]], dtype=torch.long), device=brain.device,
                purpose="actual prompt-free idle boundary")
            cursor = F.G.NativeGenerationCursor(generated, 2, None, None, [], host.backend.private_rng_state(),
                None, 2, 2, None, {"context_capacity": 8, "token_budget": None}, {})
            cursor.ultra_activity = activity
        self.addCleanup(cursor.close)
        checksum = brain.parameter_checksum()
        continuation = {"format": "omni-idle-speech-continuation", "version": 1, "brainId": brain.brain_id,
            "jobId": "a" * 32, "promptFree": True, "promptTokenCount": 0, "boundaryTokenIds": [1, 2],
            "source": {"idleCycleIndex": 0, "attentionEpoch": 0, "traceId": "b" * 32,
                "parameterChecksumBefore": checksum, "parameterChecksumAfter": checksum},
            "completion": {"trace": {"id": "b" * 32, "promptTokenCount": 0, "hiddenBehavioralPrompt": False,
                    "fixtureOnly": True, "actualIdleCognitionClaimed": False},
                "clockValue": 12.5, "previous": {"idleCycles": 0, "lastIdleCycleAt": 0., "lastActivityDecay": 0., "lastVisibleActionAt": 0.},
                "plasticityEvents": 0, "confidence": .5, "activeAssemblyIds": [], "afterimageId": ""},
            "sampling": {"temperature": .8, "topK": 0, "noise": 0., "seed": 71}}
        # The actual worker calls idle_cycle inside native_activity_call.
        # Carry that same real allocator scope through source preparation.
        with adapter.activity(), patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG mutation")):
            record = I.save_idle_speech(brain, cursor, continuation)
            source = I.IdleSpeechRestoreSource(brain, record)
            try:
                restored, continuation2 = source.decode()
                self.assertEqual(continuation2, continuation)
                self.assertEqual(restored.generated.device, brain.device)
                self.assertEqual(restored.rng_state.device.type, "cpu")
                self.assertTrue(adapter.allocator.owns_storage(restored.generated))
                self.assertIsNone(restored.token_budget)
                with torch.no_grad():
                    saved = restored.ultra_activity.sessions[region.owner_id].cursor
                    self.assertEqual(saved.next_index, 1)
                    self.assertEqual(saved.states["V"]["activity"].device.type, "mps")
                    next_input = adapter.allocator.from_cpu(torch.ones(1, 2), device=brain.device, purpose="resumed idle cortical input")
                    receipt = region.step(saved, next_input, token_index=1)
                    receipt.close()
                    self.assertEqual(saved.next_index, 2)
                self.assertNotIn("ultra_execution", F.JSON.read_json(brain.engine_path / "brain.json"))
                self.assertEqual(brain.messages, [])
                self.assertEqual(brain.traces, [])
                restored.close()
            finally: source.close()

