"""Actual native Single idle capsule/parent CAS, no idle pass or model ctor.

The completed-pass metadata is an inert fixture boundary. This checks real
cursor ownership/persistence, not autonomous speech quality or application UX.
"""
from __future__ import annotations

import importlib
import json
import unittest
from unittest.mock import patch

import torch
import test_ultra_complete_state as fixture


P = fixture.PACKAGE
I = importlib.import_module(P + ".idle_speech")
G = importlib.import_module(P + ".generation_cursor")
R = importlib.import_module(P + ".ultra_native_cortical_runtime")


class CompleteIdleSpeechCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.brain, self.owner = self.case.brain, self.case.owner
        self.brain.device = torch.device("cpu")
        self.brain._attention_epoch = lambda: 0
        self.brain.save = lambda: self.owner.save_checkpoint()

    def cursor_and_continuation(self):
        generator = torch.Generator(device="cpu"); generator.manual_seed(71)
        cursor = G.NativeGenerationCursor(torch.tensor([[1, 2]]), 2, None, None, [], generator.get_state(),
            None, 2, 2, None, {"context_capacity": 8, "token_budget": None}, {})
        cursor.ultra_activity = R.UltraGenerationActivity(self.brain.decoder)
        self.addCleanup(cursor.close)
        checksum, trace = self.brain.parameter_checksum(), "b" * 32
        continuation = {"format": "omni-idle-speech-continuation", "version": 1, "brainId": self.brain.brain_id,
            "jobId": "a" * 32, "promptFree": True, "promptTokenCount": 0, "boundaryTokenIds": [1, 2],
            "source": {"idleCycleIndex": 0, "attentionEpoch": 0, "traceId": trace,
                "parameterChecksumBefore": checksum, "parameterChecksumAfter": checksum},
            "completion": {"trace": {"id": trace, "promptTokenCount": 0, "hiddenBehavioralPrompt": False,
                    "fixtureOnly": True, "actualIdleCognitionClaimed": False},
                "clockValue": 12.5, "previous": {"idleCycles": 0, "lastIdleCycleAt": 0.,
                    "lastActivityDecay": 0., "lastVisibleActionAt": 0.},
                "plasticityEvents": 0, "confidence": .5, "activeAssemblyIds": [], "afterimageId": ""},
            "sampling": {"temperature": .8, "topK": 0, "noise": 0., "seed": 71}}
        return cursor, continuation

    def test_actual_prompt_free_idle_cursor_and_native_component_bindings_commit_under_dedicated_metadata(self):
        cursor, continuation = self.cursor_and_continuation()
        Brain = importlib.import_module(P + ".brain").AdaptiveBrain
        with patch.object(Brain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG mutation")):
            record = I.save_idle_speech(self.brain, cursor, continuation)
        metadata = json.loads((self.case.engine / "brain.json").read_text())
        pointer, body = fixture.C.validate_parent(metadata, self.brain.brain_id)
        parent = self.owner.host_store.load(pointer, lazy=True)
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self.assertEqual(canonical(body["ultra_idle_speech"]), canonical(record))
        self.assertEqual(canonical(parent["metadata"]["ultra_idle_speech"]), canonical(record))
        self.assertNotIn("ultra_execution", metadata)
        self.assertEqual(canonical(record["binding"]["neural"]), canonical(metadata["mutable_state"]))
        self.assertEqual(canonical(record["binding"]["memory"]), canonical(metadata["substrate"]["persistence"]))
        self.assertIsNone(cursor.token_budget)
        self.assertEqual(metadata["files"]["idleSpeech"], "idle-speech/")
        self.assertEqual(canonical(self.brain.__dict__["_ultra_idle_speech_manifest"]), canonical(record))
        self.assertNotIn("_ultra_pending_idle_speech_publication", self.brain.__dict__)
        files = list(I.idle_speech_files(self.case.engine, record))
        self.assertTrue(files)
        self.assertTrue(all(name.startswith("idle-speech/") and (self.case.engine / name).is_file() for name in files))
        self.assertEqual(self.brain.messages, [])
        self.assertEqual(self.brain.traces, [])
        self.assertEqual(self.brain.conversation.summary()["totalEntries"], 0)
        # A normal save is not permission to discard this still-paused job.
        with self.assertRaisesRegex(ValueError, "paused idle speech"): self.owner.save_checkpoint()


if __name__ == "__main__": unittest.main()
