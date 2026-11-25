"""Actual suspended-chat method boundaries, without a brain/model ctor.

Tiny real tensors/cursors exercise the imported resume method. The decoder
delivery and finalization endpoint are inert sentinels, explicitly not reply,
capsule authentication, training or Complete publication evidence.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
B = importlib.import_module("omni_core.brain")
C = importlib.import_module("omni_core.generation_cursor")
A = importlib.import_module("omni_core.native_action_protocol")
E = importlib.import_module("omni_core.ultra_execution_checkpoint")


def exact_receipt(step):
    return {"receiver": "native-exact-context-v1", "state": "admitted", "exactValues": True,
        "nativeDecodingUsed": True, "separateInputLane": True, "generationStep": step,
        "classification": "untrusted-source-time-values", "atomicSnapshot": False,
        "encodedBytes": 12, "requiredTokens": 12, "remainingTokens": 32,
        "snapshotSha256": "a" * 64, "encodingSha256": "b" * 64, "contextRevision": "c" * 64,
        "brainId": "native", "turnId": "turn", "requestId": "memory-request",
        "snapshotId": "snapshot", "neuralActionId": "d" * 32}


class UltraInheritedResumeBoundary(unittest.TestCase):
    def fixture(self, *, selected=(1, 2, 3, 4), replayed=(1, 2, 3, 5), exact=(), observations=()):
        brain = object.__new__(B.AdaptiveBrain)
        brain.config, brain.brain_id = SimpleNamespace(hardware_tier="ultra-workstation"), "native"
        brain.resource_policy, brain.device = SimpleNamespace(), torch.device("cpu")
        brain._activity_now = lambda: 0.
        brain._generation_activity_callback = lambda **_options: SimpleNamespace(suspension_state=lambda: {})
        brain._finish_chat_continuation = lambda context, **_options: ("inert-finalization-endpoint", context["generated"])
        brain.decoder = SimpleNamespace(last_generation_stop_reason="learned-boundary",
            last_generation_observations=list(observations), last_generation_exact_memory_context=list(exact),
            generate=lambda *_args, **_options: (torch.tensor([replayed]), [.2, .3]))
        ledger = A.NativeActionEmissionLedger("turn")
        prompt = torch.tensor([[1, 2]])
        private = torch.Generator(device="cpu").manual_seed(17)
        options = {"temperature": 1., "top_k": 1, "noise": 0., "seed": 17,
            "printable_only": True, "use_cache": False}
        cursor = C.NativeGenerationCursor(prompt, 2, None, None, [], private.get_state(), None,
            2, 2, 2, options, {})
        self.addCleanup(cursor.close)
        context = {"turn_id": "turn", "clean": "a", "input_sha256": hashlib.sha256(b"a").hexdigest(),
            "experience": {"idea_id": "actual-fixture-id"}, "recalled": [], "normalized_tools": [],
            "ponder_activity_vector": None, "ponder_activity_passes": 0, "prompt_ids": prompt,
            "candidates": [{"tensor": torch.tensor([selected])}], "selected_branch": 0, "generation_tokens": 2}
        continuation = {"format": "omni-visible-chat-continuation", "version": 1, "phase": "selected-replay",
            "ledger": ledger.suspension_state(), "organic": {}, "actionCue": torch.zeros(1, 1), "activity": {},
            "generationElapsedSeconds": 0., "streamedTokens": 0, "firstStreamTokens": 0, "streamElapsedSeconds": 0.}
        return brain, {"context": context, "cursor": cursor, "continuation": continuation,
            "privateRngOwner": E.private_rng_marker(brain.brain_id)}

    def test_actual_ultra_resume_admits_only_post_exact_memory_prefix_divergence(self):
        brain, payload = self.fixture(exact=[exact_receipt(1)])
        with patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG restore forbidden")):
            result, tensor = B.AdaptiveBrain.resume_chat(brain, payload)
        self.assertEqual(result, "inert-finalization-endpoint")
        self.assertTrue(torch.equal(tensor, torch.tensor([[1, 2, 3, 5]])))

    def test_actual_ultra_resume_keeps_earlier_prefix_strict(self):
        brain, payload = self.fixture(replayed=(1, 2, 9, 5), exact=[exact_receipt(1)])
        with self.assertRaisesRegex(RuntimeError, "selected-branch resume diverged"):
            B.AdaptiveBrain.resume_chat(brain, payload)

    def test_actual_ultra_resume_rejects_malformed_or_unused_exact_receipts(self):
        for changes in ({"nativeDecodingUsed": False}, {"generationStep": True},
                {"generationStep": 2}, {"contextRevision": "not-a-proof"}):
            with self.subTest(changes=changes):
                brain, payload = self.fixture(exact=[dict(exact_receipt(1), **changes)])
                with self.assertRaisesRegex(ValueError, "admitted native exact-memory"):
                    B.AdaptiveBrain.resume_chat(brain, payload)

    def test_actual_ultra_resume_without_any_new_observation_requires_full_equality(self):
        brain, payload = self.fixture()
        with self.assertRaisesRegex(RuntimeError, "selected-branch resume diverged"):
            B.AdaptiveBrain.resume_chat(brain, payload)


if __name__ == "__main__": unittest.main()
