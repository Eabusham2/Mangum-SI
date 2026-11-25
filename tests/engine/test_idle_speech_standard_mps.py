"""Actual ordinary MPS sampler/cursor/source transfers under ResourcePolicy.

Controlled logits and declared legacy generation pointers are not a full brain
or learned parent. Device/RAM admission uses the real existing policy/manager,
not Ultra grants or a fake GPU executor.
"""
import gc
import hashlib
import importlib
from unittest.mock import patch
import unittest

import torch
import test_idle_speech_lifecycle as lifecycle
from test_unbounded_generation import PACKAGE, offload, history_module


DEVICE = importlib.import_module(PACKAGE + ".device_resources")
SOURCE = importlib.import_module(PACKAGE + ".idle_device_source")
idle = lifecycle.idle


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class StandardIdleMpsCases(unittest.TestCase):
    drop_cursor = lifecycle.IdleSpeechLifecycleTests.drop_cursor
    close_session = lifecycle.IdleSpeechLifecycleTests.close_session
    publish_parent = lifecycle.IdleSpeechLifecycleTests.publish_parent
    session = lifecycle.IdleSpeechLifecycleTests.session

    def setUp(self):
        lifecycle.IdleSpeechLifecycleTests.setUp(self)
        self.brain.device = torch.device("mps")
        self.policy.execution_device = "mps"
        self.policy.device_resources = DEVICE.DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=self.policy)

    @staticmethod
    def retire_history():
        gc.collect()
        torch.mps.synchronize()
        history_module.retry_generation_history_cleanup()

    def test_actual_mps_idle_sampler_pauses_cold_decodes_and_completes_without_length_cap_or_replay(self):
        self.decoder.eos_after = 520
        session = self.session()
        result = session.advance(lambda: self.decoder.calls >= 3)
        self.assertTrue(result["idleSpeech"]["durable"])
        self.assertEqual(session.cursor.generated.device.type, "mps")
        self.assertEqual(self.decoder.calls, 3)
        session.close()
        completed = idle.resume_idle_speech(self.brain, preempted=lambda: False)
        self.assertTrue(completed["ran"])
        self.assertEqual(completed["trace"]["idleSpeech"]["generatedTokens"], 521)
        self.assertEqual(self.decoder.calls, 521)
        self.assertEqual(completed["actions"][0]["arguments"]["message"], "A" * 520)
        self.assertEqual(len(self.brain.events.recent()), 1)

    def test_actual_shaped_and_strided_gpu_source_hashes_use_prepaid_window_and_fence_callback_writes(self):
        base = torch.arange(64, dtype=torch.float32, device="mps").reshape(4, 4, 4)
        generated = torch.tensor([[1, 260, 68, 69]], dtype=torch.int64, device="mps")
        leaves = ((("generated",), generated), (("cache", "key"), base[:2]),
            (("cache", "value"), base.transpose(0, 1)), (("cortical", "activity"), base[1:, 1::2, 1:]))
        expected = {path: hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for path, value in leaves}
        source = SOURCE.StandardIdleDeviceSource(self.policy, leaves, self.brain.device)
        try:
            with source.read_scope(), patch.object(self.policy, "reserve_ram", side_effect=AssertionError("late read admission")), \
                    patch.object(self.policy, "require_device", side_effect=AssertionError("late device admission")):
                for path, value in leaves: self.assertEqual(source.digest(value), expected[path])
            with self.assertRaisesRegex(RuntimeError, "read-only"):
                base.data.add_(1)
            with source.read_scope(): self.assertEqual(source.digest(leaves[1][1]), expected[("cache", "key")])
        finally: source.close()
        reserve = self.policy.reserve_ram
        def mutate(size, purpose):
            if purpose == "ordinary idle bounded exact GPU source window": base.data.add_(1)
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=mutate), self.assertRaisesRegex(RuntimeError, "read-only"):
            SOURCE.StandardIdleDeviceSource(self.policy, leaves, self.brain.device)
        self.assertTrue(torch.equal(base.cpu(), torch.arange(64, dtype=torch.float32).reshape(4, 4, 4)))

    def test_device_source_quota_refusal_retains_live_exact_cursor_until_admission_then_resumes(self):
        self.decoder.eos_after = 8
        session, reserve = self.session(), self.policy.reserve_ram
        def refuse(size, purpose):
            if purpose == "ordinary idle bounded exact GPU source window":
                raise offload.NeuralStateResourcePause("actual source window refused", {"paused": True, "recoverable": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=refuse):
            result = session.advance(lambda: self.decoder.calls >= 3)
        self.assertFalse(result["idleSpeech"]["durable"])
        self.assertIsNotNone(session.cursor)
        self.assertEqual(session.cursor.generated.device.type, "mps")
        self.assertEqual(self.decoder.calls, 3)
        self.assertEqual(self.brain.messages, [])
        self.assertTrue(session.advance(lambda: False)["ran"])
        self.assertEqual(self.decoder.calls, 9)
        self.assertEqual(len(self.brain.messages), 1)

