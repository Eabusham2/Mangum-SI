"""Actual private cursor/codec/file custody, without a brain/model constructor.

The legacy binding below is a declared protocol fixture, not proof of a
complete learned-parent save. CompleteState's separate tiny native case owns
that parent boundary; these cases exercise the idle capsule itself.
"""
from __future__ import annotations

from contextlib import ExitStack
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from test_unbounded_generation import (PACKAGE, Host, model, brain_module, offload,
    paging, ledger_module, cursor_module, history_module)

idle = importlib.import_module(PACKAGE + ".idle_speech")
clock_module = importlib.import_module(PACKAGE + ".activity_clock")
codec = importlib.import_module(PACKAGE + ".execution_state_codec")


class IdleSpeechPublicationTests(unittest.TestCase):
    def setUp(self):
        self.scope = ExitStack()
        self.addCleanup(self.scope.close)
        self.scope.enter_context(patch.dict(os.environ, {}, clear=True))
        self.folder = self.scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-idle-capsule-"))
        self.root = Path(self.folder)
        self.scope.callback(self.retire_history)
        self.scope.enter_context(patch.object(model.OmniDecoder, "__init__", side_effect=AssertionError("decoder construction forbidden")))
        self.scope.enter_context(patch.object(brain_module.AdaptiveBrain, "__init__", side_effect=AssertionError("brain construction forbidden")))
        reading = offload.ResourceReading(32 * offload.GIB, 31 * offload.GIB,
            offload.MIB, 128 * offload.GIB, 100 * offload.GIB)
        self.ledger = ledger_module.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = offload.ResourcePolicy(self.root, reading_provider=lambda: reading,
            shared_resource_owner_id="idle-fixture", shared_storage_pool_bytes=offload.MIB, shared_ledger=self.ledger)
        self.pager = paging.WorkingAttentionPager(self.root / "pages", resource_policy=self.policy,
            resident_budget_bytes=4096, scratch_budget_bytes=offload.MIB, device_tile_budget_bytes=64)
        self.scope.callback(self.pager.close)
        self.decoder = Host(self.pager, eos_after=8)
        self.clock = clock_module.ActivityClock(100, paused=True, clock=lambda: 100)
        engine = self.root / "engine"
        engine.mkdir()
        self.brain = types.SimpleNamespace(brain_id="idle-fixture", engine_path=engine,
            config=types.SimpleNamespace(hardware_tier="personal"), decoder=self.decoder,
            resource_policy=self.policy, device=torch.device("cpu"),
            _owned_activity_clock=lambda: self.clock, _attention_epoch=lambda: 0)
        self.prompt = torch.tensor([[1, 260]], dtype=torch.long)
        with self.assertRaises(cursor_module.NativeGenerationSuspended) as paused:
            self.decoder.generate(self.prompt, use_cache=False, seed=12,
                suspension_check=lambda: self.decoder.calls >= 3)
        self.cursor = paused.exception.cursor
        self.scope.callback(self.drop_cursor)
        self.continuation = {"format": "omni-idle-speech-continuation", "version": 1,
            "brainId": self.brain.brain_id, "jobId": "c" * 32, "promptFree": True, "promptTokenCount": 0,
            "source": {"idleCycleIndex": 0, "attentionEpoch": 0, "traceId": "d" * 32,
                "parameterChecksumBefore": "a" * 64, "parameterChecksumAfter": "b" * 64},
            "completion": {"trace": {"id": "d" * 32, "promptTokenCount": 0, "hiddenBehavioralPrompt": False},
                "clockValue": 100., "previous": {"idleCycles": 0, "lastIdleCycleAt": 0., "lastActivityDecay": 0., "lastVisibleActionAt": 0.},
                "plasticityEvents": 0, "confidence": .8, "activeAssemblyIds": ["actual-id"], "afterimageId": ""},
            "sampling": {"temperature": .9, "topK": 40, "noise": 0., "seed": 12}, "boundaryTokenIds": [1, 260]}
        self.binding = {"mutableState": {"activeGeneration": "a" * 64, "contentSha256": "a" * 64},
            "substrate": {"activeGeneration": "b" * 64, "contentSha256": "b" * 64}, "parameterChecksum": "e" * 64}

    @staticmethod
    def retire_history():
        gc.collect()
        history_module.retry_generation_history_cleanup()

    def drop_cursor(self):
        if self.cursor is not None:
            self.cursor.close()
            self.cursor = None

    def publication(self):
        publication = idle.StandardIdleSpeechPublication(self.brain, self.cursor, self.continuation)
        def close():
            publication.active = False
            publication.close_sources()
        self.scope.callback(close)
        return publication

    def test_actual_cursor_and_codec_files_have_only_the_explicit_idle_source_and_none_limit(self):
        publication = self.publication()
        record = publication.bound_record(self.brain, self.binding)
        idle.validate_idle_speech_record(record, brain_id=self.brain.brain_id)
        selected = list(idle.idle_speech_files(self.brain.engine_path, record))
        self.assertEqual(len(selected), len(record["files"]) + 1)
        self.assertTrue(all(path.startswith("idle-speech/" + "c" * 32 + "/") for path in selected))
        descriptor = self.brain.engine_path / selected[0]
        self.assertEqual(json.loads(descriptor.read_text()), record)
        self.assertIn(hashlib.sha256(descriptor.read_bytes()).hexdigest(), descriptor.name)
        self.assertNotIn("turnId", record)
        self.assertNotIn("inputReceipt", record)
        self.assertTrue(record["promptFree"])
        self.assertEqual(record["promptTokenCount"], 0)
        reader = codec.ExecutionStateReader(publication.directory, record["files"], pager=self.pager,
            device="cpu", policy=self.policy)
        self.scope.callback(reader.close)
        payload = reader.decode(record["payload"])
        self.assertIsNone(payload["cursor"].token_budget)
        self.assertEqual(payload["continuation"], self.continuation)
        self.assertEqual(payload["activityClock"], self.clock.snapshot())
        self.assertTrue(torch.equal(payload["cursor"].generated, self.cursor.generated))
        self.assertEqual(payload["cursor"].options, self.cursor.options)

    def test_pre_admission_raw_cursor_mutation_refuses_and_preserves_the_failed_attempt(self):
        reserve = self.policy.reserve_ram
        def mutate(size, purpose):
            lease = reserve(size, purpose)
            if purpose == "idle speech exact source/file validation": self.cursor.generated[0, -1] = 69
            return lease
        with patch.object(self.policy, "reserve_ram", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "source changed during read admission"):
                idle.StandardIdleSpeechPublication(self.brain, self.cursor, self.continuation)
        attempts = list((self.brain.engine_path / "idle-speech" / self.continuation["jobId"]).iterdir())
        self.assertEqual(len(attempts), 1)
        self.assertTrue(attempts[0].is_dir())

    def test_late_raw_cursor_mutation_cannot_become_a_committed_descriptor(self):
        publication = self.publication()
        record = publication.bound_record(self.brain, self.binding)
        self.cursor.generated[0, -1] = 70
        with self.assertRaisesRegex(ValueError, "source changed"):
            publication.validate()

    def test_late_file_mutation_cannot_become_a_committed_descriptor(self):
        publication = self.publication()
        record = publication.bound_record(self.brain, self.binding)
        path = publication.directory / next(iter(record["files"]))
        with path.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            value = stream.read(1)
            stream.seek(-1, os.SEEK_END)
            stream.write(bytes([value[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "idle speech exact file changed"): publication.validate()
        self.assertFalse((self.brain.engine_path / "brain.json").exists())

    def test_closed_record_and_guard_do_not_accept_a_fake_human_or_serialized_completion_permission(self):
        publication = self.publication()
        record = publication.bound_record(self.brain, self.binding)
        self.brain._idle_speech_manifest = record
        with self.assertRaisesRegex(ValueError, "paused idle speech"):
            idle.guard_complete_idle_speech(self.brain)
        self.brain._idle_speech_completion = {"active": True, "jobId": record["jobId"]}
        with self.assertRaisesRegex(ValueError, "paused idle speech"):
            idle.guard_complete_idle_speech(self.brain)
        self.brain.__dict__.pop("_idle_speech_completion")
        idle.guard_complete_idle_speech(self.brain, pending=publication)
        for changed in ({**record, "turnId": "not-a-human-turn"}, {**record, "promptFree": False},
                {**record, "promptTokenCount": 2}, {**record, "bindingId": "f" * 64}):
            with self.assertRaises(ValueError): idle.validate_idle_speech_record(changed)


if __name__ == "__main__":
    unittest.main()
