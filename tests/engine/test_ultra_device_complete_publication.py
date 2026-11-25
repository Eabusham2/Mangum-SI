"""Real four-family MPS checkpoint composition over constructor-free roots.

This calls the actual native suspension -> Complete.save -> Store -> brain.json
path. The inherited fixture forbids AdaptiveBrain/OmniDecoder construction; its
small declared policy readings are controlled inputs, not production RCC proof.
"""
from __future__ import annotations

import gc
import hashlib
import importlib
from unittest.mock import patch
import unittest

import torch

import test_ultra_complete_device as fixture


P = fixture.P
C = fixture.fixture.single.C
R = importlib.import_module(P + ".ultra_native_cortical_runtime")
W = importlib.import_module(P + ".ultra_working_continuation")
WS = importlib.import_module(P + ".ultra_working_state")
G = importlib.import_module(P + ".generation_cursor")
E = importlib.import_module(P + ".execution_checkpoint")
D = importlib.import_module(P + ".parameter_diagnostics")
JSON = importlib.import_module(P + ".persistence")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class CompletePublicationDeviceCases(unittest.TestCase):
    setUp = fixture.CompleteDeviceCases.setUp

    def placed(self):
        brain = self.case.fresh(self.case.root / "brain", "complete-gpu-publication", fixture.fixture.config(2))
        owner = C.owned_complete_state(brain)
        owner.save_checkpoint()
        metadata = JSON.read_json(brain.engine_path / "brain.json")
        pointer, _body = C.validate_parent(metadata)
        state = owner.host_store.load(pointer, lazy=True)
        brain.device, brain.device_backend = torch.device("cpu"), "cpu"
        brain._native_backend_residency = {}
        self.policy.execution_device = "mps"
        plan = fixture.R.verified_restore_plan(brain_id=brain.brain_id, engine_path=brain.engine_path,
            config=brain.config, pointer=pointer, native_identity=metadata["nativeIdentity"])
        plan.canonical_constructor_device(brain, torch.device("mps"), "mps")
        host, root = brain._ultra_native_host, brain._ultra_native_host.result.module
        with patch.object(fixture.R, "construct_unpublished_brain_host", return_value=(host, root)):
            plan.construct_for(brain)
        memory = fixture.S.UltraNeuralSubstrate.load(owner.memory_store, state["memory"], resources=host.resources.hooks(),
            growth_guard=brain._allow_substrate_growth, pool=host.pool,
            paged_cache_parent=brain._live_paging_cache_directory / "restored-memory", reserve_spill=host.resources.reserve_spill)
        plan.adopt_memory(host, memory); brain.memory = memory
        placement = plan.prepare_target_host(brain, state["activity"])
        plan.finish()
        self.addCleanup(placement.close)
        self.addCleanup(fixture.D.retire_restored_host_device, brain)
        return brain, owner, host, host._device_adapter

    def test_actual_four_gpu_source_families_co_commit_and_resume_native_cursor(self):
        brain, owner, host, adapter = self.placed()
        brain.save = lambda: owner.save_checkpoint()
        accepted = W.working_owner(brain)
        accepted.replace_recent((("original-episode", ((1, "a" * 64), (2, "b" * 64))),))
        region = brain.decoder._ultra_cortical_region
        with adapter.activity(), torch.no_grad():
            activity = R.UltraGenerationActivity(brain.decoder, invocation_id="complete-gpu-accepted")
            cortical = region.new_cursor(activity.invocation_id, 1, dtype=torch.float32, device=brain.device)
            history = R._Readouts(region, brain.decoder)
            value = adapter.allocator.from_cpu(torch.tensor([[.25, -.5]]), device=brain.device,
                purpose="actual four-family cortical source")
            step = region.step(cortical, value, token_index=0)
            try: history.append("g:0", step.output)
            finally: step.close()
            activity.sessions[region.owner_id] = R._Session(cortical, frontier=1, history=history)
            accepted.activity = activity
            generated = adapter.allocator.from_cpu(torch.tensor([[1, 2]], dtype=torch.long), device=brain.device,
                purpose="actual four-family pending frontier")
            cursor = G.NativeGenerationCursor(generated, 2, None, None, [], host.backend.private_rng_state(),
                None, 2, 2, None, {"context_capacity": 8, "token_budget": None}, {})
            self.addCleanup(cursor.close)
            cursor.ultra_activity = activity.fork()
        journal = D.ParameterDeltaJournal([(name, getattr(brain, name)) for name in D.ParameterDeltaJournal.scope["modules"]],
            directory=self.case.root / "diagnostics", reserve_ram=self.policy.reserve_ram,
            reserve_disk=self.policy.require_disk, resource_policy=self.policy)
        self.addCleanup(journal.close)
        text, turn = "inert source checkpoint", "four-families"
        sha = hashlib.sha256(text.encode()).hexdigest()
        context = {"turn_id": turn, "input_sha256": sha, "clean": text, "admitted_input": {"inputSha256": sha}}
        worker = {"brainId": brain.brain_id, "turnId": turn, "lastStreamSequence": 0, "publishedText": "", "actions": []}
        store = E.ExecutionCheckpointStore(brain.engine_path, brain.brain_id, policy=self.policy)
        real_windows, real_publish = fixture.D.enter_checkpoint_validation_windows, owner._publish
        captured, validated = [], []

        def windows(scopes, actual_brain, *boundaries):
            real_windows(scopes, actual_brain, *boundaries)
            self.assertIs(actual_brain, brain)
            self.assertEqual(len(boundaries), 4)
            captured[:] = boundaries

        def publish(metadata, validate, head, committed):
            window = adapter.allocator.current_command_window()
            self.assertIsNotNone(window)
            families = (captured[0].device_read, captured[1]._device_read,
                captured[2].device_read, captured[3]._source_family)
            self.assertTrue(all(family is not None for family in families))
            self.assertTrue(all(family.workspace._window is window for family in families))
            with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("new RAM callback at final four-family CAS")), \
                    patch.object(adapter.allocator, "_allocate", side_effect=AssertionError("new GPU allocation at final four-family CAS")):
                validate()
            validated.append(True)
            return real_publish(metadata, validate, head, committed)

        with patch.object(fixture.D, "enter_checkpoint_validation_windows", windows), patch.object(owner, "_publish", publish), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG mutation")):
            saved = store.save(brain, context, cursor, phase="single-pass", worker_state=worker,
                journal=journal, continuation={"format": "omni-visible-chat-continuation", "version": 1})
        self.assertEqual(validated, [True])
        metadata = JSON.read_json(brain.engine_path / "brain.json")
        pointer, body = C.validate_parent(metadata)
        state = owner.host_store.load(pointer, lazy=True)
        self.assertEqual(state["metadata"], body)
        # Runtime seals retain typed tuples in memory; persisted JSON is the
        # canonical wire identity, not Python list/tuple representation.
        self.assertEqual(C.canonical(metadata["ultra_execution"]), C.canonical(saved))
        self.assertEqual(C.canonical(store.current(saved["checkpointId"])), C.canonical(saved))
        self.assertEqual(saved["neuralState"]["neural"], state["binding"]["neural"])
        self.assertEqual(saved["neuralState"]["memory"], state["binding"]["memory"])
        self.assertEqual(saved["binding"]["coreSha256"], state["binding"]["parameterChecksum"])
        self.assertTrue(owner.last_receipt["hostActivity"])
        self.assertFalse(owner.last_receipt["wholeBrainCapabilityVerified"])
        staged = WS.StagedWorkingState(state["acceptedWorking"], resources=host.resources.hooks(), pager=None)
        try:
            session = staged.record["accepted"].state["sessions"][region.owner_id]
            self.assertEqual(session["nextIndex"], 1)
            self.assertEqual(session["states"]["V"]["activity"].device.type, "cpu")
            self.assertTrue(torch.equal(session["states"]["V"]["activity"], cortical.states["V"]["activity"].cpu()))
            self.assertEqual(session["history"]["keys"], {"g:0": 0})
        finally: staged.close()
        self.assertNotIn("_ultra_pending_execution_publication", brain.__dict__)
        self.assertFalse(adapter.allocator.storage_frozen(generated))
        self.assertIs(cursor.generated, generated)
        # Exercise the real reader selection, saved implementation/platform
        # seal, learned binding, native diagnostic baseline, and typed bind.
        # The private sampler state is CPU metadata, not an MPS Generator.
        brain.working_attention_pager = None
        brain.tokenizer = importlib.import_module(P + ".tokenizer").ByteTokenizer()
        with adapter.activity(), patch.object(self.policy, "require_device", side_effect=AssertionError("legacy device resume fallback")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG restore read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG restore mutation")):
            loaded, payload, resumed_reader = store.restore(brain, saved["checkpointId"])
        self.addCleanup(resumed_reader.close)
        restored_journal = payload["context"]["before_parameters"]
        self.addCleanup(restored_journal.close)
        resumed = payload["cursor"]
        self.assertEqual(C.canonical(loaded), C.canonical(saved))
        self.assertEqual(resumed.generated.device, brain.device)
        self.assertTrue(adapter.allocator.owns_storage(resumed.generated))
        self.assertTrue(torch.equal(resumed.generated.cpu(), generated.cpu()))
        self.assertEqual(resumed.rng_state.device.type, "cpu")
        self.assertTrue(torch.equal(resumed.rng_state, cursor.rng_state))
        restored_cortical = resumed.ultra_activity.sessions[region.owner_id].cursor
        self.assertEqual(restored_cortical.next_index, 1)
        with adapter.activity(), torch.no_grad():
            self.assertTrue(torch.equal(restored_cortical.states["V"]["activity"], cortical.states["V"]["activity"]))
            next_value = adapter.allocator.from_cpu(torch.tensor([[.5, -.25]]), device=brain.device,
                purpose="actual resumed native GPU continuation")
            advanced = region.step(restored_cortical, next_value, token_index=1)
            try:
                self.assertEqual(advanced.output.device, brain.device)
                self.assertTrue(adapter.allocator.owns_storage(advanced.output))
                self.assertEqual(restored_cortical.next_index, 2)
            finally: advanced.close()
        resumed_reader.close(); restored_journal.close()
        del loaded, payload, resumed, restored_cortical, next_value, advanced
        del value, generated, step, session, captured
        cursor.close()
        accepted.close()
        gc.collect(); torch.mps.synchronize(); adapter.retry_cleanup()


if __name__ == "__main__": unittest.main()
