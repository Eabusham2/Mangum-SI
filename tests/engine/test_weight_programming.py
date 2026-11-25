"""Component contracts only: no brain construction/load/train/quiz/provider.

Native sampler, canonical checkpoint and custody qualification are mocked at
their existing seams. These tests do not qualify real-brain unlearning.
"""
import ast
import hashlib
import inspect
import json
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from omni_core import fresh_attention as A
from omni_core import weight_programming as W
from omni_core.basic_router_batch import BasicRouterBatch
from omni_core.basic_connected_activity import BasicConnectedActivityBatch
from omni_core.mcp_sampling import NativeSamplingCancelled, private_sampling_activity


SHA = "a" * 64


def fixture(*, cleared=False):
    memory = SimpleNamespace(attention_legacy_raw_active=False,
        attention_active_neuron_ids=set(), attention_recalled_assembly_ids=set(), attention_eligible_synapse_ids=set(),
        release_paged_recall_scratch=Mock())
    router = SimpleNamespace(population=SimpleNamespace(membrane=torch.zeros(3), spike_count=torch.zeros(3)),
        synapses=SimpleNamespace(pre_trace=torch.zeros(3), post_trace=torch.zeros(3)))
    return SimpleNamespace(brain_id="private-component", parameter_checksum=Mock(return_value=SHA),
        current_context={"tokenCount": 0 if cleared else 7}, recent_token_context=[] if cleared else [3, 4],
        fresh_attention_boundary={"operationId": "before-check", "epoch": 1} if cleared else None,
        working_memory=[], workspace_items=[], memory=memory, router=router, liquid_state=torch.zeros((1, 3)),
        memory_lifecycle=SimpleNamespace(afterimage_items=[], active_focus=[]), _connected_regions=None,
        _fresh_attention_paged_clear_pending=False, paged_working_memory=SimpleNamespace(count=Mock(return_value=0)))


def sample_result(brain, request, **_kwargs):
    return {"brainId": brain.brain_id, "requestId": request.request_id, "inputSha256": request.input_sha256,
        "privateWorkspace": True, "parametersMutated": False, "model": "OmniCortex/" + brain.brain_id,
        "content": {"type": "text", "text": '{"recalled":false,"answer":""}'}}


def commit_clear(brain, request_id):
    brain.current_context = {"tokenCount": 0}
    brain.recent_token_context = []
    brain.fresh_attention_boundary = {"operationId": request_id, "epoch": 2}
    return {"brainId": brain.brain_id, "committed": True, "parameterChecksum": SHA,
        "rawPriorDialogueEligible": False, "pagedCleanupPending": False, "boundary": brain.fresh_attention_boundary}


class NativeProgrammingComponentTests(unittest.TestCase):
    def test_verify_prompt_is_byte_identical_to_shared_builder(self):
        source = (Path(__file__).resolve().parents[2] / "src/shared/nativeUnlearning.ts").read_text()
        line = next(line for line in source.splitlines() if line.strip().startswith("return 'Privately attempt"))
        expected = line.split("return '", 1)[1].rsplit("' + topic;", 1)[0].replace("\\n", "\n")
        self.assertEqual(W.build_recall_check_prompt("orchid"), expected + "orchid")

    def test_private_step_uses_only_explicit_task_and_actual_sampler_hashes(self):
        brain = fixture()
        params = {"brainId": brain.brain_id, "requestId": "scoped-task", "stage": "investigate", "prompt": "inspect the exact page"}
        with patch.object(W, "sample_native_mcp", side_effect=sample_result) as sample:
            result = W.native_weight_program_step(brain, params)
        args, kwargs = sample.call_args
        self.assertIs(args[0], brain)
        self.assertEqual(args[1].messages, (("user", params["prompt"]),))
        self.assertEqual(args[1].turn_id, "")
        self.assertTrue(kwargs["fresh_activity"])
        self.assertEqual(result["promptSha256"], hashlib.sha256(params["prompt"].encode()).hexdigest())
        self.assertEqual(result["responseSha256"], hashlib.sha256(result["response"].encode()).hexdigest())
        self.assertEqual(result["parameterChecksumBefore"], result["parameterChecksumAfter"])
        self.assertFalse(result["learningPerformed"])
        self.assertFalse(result["contextRetained"])
        self.assertEqual(result["modelSource"], "same-brain")
        self.assertEqual(brain.recent_token_context, [3, 4])

    def test_verify_accepts_topic_only_not_prompt_transcript_or_deleted_facts(self):
        brain = fixture(cleared=True)
        params = {"brainId": brain.brain_id, "requestId": "verify-one", "stage": "verify", "topic": "orchid"}
        with patch.object(W, "sample_native_mcp", side_effect=sample_result) as sample:
            W.native_weight_program_step(brain, params)
            self.assertEqual(sample.call_args.args[1].messages, (("user", W.build_recall_check_prompt("orchid")),))
            for field in ("prompt", "transcript", "target", "messages", "includeContext", "trustedBackendExtensions"):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unreviewed context"):
                    W.native_weight_program_step(brain, {**params, field: "removed secret"})
        self.assertEqual(sample.call_count, 1)

    def test_verify_rejects_uncleared_context_or_activity_before_sampling(self):
        for change in (lambda b: setattr(b, "fresh_attention_boundary", None),
                       lambda b: b.current_context.update(tokenCount=1),
                       lambda b: b.memory.attention_active_neuron_ids.add("old-context"),
                       lambda b: b.paged_working_memory.count.configure_mock(return_value=1),
                       lambda b: b.liquid_state.fill_(1),
                       lambda b: b.router.synapses.pre_trace.fill_(1)):
            brain = fixture(cleared=True)
            change(brain)
            with patch.object(W, "sample_native_mcp", side_effect=AssertionError("must not sample")), self.assertRaises(RuntimeError):
                W.native_weight_program_step(brain, {"brainId": brain.brain_id, "requestId": "verify-one", "stage": "verify", "topic": "orchid"})

    def test_parameter_change_foreign_result_or_cancellation_cannot_issue_receipt(self):
        params = {"brainId": "private-component", "requestId": "scoped-task", "stage": "investigate", "prompt": "inspect"}
        brain = fixture()
        brain.parameter_checksum.side_effect = [SHA, "b" * 64]
        with patch.object(W, "sample_native_mcp", side_effect=sample_result), self.assertRaisesRegex(RuntimeError, "changed learned"):
            W.native_weight_program_step(brain, params)
        brain = fixture()
        def foreign(*args, **kwargs): return {**sample_result(*args, **kwargs), "brainId": "foreign"}
        with patch.object(W, "sample_native_mcp", side_effect=foreign), self.assertRaisesRegex(RuntimeError, "same-brain"):
            W.native_weight_program_step(brain, params)
        with patch.object(W, "sample_native_mcp", side_effect=NativeSamplingCancelled("stopped")), self.assertRaises(InterruptedError):
            W.native_weight_program_step(brain, params)
        with patch.object(W, "sample_native_mcp", side_effect=AssertionError("must not sample")), self.assertRaises(InterruptedError):
            W.native_weight_program_step(brain, params, cancelled=lambda: True)

    def test_clear_requires_canonical_save_receipt_and_equal_checksums(self):
        brain = fixture()
        brain.start_fresh_attention = Mock(side_effect=lambda request: commit_clear(brain, request))
        params = {"brainId": brain.brain_id, "requestId": "clear-before", "phase": "before_check"}
        result = W.clear_weight_program_context(brain, params)
        brain.start_fresh_attention.assert_called_once_with("clear-before")
        self.assertEqual(result["format"], "omni-native-context-clear")
        self.assertEqual(result["contextTokensBefore"], 7)
        self.assertEqual(result["contextTokensAfter"], 0)
        self.assertTrue(result["committed"])
        self.assertFalse(result["historyDeleted"])
        self.assertFalse(result["erasureProven"])
        brain = fixture()
        brain.start_fresh_attention = Mock(return_value={"committed": False})
        with self.assertRaisesRegex(RuntimeError, "fully committed"):
            W.clear_weight_program_context(brain, params)

    def test_clear_does_not_interrupt_the_canonical_commit_halfway(self):
        brain = fixture()
        cancelled = Mock(side_effect=[False, True])
        brain.start_fresh_attention = Mock(side_effect=lambda request: commit_clear(brain, request))
        W.clear_weight_program_context(brain, {"brainId": brain.brain_id, "requestId": "clear-after", "phase": "after_check"}, cancelled=cancelled)
        self.assertEqual(cancelled.call_count, 1)

    def test_clear_rejects_unreviewed_inputs_before_any_native_mutation(self):
        brain = fixture()
        brain.start_fresh_attention = Mock(side_effect=AssertionError("must not clear"))
        params = {"brainId": brain.brain_id, "requestId": "clear-before", "phase": "before_check"}
        for change in ({"target": "secret"}, {"phase": "erase-files"}, {"brainId": "foreign"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                W.clear_weight_program_context(brain, {**params, **change})


class ActivityComponentTests(unittest.TestCase):
    def test_basic_clear_uses_existing_root_participants_not_legacy_router_mutation(self):
        brain = fixture(cleared=True)
        brain.liquid_state.fill_(1)
        brain.config = SimpleNamespace(hardware_tier="personal")
        brain.memory.clear_attention_activity = Mock(return_value={"activatedNeurons": 3})
        step = SimpleNamespace(owners={"anchor": object()}, require_compute_entry=Mock())
        snapshot = SimpleNamespace(_router=SimpleNamespace(clear_attention_activity=Mock()),
            _regional_activity=SimpleNamespace(clear_attention_activity=Mock()))
        step.snapshot = snapshot
        domain = SimpleNamespace(_learning_step=step)
        with patch("omni_core.basic_learning.basic_domain_for_brain", return_value=domain), \
                patch("omni_core.basic_learning.require_basic_learning_step", return_value=step):
            result = A.clear_neural_attention_activity(brain, 2)
        brain.memory.clear_attention_activity.assert_called_once_with(2)
        snapshot._router.clear_attention_activity.assert_called_once_with(step)
        snapshot._regional_activity.clear_attention_activity.assert_called_once_with(step)
        self.assertEqual(result, {"activatedNeurons": 3})
        self.assertEqual(torch.count_nonzero(brain.liquid_state).item(), 0)

    def test_basic_router_reset_changes_only_actual_activity_and_updates_existing_participant(self):
        digest = lambda value: hashlib.sha256(value.numpy().tobytes()).digest()
        owner = SimpleNamespace(_digest=digest)
        fields = {"population.membrane": torch.ones(3), "population.spike_count": torch.ones(3),
            "synapses.pre_trace": torch.ones(3), "synapses.post_trace": torch.ones(3),
            "active_prefix_neurons": torch.tensor(3), "synapses.plasticity_events": torch.tensor(9)}
        images = [(owner, "router-activity:router:" + name, value, value.reshape(-1).view(torch.uint8), None, None)
            for name, value in fields.items()]
        step = SimpleNamespace(phase="collecting", owners={"anchor": owner}, require_compute_entry=Mock())
        participant = SimpleNamespace(snapshot=SimpleNamespace(_step=step), images=images, pending=None, require=Mock())
        step.snapshot = participant.snapshot
        with patch("omni_core.basic_learning.require_basic_learning_step", return_value=step):
            BasicRouterBatch.clear_attention_activity(participant, step)
        for name in ("population.membrane", "population.spike_count", "synapses.pre_trace", "synapses.post_trace"):
            self.assertEqual(torch.count_nonzero(fields[name]).item(), 0)
        self.assertEqual(fields["active_prefix_neurons"].item(), 3)
        self.assertEqual(fields["synapses.plasticity_events"].item(), 9)
        self.assertEqual(len(participant.expected), len(images))

    def test_basic_regional_reset_keeps_original_data_pointer_and_root_beforeimage(self):
        class Region: pass
        region = Region()
        state = torch.ones((1, 3))
        region._buffers = {"liquid_state": state}
        owner = SimpleNamespace(_activity_digest=lambda value: hashlib.sha256(value.numpy().tobytes()).digest())
        binding = SimpleNamespace(owner=owner)
        step = SimpleNamespace(phase="collecting", owners={"anchor": owner}, require_compute_entry=Mock())
        snapshot = SimpleNamespace(_step=step)
        step.snapshot = snapshot
        original = (binding, lambda: region, state, "original-root-beforeimage")
        participant = SimpleNamespace(step=step, snapshot=snapshot, originals=(original,), pending=None, _callback_depth=0,
            domain=object(), require=Mock())
        frontiers = {}
        with patch("omni_core.basic_learning.require_basic_learning_step", return_value=step), \
                patch("omni_core.basic_connected_activity._frontiers", return_value=frontiers):
            BasicConnectedActivityBatch.clear_attention_activity(participant, step)
        self.assertIs(region._buffers["liquid_state"], state)
        self.assertEqual(torch.count_nonzero(state).item(), 0)
        self.assertEqual(participant.originals, (original,))
        self.assertIn(region, frontiers)

    def test_fresh_boundary_idempotent_read_does_not_open_an_unsaved_basic_root(self):
        brain = SimpleNamespace(fresh_attention_boundary={"operationId": "already-saved"})
        body = Mock(return_value="receipt")
        decorated = A.native_fresh_attention(body)
        with patch("omni_core.ultra_app_activity.native_activity_scope", return_value=nullcontext()), \
                patch("omni_core.basic_learning.basic_operation_scope", return_value=nullcontext()) as root:
            self.assertEqual(decorated(brain, "already-saved"), "receipt")
            root.assert_not_called()
            self.assertEqual(decorated(brain, "new-boundary"), "receipt")
            root.assert_called_once_with(brain)

    def test_generic_private_activity_freshness_zeroes_only_disposable_owners_and_restores_on_error(self):
        class Memory:
            def __init__(self):
                self.growth_guard = None
                self.neurons, self.synapses = SimpleNamespace(), SimpleNamespace()
                self.attention_active_neuron_ids, self.attention_recalled_assembly_ids, self.attention_eligible_synapse_ids = {"old"}, {"old"}, {"old"}
                self.attention_legacy_raw_active = True
            def release_paged_recall_scratch(self): pass
        brain = SimpleNamespace(config=SimpleNamespace(hardware_tier="personal"), device=torch.device("cpu"),
            resource_policy=SimpleNamespace(reserve_ram=lambda *_args: nullcontext()), memory=Memory(),
            liquid_state=torch.ones((1, 3)), _connected_regions=None)
        for name in ("decoder", "memory_bridge", "idea_adapter", "liquid", "modalities"):
            setattr(brain, name, torch.nn.Identity())
        brain.router = torch.nn.Module()
        brain.router.population, brain.router.synapses = torch.nn.Module(), torch.nn.Module()
        for owner, names in ((brain.router.population, ("membrane", "spike_count")), (brain.router.synapses, ("pre_trace", "post_trace"))):
            for name in names: owner.register_buffer(name, torch.ones(3))
        memory, liquid, membrane = brain.memory, brain.liquid_state, brain.router.population.membrane
        with self.assertRaisesRegex(RuntimeError, "fixture unwind"):
            with private_sampling_activity(brain, fresh_activity=True):
                self.assertEqual(torch.count_nonzero(brain.liquid_state).item(), 0)
                self.assertEqual(torch.count_nonzero(brain.router.population.membrane).item(), 0)
                self.assertEqual(torch.count_nonzero(brain.router.synapses.pre_trace).item(), 0)
                self.assertFalse(brain.memory.attention_active_neuron_ids)
                self.assertIsNot(brain.memory, memory)
                raise RuntimeError("fixture unwind")
        self.assertIs(brain.memory, memory)
        self.assertIs(brain.liquid_state, liquid)
        self.assertIs(brain.router.population.membrane, membrane)
        self.assertTrue(torch.equal(liquid, torch.ones_like(liquid)))
        self.assertEqual(memory.attention_active_neuron_ids, {"old"})
        self.assertTrue(brain.decoder.training)

    def test_source_wiring_is_loaded_only_cancellable_and_uses_canonical_save(self):
        root = Path(__file__).resolve().parents[2]
        worker_source = (root / "engine/worker.py").read_text()
        tree = ast.parse(worker_source)
        worker = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "Worker")
        for name in ("weight_program", "weight_clear_context"):
            method = next(item for item in worker.body if isinstance(item, ast.FunctionDef) and item.name == name)
            source = ast.get_source_segment(worker_source, method)
            self.assertIn("self._get(params, allow_load=False)", source)
            self.assertIn("self._request_cancel_check(request_id)", source)
        brain_source = (root / "engine/omni_core/brain.py").read_text()
        tree = ast.parse(brain_source)
        brain = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "AdaptiveBrain")
        method = next(item for item in brain.body if isinstance(item, ast.FunctionDef) and item.name == "start_fresh_attention")
        source = ast.get_source_segment(brain_source, method)
        self.assertIn("self.save(reuse_substrate_generation=True)", source)
        self.assertIn("self.fresh_attention_boundary = boundary", source)
        self.assertIn("clear_neural_attention_activity", source)
        self.assertIn("self._clear_recent_dialogue()", source)
        self.assertNotIn("connectedRegions", source)  # v1 boundary remains schema-valid on reopen.
        self.assertNotIn("learn_experience", inspect.getsource(W.native_weight_program_step))

    def test_failed_clear_retires_ambiguous_live_owner_without_reload_or_file_deletion(self):
        from worker import Worker
        brain = fixture()
        brain.close = Mock()
        handler = SimpleNamespace(_get=Mock(return_value=brain), _request_cancel_check=Mock(return_value=lambda: False),
            brains={brain.brain_id: brain}, _inline_lock=threading.Lock(), _observation_lock=threading.Lock(),
            _inline_generations={}, _native_imagination_jobs={}, _observation_sessions={},
            cancel_native_mcp_for_brain=Mock(), notify=Mock())
        params = {"brainId": brain.brain_id, "requestId": "clear-before", "phase": "before_check"}
        with patch.object(W, "clear_weight_program_context", side_effect=RuntimeError("checkpoint refused")), \
                self.assertRaisesRegex(RuntimeError, "checkpoint refused"):
            Worker.weight_clear_context(handler, params, "rpc-one")
        handler._get.assert_called_once_with(params, allow_load=False)
        self.assertNotIn(brain.brain_id, handler.brains)
        brain.close.assert_called_once_with()
        handler.notify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
