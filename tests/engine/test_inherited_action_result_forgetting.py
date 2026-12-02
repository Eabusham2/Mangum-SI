"""Worker admission with sealed fixture data; no brain, media or snapshot load."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omni_core.brain import AdaptiveBrain
from omni_core.brain_lease import BrainOwnerLease
from omni_core.offload import NeuralStateResourcePause
from omni_core.ultra_connected_host import UltraConnectedBrainHost
from omni_core.ultra_inherited_imagination_observation import _InheritedArtifactLearning
from omni_core.unlearning_action_result import AutomaticActionResultRefused
from worker import RpcFault, Worker


class _Root:
    brain_id = "fixture-root"
    config = SimpleNamespace(hardware_tier="ultra-workstation")
    device = "cpu"
    learn_action_result = AdaptiveBrain.learn_action_result
    _sha256_identifier = staticmethod(AdaptiveBrain._sha256_identifier)
    connected_executions = {"entries": [{"rootTurnId": "fresh-turn", "ultraNativeResume": {
        "actionAliases": [{"rootActionId": "fresh-action"}],
    }}]}

    def __init__(self, storage):
        self.storage_path = storage
        self.engine_path = storage / "engine"
        self._ultra_native_host = object.__new__(UltraConnectedBrainHost)


class _Worker:
    worker_role = "neural"
    _brain_id = staticmethod(Worker._brain_id)
    _request_cancel_check = Worker._request_cancel_check
    _outer_learning_scope = Worker._outer_learning_scope
    learn_action_result = Worker.learn_action_result

    def __init__(self, root, lease):
        self.brains = {root.brain_id: root}
        self._brain_leases = {root.brain_id: lease}
        self._active_request = ("learn_action_result", "request")
        self._active_request_lock = threading.Lock()
        self._cooperative_cancel = threading.Event()
        self.cancelled_jobs = set()
        self.recoveries = []

    def _get(self, params):
        return self.brains[params["brainId"]]

    def _restore_committed_brain_after_failed_chat(self, brain, **_kwargs):
        self.recoveries.append(brain)


class InheritedActionResultForgetting(unittest.TestCase):
    def setUp(self):
        storage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "root"
        self.root = _Root(storage)
        self.worker = _Worker(self.root, self.enterContext(BrainOwnerLease(storage)))
        self.payload = 'forgotten fixture:\n"tulip"'
        self.fence = {"selected": [{"id": "old-message", "logicalId": "message:old-message", "sha256": "a" * 64,
            "turnId": "old-turn", "spans": [{"start": 0, "end": len(self.payload),
                "textSha256": sha256(self.payload.encode()).hexdigest()}]}]}
        self.enterContext(patch("omni_core.unlearning_fence.require_brain_source_fence", side_effect=lambda _brain: self.fence))
        self.prepares = []

    def _evidence(self, output):
        execution = "12345678-1234-4234-8234-123456789abc"
        evidence_id = sha256(f"{self.root.brain_id}\0{execution}\0completed-action-result-v1".encode()).hexdigest()
        provenance = {"format": "omni-completed-action-result-v1", "originBrainId": self.root.brain_id,
            "actionEventId": "application-event", "chatTurnId": "fresh-turn", "neuralActionId": "fresh-action",
            "toolId": "modality.imagine", "action": "generate", "executionState": "failed", "dispatchStarted": True,
            "completedAt": "2026-12-01T00:01:00Z"}
        raw = (json.dumps({**provenance, "evidenceId": evidence_id, "executionId": execution,
            "startedAt": "2026-12-01T00:00:00Z", "arguments": {"modality": "image"}, "outputPresent": True,
            "output": {"message": output}}) + "\n").encode()
        path = self.root.engine_path / "action-result-learning" / "evidence" / (evidence_id + ".jsonl")
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
        return {"brainId": self.root.brain_id, "storagePath": str(self.root.storage_path), "evidenceId": evidence_id,
            "executionId": execution, "evidencePath": str(path), "evidenceSha256": sha256(raw).hexdigest(), "provenance": provenance}

    def _stand_in_for_original_custody(self, owner):
        # The unfixed handler reaches this point; never capture an actual Source in this test.
        self.prepares.append(owner)
        owner.phase, owner.prepared = "prepared", True

    def test_escaped_forgotten_span_returns_job_local_refusal_before_any_custody(self):
        params = self._evidence(self.payload)
        self.assertNotIn(self.payload.encode(), Path(params["evidencePath"]).read_bytes())
        with (patch.object(_InheritedArtifactLearning, "prepare", autospec=True,
                           side_effect=self._stand_in_for_original_custody),
              self.assertRaises((RpcFault, AutomaticActionResultRefused)) as caught):
            self.worker.learn_action_result(params, "request")
        self.assertIsInstance(caught.exception, RpcFault)
        self.assertEqual(caught.exception.code, -32062)
        self.assertEqual(caught.exception.data, {"automaticActionResultRefused": True,
            "evidenceId": params["evidenceId"], "reason": "excluded-span"})
        self.assertEqual(self.prepares, [])
        self.assertFalse(getattr(self.worker, "_native_imagination_learning", {}))
        self.assertEqual(self.worker.recoveries, [])
        self.assertEqual(sha256(Path(params["evidencePath"]).read_bytes()).hexdigest(), params["evidenceSha256"])

    def test_preflight_ram_pause_is_not_a_retained_source_or_mutation_failure(self):
        params = self._evidence("an eligible result")
        pause = NeuralStateResourcePause("fixture scan RAM pressure", {"memoryPressure": True, "recoverable": True})

        def reserve(_size, operation):
            if operation == "Completed action forgetting source JSON":
                raise pause
            return nullcontext()

        self.root.resource_policy = SimpleNamespace(reserve_ram=reserve)
        with (patch.object(_InheritedArtifactLearning, "prepare", autospec=True,
                           side_effect=self._stand_in_for_original_custody),
              self.assertRaises(NeuralStateResourcePause) as caught):
            self.worker.learn_action_result(params, "request")
        self.assertIs(caught.exception, pause)
        self.assertEqual(self.prepares, [])
        self.assertFalse(getattr(self.worker, "_native_imagination_learning", {}))
        self.assertEqual(self.worker.recoveries, [])

    def test_exact_retry_reaches_the_already_retained_owner(self):
        params = self._evidence(self.payload)
        later_fence, self.fence = self.fence, {"selected": []}
        pause = NeuralStateResourcePause("fixture custody pause", {"recoverable": True})

        def pause_preparing(owner):
            self.prepares.append(owner)
            raise pause  # Stop before actual selection/file/snapshot work.

        with patch.object(_InheritedArtifactLearning, "prepare", autospec=True, side_effect=pause_preparing):
            with self.assertRaises(NeuralStateResourcePause):
                self.worker.learn_action_result(params, "request")
            key = self.root.brain_id, params["evidenceId"]
            owner = self.worker._native_imagination_learning[key]
            self.fence = later_fence
            self.worker._active_request = ("learn_action_result", "exact-retry")
            with self.assertRaises(NeuralStateResourcePause) as retried:
                self.worker.learn_action_result(params, "exact-retry")
        self.assertIs(retried.exception, pause)
        self.assertIs(retried.exception.retirement_owner, owner)
        self.assertEqual(self.prepares, [owner, owner])
        self.assertEqual(self.worker.recoveries, [])


if __name__ == "__main__":
    unittest.main()
