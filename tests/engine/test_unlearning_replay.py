"""Physical/eligible replay component checks; never creates a native brain."""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import inspect
from pathlib import Path
from types import SimpleNamespace
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from omni_core.offload import DurableReplayBuffer
from omni_core.unlearning_replay import ReplayLearningView, parent_replay_floor


class EligibleReplayComponentTests(unittest.TestCase):
    def test_evolution_text_admission_refuses_a_forgotten_passage_inside_a_new_note(self):
        from omni_core.unlearning_replay import require_eligible_evolution_texts

        forgotten = "private archived phrase 🌱"
        digest = sha256(forgotten.encode()).hexdigest()
        fence = {"revision": 3, "selectionSha256": "b" * 64, "selected": [{
            "id": "old", "logicalId": "old", "sha256": digest,
            "spans": [{"start": 0, "end": len(forgotten), "textSha256": digest}]}]}
        brain = SimpleNamespace(brain_id="fixture", resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext()))
        with patch("omni_core.unlearning_fence.require_brain_source_fence", return_value=fence):
            require_eligible_evolution_texts(brain, ["The archive contains unrelated reviewed material."], cancelled=lambda: False)
            with self.assertRaisesRegex(RuntimeError, "excluded"):
                require_eligible_evolution_texts(brain, [f"An updated note copies **{forgotten}**."])
            with self.assertRaisesRegex(RuntimeError, "excluded"):
                require_eligible_evolution_texts(brain, [forgotten])
            with patch("omni_core.unlearning_replay._MAX_TEXT_WINDOWS", 1), self.assertRaisesRegex(RuntimeError, "bounded"):
                require_eligible_evolution_texts(brain, ["Safe material long enough to exceed the scan budget."])

    def test_evolution_text_admission_rejects_a_fence_change_during_review(self):
        from omni_core.unlearning_replay import require_eligible_evolution_texts

        before = {"revision": 3, "selectionSha256": "b" * 64, "selected": []}
        after = {**before, "revision": 4, "selectionSha256": "d" * 64}
        brain = SimpleNamespace(brain_id="fixture", resource_policy=SimpleNamespace())
        with patch("omni_core.unlearning_fence.require_brain_source_fence", side_effect=[before, after]), \
                patch("omni_core.unlearning_fence.reject_source"), self.assertRaisesRegex(RuntimeError, "changed"):
            require_eligible_evolution_texts(brain, ["A new candidate note."])

    def test_connected_mini_rejects_forgotten_literal_before_opening_evolution_candidate(self):
        from omni_core import mini_connected_evolution as evolution

        omitted = "deleted archived passage 🌱"
        digest = sha256(omitted.encode()).hexdigest()
        fence = {"revision": 3, "selectionSha256": "b" * 64, "selected": [{
            "id": "old", "logicalId": "old", "sha256": digest,
            "spans": [{"start": 0, "end": len(omitted), "textSha256": digest}]}]}
        worker = SimpleNamespace(_cooperative_cancel=SimpleNamespace(is_set=lambda: False),
            _require_connected_mini_nap_quiet=Mock())
        mount = SimpleNamespace(request=SimpleNamespace(worker=worker), root_sha256="a" * 64,
            require_checkpoint_authority=Mock(return_value={"sha256": "c" * 64}))
        brain = SimpleNamespace(brain_id="fixture", resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext()),
            config=SimpleNamespace(learning_rate=.01), parameter_checksum=lambda: "d" * 64)
        with patch.object(evolution, "_mounted_graph", return_value=(mount, ())), \
                patch("omni_core.unlearning_fence.require_brain_source_fence", return_value=fence), \
                patch("omni_core.mini_connected_nap_evaluation._open_nap_evidence") as open_candidate, \
                self.assertRaisesRegex(RuntimeError, "excluded"):
            evolution.propose_mini_connected_explicit_evolution(brain, "candidate", "neural",
                [f"A follow-up note repeats {omitted} in context."], 1, cancelled=lambda: False, progress=lambda *_: None)
        open_candidate.assert_not_called()

    def test_native_chat_replay_never_trains_a_new_record_with_a_forgotten_span(self):
        from omni_core.brain import AdaptiveBrain
        digest = lambda text: sha256(text.encode("utf-8")).hexdigest()
        private = "remembered phrase 🌱"
        copied = f"Extra 🌑 context before **{private}** and after."
        allowed = copied.replace("🌱", "🌿")
        job = lambda content: {"jobId": digest("job" + content), "humanMessageId": digest(content),
                               "inputSha256": digest(content), "turnId": "new-" + digest(content)}
        rejected, accepted = job(copied), job(allowed)
        rows = {digest(text): {"content": text, "role": "human"} for text in (copied, allowed)}
        read = Mock(side_effect=lambda _kind, identity, **_options: rows[identity])
        fence = {"revision": 3, "selectionSha256": "b" * 64, "selected": [{
            "id": "original", "logicalId": "original", "sha256": digest(private), "turnId": "old",
            "spans": [{"start": 5, "end": 5 + len(private), "textSha256": digest(private)}]}]}
        brain = SimpleNamespace(brain_id="fixture", pending_chat_slow_learning=[rejected], completed_chat_slow_learning=[],
            conversation=SimpleNamespace(payload_by_id=read), config=SimpleNamespace(hardware_tier="personal"))
        brain.parameter_checksum = Mock(side_effect=LookupError("reached learned-state boundary"))
        consolidate = inspect.unwrap(AdaptiveBrain.consolidate_pending_chat_learning)
        with patch("omni_core.unlearning_fence.require_brain_source_fence", return_value=fence), \
                patch("omni_core.unlearning_fence.source_blocked", return_value=False):
            self.assertFalse(consolidate(brain)["processed"])
            brain.parameter_checksum.assert_not_called()
            self.assertEqual(brain.pending_chat_slow_learning, [rejected])
            brain.pending_chat_slow_learning.append(accepted)
            with self.assertRaisesRegex(LookupError, "learned-state boundary"):
                consolidate(brain)
            self.assertEqual(read.call_args.args[1], accepted["humanMessageId"])

    def test_connected_mini_refuses_embedded_copy_before_checkpoint_or_training(self):
        from omni_core.mini_connected_replay_queue import consolidate_mini_connected_replay
        omitted = "private fixture 🌱"
        content = f"New context: {omitted} is copied here."
        record = {"jobId": "a" * 64, "humanMessageId": "new-record"}
        ledger = SimpleNamespace(connection=object(), payload_by_id=lambda *_args, **_options: {"content": content})
        queue = {"pending": [record], "completed": [], "trainingSteps": 0}
        mount = SimpleNamespace(request=SimpleNamespace(worker=SimpleNamespace(_cooperative_cancel=SimpleNamespace(is_set=lambda: False))),
            checkpoint=SimpleNamespace(selected_root={}), require_checkpoint_authority=Mock())
        brain = SimpleNamespace(brain_id="fixture", _mini_connected_mount=mount, pending_chat_slow_learning=[record],
            completed_chat_slow_learning=[], counters={"training_steps": 0}, resource_policy=SimpleNamespace())
        fence = {"revision": 3, "selectionSha256": "b" * 64, "selected": [{
            "spans": [{"start": 0, "end": len(omitted), "textSha256": sha256(omitted.encode()).hexdigest()}]}]}
        with patch("omni_core.mini_connected_application_state._open_selected_completed_turn_ledger",
                   return_value=nullcontext((ledger, None))), \
                patch("omni_core.mini_connected_replay_queue._read", return_value=queue), \
                patch("omni_core.mini_connected_replay_queue._validate", return_value=queue), \
                patch("omni_core.unlearning_fence.require_brain_source_fence", return_value=fence):
            self.assertFalse(consolidate_mini_connected_replay(brain, "", None)["processed"])
        mount.require_checkpoint_authority.assert_not_called()
        self.assertEqual(brain.pending_chat_slow_learning, [record])

    def test_connected_mini_nap_refuses_literal_copy_but_keeps_other_sources(self):
        from omni_core.mini_connected_nap import _text_hashes
        omitted = "forgotten Mini fixture 🌱"
        surrounding = f"Another note: **{omitted}**."
        safe = surrounding.replace("🌱", "🌿")
        fence = {"selected": [{"spans": [{"start": 0, "end": len(omitted),
            "textSha256": sha256(omitted.encode()).hexdigest()}]}]}
        brain = SimpleNamespace()
        with (patch("omni_core.unlearning_fence.require_brain_source_fence", return_value=fence),
              patch("omni_core.unlearning_fence.reject_source")):
            with self.assertRaisesRegex(ValueError, "forgetting request"):
                _text_hashes(brain, (surrounding,))
            self.assertEqual(_text_hashes(brain, (safe,)), (sha256(safe.encode()).hexdigest(),))

    def test_later_exact_copy_of_excluded_vector_stays_out_of_learning_view(self):
        with tempfile.TemporaryDirectory(prefix="omni-replay-copied-vector-") as directory:
            owner = DurableReplayBuffer(Path(directory) / "replay.sqlite3", SimpleNamespace(require_disk=Mock()))
            floor = owner.append(torch.tensor([1., 2.]))
            owner.append_many((torch.tensor([1., 2.]), torch.tensor([3., 4.]), torch.tensor([3., 4.])))
            physical = owner.checkpoint()
            view = ReplayLearningView(owner, floor)
            self.assertEqual(len(view), 2)
            self.assertEqual([value.tolist() for value in view], [[3., 4.], [3., 4.]])
            self.assertEqual([value.tolist() for value in view[:]], [[3., 4.], [3., 4.]])
            self.assertEqual(view[-1].tolist(), [3., 4.])
            self.assertEqual(owner.checkpoint(), physical)

    def test_read_keeps_the_selected_snapshot_during_ram_admission(self):
        with tempfile.TemporaryDirectory(prefix="omni-replay-payload-snapshot-") as directory:
            path = Path(directory) / "replay.sqlite3"
            policy = SimpleNamespace(require_disk=Mock())
            owner = DurableReplayBuffer(path, policy)
            floor = owner.append(torch.tensor([1.]))
            next_row = owner.append(torch.tensor([2.]))
            @contextmanager
            def admit(*_args):
                with sqlite3.connect(path) as other:
                    original = other.execute("SELECT sha256,payload FROM replay WHERE sequence=?", (floor,)).fetchone()
                    other.execute("UPDATE replay SET sha256=?,payload=? WHERE sequence=?", (*original, next_row))
                yield
            policy.reserve_ram = admit
            view = ReplayLearningView(owner, floor)
            self.assertEqual(view[0].tolist(), [2.])
            self.assertEqual(len(view), 0)
            self.assertEqual(len(owner), 2)

    def test_inherited_adoption_does_not_reembed_later_copies_of_excluded_rows(self):
        from omni_core.connected_runtime import _adopt_replay
        with tempfile.TemporaryDirectory(prefix="omni-replay-parent-copied-vector-") as directory:
            root = Path(directory)
            policy = SimpleNamespace(require_disk=Mock())
            owner = DurableReplayBuffer(root / "original" / "engine" / "activity" / "replay.sqlite3", policy)
            (owner.path.parent.parent / "brain.json").write_text('{"brain_id":"left"}', encoding="utf-8")
            owner.append(torch.tensor([1.]))
            original = owner.checkpoint()
            owner.append_many((torch.tensor([1.]), torch.tensor([2.])))
            target = DurableReplayBuffer(root / "destination.sqlite3", policy)
            brain = SimpleNamespace(brain_id="root", replay=target, resource_policy=policy, config=SimpleNamespace(idea_dim=2))
            cutoff = {"sourceId": "left", "maxSequence": 1, "count": 1, "checkpointSha256": original["contentSha256"]}
            with patch("omni_core.unlearning_fence.require_brain_source_fence",
                       return_value={"cutoffs": {"nativeReplaySources": [cutoff]}}), \
                    patch("omni_core.unlearning_fence.read_source_fence", return_value=None):
                count = _adopt_replay(brain, owner.path, "left", 1, 1, None, after_sequence=1)
            self.assertEqual(count, 1)
            self.assertEqual([value.tolist() for value in target], [[0., 2.]])
            self.assertEqual(len(owner), 3)
            brain.replay = DurableReplayBuffer(root / "destination-without-fence.sqlite3", policy)
            with patch("omni_core.unlearning_fence.require_brain_source_fence", return_value=None), \
                    patch("omni_core.unlearning_fence.read_source_fence", return_value=None):
                self.assertEqual(_adopt_replay(brain, owner.path, "left", 1, 1, None, after_sequence=1), 2)
            self.assertEqual([value.tolist() for value in brain.replay], [[0., 1.], [0., 2.]])

    def test_inherited_replay_reads_only_after_verifying_the_frozen_prefix_on_the_same_reader(self):
        with tempfile.TemporaryDirectory(prefix="omni-eligible-parent-replay-") as directory:
            owner = DurableReplayBuffer(Path(directory) / "fixture.sqlite3",
                SimpleNamespace(require_disk=Mock(), reserve_ram=lambda *_args: nullcontext()))
            owner.append(torch.tensor([1.]))
            original = owner.checkpoint()
            cutoff = {"sourceId": "left", "maxSequence": original["highWaterId"], "count": original["count"],
                      "checkpointSha256": original["contentSha256"]}
            owner.append(torch.tensor([2.]))
            brain = SimpleNamespace()
            with patch("omni_core.unlearning_fence.require_brain_source_fence",
                       return_value={"cutoffs": {"nativeReplaySources": [cutoff]}}):
                with self.assertRaisesRegex(RuntimeError, "held replay reader"):
                    parent_replay_floor(brain, "left")
                with owner._connect() as source:
                    source.execute("BEGIN")
                    self.assertEqual(parent_replay_floor(brain, "left", replay_connection=source), 1)
                    source.rollback()
                    source.execute("UPDATE replay SET sha256=? WHERE sequence=1", ("a" * 64,))
                    source.commit()
                    source.execute("BEGIN")
                    with self.assertRaisesRegex(RuntimeError, "replay prefix"):
                        parent_replay_floor(brain, "left", replay_connection=source)
    def test_excluded_old_rows_remain_physically_checkpointed_and_new_rows_are_eligible(self):
        with tempfile.TemporaryDirectory(prefix="omni-eligible-replay-component-") as directory:
            policy = SimpleNamespace(require_disk=Mock(), reserve_ram=lambda *_args: nullcontext())
            owner = DurableReplayBuffer(Path(directory) / "fixture.sqlite3", policy)
            owner.append_many((torch.tensor([1., 2.]), torch.tensor([3., 4.])))
            cutoff = owner.checkpoint()
            view = ReplayLearningView(owner, cutoff["highWaterId"])
            self.assertEqual(len(view), 0)
            self.assertEqual(list(view), [])
            self.assertEqual(owner.checkpoint(), cutoff)
            self.assertEqual(len(owner), 2)
            mark = len(owner)  # Original physical rollback mark is unchanged.
            owner.append(torch.tensor([5., 6.]))
            self.assertEqual(len(owner), 3)
            self.assertEqual(len(view), 1)
            self.assertTrue(torch.equal(view[0], torch.tensor([5., 6.])))
            self.assertTrue(torch.equal(view[-1], torch.tensor([5., 6.])))
            self.assertEqual(len(view[:]), 1)
            owner.verify_checkpoint(cutoff)
            owner.truncate(mark)
            self.assertEqual(owner.checkpoint(), cutoff)
            self.assertEqual(len(view), 0)
            with self.assertRaises(IndexError): _ = view[0]

    def test_policy_guard_is_rechecked_before_each_learning_read(self):
        with tempfile.TemporaryDirectory(prefix="omni-eligible-replay-guard-") as directory:
            owner = DurableReplayBuffer(Path(directory) / "fixture.sqlite3", SimpleNamespace(require_disk=Mock(), reserve_ram=lambda *_args: nullcontext()))
            owner.append_many((torch.tensor([1.]), torch.tensor([2.])))
            guard = Mock()
            view = ReplayLearningView(owner, 0, validate=guard)
            iterator = iter(view)
            self.assertEqual(next(iterator).item(), 1.)
            guard.side_effect = RuntimeError("policy changed")
            with self.assertRaisesRegex(RuntimeError, "policy changed"): next(iterator)
            self.assertEqual(len(owner), 2)


if __name__ == "__main__": unittest.main()
