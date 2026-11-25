"""Mocked restore lifecycles and real temporary file I/O; no model execution."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from omni_core import nap_snapshot as N
from omni_core import nap_state as S
from omni_core import persistence as P
from omni_core import architecture_migration as A
from omni_core.brain import AdaptiveBrain
from omni_core.ultra_evolution_checkpoint import UltraEvolutionCheckpointSource
from omni_core.ultra_evolution_custody import UltraEvolutionPrivateStage


class Lease:
    def __init__(self, policy, count):
        self.policy, self.count, self.open = policy, count, True
        policy.held += count
    def release(self):
        if self.open:
            self.policy.held -= self.count
            self.open = False
    def __enter__(self): return self
    def __exit__(self, *_): self.release()


class Policy:
    def __init__(self, directory):
        self.held, self.admitted = 0, []
        self.shared_resource_owner_id = "private-clone-component"
        self.shared_ledger = SimpleNamespace(path=Path(directory) / "quota.sqlite")
    def reserve_ram(self, count, operation):
        self.admitted.append(("ram", count, operation))
        return Lease(self, count)
    def require_disk(self, count, operation):
        self.admitted.append(("disk", count, operation))


class FakeBrain:
    """Restore seam fixture, not AdaptiveBrain or a neural model."""
    def __init__(self, storage, policy, *, value="same learned bytes", mask=1):
        self.storage_path, self.engine_path = Path(storage), Path(storage) / "engine"
        self.resource_policy, self.brain_id = policy, "nap-source-fixture"
        self.device, self.value, self.mask = torch.device("cpu"), value, mask
        self.decoder = nn.Module()
        self.closed, self.saves, self.close_failures = False, 0, 0
    def _trainable_modules(self): return (self.decoder,)
    def parameter_checksum(self): return hashlib.sha256(self.value.encode()).hexdigest()
    def save(self):
        self.saves += 1
        self.engine_path.mkdir(parents=True, exist_ok=True)
        (self.engine_path / "brain.json").write_text(json.dumps({"brain_id": self.brain_id, "value": self.value, "mask": self.mask}))
    def close(self):
        if self.close_failures:
            self.close_failures -= 1
            raise RuntimeError("injected private close failure")
        self.closed = True


class NapSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.policy = Policy(self.root)
        self.parent = FakeBrain(self.root / "parent", self.policy)
        self.parent.save()
        self.parent.saves = 0
        evaluation = self.parent.engine_path / "evaluation"
        evaluation.mkdir()
        (evaluation / "nap-development.json").write_bytes(b"real retained development marker")
        (evaluation / "geometry-holdouts.json").write_bytes(b"independent final evaluation marker")
        self.copies, self.loads = [], []
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.addCleanup(lambda: self.assertEqual(self.policy.held, 0))
        self.stack.enter_context(patch.object(A, "assert_architecture_quiescent", lambda brain: None))
        self.stack.enter_context(patch.object(S, "capture_nap_state", lambda brain: {"mask": brain.mask}))
        self.stack.enter_context(patch.object(P, "snapshot_required_bytes", lambda path: sum(item.stat().st_size for item in Path(path).rglob("*") if item.is_file())))
        self.stack.enter_context(patch.object(P, "snapshot_files", self.copy))
        self.stack.enter_context(patch.object(N, "_resident_bytes", lambda _path: 65536))
        self.loader = self.stack.enter_context(patch.object(AdaptiveBrain, "load", side_effect=self.load))

    def copy(self, source, destination, *, resource_policy):
        self.assertIs(resource_policy, self.policy)
        self.copies.append((Path(source), Path(destination)))
        shutil.copytree(source, destination)

    def load(self, storage, expected_brain_id):
        self.assertEqual(expected_brain_id, self.parent.brain_id)
        data = json.loads((Path(storage) / "engine/brain.json").read_text())
        clone = FakeBrain(storage, self.policy, value=data["value"], mask=data["mask"])
        self.loads.append(clone)
        return clone

    def destination(self, name="trial"):
        return self.root / "candidate/nap/private" / name

    def test_standard_teacher_uses_frozen_copy_then_separate_working_copy(self):
        with N.nap_private_clone(self.parent, self.destination(), role="teacher") as clone:
            proof = N.nap_clone_source_identity(clone)
            self.assertIsNot(clone, self.parent)
            self.assertEqual(proof["parameterSha256"], self.parent.parameter_checksum())
            self.assertEqual(proof["role"], "teacher")
            self.assertFalse(clone.decoder.training)
            self.assertEqual(len(self.copies), 2)
            self.assertEqual(self.copies[1][0], (self.destination() / "original/engine").resolve())
            self.assertEqual(self.copies[1][1], (self.destination() / "working/engine").resolve())
            for name in ("nap-development.json", "geometry-holdouts.json"):
                self.assertEqual((clone.engine_path / "evaluation" / name).read_bytes(),
                    (self.parent.engine_path / "evaluation" / name).read_bytes())
        self.assertTrue(clone.closed)
        self.assertFalse(self.parent.closed)
        self.assertEqual(self.parent.saves, 1)
        self.assertTrue((self.destination() / "original/engine/brain.json").is_file())
        with self.assertRaisesRegex(N.NapCloneError, "actual issued"):
            N.nap_clone_source_identity(clone)

    def test_independent_trials_do_not_adopt_each_others_updates(self):
        with N.nap_private_clone(self.parent, self.destination("one"), role="dream-trial") as first:
            first.value = "first private adaptation"
            first.mask = 2
        with N.nap_private_clone(self.parent, self.destination("two"), role="dream-trial") as second:
            self.assertEqual(second.value, "same learned bytes")
            self.assertEqual(second.mask, 1)
            second.value = "second independent adaptation"
        self.assertEqual(self.parent.value, "same learned bytes")
        self.assertEqual(self.parent.mask, 1)

    def test_teacher_rejects_weights_masks_and_graph_changes_on_exit(self):
        for kind in ("weights", "masks", "graph"):
            with self.subTest(kind=kind), self.assertRaisesRegex(N.NapCloneError, "immutable teacher changed"):
                with N.nap_private_clone(self.parent, self.destination(kind), role="teacher") as clone:
                    if kind == "weights": clone.value = "changed"
                    elif kind == "masks": clone.mask = 0
                    else: clone.decoder.extra = nn.Identity()
            self.assertTrue(clone.closed)

    def test_teacher_change_is_detected_even_if_body_raises(self):
        with self.assertRaisesRegex(N.NapCloneError, "immutable teacher changed") as failure:
            with N.nap_private_clone(self.parent, self.destination(), role="teacher") as clone:
                clone.mask = 0
                raise RuntimeError("body failed")
        self.assertEqual(str(failure.exception.operation_error), "body failed")
        self.assertTrue(clone.closed)

    def test_graph_hash_does_not_duplicate_noncanonical_mask_spelling(self):
        class Structural(nn.Module):
            _packed_structural_fields = ("width", "active_experts", "observed_tokens")
            def __init__(self, active):
                super().__init__()
                self.width, self.active_experts, self.observed_tokens = 2, active, 0
        first = FakeBrain(self.parent.storage_path, self.policy)
        second = FakeBrain(self.parent.storage_path, self.policy)
        first.decoder, second.decoder = Structural(None), Structural((0,))
        # The mocked canonical Nap DATA is identical, as it is for the real
        # None/all-active -> explicit-all-active restoration.
        self.assertEqual(N._identity(first), N._identity(second))
        second.decoder.width = 3
        self.assertNotEqual(N._identity(first), N._identity(second))

    def test_parent_may_learn_after_teacher_snapshot_without_changing_teacher(self):
        with N.nap_private_clone(self.parent, self.destination(), role="teacher") as clone:
            original = N.nap_clone_source_identity(clone)
            self.parent.value = "main student learning proceeds separately"
            self.assertEqual(N.nap_clone_source_identity(clone), original)
            self.assertEqual(clone.value, "same learned bytes")

    def test_load_rng_is_restored_before_yield_not_after_parent_work(self):
        before = torch.get_rng_state().clone()
        load = self.load
        def noisy_load(*args, **kwargs):
            torch.rand(10)
            return load(*args, **kwargs)
        with patch.object(AdaptiveBrain, "load", side_effect=noisy_load):
            with N.nap_private_clone(self.parent, self.destination(), role="teacher"):
                self.assertTrue(torch.equal(torch.get_rng_state(), before))
                torch.rand(4)
                after_parent_work = torch.get_rng_state().clone()
        self.assertTrue(torch.equal(torch.get_rng_state(), after_parent_work))

    def test_wrong_identity_or_separate_quota_restore_is_closed_and_rejected(self):
        for kind in ("weights", "id", "quota"):
            load = self.load
            def wrong(*args, **kwargs):
                clone = load(*args, **kwargs)
                if kind == "weights": clone.value = "wrong checkpoint"
                elif kind == "id": clone.brain_id = "foreign-brain"
                else:
                    clone.resource_policy = Policy(self.root / "foreign")
                    clone.resource_policy.shared_resource_owner_id = "independent grant"
                return clone
            with self.subTest(kind=kind), patch.object(AdaptiveBrain, "load", side_effect=wrong), self.assertRaises(N.NapCloneError):
                with N.nap_private_clone(self.parent, self.destination(kind), role="teacher"):
                    self.fail("invalid clone escaped")
            self.assertTrue(self.loads[-1].closed)

    def test_cancellation_after_copy_retains_attempt_without_loading(self):
        def cancelled(): return bool(self.copies)
        with self.assertRaises(InterruptedError):
            with N.nap_private_clone(self.parent, self.destination(), role="dream-trial", cancelled=cancelled):
                self.fail("cancelled clone escaped")
        self.assertEqual(len(self.loads), 0)
        self.assertTrue((self.destination() / "original/engine/brain.json").is_file())

    def test_body_failure_closes_clone_and_retains_evidence(self):
        with self.assertRaisesRegex(RuntimeError, "body failure"):
            with N.nap_private_clone(self.parent, self.destination(), role="dream-trial") as clone:
                raise RuntimeError("body failure")
        self.assertTrue(clone.closed)
        self.assertTrue((self.destination() / "working/engine/brain.json").is_file())

    def test_close_failure_retains_exact_retry_owner(self):
        with self.assertRaisesRegex(RuntimeError, "private close failure") as failure:
            with N.nap_private_clone(self.parent, self.destination(), role="dream-trial") as clone:
                clone.close_failures = 1
        self.assertGreater(self.policy.held, 0)
        failure.exception.retirement_owner.close()
        self.assertTrue(clone.closed)
        self.assertEqual(self.policy.held, 0)

    def test_foreign_thread_cannot_retire_live_clone_custody(self):
        errors = []
        with N.nap_private_clone(self.parent, self.destination(), role="teacher") as clone:
            custody = N._LIVE[clone]
            def foreign_close():
                try:
                    custody.close()
                except BaseException as error:
                    errors.append(error)
            thread = threading.Thread(target=foreign_close)
            thread.start(); thread.join()
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], N.NapCloneError)
            self.assertFalse(clone.closed)
            self.assertEqual(N.nap_clone_source_identity(clone)["role"], "teacher")
        self.assertTrue(clone.closed)

    def test_existing_or_source_engine_destination_is_never_reused_or_deleted(self):
        existing = self.destination()
        existing.mkdir(parents=True)
        marker = existing / "user.txt"
        marker.write_bytes(b"keep")
        for path in (existing, self.parent.engine_path / "nap-private", self.parent.storage_path):
            with self.subTest(path=path), self.assertRaises(N.NapCloneError):
                with N.nap_private_clone(self.parent, path, role="teacher"):
                    self.fail("unsafe destination accepted")
        self.assertEqual(marker.read_bytes(), b"keep")

    def test_native_accelerator_source_is_not_silently_moved_to_cpu(self):
        self.parent._ultra_native_host = object()
        self.parent.device = torch.device("cuda:0")
        with self.assertRaisesRegex(N.NapCloneError, "CPU boundary"):
            with N.nap_private_clone(self.parent, self.destination(), role="teacher"):
                self.fail("unsupported native device migrated")
        self.assertEqual(str(self.parent.device), "cuda:0")
        self.assertEqual(self.parent.saves, 0)
        self.assertFalse(self.destination().exists())

    def test_ultra_uses_exact_checkpoint_and_private_restore_custodies(self):
        self.parent._ultra_native_host = object()
        checkpoints, stages = [], []
        def stage(engine, storage, region, *, policy):
            self.assertIs(policy, self.policy)
            Path(storage).mkdir()
            self.copy(engine, Path(storage) / "engine", resource_policy=policy)
            checkpoint = SimpleNamespace(engine=Path(storage) / "engine", closed=False, validates=0)
            def validate(): checkpoint.validates += 1
            def close(): checkpoint.closed = True
            checkpoint.validate, checkpoint.close = validate, close
            checkpoints.append(checkpoint)
            return checkpoint
        def restore(original_engine, storage, region, *, policy):
            self.assertEqual(Path(original_engine), checkpoints[-1].engine)
            Path(storage).mkdir()
            self.copy(original_engine, Path(storage) / "engine", resource_policy=policy)
            clone = self.load(storage, self.parent.brain_id)
            clone._ultra_native_host = object()
            private = SimpleNamespace(brain=clone, mutating=False, closed=False)
            def begin(): private.mutating = True; return clone
            def close(): private.closed = True; clone.close()
            private.begin_mutation, private.close = begin, close
            stages.append(private)
            return private
        with patch.object(UltraEvolutionCheckpointSource, "stage", side_effect=stage), \
                patch.object(UltraEvolutionPrivateStage, "restore", side_effect=restore):
            for role in ("teacher", "dream-trial", "prospective-student"):
                with self.subTest(role=role), N.nap_private_clone(self.parent, self.destination(role), role=role) as clone:
                    self.assertEqual(stages[-1].mutating, role != "teacher")
                    self.assertEqual(N.nap_clone_source_identity(clone)["role"], role)
                self.assertTrue(stages[-1].closed)
                self.assertTrue(checkpoints[-1].closed)
                self.assertGreater(checkpoints[-1].validates, 0)
        self.loader.assert_not_called()


if __name__ == "__main__": unittest.main()
