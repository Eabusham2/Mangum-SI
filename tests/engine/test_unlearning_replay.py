"""Physical/eligible replay component checks; never creates a native brain."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

import torch

from omni_core.offload import DurableReplayBuffer
from omni_core.unlearning_replay import ReplayLearningView


class EligibleReplayComponentTests(unittest.TestCase):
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
