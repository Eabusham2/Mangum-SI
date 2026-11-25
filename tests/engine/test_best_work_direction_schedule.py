"""Inert direction timing, with no generated text or loaded brain."""
import threading
import unittest
from types import SimpleNamespace

from omni_core.chat_branch_steering import BranchSteeringEpisode, attach_selected_directions


class BestWorkDirectionScheduleTests(unittest.TestCase):
    def test_queue_remains_open_after_a_sample_until_atomic_selection(self):
        episode = BranchSteeringEpisode("episode", threading.Lock())
        self.assertTrue(episode.add_branch(0))
        self.assertTrue(episode.add_branch(1))
        self.assertTrue(episode.offer(None, "all before the first sample"))
        self.assertEqual(episode.directions(0), ((1, "all before the first sample"),))
        self.assertTrue(episode.offer(0, "after this sample started"))
        self.assertTrue(episode.offer(None, "broadcast in flight"))
        self.assertTrue(episode.offer(1, "queued only"))
        self.assertEqual(episode.directions(1), ((1, "all before the first sample"), (3, "broadcast in flight"), (4, "queued only")))
        self.assertTrue(episode.offer(None, "while one draft is ready"))
        self.assertEqual(episode.directions(0)[-1], (5, "while one draft is ready"))
        self.assertFalse(episode.finish(expected_revision=4))
        self.assertTrue(episode.finish(expected_revision=5))
        self.assertFalse(episode.offer(1, "already sealed"))

    def test_same_token_recomputes_are_replayed_separately_and_resume_exactly(self):
        def blend(text, bias): return bias + (text,)
        activity = SimpleNamespace(suspension_state=lambda: {"decisionIndex": 7})
        attach_selected_directions(activity, blend, directions=[(0, 0, "first"),
            (0, 1, "after ponder"), (0, 1, "same sweep"), (1, 0, "next token")])
        bias = activity.apply_best_work_directions((), 0)
        self.assertEqual(bias, ("first",))
        self.assertIsNone(activity.apply_best_work_directions(bias, 0))  # Not a new sweep.
        activity.recompute_best_work_directions(0)
        saved = activity.suspension_state()
        self.assertEqual(saved["decisionIndex"], 7)
        self.assertEqual(saved["bestWorkDirections"]["coordinate"], (0, 1))
        resumed = SimpleNamespace(suspension_state=lambda: {"decisionIndex": 7})
        attach_selected_directions(resumed, blend, checkpoint=saved["bestWorkDirections"])
        self.assertEqual(resumed.apply_best_work_directions(bias, 0), ("first", "after ponder", "same sweep"))
        self.assertEqual(resumed.apply_best_work_directions((), 1), ("next token",))
        self.assertNotIn("bestWorkDirections", resumed.suspension_state())


if __name__ == "__main__":
    unittest.main()
