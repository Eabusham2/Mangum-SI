"""Inert owner-serial Ponder alternatives; no brain or weights are opened."""
import threading
import unittest
from types import SimpleNamespace

from omni_core.best_work_ponder import search_ponder_alternatives
from omni_core.chat_branch_steering import bind_branch_steering
from omni_core.offload import NeuralStateResourcePause


def thought(action="talk", confidence=.8, *, completed=True, passes=2):
    return {"completed": completed, "passes": passes, "continuationAction": action,
            "continuationScores": {action: confidence}}


class BestWorkPonderTests(unittest.TestCase):
    def setUp(self):
        self.grants, self.retired = [], []
        self.frames = []
        self.decline = False

    def reserve(self, size, label):
        if self.decline:
            raise NeuralStateResourcePause("fixture RAM refusal", {"memoryPressure": True})
        index = len(self.grants)
        self.grants.append((size, label))
        return SimpleNamespace(release=lambda: self.retired.append(index))

    def search(self, evaluate, **options):
        return search_ponder_alternatives(**{
            "turn_id": "test-turn", "phase": "turn-ponder", "seed": 451, "entropy": .6, "branch_budget": 16,
            "resource_policy": SimpleNamespace(reserve_ram=self.reserve), "estimated_branch_bytes": 65_540,
            "evaluate": evaluate, "progress": self.frames.append, **options})

    def test_same_policy_declines_simple_ponder_and_user_pause_without_side_effects(self):
        def must_not_start(*_args): self.fail("unneeded private branch")
        self.assertIsNone(self.search(must_not_start, entropy=.2))
        self.assertIsNone(self.search(must_not_start, suspend_check=lambda: True))
        self.assertEqual(self.grants, [])
        self.assertEqual(self.frames, [])

    def test_selects_real_ponder_action_consensus_without_fake_output(self):
        ran = []
        def evaluate(spec, directions, _report_progress):
            self.assertEqual(directions, ())
            ran.append(spec.index)
            return f"private-vector-{spec.index}", [thought("talk", .95), thought("tool", .7),
                thought("tool", .9), thought("tool", .99, completed=False)][spec.index]
        selected = self.search(evaluate)
        self.assertEqual(ran, [0, 1, 2, 3])
        self.assertEqual(sorted(self.retired), ran)
        self.assertEqual(selected["bias"], "private-vector-2")
        self.assertEqual(selected["seed"], 451 + 2 * 7919)
        self.assertEqual(selected["trace"]["continuationAction"], "tool")
        self.assertEqual(self.frames[-1]["selectedBranch"], 2)
        self.assertEqual(self.frames[-1]["completedBranches"], 4)
        for frame in self.frames:
            self.assertEqual(frame["totalCandidateTokens"], 0)
            self.assertEqual(frame["tokensPerSecond"], 0.)
            self.assertNotIn("text", {key for branch in frame["branches"] for key in branch})

    def test_broadcast_revises_ready_thought_and_queued_branch_sees_specific_steer(self):
        owner, lock = SimpleNamespace(best_work_episode=None), threading.RLock()
        ran = []
        def evaluate(spec, directions, _report_progress):
            ran.append((spec.index, tuple(text for _, text in directions)))
            if spec.index == 1 and not directions:
                episode = owner.best_work_episode
                self.assertTrue(episode.offer(None, "every branch"))
                self.assertTrue(episode.offer(2, "only branch two"))
            return spec.index, thought(confidence=.7 + .05 * spec.index)
        with bind_branch_steering(owner, lock, owner_check=lambda: True):
            selected = self.search(evaluate, branch_budget=2)
            self.assertFalse(owner.best_work_episode.offer(None, "too late"))
        self.assertEqual(ran, [(0, ()), (1, ()), (2, ("every branch", "only branch two")),
                               (0, ("every branch",)), (1, ("every branch",))])
        self.assertEqual(selected["directions"], ((1, "every branch"), (2, "only branch two")))

    def test_incomplete_resource_attempt_returns_to_the_live_ponder_owner(self):
        self.assertIsNone(self.search(lambda *_: (None, thought(completed=False)), entropy=.1, manual=True))
        self.assertNotIn("selectedBranch", self.frames[-1])
        self.assertEqual(self.frames[-1]["stopReason"], "ponder-incomplete")
        self.assertEqual(sorted(self.retired), list(range(len(self.grants))))
        self.decline = True
        self.assertIsNone(self.search(lambda *_: self.fail("RAM refused before evaluation")))

    def test_pause_after_first_private_thought_does_not_persist_speculative_state(self):
        ran = []
        def evaluate(spec, _directions, _report_progress):
            ran.append(spec.index)
            return spec.index, thought()
        selected = self.search(evaluate, suspend_check=lambda: bool(ran), branch_budget=2)
        self.assertIsNone(selected)
        self.assertEqual(ran, [0])
        self.assertEqual(self.frames[-1]["stopReason"], "suspended")
        self.assertNotIn("selectedBranch", self.frames[-1])
        self.assertEqual(sorted(self.retired), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
