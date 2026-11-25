"""Extract Ponder control over inert arithmetic callbacks, no neural model."""
from __future__ import annotations

import ast
import copy
import importlib.util
import math
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("pure_ponder_frontier", CORE / "ponder_frontier.py")
frontiers = importlib.util.module_from_spec(spec); spec.loader.exec_module(frontiers)
source = ast.parse((CORE / "brain.py").read_text())
method = copy.deepcopy(next(node for node in ast.walk(source) if isinstance(node, ast.FunctionDef) and node.name == "_native_pre_speech_ponder"))
method.decorator_list = []
method.body = [node for node in method.body if not isinstance(node, ast.ImportFrom)]
namespace = {"torch": torch, "F": F, "time": time, "ACTION_KINDS": ("talk", "ponder"),
    "ChatGenerationCancelled": type("ChatGenerationCancelled", (RuntimeError,), {}),
    "NativePonderSuspended": frontiers.NativePonderSuspended,
    "validate_ponder_frontier": frontiers.validate_ponder_frontier}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.parse("from __future__ import annotations").body[0], method], type_ignores=[])), "inert-private-ponder", "exec"), namespace)
run = namespace["_native_pre_speech_ponder"]


class Owner:
    """Plain tensors and arithmetic functions, no nn.Module/brain/optimizer."""
    def __init__(self):
        self.calls, self.stop_at = 0, None
        self.liquid_state = torch.zeros((1, 3))
        self.population = SimpleNamespace(membrane=torch.zeros(3), spike_count=torch.zeros(3))
        self.router = SimpleNamespace(population=self.population, route=self.route)
        self.config = SimpleNamespace(liquid_dynamics=True, spiking_dynamics=True)
        self.resource_policy = SimpleNamespace(status=lambda: {}, reserve_ram=lambda *_: nullcontext())
        self.decoder = SimpleNamespace(internal_action_policy=lambda _: torch.tensor([[0., 1.]]))
        self.idea_adapter = lambda value: value * .9
        self.liquid = lambda current, state, elapsed: (state * .5 + current * .1, {"threshold_offset": torch.zeros(1)})
    def route(self, value, **_):
        self.calls += 1
        self.population.membrane.add_(value[0])
        self.population.spike_count.add_(1)
        return value + .01, {}
    def suspended(self): return self.stop_at is not None and self.calls >= self.stop_at


def execute(owner, **kwargs):
    return run(owner, torch.ones((1, 3)), torch.ones((1, 3)), seed=17, confidence=.4,
        noise=.02, capture_suspension=True, suspension_check=owner.suspended, **kwargs)


class PrivatePonderFrontierTests(unittest.TestCase):
    def test_pause_resume_matches_uninterrupted_arithmetic_and_pass_frontier(self):
        baseline = Owner(); expected, original = execute(baseline)
        paused = Owner(); paused.stop_at = 2
        completed = []
        with self.assertRaises(frontiers.NativePonderSuspended) as stopped:
            execute(paused, completion_callback=completed.append)
        frontier = stopped.exception.frontier
        self.assertEqual(frontier["passes"], 2)
        self.assertEqual(frontier["routerSteps"], 4)
        self.assertEqual(completed, [])
        self.assertTrue(torch.equal(paused.population.membrane, torch.zeros(3)))
        self.assertTrue(torch.equal(paused.population.spike_count, torch.zeros(3)))
        resumed = Owner()
        result, trace = execute(resumed, resume_state=frontier)
        self.assertTrue(torch.equal(result, expected))
        self.assertEqual(trace["passes"], original["passes"])
        self.assertEqual(resumed.calls + paused.calls, baseline.calls)
        self.assertEqual(trace["router_steps"], original["router_steps"])
        self.assertTrue(trace["completed"])
        self.assertTrue(torch.equal(resumed.population.membrane, torch.zeros(3)))
    def test_resume_does_not_redraw_exploration_or_advance_global_rng(self):
        paused = Owner(); paused.stop_at = 1
        with self.assertRaises(frontiers.NativePonderSuspended) as stopped: execute(paused)
        original = torch.randn
        before = torch.get_rng_state().clone()
        def fail(*_args, **_kwargs): self.fail("resume redrew the saved private exploration")
        torch.randn = fail
        try: execute(Owner(), resume_state=stopped.exception.frontier)
        finally: torch.randn = original
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
    def test_invalid_seed_shape_nonfinite_and_counts_are_rejected(self):
        paused = Owner(); paused.stop_at = 1
        with self.assertRaises(frontiers.NativePonderSuspended) as stopped: execute(paused)
        for changes in ({"seed": 12}, {"passes": True}, {"elapsedSeconds": float("inf")},
            {"current": torch.zeros(3)}, {"anchor": torch.full((1, 3), float("nan"))}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                execute(Owner(), resume_state={**stopped.exception.frontier, **changes})
    def test_cancel_after_resume_restores_the_live_owner_activity(self):
        paused = Owner(); paused.stop_at = 1
        with self.assertRaises(frontiers.NativePonderSuspended) as stopped: execute(paused)
        resumed = Owner()
        with self.assertRaises(namespace["ChatGenerationCancelled"]):
            execute(resumed, resume_state=stopped.exception.frontier, cancel_check=lambda: True)
        self.assertTrue(torch.equal(resumed.population.membrane, torch.zeros(3)))
        self.assertTrue(torch.equal(resumed.population.spike_count, torch.zeros(3)))
    def test_private_episode_pause_does_not_fabricate_finished_or_failed_decision(self):
        tree = ast.parse((CORE / "ponder_episode.py").read_text())
        class RemoveRelative(ast.NodeTransformer):
            def visit_ImportFrom(self, node): return None if node.level else node
        tree = RemoveRelative().visit(tree)
        scope = {"NativePonderSuspended": frontiers.NativePonderSuspended}
        exec(compile(ast.fix_missing_locations(tree), "inert-ponder-episode", "exec"), scope)
        action = {"kind": "ponder", "actionId": "a" * 32, "arguments": {}}
        ledger = SimpleNamespace(actions={"key": action}, active_ponder_action_id=None)
        with self.assertRaises(frontiers.NativePonderSuspended):
            with scope["NativePonderEpisode"](ledger, action, suspension_type=frontiers.NativePonderSuspended):
                raise frontiers.NativePonderSuspended({"inert": True})
        self.assertIsNone(ledger.active_ponder_action_id)
        self.assertEqual(action["arguments"], {})
        # The same selected action can own the resumed private episode.
        with scope["NativePonderEpisode"](ledger, action) as episode:
            episode.finish({"completed": True})
        self.assertTrue(action["arguments"]["completedInTurn"])


if __name__ == "__main__": unittest.main()
