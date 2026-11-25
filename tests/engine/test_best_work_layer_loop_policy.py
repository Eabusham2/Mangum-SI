"""Real branch policy and scheduler over inert owners, no neural execution."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
tree = ast.parse((CORE / "best_work_layer_loop.py").read_text())
function = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
calls = []
def eligible(decoder, policy):
    calls.append((decoder, policy))
    return dict(policy) if decoder.eligible else None
namespace = {"decoder_layer_loop_policy": eligible}
exec(compile(ast.Module(body=[function], type_ignores=[]), "real-best-work-loop-policy", "exec"), namespace)
resolve = namespace[function.name]
spec = importlib.util.spec_from_file_location("inert_loop_scheduler", CORE / "best_work.py")
best = importlib.util.module_from_spec(spec); sys.modules[spec.name] = best; spec.loader.exec_module(best)


class BranchLoopPolicyTests(unittest.TestCase):
    def setUp(self): calls.clear()

    def test_ordinary_and_alternating_comparison_branches_do_not_call_loop_resolver(self):
        decoder = SimpleNamespace(eligible=True)
        for index in range(17):
            result = resolve(decoder, best.BranchSpec(index, 7 + index * 7919, .65, index == 0))
            if index % 2 == 0: self.assertIsNone(result)
            else:
                self.assertEqual(result, {"version": 1, "method": "anchored-euler", "steps": 2,
                    "width": 4, "anchor": .5, "cache": "first", "integrationTime": 1})
        self.assertEqual(len(calls), 8)

    def test_policy_does_not_claim_an_unavailable_middle_window(self):
        self.assertIsNone(resolve(SimpleNamespace(eligible=False), best.BranchSpec(1, 7, .2)))
        self.assertEqual(len(calls), 1)

    def test_invalid_identity_cannot_turn_the_ordinary_branch_into_looped(self):
        for index, ordinary in ((0, False), (1, True), (True, False), (-1, False), (17, False), (1, 0)):
            with self.subTest(index=index, ordinary=ordinary), self.assertRaises(ValueError):
                resolve(SimpleNamespace(eligible=True), SimpleNamespace(index=index, ordinary=ordinary))
        self.assertEqual(calls, [])

    def test_policy_values_are_owned_and_not_shared_mutable_defaults(self):
        decoder = SimpleNamespace(eligible=True)
        first = resolve(decoder, best.BranchSpec(1, 7, .2)); first["steps"] = 3
        second = resolve(decoder, best.BranchSpec(3, 9, .5))
        self.assertEqual(second["steps"], 2)

    def test_actual_search_retains_baseline_and_can_select_a_looped_candidate(self):
        seen, released = [], []
        decoder = SimpleNamespace(eligible=True)
        class Session:
            done = False
            def __init__(self, specification):
                self.specification = specification
                self.mean_log_probability = -.01 if specification.index == 1 else -10.
            def advance(self): self.done = True; return None
            def close(self): pass
        def start(specification):
            policy = resolve(decoder, specification)
            seen.append((specification.index, policy))
            return Session(specification), {"layerLoop": policy}, lambda: released.append(specification.index)
        result = best.run_best_work(seed=7, ordinary_temperature=.65, normalized_entropy=.5,
            exploration_budget=4, start=start,
            finish=lambda specification, _session, metadata: {"text": "same inert answer", **metadata},
            cancelled=lambda: False, steered=lambda: False)
        self.assertEqual([index for index, _policy in seen], [0, 1, 2, 3, 4])
        self.assertEqual([index for index, policy in seen if policy], [1, 3])
        chosen = result["candidates"][result["selected"]]
        self.assertEqual(chosen["index"], 1)
        self.assertIsNotNone(chosen["layerLoop"])
        self.assertFalse(result["selection"]["correctnessProven"])
        self.assertEqual(sorted(released), list(range(5)))


if __name__ == "__main__": unittest.main()
