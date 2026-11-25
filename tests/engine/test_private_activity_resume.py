"""Actual activity/cursor control over inert heads and small tensors only."""
from __future__ import annotations

import ast
import copy
import importlib.util
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("pure_pending_activity_frontier", CORE / "ponder_frontier.py")
frontier = importlib.util.module_from_spec(spec); spec.loader.exec_module(frontier)


def method(file, name, namespace):
    node = copy.deepcopy(next(node for node in ast.walk(ast.parse((CORE / file).read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == name))
    node.decorator_list = []
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.parse("from __future__ import annotations").body[0], node], type_ignores=[])),
        "inert-pending-native-activity", "exec"), namespace)
    return namespace[name]


class Ledger:
    def __init__(self): self.actions, self.stop_selected, self.registered = {}, False, 0
    def register(self, action, **_):
        self.registered += 1
        value = {**action, "arguments": {}, "actionId": "a" * 32}
        self.actions["selected"] = value
        return value


class PendingActivityTests(unittest.TestCase):
    def setup_callback(self):
        ledger = Ledger(); calls = []
        def select(*_, **__):
            calls.append("choose")
            return {}, [{"kind": "ponder", "confidence": .4, "arguments": {}}]
        def ponder(state, _other, **options):
            calls.append(("ponder", options["resume_state"]))
            if options["resume_state"] is None:
                raise frontier.NativePonderSuspended({"savedPass": 2})
            return state + 1, {"completed": True, "passes": 3, "stop_reason": "learned-action-transition"}
        owner = SimpleNamespace(config=SimpleNamespace(vocab_size=261, max_seq_len=16),
            decoder=SimpleNamespace(action_policy=lambda _: torch.tensor([[1., 0.]]), internal_action_policy=lambda _: torch.tensor([[0., 1.]])),
            _select_structured_actions=select, _selected_native_ponder=ponder)
        space = {"torch": torch, "math": math, "NativePonderSuspended": frontier.NativePonderSuspended,
            "NativeActivitySuspended": frontier.NativeActivitySuspended, "decode_ponder_self_report": lambda *_args, **_kwargs: None}
        make = method("brain.py", "_generation_activity_callback", space)
        options = dict(schemas=[], input_text="inert", assembly_ids=[], organic_state={}, action_cue=torch.zeros((1, 3)),
            ledger=ledger, seed=7, exact_private_suspension=True)
        return owner, ledger, calls, make, options
    def test_resume_keeps_selected_action_and_decision_index_without_resampling_heads(self):
        owner, ledger, calls, make, options = self.setup_callback()
        callback = make(owner, **options)
        with self.assertRaises(frontier.NativeActivitySuspended): callback(torch.ones((1, 3)), 0, .3)
        state = callback.suspension_state()
        self.assertEqual(state["decisionIndex"], 1)
        self.assertEqual(state["pendingPonder"]["frontier"], {"savedPass": 2})
        resumed = make(owner, **options, continuation_state=state)
        result = resumed(torch.ones((1, 3)), 0, .3)
        self.assertTrue(result["recomputeBeforeSpeech"])
        self.assertEqual(calls, ["choose", ("ponder", None), ("ponder", {"savedPass": 2})])
        self.assertEqual(ledger.registered, 1)
        self.assertEqual(resumed.suspension_state()["decisionIndex"], 1)
        self.assertNotIn("pendingPonder", resumed.suspension_state())
    def test_pending_action_cannot_move_to_another_prefix_or_visible_emitter(self):
        owner, ledger, calls, make, options = self.setup_callback()
        callback = make(owner, **options)
        with self.assertRaises(frontier.NativeActivitySuspended): callback(torch.ones((1, 3)), 0, .3)
        state = callback.suspension_state()
        resumed = make(owner, **options, continuation_state=state)
        with self.assertRaises(ValueError): resumed(torch.ones((1, 3)), 1, .3)
        with self.assertRaises(ValueError): make(owner, **options, emit=lambda *_: self.fail("must not emit"))
        self.assertEqual(ledger.registered, 1)
    def test_pending_action_requires_its_original_ledger(self):
        owner, ledger, calls, make, options = self.setup_callback()
        callback = make(owner, **options)
        with self.assertRaises(frontier.NativeActivitySuspended): callback(torch.ones((1, 3)), 0, .3)
        state = callback.suspension_state(); ledger.actions.clear()
        resumed = make(owner, **options, continuation_state=state)
        with self.assertRaises(ValueError): resumed(torch.ones((1, 3)), 0, .3)
    def test_pending_sample_cursor_validation_preserves_uncommitted_rng_and_geometry(self):
        validate = method("generation_cursor.py", "validate", {"torch": torch, "math": math})
        inputs = torch.tensor([[1, 260]])
        rng = torch.Generator().get_state()
        pending = {"step": 0, "token": torch.tensor([[68]]), "logProbability": -.2, "entropy": .3, "speechRngState": rng.clone()}
        cursor = SimpleNamespace(generated=inputs, input_length=2, token_budget=3, entropies=[],
            emission_start=2, last_text_boundary=2, rng_state=rng, window_start=0, text_boundaries=None,
            pending_activity=pending, exact_context_tokens=None, exact_context_proof=None,
            options={"context_capacity": 16}, minimum_context_tokens=lambda: 2)
        validate(cursor, inputs, {"context_capacity": 16})
        for change in ({"step": 1}, {"logProbability": .2}, {"entropy": float("nan")},
            {"token": torch.tensor([[1, 2]])}, {"speechRngState": torch.ones(2)}):
            cursor.pending_activity = {**pending, **change}
            with self.subTest(change=list(change)), self.assertRaises(ValueError): validate(cursor, inputs, {"context_capacity": 16})
    def test_real_loop_reuses_the_pending_sample_before_any_forward_dispatch(self):
        source = (CORE / "model.py").read_text()
        tree = ast.parse(source)
        loop = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_generate_scoped_iter")
        cases = [node for node in ast.walk(loop) if isinstance(node, ast.If) and ast.unparse(node.test) == "pending_activity is not None"]
        self.assertEqual(len(cases), 1)
        pending_branch = ast.get_source_segment(source, cases[0])
        self.assertLess(pending_branch.index('sampled = (pending_activity["token"]'), pending_branch.index("elif _defer_forward:"))
        self.assertIn("except NativeActivitySuspended:", ast.get_source_segment(source, loop))
        self.assertIn("pending_activity=pending_activity", ast.get_source_segment(source, loop))


if __name__ == "__main__": unittest.main()
