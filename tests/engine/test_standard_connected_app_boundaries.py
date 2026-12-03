"""DRAFT exact method/expression boundaries, NOT real chat/merge lifecycle.

The actual connected driver consumes a real numeric-operator iterator, not a
sampler or fabricated completion receipt. Its input Tensor remains the input;
no generated reply, exact-memory receipt or full Brain is invented. The media
case evaluates only the exact final result expression with the actual owner
selector; it does NOT run/qualify Brain._train_media.
"""
import ast
from pathlib import Path
import unittest

import torch

import test_standard_connected_runtime as _fixture_standard_connected_runtime
from omni_core import brain as B
from omni_core import generation_invocation as I
from omni_core import standard_connected_runtime as C
from omni_core.standard_connected_learning import has_standard_learning_owners


ACTIVITIES = {"last_generation_ultra_activity", "last_generation_standard_activity", C.ACTIVITY_FIELD}


class StandardConnectedAppBoundaryCases(unittest.TestCase):
    def setUp(self):
        # Only helper setup/teardown is composed. None of the seven parked
        # test methods is invoked or inherited by this new class.
        self.fixture = _fixture_standard_connected_runtime.StandardConnectedOperatorCases("runTest")
        self.addCleanup(self.cleanup_fixture)
        self.fixture.setUp()

    def cleanup_fixture(self):
        # Propagate the actual ExitStack ACK/failure to THIS test outcome;
        # a nested TestCase.doCleanups() boolean must not hide its errors.
        result = None if self._outcome is None else self._outcome.result
        if result is not None and any(test is self for test, _error in (*result.failures, *result.errors)):
            self.fixture.retain_scratch = True
        stack = getattr(self.fixture, "stack", None)
        if stack is not None: stack.close()
        self.fixture._cleanups.clear()  # same callback already acknowledged

    def numeric_iterator(self, brain, capture, *, invalid=False):
        """One actual no-grad operator advance; ZERO sampling/output tokens."""
        frame = I.current_generation_invocation()
        if frame is None: raise AssertionError("actual driver did not install its owned invocation")
        inputs = torch.tensor([[1, 65]])
        self.fixture.step(brain.decoder, frame, inputs)
        capture["frame"] = frame
        capture["cohort"] = frame.state_for(brain.decoder)[C.ACTIVITY_FIELD]
        capture["metadata"] = [(node, dict(frame.state_for(node))) for node in frame.owners.values()]
        if invalid: frame.state_for(brain.decoder)["_modules"] = {}
        yield {"numericOperatorBoundary": True}  # local test event, NOT a token/action/receipt
        return inputs, []

    @torch.no_grad()
    def test_owned_driver_publishes_actual_root_and_nested_metadata_before_retirement_not_into_foreign_frame(self):
        brain, _graph = self.fixture.graph(nested=True)
        capture = {}
        iterator = C.drive_generation(brain.decoder, self.numeric_iterator(brain, capture))
        self.addCleanup(iterator.close)
        self.assertEqual(next(iterator), {"numericOperatorBoundary": True})
        self.assertIsNone(I.current_generation_invocation())
        foreign = self.fixture.frame(brain.decoder)
        original_foreign = {name: dict(values) for name, values in foreign.metadata.items()}
        with foreign.activate():
            with self.assertRaises(StopIteration) as completed: next(iterator)
            self.assertIs(I.current_generation_invocation(), foreign)
        self.assertEqual(completed.exception.value[0].tolist(), [[1, 65]])
        self.assertEqual(completed.exception.value[1], [])  # no sampled probability/entropy is fabricated
        self.assertTrue(capture["cohort"].closed)
        for node, state in capture["metadata"]:
            for name, value in state.items():
                if name not in ACTIVITIES:
                    self.assertIs(node.__dict__[name], value)  # same actual admitted allocation, no clone
                else:
                    self.assertNotIn(name, node.__dict__)  # no retired activity authority exported
        self.assertTrue(any(node is not brain.decoder and "last_generation_neural_state" in state
            for node, state in capture["metadata"]))
        for name, values in original_foreign.items():
            self.assertEqual(set(values), set(foreign.metadata[name]))
            for key, value in values.items(): self.assertIs(foreign.metadata[name][key], value)
        self.fixture.limits()

    @torch.no_grad()
    def test_external_invocation_driver_keeps_actual_metadata_and_activity_private_until_its_real_owner_closes(self):
        brain, _graph = self.fixture.graph()
        frame, capture = self.fixture.frame(brain.decoder), {}
        original = dict(brain.decoder.__dict__)
        with frame.activate():
            iterator = C.drive_generation(brain.decoder, self.numeric_iterator(brain, capture))
            self.addCleanup(iterator.close)
            next(iterator)
            with self.assertRaises(StopIteration): next(iterator)
        self.assertFalse(capture["cohort"].closed)
        self.assertIs(frame.state_for(brain.decoder)[C.ACTIVITY_FIELD], capture["cohort"])
        for name in I.GENERATION_FIELDS:
            self.assertEqual(name in original, name in brain.decoder.__dict__)
            if name in original: self.assertIs(brain.decoder.__dict__[name], original[name])
        frame.close_ultra_activity()
        self.assertTrue(capture["cohort"].closed)
        self.fixture.limits()

    @torch.no_grad()
    def test_owned_driver_rejects_undeclared_metadata_before_any_result_slot_or_model_registry_write(self):
        brain, _graph = self.fixture.graph()
        capture, modules, before = {}, brain.decoder._modules, dict(brain.decoder.__dict__)
        iterator = C.drive_generation(brain.decoder, self.numeric_iterator(brain, capture, invalid=True))
        self.addCleanup(iterator.close)
        next(iterator)
        with self.assertRaisesRegex(ValueError, "undeclared metadata"): next(iterator)
        self.assertIs(brain.decoder._modules, modules)
        for name in I.GENERATION_FIELDS:
            self.assertEqual(name in before, name in brain.decoder.__dict__)
            if name in before: self.assertIs(brain.decoder.__dict__[name], before[name])
        self.assertTrue(capture["cohort"].closed)  # rejection still retires its own actual frame
        self.fixture.limits()

    def test_exact_media_result_expression_uses_actual_connected_owner_without_fake_pending_cleanup_authority(self):
        brain, _graph = self.fixture.graph()
        parsed = ast.parse(Path(B.__file__).read_text())
        owner = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "_train_media")
        expressions = [value for node in ast.walk(method) if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)
            for key, value in zip(node.value.keys, node.value.values) if key is None and isinstance(value, ast.IfExp)
            and isinstance(value.body, ast.Dict)
            and any(isinstance(name, ast.Constant) and name.value == "regional_learning_cleanup_pending" for name in value.body.keys)]
        self.assertEqual(len(expressions), 1)
        test = expressions[0].test
        self.assertIsInstance(test, ast.Call)
        self.assertIsInstance(test.func, ast.Name)
        self.assertEqual(test.func.id, "has_standard_learning_owners")
        # Exact production result expression; no whole method, fake current
        # receipt/retirement owner, learning or permission grant is executed.
        result = eval(compile(ast.Expression(expressions[0]), str(B.__file__), "eval"),
            {"has_standard_learning_owners": has_standard_learning_owners, "float": float, "bool": bool}, {"self": brain})
        self.assertEqual(result, {"regional_learning_cleanup_pending": 0.})
        self.assertNotIn("standard_regional", brain.decoder._modules)
        self.fixture.limits()


if __name__ == "__main__": unittest.main()
