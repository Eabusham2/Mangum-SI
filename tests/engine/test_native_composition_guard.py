"""NEW cheap wrapper-provenance controls; no model/host/source/cursor."""
from contextlib import ExitStack
import hashlib
import inspect
import sys
import unittest
from unittest.mock import patch

from omni_core import brain as B, model as M
from omni_core.whole_path_scheduler import owned_memory_effect
from native_composition_guard import NumericLearningStepGuard


class NativeCompositionGuardCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        for owner in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("no full constructor")))

    @staticmethod
    def invoke(guard, operation):
        def profile(frame, event, _argument):
            if event == "call": guard.observe(frame)
        before = sys.getprofile()
        sys.setprofile(profile)
        try: return operation()
        finally: sys.setprofile(before)

    def test_actual_decorator_zero_is_observed_exactly_once(self):
        calls = []
        @owned_memory_effect("experience-learning")
        def learn(owner, text, *, steps, source):
            calls.append(steps); return "actual-inert-zero-body"
        guard = NumericLearningStepGuard(learn)
        self.assertIsNot(guard.code, learn.__code__)
        self.assertEqual(self.invoke(guard, lambda: learn(object(), "A", steps=0, source="self")), "actual-inert-zero-body")
        self.assertEqual(calls, [0]); self.assertEqual(guard.rejected, 0)
        self.assertEqual(guard.observations, [{"steps": 0, "source": "self", "textSha256": hashlib.sha256(b"A").hexdigest()}])

    def test_positive_step_is_refused_before_the_actual_callback_body(self):
        calls = []
        @owned_memory_effect("experience-learning")
        def learn(owner, text, *, steps, source):
            calls.append(steps)
        guard = NumericLearningStepGuard(learn)
        with self.assertRaisesRegex(AssertionError, "positive or implicit-step"):
            self.invoke(guard, lambda: learn(object(), "A", steps=1, source="self"))
        self.assertEqual(calls, []); self.assertEqual(guard.observations, []); self.assertEqual(guard.rejected, 1)

    def test_unrelated_method_with_the_same_production_wrapper_is_ignored(self):
        @owned_memory_effect("experience-learning")
        def learn(owner, text, *, steps, source): return steps
        @owned_memory_effect("different-inert-operation")
        def unrelated(owner, text, *, steps, source): return "not-learning"
        self.assertIs(learn.__code__, unrelated.__code__)
        guard = NumericLearningStepGuard(learn)
        self.assertEqual(self.invoke(guard, lambda: unrelated(object(), "not a model", steps=7, source="inert")), "not-learning")
        self.assertEqual(guard.observations, []); self.assertEqual(guard.rejected, 0)

    def test_actual_brain_body_has_bound_steps_without_invocation(self):
        method = B.AdaptiveBrain._learn_experience_impl
        guard = NumericLearningStepGuard(method)
        body = inspect.unwrap(method)
        self.assertIs(guard.code, body.__code__)
        self.assertIsNot(guard.code, method.__code__)
        self.assertIn("steps", inspect.signature(body).parameters)
        self.assertIn("steps", guard.code.co_varnames)
