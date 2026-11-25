"""Official interpreter metadata only; no Torch, model or provider."""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
import threading
from types import ModuleType
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("_execution_instrumentation_component",
    ROOT / "engine/omni_core/execution_instrumentation.py")
P = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = P; SPEC.loader.exec_module(P)


def example(): return "test".encode()


@contextmanager
def monitored(code, event, callback):
    monitoring = sys.monitoring
    tool = next((slot for slot in range(5, -1, -1) if monitoring.get_tool(slot) is None), None)
    if tool is None: raise unittest.SkipTest("all interpreter monitoring slots are in use")
    monitoring.use_tool_id(tool, "Omni component metadata check")
    previous_global, previous_local = monitoring.get_events(tool), monitoring.get_local_events(tool, code)
    previous_callback = monitoring.register_callback(tool, event, callback)
    try:
        yield monitoring, tool
    finally:
        if monitoring.get_tool(tool) is None: monitoring.use_tool_id(tool, "Omni component cleanup")
        monitoring.set_events(tool, previous_global)
        monitoring.set_local_events(tool, code, previous_local)
        monitoring.register_callback(tool, event, previous_callback)
        monitoring.free_tool_id(tool)


class ExecutionInstrumentationCases(unittest.TestCase):
    def test_clear_real_current_interpreter(self):
        self.assertTrue(P.python_callbacks_clear((example.__code__,)))
    def test_code_tree_contains_actual_nested_code_without_structural_dedup(self):
        def outer():
            def inner(): return 3
            return inner()
        clone = example.__code__.replace()
        tree = P.callback_code_tree((outer.__code__, example.__code__, clone))
        self.assertIsNotNone(tree)
        self.assertTrue(any(code.co_name == "inner" for code in tree))
        self.assertTrue(any(code is example.__code__ for code in tree))
        self.assertTrue(any(code is clone for code in tree))
    def test_code_tree_unknown_and_oversized_metadata_declines(self):
        self.assertIsNone(P.callback_code_tree((example,)))
        self.assertIsNone(P.callback_code_tree((example.__code__,), limit=0))
        self.assertIsNone(P.callback_code_tree((example.__code__, example.__code__.replace()), limit=1))
        self.assertIsNone(P.callback_code_tree((example.__code__,), limit=8193))
    def test_empty_or_non_code_closure_cannot_prove_local_callbacks_clear(self):
        self.assertFalse(P.python_callbacks_clear((example,)))
        self.assertFalse(P.python_callbacks_clear(iter((example.__code__,))))
        if sys.version_info >= (3, 12): self.assertFalse(P.python_callbacks_clear(()))
    def test_current_profile_forces_original_path(self):
        previous = sys.getprofile()
        try:
            sys.setprofile(lambda *_args: None)
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))
        finally: sys.setprofile(previous)
    def test_current_trace_forces_original_path(self):
        previous = sys.gettrace()
        try:
            sys.settrace(lambda *_args: None)
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))
        finally: sys.settrace(previous)
    def test_future_thread_profile_is_an_explicit_separate_precondition(self):
        previous = threading.getprofile()
        try:
            threading.setprofile(lambda *_args: None)
            self.assertTrue(P.python_callbacks_clear((example.__code__,)))
            self.assertFalse(P.python_callbacks_clear((example.__code__,), include_future_threads=True))
        finally: threading.setprofile(previous)
    def test_future_thread_trace_is_checked_when_requested(self):
        previous = threading.gettrace()
        try:
            threading.settrace(lambda *_args: None)
            self.assertFalse(P.python_callbacks_clear((example.__code__,), include_future_threads=True))
        finally: threading.settrace(previous)
    def test_replaced_profile_getter_is_unknown_even_if_it_returns_none(self):
        with patch.object(sys, "getprofile", lambda: None):
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))
    def test_missing_old_threading_queries_import_and_decline_only_the_unknown_future_proof(self):
        spec = importlib.util.spec_from_file_location("_old_threading_instrumentation_component", SPEC.origin)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"threading": ModuleType("threading")}): spec.loader.exec_module(module)
        self.assertTrue(module.python_callbacks_clear((example.__code__,)))
        self.assertFalse(module.python_callbacks_clear((example.__code__,), include_future_threads=True))
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_global_events_force_original_path(self):
        with monitored(example.__code__, sys.monitoring.events.LINE, lambda *_args: None) as (m, tool):
            m.set_events(tool, m.events.LINE)
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_local_events_are_checked_even_when_global_masks_are_empty(self):
        with monitored(example.__code__, sys.monitoring.events.LINE, lambda *_args: None) as (m, tool):
            m.set_local_events(tool, example.__code__, m.events.LINE)
            self.assertEqual(m.get_events(tool), 0)
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_freed_tool_local_events_and_callback_are_not_treated_as_clear(self):
        called = []
        with monitored(example.__code__, sys.monitoring.events.LINE, lambda *_args: called.append(1)) as (m, tool):
            m.set_local_events(tool, example.__code__, m.events.LINE)
            m.free_tool_id(tool)
            self.assertIsNone(m.get_tool(tool))
            self.assertNotEqual(m.get_local_events(tool, example.__code__), 0)
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))
            example()
            self.assertTrue(called)
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_distinct_equal_code_objects_have_independent_local_event_masks(self):
        clone = example.__code__.replace()
        self.assertEqual(clone, example.__code__); self.assertIsNot(clone, example.__code__)
        with monitored(clone, sys.monitoring.events.LINE, lambda *_args: None) as (m, tool):
            m.set_local_events(tool, clone, m.events.LINE)
            self.assertEqual(m.get_local_events(tool, example.__code__), 0)
            self.assertFalse(P.python_callbacks_clear((example.__code__, clone)))
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_c_builtin_call_is_observed_on_the_original_caller_code(self):
        called = []
        with monitored(example.__code__, sys.monitoring.events.CALL, lambda *_args: called.append(1)) as (m, tool):
            m.set_local_events(tool, example.__code__, m.events.CALL)
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))
            example(); self.assertTrue(called)
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_clear_result_is_never_cached(self):
        self.assertTrue(P.python_callbacks_clear((example.__code__,)))
        with monitored(example.__code__, sys.monitoring.events.LINE, lambda *_args: None) as (m, tool):
            m.set_local_events(tool, example.__code__, m.events.LINE)
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))
        self.assertTrue(P.python_callbacks_clear((example.__code__,)))
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_unknown_monitoring_query_is_not_an_empty_mask_proof(self):
        with patch.object(sys.monitoring, "get_local_events", lambda *_args: 0):
            self.assertFalse(P.python_callbacks_clear((example.__code__,)))


if __name__ == "__main__": unittest.main()
