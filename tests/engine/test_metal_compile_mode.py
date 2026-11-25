"""First-public-compile metadata only; no Metal/device/model computation."""
import functools
import importlib.util
import inspect
import os
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[2] / "engine/omni_core/metal_compile_mode.py"


def alias(name):
    spec = importlib.util.spec_from_file_location(name, PATH)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


MODE = alias("owned_compile_mode_unit")


class MetalCompileModeCases(unittest.TestCase):
    def fixture(self, callback=None):
        calls, sentinel = [], object()
        def compile_shader(source: str):
            """Original fake public API documentation."""
            calls.append(source)
            return callback(source) if callback is not None else sentinel
        torch = types.SimpleNamespace(__version__="2.10.0", version=types.SimpleNamespace(git_version=MODE._TORCH_GIT_REVISION),
            mps=types.SimpleNamespace(compile_shader=compile_shader))
        return torch, compile_shader, calls, sentinel

    def test_install_is_metadata_only_signature_return_and_keyword_behavior_are_preserved(self):
        torch, original, calls, sentinel = self.fixture()
        with patch.object(MODE, "_known_actual_compile", return_value=True), patch.dict(os.environ, {"PYTORCH_MPS_FAST_MATH": "0"}):
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))
            self.assertTrue(MODE.install_owned_metal_compile_recorder(torch))
            self.assertEqual(calls, [])
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))
            wrapped = torch.mps.compile_shader
            self.assertEqual(inspect.signature(wrapped), inspect.signature(original))
            self.assertEqual(wrapped.__doc__, original.__doc__)
            self.assertEqual(wrapped.__annotations__, original.__annotations__)
            self.assertIs(wrapped.__wrapped__, original)
            self.assertIs(wrapped(source="required-native-shader"), sentinel)
            self.assertEqual(calls, ["required-native-shader"])
            self.assertTrue(MODE.witnessed_safe_metal_compile(torch))
            with self.assertRaises(TypeError): wrapped()
            with self.assertRaises(TypeError): wrapped("a", "b")
            self.assertEqual(calls, ["required-native-shader"])

    def test_catalog_and_inspection_roles_never_install_or_compile(self):
        for role in ("catalog", "inspection", "unknown"):
            torch, original, calls, _sentinel = self.fixture()
            with patch.object(MODE, "_known_actual_compile", return_value=True):
                self.assertFalse(MODE.install_owned_metal_compile_recorder(torch, worker_role=role))
            self.assertIs(torch.mps.compile_shader, original)
            self.assertEqual(calls, [])
            self.assertNotIn(MODE._INSTALL_LOCK_ATTRIBUTE, vars(torch.mps))

    def test_safe_fast_and_explicit_empty_follow_native_flag_rule_without_modifying_environment(self):
        for value, expected in ((None, True), ("0", True), ("1", False), ("", False), ("false", False)):
            torch, _original, _calls, _sentinel = self.fixture()
            with patch.object(MODE, "_known_actual_compile", return_value=True), patch.dict(os.environ, {}, clear=True):
                if value is not None: os.environ["PYTORCH_MPS_FAST_MATH"] = value
                before = dict(os.environ)
                MODE.install_owned_metal_compile_recorder(torch)
                torch.mps.compile_shader("ordinary shader")
                self.assertEqual(MODE.witnessed_safe_metal_compile(torch), expected, value)
                self.assertEqual(dict(os.environ), before)

    def test_changed_current_flag_blocks_safe_without_changing_first_native_mode(self):
        torch, _original, _calls, _sentinel = self.fixture()
        with patch.object(MODE, "_known_actual_compile", return_value=True), patch.dict(os.environ, {"PYTORCH_MPS_FAST_MATH": "0"}):
            MODE.install_owned_metal_compile_recorder(torch); torch.mps.compile_shader("first")
            self.assertTrue(MODE.witnessed_safe_metal_compile(torch))
            os.environ["PYTORCH_MPS_FAST_MATH"] = "1"
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))
            torch.mps.compile_shader("later request cannot reset native first mode")
            os.environ["PYTORCH_MPS_FAST_MATH"] = "0"
            self.assertTrue(MODE.witnessed_safe_metal_compile(torch))

    def test_first_failure_is_preserved_and_permanently_unknown(self):
        failure = RuntimeError("original compile/cleanup failure")
        def callback(source):
            if source == "bad": raise failure
            return source
        torch, _original, calls, _sentinel = self.fixture(callback)
        with patch.object(MODE, "_known_actual_compile", return_value=True), patch.dict(os.environ, {"PYTORCH_MPS_FAST_MATH": "0"}):
            MODE.install_owned_metal_compile_recorder(torch)
            with self.assertRaises(RuntimeError) as caught: torch.mps.compile_shader("bad")
            self.assertIs(caught.exception, failure)
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))
            self.assertEqual(torch.mps.compile_shader("later"), "later")
            self.assertTrue(MODE.install_owned_metal_compile_recorder(torch))
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))
            self.assertEqual(calls, ["bad", "later"])

    def test_process_entry_state_is_shared_and_never_reset_across_module_aliases(self):
        second = alias("another_private_bootstrap_alias")
        torch, _original, calls, _sentinel = self.fixture()
        with patch.object(MODE, "_known_actual_compile", return_value=True), patch.object(second, "_known_actual_compile", return_value=True), \
                patch.dict(os.environ, {"PYTORCH_MPS_FAST_MATH": "1"}):
            self.assertTrue(MODE.install_owned_metal_compile_recorder(torch))
            wrapped = torch.mps.compile_shader; wrapped("first Fast compile")
            os.environ["PYTORCH_MPS_FAST_MATH"] = "0"
            self.assertTrue(second.install_owned_metal_compile_recorder(torch))
            self.assertIs(torch.mps.compile_shader, wrapped)
            self.assertIs(second._state(torch), MODE._state(torch))
            self.assertFalse(second.witnessed_safe_metal_compile(torch))
            self.assertEqual(calls, ["first Fast compile"])

    def test_unknown_replacement_detachment_and_original_code_mutation_cannot_borrow_witness(self):
        torch, original, _calls, _sentinel = self.fixture()
        with patch.object(MODE, "_known_actual_compile", return_value=True), patch.dict(os.environ, {"PYTORCH_MPS_FAST_MATH": "0"}):
            MODE.install_owned_metal_compile_recorder(torch); torch.mps.compile_shader("first")
            wrapped = torch.mps.compile_shader
            @functools.wraps(wrapped)
            def foreign(source): return wrapped(source)
            torch.mps.compile_shader = foreign
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))
            self.assertFalse(MODE.install_owned_metal_compile_recorder(torch))
            torch.mps.compile_shader = original
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))
            self.assertFalse(MODE.install_owned_metal_compile_recorder(torch))
            torch.mps.compile_shader = wrapped
            original.__code__ = original.__code__.replace(co_name="changed_original_code")
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))

    def test_concurrent_conflicting_first_compile_modes_are_unknown(self):
        entered, release = threading.Event(), threading.Event()
        def callback(source):
            if source == "first":
                entered.set()
                if not release.wait(2): raise RuntimeError("inert first-call fixture timed out")
            return source
        torch, _original, calls, _sentinel = self.fixture(callback)
        with patch.object(MODE, "_known_actual_compile", return_value=True), patch.dict(os.environ, {"PYTORCH_MPS_FAST_MATH": "0"}):
            MODE.install_owned_metal_compile_recorder(torch)
            thread = threading.Thread(target=lambda: torch.mps.compile_shader("first"))
            thread.start(); self.assertTrue(entered.wait(2))
            os.environ["PYTORCH_MPS_FAST_MATH"] = "1"; torch.mps.compile_shader("overlapping")
            os.environ["PYTORCH_MPS_FAST_MATH"] = "0"; release.set(); thread.join(2)
            self.assertFalse(thread.is_alive()); self.assertEqual(calls, ["first", "overlapping"])
            self.assertFalse(MODE.witnessed_safe_metal_compile(torch))


if __name__ == "__main__": unittest.main()
