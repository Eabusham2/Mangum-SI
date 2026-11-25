"""Stdlib-only original Path-default metadata; no sampler, OS probe or brain."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


PACKAGE = "_original_native_path_default_metadata"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
M = importlib.import_module(PACKAGE + ".managed_process_memory")
C = importlib.import_module(PACKAGE + ".exact_prefix_reuse")


class NativePathDefaultMetadataCases(unittest.TestCase):
    def test_original_native_paths_qualify_without_torch_or_running_the_helper(self):
        function = M.native_family_memory_containment
        kwargs = function.__kwdefaults__
        defaults = kwargs["proc_root"], kwargs["cgroup_root"]
        self.assertTrue(C.canonical_pure_function(function))
        self.assertIsNotNone(C.native_pure_helper_codes(vars(M)))
        row = C._CANONICAL_HELPERS[function]
        self.assertEqual([value[0] for key, value in row[2][2] if key in ("proc_root", "cgroup_root")],
            ["native-path", "native-path"])
        # Legitimate native formatting may prime derived caches; logical
        # defaults stay original. These are trusted standard-library objects.
        for value in defaults: str(value)
        self.assertTrue(C.canonical_pure_function(function))
        original = function.__code__
        try:
            function.__code__ = original.replace()
            self.assertFalse(C.canonical_pure_function(function))
        finally:
            function.__code__ = original
        self.assertTrue(C.canonical_pure_function(function))
        self.assertIs(function.__kwdefaults__, kwargs)
        self.assertTrue(all(kwargs[key] is value for key, value in zip(("proc_root", "cgroup_root"), defaults)))
        self.assertFalse(any(name == "torch" or name.startswith("torch.") or name == PACKAGE + ".model" for name in sys.modules))

    def test_changed_logical_path_defaults_subclass_and_slot_hooks_are_literal_without_callbacks(self):
        function, effects = M.native_family_memory_containment, []
        kwargs, value = function.__kwdefaults__, function.__kwdefaults__["proc_root"]
        layout = next(layout for layout in C._NATIVE_PATH_LAYOUTS if type(value) is layout[0])
        name, descriptor = layout[2][0]
        raw = descriptor.__get__(value, type(value))
        original_parts = tuple(raw)
        try:
            raw[:] = ["/different-native-root"]
            self.assertFalse(C.canonical_pure_function(function))
        finally:
            raw[:] = original_parts
        self.assertTrue(C.canonical_pure_function(function))
        replacement = type(value)("/proc")
        try:
            kwargs["proc_root"] = replacement
            self.assertFalse(C.canonical_pure_function(function))
        finally:
            kwargs["proc_root"] = value
        class Hostile(type(value)):
            def __getattribute__(self, name): effects.append("getter"); raise AssertionError("path getter ran")
            def __str__(self): effects.append("str"); raise AssertionError("path str ran")
            def __fspath__(self): effects.append("fspath"); raise AssertionError("path fspath ran")
            def __eq__(self, other): effects.append("equality"); raise AssertionError("path equality ran")
        hostile = object.__new__(Hostile)
        try:
            kwargs["proc_root"] = hostile
            self.assertFalse(C.canonical_pure_function(function))
            self.assertEqual(C._helper_definition_value(hostile)[0], "opaque")
        finally:
            kwargs["proc_root"] = value
        slot_owner = next(base for base in type.__dict__["__mro__"].__get__(type(value), type(type(value)))
            if name in type.__dict__["__dict__"].__get__(base, type(base)))
        def getter(_self): effects.append("slot"); raise AssertionError("custom path slot ran")
        with patch.object(slot_owner, name, property(getter)):
            self.assertFalse(C.canonical_pure_function(function))
            self.assertIsNone(C._helper_native_path_state(value))
        self.assertEqual(effects, [])
        self.assertTrue(C.canonical_pure_function(function))


if __name__ == "__main__": unittest.main()
