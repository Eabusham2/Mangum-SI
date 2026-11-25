"""Closed native byte comparison, not runtime/ownership qualification."""
from __future__ import annotations

import importlib
from pathlib import Path
import tempfile
import unittest

import test_ultra_host_activity_state as fixture


B = importlib.import_module(fixture.PACKAGE + ".ultra_inherited_binding")


class InheritedByteComparisonCases(unittest.TestCase):
    def test_actual_verified_store_leaves_compare_to_bounded_native_streams_not_pointer_names(self):
        with tempfile.TemporaryDirectory(prefix="omni-ultra-inherited-byte-contract-") as directory:
            store = fixture.S.UltraStateStore(Path(directory).resolve() / "state", "inert-byte-scope",
                metadata_budget_bytes=65536, payload_budget_bytes=4096)
            try:
                pointer = store.save({"format": "inert-native-tree", "bytes": b"abcd", "state": (3, -0., True)}, 1)
                saved = store.load(pointer, lazy=True)
                current = {"format": "inert-native-tree", "bytes": fixture.S.ByteSource(4, lambda: iter((b"ab", b"cd"))), "state": (3, -0., True)}
                B.require_same_native_state(current, saved)
                current["bytes"] = fixture.S.ByteSource(4, lambda: iter((b"ab", b"c!")))
                with self.assertRaisesRegex(ValueError, "source bytes"): B.require_same_native_state(current, saved)
            finally: store.close()

    def test_no_silent_schema_signed_zero_partial_stream_or_scalar_coercion(self):
        for current, expected in (({"value": 0.}, {"value": -0.}), ({"value": 1}, {"value": True}),
                ({"value": [1]}, {"value": (1,)}), ({"extra": None}, {}),
                (fixture.S.ByteSource(4, lambda: iter((b"ab",))), b"abcd")):
            with self.subTest(current=current):
                with self.assertRaises(ValueError): B.require_same_native_state(current, expected)

    def test_cursor_binding_cannot_be_constructed_as_a_permission_bearing_flag(self):
        with self.assertRaisesRegex(ValueError, "actual native source comparison"):
            B.UltraInheritedCursorBinding(object(), object(), object(), {}, object(), {})


if __name__ == "__main__": unittest.main()
