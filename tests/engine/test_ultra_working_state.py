"""Actual accepted activity Store2 bytes, no brain/model construction."""
from __future__ import annotations

import importlib
import unittest
import warnings
from unittest.mock import patch

import torch

import test_ultra_complete_state as fixture

PACKAGE = fixture.PACKAGE
S = importlib.import_module(PACKAGE + ".ultra_working_state")
W = importlib.import_module(PACKAGE + ".ultra_working_continuation")
C = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")


class PortableSourceIdContracts(unittest.TestCase):
    def state(self, prefix):
        return dict(format=C.FORMAT, version=C.VERSION, invocationId="portable:source-test", branchId=None,
            sourcePrefix=prefix, sourceNamespace="portable:owned", regionIds=(), pending=None, sessions={},
            implementationSha256="a" * 64)

    def test_portable_prefix_does_not_normalize_or_replace_the_source(self):
        if not C._PORTABLE_ID_LEGACY or not C._portable_id_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        self.assertTrue(C._portable_source_ids_stock())
        ids = tuple(f"{index:064x}" for index in range(128))
        value = C.UltraGenerationActivityState(self.state(ids))
        try:
            self.assertIs(value.state["sourcePrefix"], ids)
        finally:
            value.close()
        for bad, error, message in (("❛", ValueError, "exact original identity digest"),
                ("F", ValueError, "exact original identity digest"), ("\ud800", UnicodeEncodeError, "surrogates")):
            for position in (0, 31, 63):
                with self.subTest(value=repr(bad), position=position):
                    invalid = ("a" * position + bad + "0" * (63 - position),) + ids[1:]
                    with self.assertRaisesRegex(error, message):
                        C.UltraGenerationActivityState(self.state(invalid))

    def test_unknown_builtin_is_not_called_during_optional_prefix_validation(self):
        if not C._PORTABLE_ID_LEGACY or not C._portable_id_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        ids = tuple(f"{index:064x}" for index in range(128))
        record = self.state(ids)
        # The original portable validator doesn't call `all`. Replacing it
        # must decline the shortcut without calling the replacement to prove it.
        with patch("builtins.all", side_effect=AssertionError("optional guard called replaced builtin")):
            value = C.UltraGenerationActivityState(record)
        try:
            self.assertIs(value.state, record)
        finally:
            value.close()

    def test_portable_source_proof_shares_unchanged_tuple_without_copy(self):
        ids = ("1" * 64, "2" * 64)
        record = self.state(ids)
        value = C.UltraGenerationActivityState(record)
        try:
            validated, namespace = value._verified_source(record)
            self.assertIs(validated, ids)
            self.assertIs(namespace, record["sourceNamespace"])
            record["sourceNamespace"] = "changed:turn"
            with self.assertRaisesRegex(ValueError, "identities changed before verified restore"):
                value._verified_source(record)
        finally:
            value.close()

    def test_moved_source_ids_are_rejected_through_shared_capsule_lifetime(self):
        ids = ["1" * 64, "2" * 64]
        record = self.state(ids)
        value = C.UltraGenerationActivityState(record)
        fork = value.fork()
        shared = value._shared
        value.close()
        try:
            self.assertEqual(fork._verified_source(record)[0], tuple(ids))
            ids[0] = "3" * 64
            with self.assertRaisesRegex(ValueError, "identities changed before verified restore"):
                fork._verified_source(record)
            class Opaque(str):
                def __eq__(self, other):
                    raise AssertionError("changed source must not run custom equality")
            ids[0] = Opaque("1" * 64)
            with self.assertRaisesRegex(ValueError, "identities changed before verified restore"):
                fork._verified_source(record)
        finally:
            fork.close()
        self.assertIsNone(shared["source"])
        self.assertIsNone(shared["state"])


class TypedStringRunContracts(unittest.TestCase):
    def test_bulk_typed_runs_preserve_wire_types_depth_and_fresh_containers(self):
        if not S._TREE_LEGACY or not S._tree_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        values = ("café", "\0", "\ud800", "") * (S._TREE_MIN_STRINGS // 4)
        self.assertTrue(S._bulk_plain_strings(values))
        for source in (values, list(values)):
            with self.subTest(kind=type(source).__name__):
                encoded = S._encode(source, 8192)
                self.assertEqual(encoded, {"kind": type(source).__name__, "items": values})
                self.assertIsNot(encoded["items"], values)
                self.assertEqual(S._inspect(encoded), (0, 0))
                decoded = object.__new__(S.StagedWorkingState)._decode(encoded, None)
                self.assertIs(type(decoded), type(source))
                self.assertEqual(decoded, source)
                self.assertIsNot(decoded, encoded["items"])
                self.assertEqual(S._metadata_size(source), 512 + sum(384 + len(value) * 4 for value in source))
                with self.assertRaisesRegex(S.UltraWorkingStateError, "nesting"):
                    S._encode(source, 8192, depth=96)
                with self.assertRaisesRegex(S.UltraWorkingStateError, "nesting"):
                    S._inspect(encoded, depth=96)

    def test_replaced_scalar_validator_still_observes_all_original_items(self):
        if not S._TREE_LEGACY or not S._tree_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        value = ("source",) * S._TREE_MIN_STRINGS
        self.assertTrue(S._bulk_plain_strings(value))
        original, seen = S._json, []
        def observe(item):
            seen.append(item)
            return original(item)
        with patch.object(S, "_json", observe):
            self.assertEqual(S._encode(value, 8192)["items"], value)
        self.assertEqual(seen, list(value))


class WorkingStateCases(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def roundtrip(self, paged):
        source = self.fixture.accepted_working(paged=paged)
        host = self.fixture.host
        with source.save_boundary() as boundary:
            with S.capture_working_state(boundary, resources=host.resources.hooks(), chunk_bytes=64) as record:
                with patch.object(torch, "stack", side_effect=AssertionError("whole-history tensor stack")):
                    pointer = self.fixture.owner.host_store.save(record, 0, validate_source=boundary.validate)
        saved = self.fixture.owner.host_store.load(pointer, lazy=True)
        pager = self.fixture.brain.decoder._working_pager() if paged else None
        staged = S.StagedWorkingState(saved, resources=host.resources.hooks(), pager=pager)
        self.addCleanup(staged.close)
        restored = W.UltraWorkingContinuation.restore(self.fixture.brain.decoder, staged.record, owner_id=source.owner_id)
        self.addCleanup(restored.close)
        staged.close()
        self.assertEqual(restored.recent_spans, source.recent_spans)
        region_id = self.fixture.brain.decoder._ultra_cortical_region.owner_id
        old, new = source.activity.sessions[region_id], restored.activity.sessions[region_id]
        self.assertEqual(new.cursor.next_index, old.cursor.next_index)
        self.assertEqual(new.history.keys, old.history.keys)
        self.assertTrue(torch.equal(new.history.read("g:0", torch.device("cpu")), old.history.read("g:0", torch.device("cpu"))))
        self.assertTrue(torch.equal(new.cursor.states["V"]["activity"], old.cursor.states["V"]["activity"]))
        if paged:
            self.assertIsNotNone(new.history.sequence)
            self.assertIsNot(new.history.sequence, old.history.sequence)

    def test_exact_resident_cursor_controls_readouts_and_source_ledger_roundtrip(self):
        self.roundtrip(False)

    def test_exact_cold_paged_readouts_stream_without_whole_history_stack(self):
        self.roundtrip(True)

    def test_cold_page_preserves_a_no_mode_cpu_factory_refusal(self):
        source = self.fixture.accepted_working(paged=True)
        region_id = self.fixture.brain.decoder._ultra_cortical_region.owner_id
        sequence = source.activity.sessions[region_id].history.sequence
        self.assertIsNotNone(sequence)
        self.assertGreater(S._page_record(sequence, 0, 64)["data"].size, 0)
        marker = InterruptedError("original CPU scalar dispatch")
        factory, calls = torch.empty, []

        def refuse(*_args, **_kwargs):
            calls.append("empty")
            raise marker

        # Register a real backend callback without wrapping torch.empty or
        # entering a dispatch mode. The original failure must still be seen.
        library = torch.library.Library("aten", "IMPL", "CPU")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Warning only once for all operators.*", category=UserWarning)
                library.impl("empty.memory_format", refuse)
            self.assertIs(torch.empty, factory)
            self.assertEqual(torch._C._len_torch_dispatch_stack(), 0)
            with self.assertRaises(InterruptedError) as observed:
                S._page_record(sequence, 0, 64)
            self.assertIs(observed.exception, marker)
            self.assertEqual(calls, ["empty"])
        finally:
            library._destroy()


if __name__ == "__main__": unittest.main()
