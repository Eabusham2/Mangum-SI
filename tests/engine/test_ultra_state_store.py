"""Durable Ultra raw-snapshot fixtures; no neural models, engines or training."""

from __future__ import annotations

from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import ast
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref
import uuid


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_state_store_fixture"
namespace = ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
SPEC = importlib.util.spec_from_file_location(PACKAGE + ".ultra_state_store", ROOT / "engine/omni_core/ultra_state_store.py")
S = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = S
SPEC.loader.exec_module(S)
acceleration_scope = importlib.import_module(PACKAGE + ".acceleration").acceleration_scope


class Pressure(RuntimeError):
    pass


class Reservation:
    def __init__(self):
        self.deny = None
        self.calls, self.active, self.maximum_active = [], [], 0

    @contextmanager
    def __call__(self, size, operation):
        self.calls.append((size, operation))
        if self.deny is not None and self.deny in operation:
            raise Pressure("inert resource admission refusal")
        self.active.append(size)
        self.maximum_active = max(self.maximum_active, sum(self.active))
        try:
            yield self
        finally:
            self.active.remove(size)


class UltraStateStoreCases(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-inert-store-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.reservation = Reservation()
        self.store = S.UltraStateStore(self.directory / "store", "brain:fixture", chunk_bytes=64,
            metadata_budget_bytes=128 * 1024, payload_budget_bytes=1024 * 1024, reserve=self.reservation)
        self.addCleanup(self.store.close)

    def blob_path(self, pointer, value):
        return self.store.root / pointer.generation / "blobs" / (hashlib.sha256(value).hexdigest() + ".bin")

    def forged_manifest(self, pointer, change):
        path = self.store.root / pointer.generation / "manifest.json"
        manifest = json.loads(path.read_bytes())
        change(manifest)
        encoded = S._canonical(manifest)
        path.write_bytes(encoded)
        return S.StatePointer(pointer.owner_scope, pointer.generation, pointer.revision, hashlib.sha256(encoded).hexdigest())

    def test_derived_cache_preparation_creates_private_parents_without_touching_siblings(self):
        parent = self.directory / "engine" / "state" / "live-substrate-cache"
        target = parent / ("c" * 32)
        self.assertEqual(S._prepare_cache_directory(target), target)
        kept = target / "owned.txt"
        kept.write_text("keep")
        self.assertEqual(S._prepare_cache_directory(target), target)
        self.assertEqual(kept.read_text(), "keep")
        if os.name == "posix":
            for path in (parent, target):
                self.assertEqual(path.stat().st_mode & 0o777, 0o700)
        strict = self.directory / "missing-authority" / "checkpoint"
        with self.assertRaisesRegex(S.UltraStateError, "parent directory must already exist"):
            S.UltraStateStore(strict, "brain:fixture")
        self.assertFalse(strict.parent.exists())

    def test_derived_cache_preparation_refuses_symlink_ancestors_files_and_traversal(self):
        outside = self.directory / "outside"
        outside.mkdir()
        link = self.directory / "linked-cache"
        link.symlink_to(outside, target_is_directory=True)
        regular = self.directory / "not-a-directory"
        regular.write_text("keep")
        for path in (link / "child" / "cache", regular / "child", self.directory / ".." / "escape"):
            with self.subTest(path=path), self.assertRaises(S.UltraStateError):
                S._prepare_cache_directory(path)
        self.assertEqual(tuple(outside.iterdir()), ())
        self.assertEqual(regular.read_text(), "keep")

    @unittest.skipUnless(os.name == "posix", "needs directory descriptors")
    def test_derived_cache_preparation_does_not_follow_a_replaced_parent(self):
        parent, outside = self.directory / "cache-parent", self.directory / "outside"
        parent.mkdir(); outside.mkdir()
        moved = self.directory / "original-parent"
        child = S._Directory.child
        changed = False

        def replace_parent(directory, name, **options):
            nonlocal changed
            if directory.path == parent and not changed:
                changed = True
                parent.rename(moved)
                parent.symlink_to(outside, target_is_directory=True)
            return child(directory, name, **options)

        with patch.object(S._Directory, "child", replace_parent):
            with self.assertRaises(S.UltraStateError):
                S._prepare_cache_directory(parent / "session" / "pages")
        self.assertTrue(changed)
        self.assertEqual(tuple(outside.iterdir()), ())

    def _rollback_cache_boundary(self, relative, class_name, *, refuse_disk=False):
        # Run the unchanged production method with inert closure metadata and
        # the real StateStore, stopping before any neural source is inspected.
        path = ROOT / "engine/omni_core" / relative
        tree = ast.parse(path.read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "_capture_disk")
        class ReachedNeuralCapture(RuntimeError): pass
        def neural_boundary(*_args): raise ReachedNeuralCapture()
        namespace = dict(Path=Path, uuid=uuid, UltraStateStore=S.UltraStateStore,
            _safe_ancestors=S._safe_ancestors, _prepare_cache_directory=S._prepare_cache_directory,
            UltraNativeNeuralStateError=ValueError, UltraNativeRollbackError=ValueError,
            UltraNativeNeuralState=SimpleNamespace(_size=lambda _closure: 0),
            checkpoint=SimpleNamespace(_locked=neural_boundary))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(path), "exec"), namespace)
        joint = class_name == "UltraNativeNeuralMutationSnapshot"
        directory = self.directory / ("joint" if joint else "projection") / "new-transaction" / "neural"
        source = SimpleNamespace(metadata_budget=4096, max_nodes=64, scope="brain:inert-cache", _admissions=[],
            _retired=[], _state_store=None, _admit=lambda *_args: object(), _inspect=neural_boundary,
            closure=SimpleNamespace(projections=(), recurrences=()) if joint else ((), (), (), ()))
        reservations = []
        def reserve_disk(size, purpose):
            self.assertFalse(directory.exists(), "cache was created before its disk admission")
            reservations.append((size, purpose))
            if refuse_disk: raise Pressure("inert disk refusal")
        arguments = (None, {}, [], directory, reserve_disk, None, 8) if joint else (None, 0, directory, reserve_disk, None, 8)
        try:
            with self.assertRaises(Pressure if refuse_disk else ReachedNeuralCapture):
                namespace["_capture_disk"](source, *arguments)
            self.assertTrue(reservations)
            if refuse_disk:
                self.assertFalse(directory.exists())
                self.assertIsNone(source._state_store)
            else:
                self.assertTrue(directory.is_dir())
                self.assertEqual(source._state_store.root.parent, directory)
                self.assertIsNone(source._state_store.current_pointer())
        finally:
            if source._state_store is not None: source._state_store.discard_ephemeral()

    def test_joint_rollback_prepares_missing_cache_parents_after_disk_admission(self):
        self._rollback_cache_boundary("ultra_native_neural_state.py", "UltraNativeNeuralMutationSnapshot")

    def test_projection_rollback_prepares_nested_cache_parents_after_disk_admission(self):
        self._rollback_cache_boundary("ultra_native_rollback.py", "UltraNativeMutationSnapshot")

    def test_refused_rollback_disk_admission_creates_no_cache_parents(self):
        for relative, name in (("ultra_native_neural_state.py", "UltraNativeNeuralMutationSnapshot"),
                               ("ultra_native_rollback.py", "UltraNativeMutationSnapshot")):
            with self.subTest(relative=relative): self._rollback_cache_boundary(relative, name, refuse_disk=True)

    def test_compositional_types_round_trip_without_executable_or_base64_data(self):
        snapshot = {"nil": None, "bool": True, "int": -(2 ** 128), "float": -0.0, "text": "hello \U0001f9e0",
            "list": [1, {}, []], "tuple": (b"\x00\xff" * 40, (), False), "emptyBytes": b""}
        pointer = self.store.save(snapshot, 0)
        restored = self.store.load(lazy=False)
        self.assertEqual(restored, snapshot)
        self.assertIs(type(restored["tuple"]), tuple)
        self.assertIs(type(restored["list"]), list)
        self.assertIs(type(restored["bool"]), bool)
        self.assertEqual(S._canonical(restored["float"]), b"-0.0")
        manifest = (self.store.root / pointer.generation / "manifest.json").read_text()
        self.assertNotIn("base64", manifest)
        self.assertNotIn("__reduce__", manifest)
        self.assertEqual(self.store.load(pointer.record(), lazy=False), snapshot)

    def test_lazy_restore_verifies_full_closure_and_materializes_only_explicitly(self):
        raw = bytes(range(256)) * 20
        pointer = self.store.save({"weights": raw}, 1)
        calls_before = len(self.reservation.calls)
        lazy = self.store.load(lazy=True)
        self.assertIsInstance(lazy["weights"], S.VerifiedBlob)
        operations = [operation for _size, operation in self.reservation.calls[calls_before:]]
        self.assertFalse(any("full snapshot" in operation for operation in operations))
        pages = list(lazy["weights"].iter_chunks())
        self.assertTrue(all(len(page) <= 64 for page in pages))
        self.assertEqual(b"".join(pages), raw)
        self.assertEqual(lazy["weights"].materialize(), raw)
        self.assertEqual(lazy["weights"].pointer, pointer)

    def test_unsigned_store_cannot_use_signed_ladder_ram_admission(self):
        pointer = self.store.save({"weights": bytes(256)}, 1)
        before = list(self.reservation.calls)
        with self.assertRaisesRegex(ValueError, "needs an issued signed lazy read"):
            self.store.load(pointer, lazy=True, _optional_prefix_ram_policy=object())
        self.assertEqual(self.reservation.calls, before)
        blob = self.store.load(pointer, lazy=True)["weights"]
        before = list(self.reservation.calls)
        with self.assertRaisesRegex(ValueError, "needs an issued signed lazy read"):
            next(blob.iter_chunks(_optional_prefix_ram_policy=object()))
        self.assertEqual(self.reservation.calls, before)

    def test_immutable_explicit_reader_does_not_create_missing_lock_or_current(self):
        pointer = self.store.save({"native": b"exact portable bytes"}, 1)
        self.store.close()
        (self.store.root / "CURRENT").unlink()
        (self.store.root / "LOCK").unlink()
        reader = S.UltraStateStore.open_immutable(self.store.root, pointer.owner_scope, chunk_bytes=64, reserve=self.reservation)
        self.addCleanup(reader.close)
        self.assertEqual(reader.load(pointer, lazy=False), {"native": b"exact portable bytes"})
        for operation in (lambda: reader.load(), lambda: reader.save({}, 2), lambda: reader.recover_current(pointer)):
            with self.assertRaises(S.UltraStateError): operation()
        self.assertFalse((self.store.root / "CURRENT").exists())
        self.assertFalse((self.store.root / "LOCK").exists())

    def test_duplicate_byte_values_have_one_closed_blob_and_shared_materialization(self):
        raw = b"same packed bytes" * 50
        pointer = self.store.save({"first": raw, "second": bytes(bytearray(raw))}, 0)
        files = list((self.store.root / pointer.generation / "blobs").iterdir())
        self.assertEqual(len(files), 1)
        lazy = self.store.load()
        self.assertIs(lazy["first"], lazy["second"])
        eager = self.store.load(lazy=False)
        self.assertIs(eager["first"], eager["second"])

    def test_previous_generations_remain_addressable_after_new_commit(self):
        original = self.store.save({"state": b"one"}, 3)
        next_pointer = self.store.save({"state": b"two"}, 4)
        self.assertEqual(self.store.current_pointer(), next_pointer)
        self.assertEqual(self.store.load(original, lazy=False), {"state": b"one"})
        self.assertEqual(self.store.load(lazy=False), {"state": b"two"})
        for revision in (3, 4, True, -1):
            with self.assertRaises(S.UltraStateError):
                self.store.save({}, revision)
        self.assertEqual(self.store.current_pointer(), next_pointer)

    def test_explicit_parent_recovery_repairs_absent_or_advanced_current_without_replaying_bytes(self):
        accepted = self.store.save({"accepted": b"keep original"}, 3)
        later = self.store.save({"uncommitted_child": b"do not adopt"}, 4)
        generation = (self.store.root / accepted.generation / "manifest.json").read_bytes()
        receipt = self.store.recover_current(accepted)
        self.assertTrue(receipt["recovered"])
        self.assertFalse(receipt["payloadReplayed"])
        self.assertEqual(self.store.current_pointer(), accepted)
        self.assertEqual(self.store.load(later, lazy=False), {"uncommitted_child": b"do not adopt"})
        (self.store.root / "CURRENT").unlink()
        self.assertTrue(self.store.recover_current(accepted.record())["recovered"])
        self.assertFalse(self.store.recover_current(accepted)["recovered"])
        self.assertEqual((self.store.root / accepted.generation / "manifest.json").read_bytes(), generation)

    def test_recovery_final_source_guard_and_lost_rename_acknowledgement_preserve_commit_fate(self):
        accepted = self.store.save({"accepted": b"keep original"}, 3)
        later = self.store.save({"later": b"keep later"}, 4)
        blob = self.blob_path(accepted, b"keep original")
        original_write = self.store._write_file
        def late_mutation(directory, name, data, owned=None):
            result = original_write(directory, name, data, owned)
            if name.startswith("recover-"): blob.write_bytes(b"bad original!")
            return result
        with patch.object(self.store, "_write_file", late_mutation):
            with self.assertRaisesRegex(S.UltraStateError, "checksum"):
                self.store.recover_current(accepted)
        self.assertEqual(self.store.current_pointer(), later)
        blob.write_bytes(b"keep original")
        original_publish = self.store._publish_pointer
        def lost_ack(name):
            original_publish(name)
            raise OSError("fixture lost pointer acknowledgement")
        with patch.object(self.store, "_publish_pointer", lost_ack):
            with self.assertRaises(S.UltraStateCommitUncertain): self.store.recover_current(accepted)
        self.assertEqual(self.store.current_pointer(), accepted)

    def test_failed_blob_write_cleans_only_uncommitted_attempt(self):
        previous = self.store.save({"state": b"old"}, 0)
        before = {entry.name for entry in self.store.root.iterdir()}
        original = self.store._write_blob
        def fail_after_write(*arguments):
            original(*arguments)
            raise OSError("inert write interruption")
        with patch.object(self.store, "_write_blob", fail_after_write):
            with self.assertRaises(OSError):
                self.store.save({"state": b"new"}, 1)
        self.assertEqual(self.store.current_pointer(), previous)
        self.assertEqual({entry.name for entry in self.store.root.iterdir()}, before)
        self.assertEqual(self.store.load(lazy=False), {"state": b"old"})

    def test_failed_pointer_publish_leaves_previous_generation_and_no_partial_current(self):
        previous = self.store.save({"state": b"old"}, 0)
        before = {entry.name for entry in self.store.root.iterdir()}
        with patch.object(self.store, "_publish_pointer", side_effect=OSError("inert rename failure")):
            with self.assertRaises(OSError):
                self.store.save({"state": b"new"}, 1)
        self.assertEqual(self.store.current_pointer(), previous)
        self.assertEqual({entry.name for entry in self.store.root.iterdir()}, before)

    def test_rename_acknowledgement_loss_keeps_complete_new_and_previous_generations(self):
        previous = self.store.save({"state": b"old"}, 0)
        original = self.store._publish_pointer
        def publish_then_fail(name):
            original(name)
            raise OSError("inert acknowledgement loss")
        with patch.object(self.store, "_publish_pointer", publish_then_fail):
            with self.assertRaises(S.UltraStateCommitUncertain) as failure:
                self.store.save({"state": b"new"}, 1)
        self.assertEqual(self.store.current_pointer(), failure.exception.pointer)
        self.assertEqual(self.store.load(lazy=False), {"state": b"new"})
        self.assertEqual(self.store.load(previous, lazy=False), {"state": b"old"})

    def test_postpublication_directory_sync_failure_reports_uncertainty_without_deleting(self):
        previous = self.store.save({"state": b"old"}, 0)
        sync = self.store._directory.fsync
        def fail_only_after_publication():
            if self.store._current().revision == 1:
                raise OSError("inert postpublication sync failure")
            sync()
        with patch.object(self.store._directory, "fsync", fail_only_after_publication):
            with self.assertRaises(S.UltraStateCommitUncertain):
                self.store.save({"state": b"new"}, 1)
        self.assertEqual(self.store.load(lazy=False), {"state": b"new"})
        self.assertEqual(self.store.load(previous, lazy=False), {"state": b"old"})

    def test_concurrent_owner_instances_serialize_revision_and_never_mix_generations(self):
        self.store.save({"state": b"initial"}, 0)
        second = S.UltraStateStore(self.store.root, self.store.owner_scope, chunk_bytes=64)
        self.addCleanup(second.close)
        ready = threading.Barrier(2)
        def save(store, revision, value):
            ready.wait(timeout=5)
            try:
                return store.save({"state": value}, revision)
            except S.UltraStateError as error:
                if "revision must advance" not in str(error):
                    raise
                return None
        with ThreadPoolExecutor(max_workers=2) as executor:
            one = executor.submit(save, self.store, 1, b"one" * 300)
            two = executor.submit(save, second, 2, b"two" * 300)
            one.result(timeout=10)
            two.result(timeout=10)
        self.assertEqual(self.store.current_pointer().revision, 2)
        self.assertEqual(self.store.load(lazy=False), {"state": b"two" * 300})

    def test_cleanup_preserves_unexpected_user_file_in_attempt_directory(self):
        previous = self.store.save({"state": b"old"}, 0)
        kept = []
        def injected_file_then_fail(directory, *_arguments):
            path = directory.path / "user-kept.txt"
            path.write_text("preserve this unrelated payload")
            kept.append(path)
            raise OSError("inert partial attempt")
        with patch.object(self.store, "_write_blob", injected_file_then_fail):
            with self.assertRaises(OSError):
                self.store.save({"state": b"new"}, 1)
        self.assertEqual(kept[0].read_text(), "preserve this unrelated payload")
        self.assertEqual(self.store.current_pointer(), previous)
        self.assertEqual(self.store.load(lazy=False), {"state": b"old"})

    def test_blob_damage_is_rejected_before_returning_lazy_or_eager_snapshot(self):
        raw = b"safe" * 100
        pointer = self.store.save({"state": raw}, 0)
        path = self.blob_path(pointer, raw)
        path.write_bytes(b"nope" * 100)
        for lazy in (True, False):
            with self.assertRaisesRegex(S.UltraStateError, "digest"):
                self.store.load(lazy=lazy)

    def test_single_chunk_digest_proves_actual_blob_and_lazy_chunk_together(self):
        self.assertEqual(self.store.chunk_bytes, 64)
        values = {"empty": b"", "short": b"short", "full": bytes(range(64)), "split": b"A" * 64 + b"B"}
        pointer = self.store.save(values, 1)
        digest = hashlib.sha256
        checked = []
        def trace(*args, **kwargs):
            if args and args[0] is not None:
                checked.append(args[0])
            return digest(*args, **kwargs)
        with patch.object(S.hashlib, "sha256", trace):
            result = self.store.load(pointer)
        # Single-chunk verification hashes the exact bytes for both proofs,
        # while later iteration still reads and hashes each chunk afresh.
        for name, payload in values.items():
            hashes = tuple(digest(payload[i:i + 64]).hexdigest() for i in range(0, len(payload), 64))
            self.assertEqual(result[name].sha256, digest(payload).hexdigest())
            self.assertEqual(result[name].chunk_hashes, hashes)
            self.assertEqual(result[name].materialize(), payload)
        self.assertEqual(checked.count(values["short"]), 1)
        self.assertEqual(checked.count(values["full"]), 1)
        self.blob_path(pointer, values["full"]).write_bytes(b"z" * 64)
        with self.assertRaisesRegex(S.UltraStateError, "digest"):
            self.store.load(pointer)
        with self.assertRaisesRegex(S.UltraStateError, "page changed"):
            next(result["full"].iter_chunks())

    def test_lazy_reference_rechecks_each_page_before_yield_after_postload_tampering(self):
        raw = b"a" * 300
        pointer = self.store.save({"state": raw}, 0)
        reference = self.store.load()["state"]
        self.blob_path(pointer, raw).write_bytes(b"b" + raw[1:])
        reader = reference.iter_chunks()
        with self.assertRaisesRegex(S.UltraStateError, "page changed"):
            next(reader)
        with self.assertRaises(S.UltraStateError):
            reference.materialize()

    def test_eager_materialization_rechecks_manifest_inventory_and_blobs_after_admission(self):
        values = {"a": b"short", "b": b"two chunks" * 11}
        for damage, message in (("manifest", "verified blob manifest changed"),
                                ("names", "unexpected extra entries"),
                                ("payload", "verified blob page changed")):
            with self.subTest(damage=damage):
                root = self.directory / damage
                with S.UltraStateStore(root, "brain:fixture", chunk_bytes=64) as store:
                    pointer = store.save(values, 1)
                    generation = root / pointer.generation
                    def reserve(size, operation):
                        if operation == "Ultra full snapshot payload materialization":
                            if damage == "manifest":
                                path = generation / "manifest.json"
                                record = json.loads(path.read_bytes())
                                record["revision"] += 1
                                path.write_bytes(S._canonical(record))
                            elif damage == "names":
                                (generation / "blobs" / "unexpected.bin").write_bytes(b"extra")
                            else:
                                path = generation / "blobs" / (hashlib.sha256(values["a"]).hexdigest() + ".bin")
                                path.write_bytes(b"other")
                        return self.reservation(size, operation)
                    store.reserve = reserve
                    with self.assertRaisesRegex(S.UltraStateError, message):
                        store.load(pointer, lazy=False)
                    self.assertEqual(self.reservation.active, [])

    def test_eager_manifest_reuse_rechecks_parser_budget_inside_its_admission(self):
        value = b"nested"
        for _ in range(32):
            value = [value]
        pointer = self.store.save(value, 1)
        path = self.store.root / pointer.generation / "manifest.json"
        manifest_size = path.stat().st_size
        manifest_reservation = manifest_size * 32 + min(manifest_size, self.store.chunk_bytes) + 4096
        def reserve(size, operation):
            if operation == "Ultra full snapshot payload materialization":
                self.reading_eager = True
            if self.reading_eager and operation == "Ultra metadata parse admission" and size == manifest_reservation:
                self.store.max_depth = 1
            return self.reservation(size, operation)
        self.reading_eager = False
        self.store.reserve = reserve
        with self.assertRaisesRegex(S.UltraStateError, "metadata nesting"):
            self.store.load(pointer, lazy=False)
        self.assertTrue(self.reading_eager)
        self.assertEqual(self.reservation.active, [])

    def test_missing_extra_truncated_and_appended_blobs_fail_closed(self):
        for damage in ("missing", "extra", "short", "long"):
            root = self.directory / ("case-" + damage)
            with S.UltraStateStore(root, "brain:fixture", chunk_bytes=64) as store:
                raw = b"packed" * 30
                pointer = store.save({"state": raw}, 0)
                blobdir = root / pointer.generation / "blobs"
                path = blobdir / (hashlib.sha256(raw).hexdigest() + ".bin")
                if damage == "missing": path.unlink()
                elif damage == "extra": (blobdir / "unexpected.bin").write_bytes(b"extra")
                elif damage == "short": path.write_bytes(raw[:-1])
                else: path.write_bytes(raw + b"extra")
                with self.assertRaises(S.UltraStateError):
                    store.load()

    def test_foreign_owner_and_pointer_traversal_cannot_read_or_overwrite_state(self):
        pointer = self.store.save({"state": b"private"}, 0)
        with self.assertRaises(S.UltraStateError):
            S.UltraStateStore(self.store.root, "brain:other")
        forged = S.StatePointer("brain:other", pointer.generation, 0, pointer.manifest_sha256)
        with self.assertRaises(S.UltraStateError):
            self.store.load(forged)
        for generation in ("../outside", "/tmp", "gen-" + "a" * 31, "gen-" + "a" * 32 + "/blobs"):
            with self.assertRaises(S.UltraStateError):
                S.StatePointer("brain:fixture", generation, 0, pointer.manifest_sha256)

    def test_unowned_nonempty_directory_and_symlink_root_are_rejected_without_deleting(self):
        root = self.directory / "unowned"
        root.mkdir()
        kept = root / "user.txt"
        kept.write_text("keep")
        with self.assertRaises(S.UltraStateError):
            S.UltraStateStore(root, "brain:fixture")
        self.assertEqual(kept.read_text(), "keep")
        linked = self.directory / "linked"
        linked.symlink_to(self.store.root, target_is_directory=True)
        with self.assertRaises(S.UltraStateError):
            S.UltraStateStore(linked, "brain:fixture")

    def test_symlink_and_hardlink_blob_files_are_rejected(self):
        for link_type in ("symlink", "hardlink"):
            with S.UltraStateStore(self.directory / link_type, "brain:fixture") as store:
                raw = b"closed payload"
                pointer = store.save({"state": raw}, 0)
                blob = store.root / pointer.generation / "blobs" / (hashlib.sha256(raw).hexdigest() + ".bin")
                external = self.directory / (link_type + "-external")
                blob.rename(external)
                if link_type == "symlink": blob.symlink_to(external)
                else: S.os.link(external, blob)
                with self.assertRaises(S.UltraStateError):
                    store.load()
                self.assertEqual(external.read_bytes(), raw)

    def test_unknown_tags_dictionary_keys_and_unreferenced_inventory_are_rejected(self):
        for name, change in (("tag", lambda value: value.update(tree=["python-import", "os"])),
                ("dictionary", lambda value: value.update(tree=["d", [["x", ["n"]], ["x", ["n"]]]])),
                ("missing-reference", lambda value: value.update(tree=["x", "0" * 64])),
                ("unreferenced", lambda value: value.update(tree=["n"], nodeCount=1)),
                ("wrong-count", lambda value: value.update(nodeCount=999)),
                ("wrong-payload", lambda value: value.update(payloadBytes=999)),
                ("extra-field", lambda value: value.update(executable="never"))):
            with self.subTest(case=name):
                pointer = self.store.save({"state": b"valid"}, len(list(self.store.root.glob("gen-*"))))
                forged = self.forged_manifest(pointer, change)
                with self.assertRaises(S.UltraStateError):
                    self.store.load(forged)

    def test_metadata_digest_duplicate_keys_and_noncanonical_encoding_rejected(self):
        pointer = self.store.save({"state": b"valid"}, 0)
        path = self.store.root / pointer.generation / "manifest.json"
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        with self.assertRaises(S.UltraStateError):
            self.store.load()
        path.write_bytes(b'{"format":"a","format":"b"}')
        forged = S.StatePointer(pointer.owner_scope, pointer.generation, pointer.revision, hashlib.sha256(path.read_bytes()).hexdigest())
        with self.assertRaisesRegex(S.UltraStateError, "duplicate"):
            self.store.load(forged)

    def test_invalid_snapshot_values_and_cycles_fail_before_creating_generation(self):
        before = {entry.name for entry in self.store.root.iterdir()}
        cycle = []; cycle.append(cycle)
        for snapshot in (cycle, {1: "not a string key"}, {"bad": float("nan")}, {"bad": float("inf")},
                {"bad": object()}, {"bad": bytearray(b"mutable")}, {"bad": lambda: None}, {"bad": 10 ** 1100}):
            with self.assertRaises(S.UltraStateError):
                self.store.save(snapshot, 0)
        self.assertEqual({entry.name for entry in self.store.root.iterdir()}, before)

    def test_configured_payload_metadata_node_and_depth_limits_never_truncate(self):
        cases = (({"payload_budget_bytes": 3}, {"bytes": b"four"}),
            ({"metadata_budget_bytes": 512}, {"text": "large" * 1000}),
            ({"max_nodes": 2}, [None, None]), ({"max_depth": 2}, [[[None]]]))
        for ordinal, (settings, snapshot) in enumerate(cases):
            with S.UltraStateStore(self.directory / ("budget-" + str(ordinal)), "brain:fixture", **settings) as store:
                with self.assertRaises(S.UltraStateBudgetError):
                    store.save(snapshot, 0)
                self.assertIsNone(store.current_pointer())
                self.assertFalse(list(store.root.glob("gen-*")))

    def test_payload_budget_counts_unique_closed_bytes_not_duplicate_references(self):
        with S.UltraStateStore(self.directory / "dedup-budget", "brain:fixture", payload_budget_bytes=4) as store:
            store.save([b"same", b"same", b"same"], 0)
            self.assertEqual(store.load(lazy=False), [b"same"] * 3)
            with self.assertRaises(S.UltraStateBudgetError):
                store.save([b"same", b"more"], 1)

    def test_page_hash_inventory_admission_precedes_large_lazy_metadata_allocation(self):
        with S.UltraStateStore(self.directory / "hash-budget", "brain:fixture", chunk_bytes=1,
                metadata_budget_bytes=1024) as store:
            store.save(b"x" * 100, 0)
            with self.assertRaisesRegex(S.UltraStateBudgetError, "page hash"):
                store.load()

    def test_resource_refusal_prevents_save_and_payload_materialization(self):
        pointer = self.store.save({"state": b"safe" * 100}, 0)
        lazy = self.store.load()["state"]
        before = {entry.name for entry in self.store.root.iterdir()}
        self.reservation.deny = "metadata encoding"
        with self.assertRaises(Pressure):
            self.store.save({"state": b"new"}, 1)
        self.assertEqual({entry.name for entry in self.store.root.iterdir()}, before)
        self.reservation.deny = "full blob"
        with self.assertRaises(Pressure):
            lazy.materialize()
        self.reservation.deny = "full snapshot"
        with self.assertRaises(Pressure):
            self.store.load(lazy=False)
        self.reservation.deny = None
        self.assertEqual(self.store.current_pointer(), pointer)
        self.assertEqual(self.reservation.active, [])

    def test_lazy_snapshot_can_be_resaved_by_streaming_without_full_materialization(self):
        snapshot = {"state": b"packed" * 300}
        first = self.store.save(snapshot, 0)
        lazy = self.store.load()
        self.reservation.deny = "full blob"
        second = self.store.save(lazy, 1)
        self.reservation.deny = None
        self.assertEqual(self.store.load(second, lazy=False), snapshot)
        self.assertEqual(self.store.load(first, lazy=False), snapshot)

    def test_lazy_reference_from_a_second_handle_of_same_store_can_stream_into_save(self):
        snapshot = {"state": b"packed" * 300}
        self.store.save(snapshot, 0)
        with S.UltraStateStore(self.store.root, self.store.owner_scope, chunk_bytes=128) as second:
            lazy = second.load()
            pointer = self.store.save(lazy, 1)
            self.assertEqual(self.store.load(pointer, lazy=False), snapshot)

    def test_short_reads_and_writes_are_completed_with_bounded_transfers(self):
        read, write = S.os.read, S.os.write
        sizes = []
        def short_write(descriptor, value):
            sizes.append(len(value))
            return write(descriptor, value[:7])
        def short_read(descriptor, count):
            sizes.append(count)
            return read(descriptor, min(count, 5))
        snapshot = {"state": bytes(range(255)) * 4}
        with patch.object(S.os, "write", short_write), patch.object(S.os, "read", short_read):
            self.store.save(snapshot, 0)
            self.assertEqual(self.store.load(lazy=False), snapshot)
        self.assertLessEqual(max(sizes), self.store.chunk_bytes)

    def test_complete_blob_chunk_reuses_immutable_read_without_copy(self):
        chunk = bytes(range(32))
        with patch.object(S.os, "read", return_value=chunk) as read:
            self.assertIs(self.store._read_exact(73, len(chunk)), chunk)
            read.assert_called_once_with(73, len(chunk))
        with patch.object(S.os, "read") as read:
            self.assertEqual(self.store._read_exact(73, 0), b"")
            read.assert_not_called()

    def test_acceleration_off_keeps_original_verified_blob_and_page_proofs(self):
        snapshot = {"small": b"small", "pages": bytes(range(200)) * 3}
        pointer = self.store.save(snapshot, 1)
        expected = self.store.load(pointer)
        with acceleration_scope(False), patch.object(self.store, "_hash_blob_pages",
                wraps=self.store._hash_blob_pages) as literal:
            off = self.store.load(pointer)
            self.assertEqual(self.store.load(pointer, lazy=False), snapshot)
        self.assertEqual(len(literal.call_args_list), 2 * len(snapshot))
        for key, blob in off.items():
            self.assertEqual(blob.sha256, expected[key].sha256)
            self.assertEqual(blob.chunk_hashes, expected[key].chunk_hashes)

    def test_single_page_materialization_reuses_read_and_still_checks_eof(self):
        raw = bytes(range(256)) * 4096
        store = S.UltraStateStore(self.directory / "large-page", "brain:fixture", chunk_bytes=len(raw),
            payload_budget_bytes=len(raw), reserve=self.reservation)
        self.addCleanup(store.close)
        pointer = store.save({"state": raw}, 1)
        blob = store.load(pointer)["state"]
        read_exact, original_read = store._read_exact, S.os.read
        observed = []

        def observe(descriptor, count):
            data = read_exact(descriptor, count)
            observed.append((descriptor, data))
            return data

        with patch.object(store, "_read_exact", observe):
            materialized = blob.materialize()
            self.assertEqual(materialized, raw)
            self.assertIs(materialized, observed[-1][1])
            observed.clear()

            def trailing(descriptor, count):
                if observed and descriptor == observed[-1][0] and count == 1:
                    return b"X"
                return original_read(descriptor, count)

            with patch.object(S.os, "read", trailing), self.assertRaisesRegex(S.UltraStateError, "inventory changed"):
                blob.materialize()

    def test_exact_blob_chunk_keeps_short_read_requests_eof_and_stop(self):
        with patch.object(S.os, "read", side_effect=(b"ab", b"c", b"de")) as read:
            self.assertEqual(self.store._read_exact(73, 5), b"abcde")
            self.assertEqual([call.args for call in read.call_args_list], [(73, 5), (73, 3), (73, 2)])
        for pieces in ((b"",), (b"ab", b"")):
            with self.subTest(pieces=pieces), patch.object(S.os, "read", side_effect=pieces) as read:
                with self.assertRaisesRegex(S.UltraStateError, "blob was truncated"):
                    self.store._read_exact(73, 5)
                self.assertEqual(read.call_count, len(pieces))
        stop = InterruptedError("inert blob read interrupted")
        with patch.object(S.os, "read", side_effect=(b"ab", stop)) as read:
            with self.assertRaises(InterruptedError) as raised:
                self.store._read_exact(73, 5)
            self.assertIs(raised.exception, stop)
            self.assertEqual([call.args for call in read.call_args_list], [(73, 5), (73, 3)])

    def test_blob_stop_survives_native_ram_release_failure_and_owned_retry(self):
        self._check_blob_ram_retry(streaming=False)

    def test_blob_stream_stop_survives_native_ram_release_failure_and_owned_retry(self):
        self._check_blob_ram_retry(streaming=True)

    def _check_blob_ram_retry(self, *, streaming):
        from types import ModuleType
        package = "ultra_blob_native_cleanup_fixture"
        namespace = ModuleType(package)
        namespace.__path__ = [str(ROOT / "engine/omni_core")]
        sys.modules[package] = namespace
        native = importlib.import_module(package + ".ultra_state_store")
        offload = importlib.import_module(package + ".offload")
        payload = b"materialized verified blob" * 59
        expected_purpose = "Ultra verified blob page read" if streaming else "Ultra full blob materialization"
        for committed in (False, True):
            with self.subTest(committed=committed):
                root = self.directory / f"native-release-{committed}"
                root.mkdir()
                ledger = offload.SharedResourceLedger(root / "quota.sqlite3")
                policy = offload.ResourcePolicy(root, shared_resource_owner_id="blob-owner", shared_ledger=ledger,
                    include_accelerator_memory=False, disk_reserve_bytes=0, execution_device="cpu")
                stop = InterruptedError("original verified blob read stopped")
                lost = OSError("original materialization RAM release not acknowledged")
                retry_lost = OSError("the first retry still has no acknowledgement")
                claims, attempts = [], []
                def reserve(size, purpose):
                    lease = policy.reserve_ram(size, purpose)
                    if purpose == expected_purpose: claims.append(lease)
                    return lease
                with native.UltraStateStore(root / "store", "blob-owner", chunk_bytes=64, reserve=reserve) as store:
                    store.save({"payload": payload}, 1)
                    reference = store.load()["payload"]
                    read, release = native.os.read, ledger.release
                    def interrupt_payload(fd, size):
                        data = read(fd, size)
                        if size == 64 and native.os.fstat(fd).st_size == len(payload): raise stop
                        return data
                    def lose_ack(token):
                        if claims and token == claims[0]._lease.token:
                            attempts.append(token)
                            if len(attempts) == 1:
                                if committed: release(token)
                                raise lost
                            if len(attempts) == 2: raise retry_lost
                        return release(token)
                    with patch.object(native.os, "read", interrupt_payload), patch.object(ledger, "release", lose_ack):
                        with self.assertRaises(InterruptedError) as caught:
                            if streaming: next(reference.iter_chunks())
                            else: reference.materialize()
                        self.assertIs(caught.exception, stop)
                        self.assertIs(stop.cleanup_error, lost)
                        self.assertIs(stop.cleanup_retirement_owner, store)
                        claim, = claims
                        token = claim._lease.token
                        self.assertEqual(attempts, [token])
                        charged = 0 if committed else (0 if streaming else 2 * len(payload)) + 4 * 64 + 4096
                        self.assertEqual(ledger.status()["ramEscrowBytes"], charged)
                        with self.assertRaises(OSError) as retried: store.close()
                        self.assertIs(retried.exception, retry_lost)
                        self.assertEqual(ledger.status()["ramEscrowBytes"], charged)
                        store.close()
                        self.assertEqual(attempts, [token, token, token])
                        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_blob_stop_does_not_reexit_unknown_reservation_context(self):
        self.store.save({"state": b"valid"}, 0)
        reference = self.store.load()["state"]
        stop, cleanup = InterruptedError("original read Stop"), OSError("custom exit failed")
        exited = []
        @contextmanager
        def reserve(_size, _purpose):
            try: yield
            finally:
                exited.append(True)
                raise cleanup
        with patch.object(self.store, "_blob_chunks", side_effect=stop):
            with self.assertRaises(InterruptedError) as caught: reference.materialize(reserve=reserve)
        self.assertIs(caught.exception, stop)
        self.assertIs(stop.cleanup_error, cleanup)
        self.assertFalse(hasattr(stop, "cleanup_retirement_owner"))
        self.store.close()
        self.assertEqual(exited, [True])

    def test_closed_store_cannot_be_reused_by_lazy_references(self):
        self.store.save({"state": b"valid"}, 0)
        reference = self.store.load()["state"]
        self.store.close()
        with self.assertRaisesRegex(S.UltraStateError, "closed"):
            reference.materialize()

    def test_owner_and_generation_markers_reject_boolean_versions(self):
        pointer = self.store.save({}, 0)
        path = self.store.root / pointer.generation / "generation.json"
        marker = json.loads(path.read_bytes()); marker["version"] = True
        path.write_bytes(S._canonical(marker))
        with self.assertRaises(S.UltraStateError):
            self.store.load()

    def test_nonfinite_metadata_exponents_are_rejected_even_with_a_matching_digest(self):
        pointer = self.store.save({}, 0)
        path = self.store.root / pointer.generation / "manifest.json"
        raw = path.read_bytes().replace(b'"tree":["d",[]]', b'"tree":["f",1e999]')
        path.write_bytes(raw)
        forged = S.StatePointer(pointer.owner_scope, pointer.generation, pointer.revision, hashlib.sha256(raw).hexdigest())
        with self.assertRaisesRegex(S.UltraStateError, "non-finite"):
            self.store.load(forged)

    def test_ephemeral_factory_discards_only_its_exclusively_created_store(self):
        root = self.directory / "ephemeral"
        batch = S.UltraStateStore.create_ephemeral(root, "brain:fixture", chunk_bytes=64)
        batch.save({"page": b"packed page" * 100}, 0)
        batch.discard_ephemeral()
        self.assertFalse(root.exists())
        with self.assertRaises(S.UltraStateError): self.store.discard_ephemeral()
        with self.assertRaises(FileExistsError):
            S.UltraStateStore.create_ephemeral(self.store.root, "brain:fixture")

    def test_ephemeral_discard_refuses_unknown_or_replaced_files_before_any_deletion(self):
        for kind in ("added", "replaced"):
            root = self.directory / ("ephemeral-" + kind)
            batch = S.UltraStateStore.create_ephemeral(root, "brain:fixture")
            self.addCleanup(batch.close)
            pointer = batch.save({"page": b"packed"}, 0)
            if kind == "added":
                (root / "user-file.txt").write_text("preserve evidence")
            else:
                original = root / "OWNER.json"
                original.rename(self.directory / "retained-old-owner")
                original.write_bytes((self.directory / "retained-old-owner").read_bytes())
            before = {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            with self.assertRaises(S.UltraStateError): batch.discard_ephemeral()
            after = {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            self.assertEqual(after, before)
            self.assertTrue((root / pointer.generation / "manifest.json").exists())

    def test_ephemeral_factory_cleans_its_empty_directory_after_bad_configuration(self):
        root = self.directory / "bad-ephemeral"
        with self.assertRaises(S.UltraStateError):
            S.UltraStateStore.create_ephemeral(root, "brain:fixture", chunk_bytes=0)
        self.assertFalse(root.exists())

    def test_trusted_streaming_source_uses_two_bounded_passes_and_restores_plain_bytes(self):
        raw, passes = b"raw packed eligibility" * 100, []
        def chunks():
            passes.append(True)
            for offset in range(0, len(raw), 33): yield raw[offset:offset + 33]
        pointer = self.store.save({"packed": S.ByteSource(len(raw), chunks)}, 0)
        self.assertEqual(len(passes), 2)
        self.assertEqual(self.store.load(lazy=False), {"packed": raw})
        manifest = (self.store.root / pointer.generation / "manifest.json").read_text()
        self.assertNotIn("ByteSource", manifest)
        self.assertNotIn("chunks", manifest)

    def test_stream_serializer_does_not_retain_owned_source_after_save(self):
        raw = b"owned saved activation bytes"
        passes = []
        def chunks():
            passes.append(True)
            yield raw
        source = S.ByteSource(len(raw), chunks)
        observed = weakref.ref(source)
        restore_gc = gc.isenabled()
        gc.disable()
        try:
            pointer = self.store.save({"nested": [{"value": source}]}, 1)
            self.assertEqual(passes, [True, True])
            self.assertIs(observed(), source)  # The caller still owns its reference.
            del source
            self.assertIsNone(observed())   # No unrelated cyclic GC required.
            self.assertEqual(self.store.load(pointer, lazy=False), {"nested": [{"value": raw}]})
        finally:
            if restore_gc: gc.enable()

    def test_streaming_source_changes_between_hash_and_write_cannot_publish(self):
        previous = self.store.save({"retained": b"old"}, 0)
        calls = []
        def chunks():
            calls.append(True)
            yield b"same" if len(calls) == 1 else b"evil"
        with self.assertRaises(S.UltraStateError):
            self.store.save({"packed": S.ByteSource(4, chunks)}, 1)
        self.assertEqual(self.store.current_pointer(), previous)
        self.assertEqual(self.store.load(lazy=False), {"retained": b"old"})

    def test_streaming_source_rejects_malformed_chunks_sizes_and_subclasses(self):
        class ForeignSource(S.ByteSource): pass
        for value in (S.ByteSource(2, lambda: iter((b"x",))),
                      S.ByteSource(1, lambda: iter((b"xx",))),
                      S.ByteSource(0, lambda: iter((b"",))),
                      S.ByteSource(65, lambda: iter((b"x" * 65,))),
                      S.ByteSource(1, lambda: iter((bytearray(b"x"),))),
                      ForeignSource(1, lambda: iter((b"x",)))):
            with self.subTest(value=type(value).__name__), self.assertRaises(S.UltraStateError):
                self.store.save({"packed": value}, 0)
        self.assertIsNone(self.store.current_pointer())

    def test_ephemeral_files_bind_and_commit_real_native_disk_reservations(self):
        spec = importlib.util.spec_from_file_location("owned_state_native_ledger", ROOT / "engine/omni_core/shared_resource_ledger.py")
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        ledger = module.SharedResourceLedger(self.directory / "disk-ledger.sqlite")
        ledger.register_owner("brain:fixture", 1024 * 1024)
        commits, bindings = [], []
        class Lease:
            def __init__(self, native): self.native = native
            def bind_path(self, path):
                self.assert_created(path); bindings.append(path)
                self.native.bind_path(path)
            def commit(self, *, path):
                self.assert_created(path); commits.append(path)
                self.native.commit(path=path)
            def release(self): self.native.release()
            @staticmethod
            def assert_created(path):
                if not path.is_file(): raise AssertionError("disk accounting preceded actual exclusive file creation")
        def reserve(size, purpose):
            self.assertGreaterEqual(size, 4096)
            return Lease(ledger.reserve("brain:fixture", "spill", size))
        batch = S.UltraStateStore.create_ephemeral(self.directory / "native-batch", "brain:fixture",
            chunk_bytes=32, reserve_spill=reserve)
        batch.save({"weights": b"genuinely allocated" * 20}, 0)
        actual = {path for path in batch.root.rglob("*") if path.is_file()}
        self.assertTrue(actual <= set(commits))
        self.assertGreater(len(bindings), 5)
        status = ledger.status()
        self.assertGreater(status["physicalSpillUsageBytes"], 0)
        self.assertEqual(status["pendingSpillBytes"], 0)
        batch.discard_ephemeral()
        self.assertFalse(batch.root.exists())
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__":
    unittest.main()
