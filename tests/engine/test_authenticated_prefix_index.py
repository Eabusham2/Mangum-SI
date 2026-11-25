"""Actual bounded Store/crypto/inode-journal components; no neural model execution."""
import hashlib
import gc
import importlib
import json
import os
from pathlib import Path
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import test_persistent_cache_auth as FIXTURE


S = importlib.import_module(FIXTURE.PACKAGE + ".ultra_state_store")
INDEX = importlib.import_module(FIXTURE.PACKAGE + ".authenticated_prefix_index")
AUTH, ANCHOR = FIXTURE.AUTH, FIXTURE.ANCHOR


class Ram(FIXTURE.Lease):
    def __enter__(self): return self
    def __exit__(self, *_args): self.release()


class Spill:
    def __init__(self, policy, size): self.policy, self.size, self.path, self.closed = policy, size, None, False
    def bind_path(self, path): self.path = Path(path)
    def commit(self, *, path):
        self.path = Path(path)
        info = self.path.stat()
        self.policy.physical[(info.st_dev, info.st_ino)] = self.path
    def release(self): self.closed = True


class Policy(FIXTURE.Policy):
    def __init__(self):
        super().__init__(); self.spills, self.physical, self.denied, self.reconciled = [], {}, False, 0
    def reserve_ram(self, size, _purpose):
        if self.refuse: raise RuntimeError("metadata refused")
        self.held += size
        return Ram(self, size)
    def reserve_spill(self, size, _purpose):
        if self.denied: raise RuntimeError("currently selected spill pool too small")
        value = Spill(self, size); self.spills.append(value); return value
    def reconcile_shared_owner(self, *, max_entries):
        self.reconciled += 1
        for identity, path in tuple(self.physical.items())[:max_entries]:
            if not path.exists() or (path.stat().st_dev, path.stat().st_ino) != identity: self.physical.pop(identity, None)
        return {"physicallyOwnedFiles": len(self.physical)}


class AuthenticatedPrefixIndexCases(unittest.TestCase):
    setUp = FIXTURE.PersistentAuthenticationCases.setUp
    cleanup = FIXTURE.PersistentAuthenticationCases.cleanup
    write = FIXTURE.PersistentAuthenticationCases.write
    packet = FIXTURE.PersistentAuthenticationCases.packet
    capture = FIXTURE.PersistentAuthenticationCases.capture
    binding = FIXTURE.PersistentAuthenticationCases.binding

    def fixture(self, *, two_blobs=False, lineage=(), key=None, wrap_record=False):
        worker, brain, anchor, _claims = self.binding()
        brain.engine_path = self.root.parent / "brain" / "engine"; brain.engine_path.mkdir(parents=True)
        brain.resource_policy = Policy()
        self.assertTrue(AUTH.bind_cache_auth_brain(worker, brain))
        ops = SimpleNamespace(brain=brain, policy=brain.resource_policy, unchanged=lambda: True)
        binding = {name: hashlib.sha256(name.encode()).hexdigest() for name in INDEX._BINDING}
        binding["sourceSha256"] = AUTH.persistent_cache_source_sha256(brain, anchor)
        if key is None: key = hashlib.sha256(b"group").hexdigest(), 32, hashlib.sha256(b"prefix").hexdigest()
        path = INDEX.choose_directory(ops, key, binding)
        self.assertIsNotNone(path)
        store = S.UltraStateStore.create_ephemeral(path, INDEX.persistent_owner_scope(ops),
            metadata_budget_bytes=32768, chunk_bytes=8192, reserve=ops.policy.reserve_ram, reserve_spill=ops.policy.reserve_spill)
        self.addCleanup(store.close)
        body = {"pureDerivedBytes": b"\x00\x01\xfe\xff" * 8}
        if two_blobs: body["otherDerivedBytes"] = b"another exact derived tile" * 3
        if wrap_record:
            body = dict(format="omni-derived-pure-record-v1", group=key[0], cut=key[1], prefix=key[2],
                computeNs=10_000_000, body=body)
        pointer = store.save(body, 1)
        self.assertTrue(INDEX.publish_index(ops, store, pointer, key, 2000, binding, lineage=lineage))
        return worker, ops, anchor, binding, key, store, pointer

    def test_signed_digest_only_edges_survive_reopen_but_do_not_authorize_other_leaves(self):
        lineage = ((8, "a" * 64), (16, "b" * 64))
        _worker, ops, _anchor, binding, key, store, pointer = self.fixture(lineage=lineage)
        self.assertEqual(INDEX.issued_index_lineage(ops, store, pointer, key), lineage)
        path = store.root / "AUTH.json"
        store.close()
        raw = json.loads(path.read_text())
        self.assertEqual(raw["version"], 2)
        self.assertEqual(raw["lineage"], [[cut, digest] for cut, digest in lineage])

        reopened, exact, _setup = INDEX.open_index(ops, key, binding)
        self.addCleanup(reopened.close)
        self.assertEqual(INDEX.issued_index_lineage(ops, reopened, exact, key), lineage)
        ancestor = key[0], *lineage[-1]
        self.assertIsNone(INDEX.open_index(ops, ancestor, binding))
        self.assertEqual(INDEX.issued_index_lineage(ops, reopened, exact, ancestor), ())
        reopened.close()

        # Changing just one well-formed digest preserves the shape of the
        # index and exact leaf pointer, but must break both signed domains.
        raw["lineage"][0][1] = "c" * 64
        path.write_text(json.dumps(raw))
        self.assertIsNone(INDEX.open_index(ops, key, binding))
        self.assertIsNone(INDEX.open_cleanup_index(ops, key))

    def test_warm_signed_branch_walk_prefers_exact_ancestors_and_retains_legacy_fallback(self):
        disk = importlib.import_module(FIXTURE.PACKAGE + ".persistent_prefix_reuse")
        group = hashlib.sha256(b"test-branch-group").hexdigest()
        left = bytes(range(40))
        right = left[:8] + bytes(reversed(left[8:]))
        def edge(data, cut): return cut, hashlib.sha256(data[:cut]).hexdigest()
        def key(data, cut): return group, *edge(data, cut)
        leaf = key(left, 32)
        _worker, ops, _anchor, binding, _key, writer, _pointer = self.fixture(
            key=leaf, lineage=tuple(edge(left, cut) for cut in (8, 16)), wrap_record=True)
        writer.close()
        for alternate in (key(left, 16), key(right, 24), key(left, 40)):
            root = INDEX.choose_directory(ops, alternate, binding)
            with S.UltraStateStore.create_ephemeral(root, INDEX.persistent_owner_scope(ops),
                    metadata_budget_bytes=32768, chunk_bytes=8192, reserve=ops.policy.reserve_ram,
                    reserve_spill=ops.policy.reserve_spill) as store:
                pointer = store.save({"pureDerivedBytes": b"verified-other-leaf"}, 1)
                self.assertTrue(INDEX.publish_index(ops, store, pointer, alternate, 2000, binding))

        bank = SimpleNamespace(entries={}, busy=0, revoked=False, refused=None)
        with patch.object(disk, "_bank", return_value=bank), patch.object(disk, "persistent_cache_binding", return_value=binding):
            read = disk.get_pure_record(ops, *leaf)
            self.assertIsNotNone(read)
            held = bank.entries[leaf]
            self.addCleanup(held.close)
            with read:
                self.assertEqual(held.lineage, tuple(edge(left, cut) for cut in (8, 16)))

        def query(data, cuts):
            probes, lstat = [], Path.lstat
            def observe(path):
                if INDEX._LEAF.fullmatch(path.name): probes.append(path.name)
                return lstat(path)
            with patch.object(disk, "_prefixes", return_value=iter(edge(data, cut) for cut in cuts)), \
                    patch.object(Path, "lstat", observe):
                result = disk._longest_restore_key(ops, bank, group, with_live_fallback=True)
            return result, probes

        (result, fallback), probes = query(left, (4, 8, 12, 16, 20))
        self.assertEqual((result, fallback), (key(left, 16), None))
        self.assertNotIn(INDEX._leaf_name(key(left, 12)), probes)
        with INDEX.open_index(ops, result, binding)[0] as verified:
            self.assertTrue(verified.root.name == INDEX._leaf_name(result))

        # Different 16-token digest drops the hydrated branch; the longer
        # compatible v1 leaf still uses its own original lookup and signature.
        self.assertEqual(query(right, (8, 16, 24))[0], (key(right, 24), None))
        self.assertEqual(query(left, (8, 16, 32, 40))[0], (key(left, 40), leaf))
        held.close(); bank.entries.clear()  # Eviction must lose just the live branch hints.
        self.assertEqual(query(right, (8, 16, 24))[0], (key(right, 24), None))

    def test_actual_pointer_reopens_with_current_zero_growth_quota_and_never_uses_current(self):
        worker, ops, _anchor, binding, key, store, pointer = self.fixture()
        root = store.root; store.close()
        self.assertTrue(root.exists())
        self.assertIsNone(INDEX.choose_directory(ops, key, binding))
        first_spills = len(ops.policy.spills)
        with patch.object(S.UltraStateStore, "_current", side_effect=AssertionError("CURRENT cannot issue read authority")):
            opened = INDEX.open_index(ops, key, binding)
            self.assertIsNotNone(opened)
            reader, exact, setup = opened
            self.addCleanup(reader.close)
            self.assertEqual(exact, pointer); self.assertEqual(setup, 2000)
            self.assertEqual(INDEX.issued_index_lineage(ops, reader, exact, key), ())
            self.assertEqual(reader.load(exact, lazy=False), {"pureDerivedBytes": b"\x00\x01\xfe\xff" * 8})
        self.assertTrue(ops.policy.spills[first_spills:])
        self.assertTrue(all(lease.size == 0 for lease in ops.policy.spills[first_spills:]))
        self.assertIs(worker.brains[ops.brain.brain_id], ops.brain)

    def test_old_epoch_cleanup_cannot_supply_data_authority_and_needs_no_new_spill_room(self):
        _worker, ops, _anchor, binding, key, store, pointer = self.fixture()
        root = store.root; store.close()
        self.assertTrue(AUTH.revoke_persistent_cache(ops.brain))
        self.assertIsNone(INDEX.open_index(ops, key, binding))
        ops.policy.denied = True
        cleanup = INDEX.open_cleanup_index(ops, key)
        self.assertIsNotNone(cleanup)
        self.assertFalse(isinstance(cleanup, S.UltraStateStore)); self.assertFalse(hasattr(cleanup, "load")); self.assertFalse(hasattr(cleanup, "pointer"))
        cleanup.discard_ephemeral()
        self.assertFalse(root.exists()); self.assertEqual(ops.policy.reconciled, 1); self.assertEqual(ops.policy.physical, {})

    def test_live_revalidation_checks_actual_issuer_pointer_epoch_and_source_without_new_custody(self):
        _worker, ops, _anchor, binding, key, store, pointer = self.fixture()
        count = len(ops.policy.spills)
        self.assertTrue(INDEX.revalidate_index(ops, store, pointer, key, binding))
        self.assertEqual(len(ops.policy.spills), count)
        copied = S.StatePointer.from_record(pointer.record())
        self.assertFalse(INDEX.revalidate_index(ops, store, copied, key, binding))
        self.assertFalse(INDEX.revalidate_index(ops, store, pointer, key, {**binding, "cueSha256": "0" * 64}))
        self.assertTrue(AUTH.revoke_persistent_cache(ops.brain))
        self.assertFalse(INDEX.revalidate_index(ops, store, pointer, key, binding))
        store.close()
        self.assertFalse(INDEX.revalidate_index(ops, store, pointer, key, binding))

    def test_changed_checkpoint_only_permits_delete_domain_and_missing_key_preserves_files(self):
        _worker, ops, _anchor, binding, key, store, _pointer = self.fixture()
        root = store.root; store.close()
        ops.brain.decoder.revision += 1
        self.assertIsNone(INDEX.open_index(ops, key, binding))
        raw = self.key_path.read_bytes(); self.key_path.unlink()
        self.assertIsNone(INDEX.open_cleanup_index(ops, key)); self.assertTrue(root.exists())
        descriptor = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream: stream.write(raw)
        cleanup = INDEX.open_cleanup_index(ops, key)
        self.assertIsNotNone(cleanup)
        cleanup.discard_ephemeral(); self.assertFalse(root.exists())

    def test_data_and_cleanup_domains_cannot_be_swapped_or_retargeted(self):
        _worker, ops, anchor, binding, key, store, _pointer = self.fixture()
        root = store.root; store.close()
        value = json.loads((root / "AUTH.json").read_bytes())
        self.assertFalse(AUTH.verify_persistent_cache(ops.brain, anchor, value["claims"], value["cleanup"]))
        self.assertFalse(AUTH.verify_persistent_cleanup(ops.brain,
            INDEX._cleanup_claims(root, root.name, INDEX._metadata(value), value["claims"], value["proof"]), value["proof"]))
        value["pointer"]["revision"] += 1
        (root / "AUTH.json").write_bytes(INDEX._canonical(value))
        self.assertIsNone(INDEX.open_index(ops, key, binding)); self.assertIsNone(INDEX.open_cleanup_index(ops, key))
        self.assertTrue(root.exists())

    def test_same_inode_data_change_is_rejected_before_any_cleanup_unlink(self):
        _worker, ops, _anchor, binding, key, store, pointer = self.fixture()
        root = store.root; store.close()
        opened = INDEX.open_index(ops, key, binding)
        self.assertIsNotNone(opened)
        reader = opened[0]; self.addCleanup(reader.close)
        blob = next((root / pointer.generation / "blobs").iterdir())
        names = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
        blob.write_bytes(b"changed" * 4)
        with self.assertRaisesRegex((ValueError, S.UltraStateError), "changed"):
            reader.discard_ephemeral()
        self.assertEqual(sorted(str(path.relative_to(root)) for path in root.rglob("*")), names)
        self.assertIsNone(INDEX.open_index(ops, key, binding)); self.assertIsNone(INDEX.open_cleanup_index(ops, key))

    def test_symlink_and_hardlink_never_acquire_cleanup_or_read_authority(self):
        _worker, ops, _anchor, binding, key, store, pointer = self.fixture()
        root = store.root; store.close()
        blob = next((root / pointer.generation / "blobs").iterdir())
        alias = self.root.parent / "foreign-alias"
        os.link(blob, alias)
        self.assertIsNone(INDEX.open_index(ops, key, binding)); self.assertIsNone(INDEX.open_cleanup_index(ops, key))
        alias.unlink()
        backup = self.root.parent / "foreign-file"
        blob.rename(backup); blob.symlink_to(backup)
        self.assertIsNone(INDEX.open_index(ops, key, binding)); self.assertIsNone(INDEX.open_cleanup_index(ops, key))
        self.assertTrue(backup.exists()); self.assertTrue(blob.is_symlink())

    def test_unknown_entries_and_time_only_changes_preserve_every_remaining_file(self):
        _worker, ops, _anchor, binding, key, store, pointer = self.fixture()
        root = store.root; store.close()
        reader = INDEX.open_index(ops, key, binding)[0]; self.addCleanup(reader.close)
        unknown = root / "user-note.txt"; unknown.write_text("not cache-owned")
        before = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
        with self.assertRaisesRegex((ValueError, S.UltraStateError), "entries|closure"):
            reader.discard_ephemeral()
        self.assertEqual(before, sorted(str(path.relative_to(root)) for path in root.rglob("*")))
        unknown.unlink()
        blob = next((root / pointer.generation / "blobs").iterdir())
        info = blob.stat(); os.utime(blob, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))
        with self.assertRaisesRegex((ValueError, S.UltraStateError), "changed"):
            reader.discard_ephemeral()
        self.assertIsNone(INDEX.open_cleanup_index(ops, key))

    def test_partial_unlink_failure_keeps_custody_and_retries_missing_owned_files(self):
        _worker, ops, _anchor, _binding, key, store, pointer = self.fixture(two_blobs=True)
        root = store.root; store.close()
        cleanup = INDEX.open_cleanup_index(ops, key)
        self.assertIsNotNone(cleanup); self.addCleanup(cleanup.close)
        original = S._Directory.unlink_owned
        deleted = []
        def unlink(directory, name, identity, **options):
            if directory.path.name == "blobs":
                if deleted: raise OSError("transient second inode unlink refusal")
                result = original(directory, name, identity, **options); deleted.append(name); return result
            return original(directory, name, identity, **options)
        with patch.object(S._Directory, "unlink_owned", unlink):
            with self.assertRaisesRegex(OSError, "second inode"):
                cleanup.discard_ephemeral()
        self.assertEqual(len(deleted), 1)
        self.assertEqual(len(list((root / pointer.generation / "blobs").iterdir())), 1)
        self.assertEqual(ops.policy.reconciled, 0)
        cleanup.discard_ephemeral()
        self.assertFalse(root.exists()); self.assertEqual(ops.policy.physical, {})

    def test_final_unlink_guard_refuses_same_inode_mutation_after_complete_preflight(self):
        _worker, ops, _anchor, _binding, key, store, pointer = self.fixture()
        root = store.root; store.close()
        cleanup = INDEX.open_cleanup_index(ops, key); self.addCleanup(cleanup.close)
        original = S._Directory.unlink_owned
        def changed(directory, name, identity, **options):
            if directory.path.name == "blobs":
                path = directory.path / name; path.write_bytes(b"changed after preflight")
            return original(directory, name, identity, **options)
        with patch.object(S._Directory, "unlink_owned", changed):
            with self.assertRaisesRegex(S.UltraStateError, "changed"):
                cleanup.discard_ephemeral()
        self.assertTrue(root.exists())
        self.assertTrue(next((root / pointer.generation / "blobs").iterdir()).exists())
        self.assertTrue((root / "AUTH.json").exists()); self.assertEqual(ops.policy.reconciled, 0)

    def test_closed_or_forged_guard_never_revives_imported_journal_delete_authority(self):
        _worker, ops, _anchor, binding, key, store, _pointer = self.fixture()
        root = store.root; store.close()
        with self.assertRaisesRegex(S.UltraStateError, "retired"):
            store.discard_ephemeral()
        reader = INDEX.open_index(ops, key, binding)[0]; self.addCleanup(reader.close)
        actual = reader._authenticated_prefix_unlink_guard
        reader._authenticated_prefix_unlink_guard = {"approved": True}
        with self.assertRaisesRegex(S.UltraStateError, "actual issued owner"):
            reader.discard_ephemeral()
        self.assertTrue(root.exists())
        reader._authenticated_prefix_unlink_guard = actual

    def test_reduced_pool_refuses_read_adoption_but_not_authenticated_cleanup(self):
        _worker, ops, _anchor, binding, key, store, _pointer = self.fixture()
        root = store.root; store.close(); ops.policy.denied = True
        self.assertIsNone(INDEX.open_index(ops, key, binding))
        self.assertTrue(root.exists())
        cleanup = INDEX.open_cleanup_index(ops, root.name)
        self.assertIsNotNone(cleanup); cleanup.discard_ephemeral()
        self.assertFalse(root.exists())

    def test_stop_interruptions_propagate_instead_of_running_ordinary_model_fallback(self):
        _worker, ops, _anchor, binding, key, store, pointer = self.fixture()
        def stopped(): raise InterruptedError("actual owner Stop")
        ops.unchanged = stopped
        for operation in (lambda: INDEX.choose_directory(ops, key, binding),
                lambda: INDEX.publish_index(ops, store, pointer, key, 1, binding),
                lambda: INDEX.open_index(ops, key, binding),
                lambda: INDEX.revalidate_index(ops, store, pointer, key, binding)):
            with self.assertRaisesRegex(InterruptedError, "owner Stop"): operation()
        ops.unchanged = lambda: True
        def denied(*_arguments): raise InterruptedError("actual metadata Stop")
        with patch.object(ops.policy, "reserve_ram", denied):
            with self.assertRaisesRegex(InterruptedError, "metadata Stop"):
                INDEX.open_cleanup_index(ops, key)

    def test_abandoned_read_handle_keeps_metadata_custody_until_bounded_safe_reaping(self):
        _worker, ops, _anchor, binding, key, store, _pointer = self.fixture()
        store.close()
        baseline = ops.policy.held
        opened = INDEX.open_index(ops, key, binding)
        reader = opened[0]
        self.assertGreater(ops.policy.held, baseline)
        reference, descriptor = weakref.ref(reader), reader._directory.fd
        del reader, opened
        gc.collect()
        self.assertIsNone(reference())
        self.assertGreater(ops.policy.held, baseline)  # No GC-based free credit.
        self.assertGreaterEqual(AUTH._reap_retired(), 1)
        self.assertEqual(ops.policy.held, baseline)
        if descriptor is not None:
            with self.assertRaises(OSError): os.fstat(descriptor)

    def test_actual_sqlite_inode_custody_deduplicates_adoption_and_reconciles_deleted_files(self):
        _worker, ops, _anchor, binding, key, store, _pointer = self.fixture()
        root = store.root; store.close()
        ledger_module = importlib.import_module(FIXTURE.PACKAGE + ".shared_resource_ledger")
        ledger = ledger_module.SharedResourceLedger(self.root.parent / "current-quota.sqlite3")
        ledger.register_owner(ops.brain.brain_id, 1024 * 1024)
        # Existing committed files, not new payload allocations: attach exact
        # CURRENT native inode rows, then prove repeated zero-byte adoption.
        for path in root.rglob("*"):
            if path.is_file():
                lease = ledger.reserve(ops.brain.brain_id, "spill", 0)
                lease.bind_path(path); lease.commit(path=path); lease.release()
        before = ledger.status()["physicalSpillUsageBytes"]
        self.assertGreater(before, 0)
        calls = []
        def reserve(size, _purpose):
            calls.append(size); return ledger.reserve(ops.brain.brain_id, "spill", size)
        ops.policy.reserve_spill = reserve
        ops.policy.reconcile_shared_owner = lambda **options: ledger.reconcile_owner(ops.brain.brain_id, **options)
        reader = INDEX.open_index(ops, key, binding)[0]
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], before)
        self.assertTrue(calls); self.assertEqual(set(calls), {0})
        reader.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], before)
        ledger.register_owner(ops.brain.brain_id, 0)
        self.assertIsNone(INDEX.open_index(ops, key, binding))
        count = len(calls)
        cleanup = INDEX.open_cleanup_index(ops, key)
        self.assertIsNotNone(cleanup); cleanup.discard_ephemeral()
        self.assertEqual(len(calls), count)
        self.assertFalse(root.exists()); self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__": unittest.main()
