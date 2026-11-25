"""Real child exits and durable SQLite aliases; no brain/model/provider."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from omni_core.shared_resource_ledger import SharedResourceLedger


CHILD = r'''
import os,sys
from pathlib import Path
import torch
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.bounded_tensor_io import atomic_save_tensors_bounded, _begin_owned_tensor_publication
root=Path(sys.argv[1]); mode=sys.argv[2]
parent=root/'session'; parent.mkdir()
target=parent/'snapshot.packed-rollback'
ledger=SharedResourceLedger(root/'quota.sqlite3')
ledger.register_owner('crash-publication',1048576)
lease=ledger.reserve('crash-publication','spill',131072)
lease.bind_path(target)
publication=_begin_owned_tensor_publication(target)
if mode in ('foreign-before','invalid-header'): target.write_bytes(b'foreign target survives')
def chunk(*_data):
    if mode=='foreign-after': target.write_bytes(b'foreign target survives')
    if mode=='hardlink': os.link(publication.temporary,target)
    if mode!='after': os._exit(0)
if mode=='after':
    original=os.replace
    def replace(*arguments,**settings):
        original(*arguments,**settings)
        os._exit(0)
    os.replace=replace
try:
    values=torch.arange(65536,dtype=torch.int64).to(torch.uint8)
    if mode=='invalid-header': values=values.view(256,256).t()
    atomic_save_tensors_bounded(target,{'codes':values},
        chunk_bytes=65536,on_chunk=chunk,spill_lease=lease,_publication=publication)
except ValueError:
    if mode in ('foreign-before','invalid-header'): os._exit(0)
    raise
raise AssertionError('fault did not terminate its real writer')
'''


class RollbackCrashCustodyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="omni-rollback-crash-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.serial = 0

    def crashed(self, mode):
        root = self.root / str(self.serial); self.serial += 1; root.mkdir()
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "engine")
        result = subprocess.run([sys.executable, "-c", CHILD, str(root), mode], env=environment,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        with ledger._transaction() as db:
            token, identity, future, raw = db.execute("SELECT token,identity,path,publication FROM leases WHERE owner='crash-publication'").fetchone()
            stored = db.execute("SELECT path FROM files WHERE identity=?", (identity,)).fetchone()[0]
        binding = json.loads(raw)
        self.assertEqual(binding["phase"], "prepared")
        self.assertEqual(future, binding["target"])
        self.assertEqual(stored, binding["temporary"])
        ledger.reconcile_owner("crash-publication")
        self.assertGreaterEqual(ledger.status()["physicalSpillUsageBytes"], 131072)
        return root, ledger, token, binding

    def remove_owned(self, ledger, token, binding):
        actual = next(Path(name) for name in (binding["temporary"], binding["target"]) if Path(name).exists())
        self.assertTrue(ledger.file_publication_cleanup_allowed(token, actual, require_publication=True))
        actual.unlink()
        ledger.backing_closed(token)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_both_sides_of_real_rename_preserve_actual_nonempty_backing_charge(self):
        for mode in ("before", "after"):
            with self.subTest(mode=mode):
                _root, ledger, token, binding = self.crashed(mode)
                actual = Path(binding["temporary"] if mode == "before" else binding["target"])
                self.assertGreaterEqual(actual.stat().st_size, 65536)
                with ledger._transaction() as db:
                    normalized = db.execute("SELECT path FROM leases WHERE token=?", (token,)).fetchone()[0]
                self.assertEqual(normalized, str(actual))
                self.remove_owned(ledger, token, binding)

    def test_missing_or_replaced_original_parent_never_counts_as_deleted_data(self):
        for replacement in (False, True):
            with self.subTest(replacement=replacement):
                root, ledger, token, binding = self.crashed("before")
                parent = Path(binding["parent"]); moved = root / "moved-original-session"
                parent.rename(moved)
                if replacement: parent.mkdir()
                before = ledger.status()["physicalSpillUsageBytes"]
                ledger.reconcile_owner("crash-publication")
                self.assertEqual(ledger.status()["physicalSpillUsageBytes"], before)
                self.assertFalse(ledger.file_publication_cleanup_allowed(token, binding["temporary"], require_publication=True))
                with self.assertRaises(ValueError): ledger.backing_closed(token)
                ledger.release(token)
                self.assertEqual(ledger.status()["physicalSpillUsageBytes"], before)
                if replacement: parent.rmdir()
                moved.rename(parent); ledger.reconcile_owner("crash-publication")
                self.remove_owned(ledger, token, binding)

    def test_foreign_future_target_never_steals_the_actual_temporary_identity(self):
        for mode in ("foreign-before", "foreign-after"):
            with self.subTest(mode=mode):
                root, ledger, token, binding = self.crashed(mode)
                temporary, target = Path(binding["temporary"]), Path(binding["target"])
                self.assertEqual(target.read_bytes(), b"foreign target survives")
                ledger.reconcile_owner("crash-publication")
                with ledger._transaction() as db:
                    stored = db.execute("SELECT path FROM files").fetchone()[0]
                    identity = db.execute("SELECT identity FROM leases WHERE token=?", (token,)).fetchone()[0]
                self.assertEqual(stored, str(temporary))
                self.assertEqual(identity, "%d:%d" % (temporary.stat().st_dev, temporary.stat().st_ino))
                self.assertFalse(ledger.file_publication_cleanup_allowed(token, target, require_publication=True))
                self.assertFalse(ledger.file_publication_cleanup_allowed(token, temporary, require_publication=True))
                preserved = root / "preserved-foreign"; target.rename(preserved)
                ledger.reconcile_owner("crash-publication")
                self.remove_owned(ledger, token, binding)
                self.assertEqual(preserved.read_bytes(), b"foreign target survives")

    def test_external_hardlink_refuses_normalization_and_cleanup_until_removed(self):
        _root, ledger, token, binding = self.crashed("hardlink")
        temporary, target = Path(binding["temporary"]), Path(binding["target"])
        self.assertEqual(temporary.stat().st_nlink, 2)
        self.assertFalse(ledger.file_publication_cleanup_allowed(token, temporary, require_publication=True))
        self.assertFalse(ledger.file_publication_cleanup_allowed(token, target, require_publication=True))
        before = ledger.status()["physicalSpillUsageBytes"]
        ledger.reconcile_owner("crash-publication")
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], before)
        target.unlink(); ledger.reconcile_owner("crash-publication")
        self.remove_owned(ledger, token, binding)

    def test_pre_create_validation_failure_never_adopts_an_existing_foreign_target(self):
        root = self.root / "invalid-header"; root.mkdir()
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "engine")
        result = subprocess.run([sys.executable, "-c", CHILD, str(root), "invalid-header"], env=environment,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        ledger.reconcile_owner("crash-publication")
        target = root / "session/snapshot.packed-rollback"
        with ledger._transaction() as db:
            token, identity, raw = db.execute("SELECT token,identity,publication FROM leases").fetchone()
            self.assertEqual(db.execute("SELECT COUNT(*) FROM files").fetchone()[0], 0)
        self.assertIsNone(identity); self.assertEqual(json.loads(raw)["phase"], "uncreated")
        self.assertEqual(target.read_bytes(), b"foreign target survives")
        self.assertFalse(ledger.file_publication_cleanup_allowed(token, target, require_publication=True))
        self.assertEqual(ledger.status()["pendingSpillBytes"], 131072)
        preserved = root / "preserved-foreign"; target.rename(preserved)
        ledger.reconcile_owner("crash-publication")
        self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(preserved.read_bytes(), b"foreign target survives")


if __name__ == "__main__": unittest.main()
