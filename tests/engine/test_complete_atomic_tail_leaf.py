"""DRAFT: ONE real FS/ledger receiver boundary; no authentic Complete proof.

Uses actual ResourcePolicy/spill/Directory with a small synthetic JSON file.
No CompleteState/Group/Source/Brain/native owner is constructed or forged.
Passing this leaf would NOT qualify the retained Group, authoritative atomic
publisher, neural save, durability across power loss, or a media forward.
Runtime requires Root's separate approval; old successful cohorts stay parked.
"""
from contextlib import contextmanager
import hashlib
import json
import os
import sys
import unittest

import test_root_metadata_publication as file_controls
from omni_core.offload import _PolicyResourceLease
from omni_core.shared_resource_ledger import SharedAllocationLease
from omni_core.ultra_state_store import _Directory


@contextmanager
def actual_return_loss(code, receiver, message, *, syscall=None):
    """Raise only AFTER this exact canonical receiver's actual successful work."""
    previous = sys.getprofile()
    seen = {"injected": False, "syscallReturn": False}
    def profile(frame, event, arg):
        exact = frame.f_code is code and frame.f_locals.get("self") is receiver
        if exact and event == "c_return" and syscall is not None and arg is syscall:
            seen["syscallReturn"] = True
        if (exact and event == "return" and not seen["injected"]
                and (arg is receiver if syscall is None else seen["syscallReturn"])):
            seen["injected"] = True
            sys.setprofile(previous)
            raise OSError(message)
        if previous is not None: previous(frame, event, arg)
    sys.setprofile(profile)
    try: yield seen
    finally: sys.setprofile(previous)


class Cases(unittest.TestCase):
    # Reuse only the reviewed real-policy lifecycle, NOT inheritance/imported
    # TestCase aliases: none of the ten old controls become cases in this class.
    setUp = file_controls.Cases.setUp
    sample = file_controls.Cases.sample
    tearDown = file_controls.Cases.tearDown
    _partial_setup_cleanup = file_controls.Cases._partial_setup_cleanup
    _recorded_success = file_controls.Cases._recorded_success

    def rows(self, token, identity):
        # Inspect actual quota rows. These observations never issue permission.
        with self.ledger._transaction() as database:
            lease = database.execute("SELECT token,owner,kind,state,identity,path,bytes FROM leases WHERE token=?",
                (token,)).fetchone()
            files = database.execute("SELECT identity,bytes,path,physical FROM files WHERE identity=?", (identity,)).fetchall()
            tokens = database.execute("SELECT token FROM leases WHERE owner=? AND kind='spill' ORDER BY token",
                (self.policy.shared_resource_owner_id,)).fetchall()
        return lease, files, tokens

    @unittest.skipUnless(os.name == "posix", "requires actual FD-backed Directory.fsync; no Windows qualification")
    def test_same_spill_token_and_original_directory_retry_after_actual_return_loss(self):
        scratch = self.resources.hooks().acquire(131072, "synthetic atomic-tail leaf bounded file/ledger metadata")
        self.retained.append(scratch)
        raw = json.dumps({"syntheticMetadataOnly": True, "sequence": 1, "note": "real file, no brain"},
            ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.assertLess(len(raw), 1024)
        target = self.engine / "atomic-tail-leaf.json"
        final = self.resources.reserve_spill(len(raw) + 65536, "Ultra authoritative committed metadata")
        self.retained.append(final)
        self.assertIs(type(final), _PolicyResourceLease)
        lower = final._lease
        self.assertIs(type(lower), SharedAllocationLease)
        self.assertIs(lower.ledger, self.ledger)
        self.assertEqual(lower.kind, "spill")
        token = lower.token
        final.bind_path(target)
        self.sample()
        with _Directory.root(self.engine) as directory:
            original_directory_fd = directory.fd
            directory_identity = os.fstat(directory.fd)
            descriptor = directory.open(target.name, create=True, writable=True)
            try:
                offset = 0
                while offset < len(raw):
                    written = os.write(descriptor, raw[offset:offset + 65536])
                    self.assertGreater(written, 0)
                    offset += written
                os.fsync(descriptor)
                info = os.fstat(descriptor)
            finally: os.close(descriptor)
            identity = "%d:%d" % (info.st_dev, info.st_ino)
            final_ack = False
            with actual_return_loss(_PolicyResourceLease.commit.__code__, final, "actual final.commit RETURN ACK loss") as lost_commit:
                with self.assertRaisesRegex(OSError, "final.commit RETURN ACK"):
                    final.commit(path=target)
                    final_ack = True
            self.assertTrue(lost_commit["injected"])
            self.assertFalse(final_ack)  # Local ACK is NOT inferred from ledger state.
            committed_rows = self.rows(token, identity)
            self.assertEqual(committed_rows[0], (token, self.policy.shared_resource_owner_id,
                "spill", "allocated", identity, str(target), 0))
            self.assertEqual(committed_rows[2], [(token,)])
            self.assertEqual(len(committed_rows[1]), 1)
            quota = self.ledger.status()
            final.commit(path=target)  # SAME actual object/token; no new reservation/file.
            final_ack = True
            self.assertIs(final._lease, lower)
            self.assertEqual(lower.token, token)
            self.assertEqual(self.rows(token, identity), committed_rows)
            self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], quota["physicalSpillUsageBytes"])
            self.assertTrue(final_ack)
            sync_ack = False
            with actual_return_loss(_Directory.fsync.__code__, directory, "actual Directory.fsync RETURN ACK loss",
                    syscall=os.fsync) as lost_sync:
                with self.assertRaisesRegex(OSError, "fsync RETURN ACK"):
                    directory.fsync()
                    sync_ack = True
            self.assertTrue(lost_sync["syscallReturn"])
            self.assertTrue(lost_sync["injected"])
            self.assertFalse(sync_ack)
            self.assertEqual(directory.fd, original_directory_fd)
            directory.fsync()  # Original still-open Directory; no replacement scope.
            sync_ack = True
            after = os.fstat(directory.fd)
            self.assertEqual((after.st_dev, after.st_ino), (directory_identity.st_dev, directory_identity.st_ino))
            descriptor = directory.open(target.name)
            try:
                self.assertEqual(os.read(descriptor, len(raw) + 1), raw)
                final_info = os.fstat(descriptor)
            finally: os.close(descriptor)
            self.assertEqual((final_info.st_dev, final_info.st_ino, final_info.st_size),
                (info.st_dev, info.st_ino, len(raw)))
            self.assertEqual(self.rows(token, identity), committed_rows)
            self.assertTrue(sync_ack)
        self.assertIsNone(directory.fd)  # Actual original close RETURN ACK.
        self.sample()
        print("COMPLETE_ATOMIC_TAIL_LEAF", json.dumps({"path": str(target), "syntheticMetadataOnly": True,
            "sameLeaseToken": token, "fileSha256": hashlib.sha256(raw).hexdigest(),
            "commitReturnLoss": lost_commit["injected"], "fsyncReturnLoss": lost_sync["injected"],
            "actualFsyncReturnObserved": lost_sync["syscallReturn"], "originalDirectoryCloseAcknowledged": True,
            "authenticCompleteQualification": False}), flush=True)


if __name__ == "__main__": unittest.main()
