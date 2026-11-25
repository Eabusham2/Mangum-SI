"""Real quota/directory churn, independent of any chat custodian permission.

Only the private stat tuple helper is reused. No Q owner is fabricated, no
model/host/cursor/checkpoint is constructed, and retained originals are read
only. The named-file mutations below affect separate disposable negative
copies, never an execution source or its authentication.
"""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import tempfile
import unittest
from unittest.mock import patch

from omni_core import brain as B, model as M, offload as O
from omni_core import chat_output_custody as Q
from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.persistence import atomic_write_json
from omni_core.shared_resource_ledger import SharedResourceLedger, SharedAllocationLease


SOURCE = os.environ.get("OMNI_CHAT_IDENTITY_SOURCE")
FIELDS = ("device", "inode", "size", "mtimeNs", "ctimeNs", "mode")
DIRECTORY_FIELDS = ("device", "inode", "mode")


@unittest.skipUnless(SOURCE, "explicit retained file-only source path required")
class ActualChatOutputFileIdentityDiagnosticCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(B.AdaptiveBrain, "__init__",
            side_effect=AssertionError("no full Brain constructor")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "__init__",
            side_effect=AssertionError("no Decoder constructor")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "generate",
            side_effect=AssertionError("no sampler")))
        self.source = Path(SOURCE).resolve(strict=True)
        self.originals = {name: self.source / "engine" / name
            for name in ("brain.json", "conversation.sqlite3")}
        self.original_hashes = {name: self.sha(path) for name, path in self.originals.items()}
        expected = json.loads((self.source.parent / "expected9.json").read_bytes())
        self.assertEqual(self.original_hashes["brain.json"], expected["rootMetadataSha256"])
        self.temp = Path(self.stack.enter_context(tempfile.TemporaryDirectory(
            prefix="omni-chat-file-identity-"))).resolve()
        self.storage, self.engine = self.temp / "storage", self.temp / "storage/engine"
        self.engine.mkdir(parents=True)
        for name, path in self.originals.items():
            shutil.copy2(path, self.engine / name)
        self.assertEqual(self.hashes(), self.original_hashes)
        self.paths = {"storage": self.storage, "engine": self.engine,
            "parent": self.engine / "brain.json", "conversation": self.engine / "conversation.sqlite3"}
        self.descriptors = {}
        self.trace = []
        free = os.statvfs(self.storage)
        self.free_before = free.f_bavail * free.f_frsize
        self.assertGreater(self.free_before, O.GIB + 64 * O.MIB)

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def hashes(self):
        return {name: self.sha(self.engine / name) for name in self.originals}

    def policy(self, *, colocated):
        ledger_path = self.storage / "quota.sqlite3" if colocated else self.temp / "external-quota/quota.sqlite3"
        self.ledger = SharedResourceLedger(ledger_path)
        policy = O.ResourcePolicy(self.storage, hardware_tier="ultra-workstation", execution_device="cpu",
            ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="chat-file-identity-control",
            shared_storage_pool_bytes=64 * O.MIB, shared_ledger=self.ledger)
        policy._adaptive_disk_reserve = lambda _total: O.GIB  # owned diagnostic only; actual statfs
        self.assertIsNone(policy.reading_provider)
        # Initial registration/schema writes happen BEFORE source capture.
        self.assertIs(policy.shared_ledger, self.ledger)
        return policy

    def open_sources(self):
        for name, path in self.paths.items():
            directory = name in {"storage", "engine"}
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                | (getattr(os, "O_DIRECTORY", 0) if directory else 0))
            self.stack.callback(os.close, descriptor)
            info = os.fstat(descriptor)
            self.assertTrue(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))
            self.descriptors[name] = descriptor

    def snapshot(self):
        def record(value):
            return tuple(getattr(value, name) for name in
                ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_mode"))
        output = {}
        for name, path in self.paths.items():
            descriptor = os.fstat(self.descriptors[name])
            named = os.stat(path, follow_symlinks=False)
            output[name] = {"fd": Q._file_identity(descriptor), "path": Q._file_identity(named),
                "rawFd": record(descriptor), "rawPath": record(named)}
        return output

    def differences(self, before, after):
        return {name: {kind: {field: {"before": old, "after": new}
                    for field, old, new in zip(DIRECTORY_FIELDS if name in {"storage", "engine"} else FIELDS,
                        before[name][kind], after[name][kind]) if old != new}
                for kind in ("fd", "path") if before[name][kind] != after[name][kind]}
            for name in self.paths if any(before[name][kind] != after[name][kind] for kind in ("fd", "path"))}

    def raw_differences(self, before, after):
        return {name: {kind: {field: {"before": old, "after": new}
                    for field, old, new in zip(FIELDS, before[name][kind], after[name][kind]) if old != new}
                for kind in ("rawFd", "rawPath") if before[name][kind] != after[name][kind]}
            for name in self.paths if any(before[name][kind] != after[name][kind] for kind in ("rawFd", "rawPath"))}

    def note(self, phase, before, after, hashes_before, **extra):
        row = {"phase": phase, "paths": {name: str(path) for name, path in self.paths.items()},
            "before": before, "after": after, "differingFields": self.differences(before, after),
            "rawStatDifferences": self.raw_differences(before, after),
            "namedHashesBefore": hashes_before, "namedHashesAfter": self.hashes(), **extra}
        self.trace.append(row)
        return row

    def finish(self):
        self.assertEqual({name: self.sha(path) for name, path in self.originals.items()}, self.original_hashes)
        physical = sum(path.stat().st_blocks * 512 for path in self.temp.rglob("*") if path.is_file())
        self.assertLess(physical, 64 * O.MIB)
        self.assertLess(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 768 * O.MIB)
        print("CHAT_OUTPUT_FILE_IDENTITY_DIAGNOSTIC " + json.dumps({"case": self._testMethodName,
            "trace": self.trace, "actualStatfsFreeBytesBefore": self.free_before,
            "physicalTargetBytes": physical, "originalsUnchanged": self.original_hashes,
            "actualCustodianIssued": False, "checkpointOrModelExecuted": False}, sort_keys=True), flush=True)

    def reserve_control(self, *, colocated):
        policy = self.policy(colocated=colocated)
        self.open_sources()
        before, hashes = self.snapshot(), self.hashes()
        with policy.reserve_ram(4096, "real shared quota transaction file-identity diagnostic") as lease:
            self.assertIs(type(lease), O._PolicyResourceLease)
            self.assertIs(type(lease._lease), SharedAllocationLease)
            self.assertIs(lease._lease.ledger, self.ledger)
            self.assertEqual(lease._lease.kind, "ram")
            row = self.note("real-reserve-colocated" if colocated else "real-reserve-external", before,
                self.snapshot(), hashes, actualQuotaLedgerPath=str(self.ledger.path))
            self.assertEqual(row["namedHashesAfter"], hashes)
            self.assertEqual(row["differingFields"], {})
            if colocated:
                self.assertEqual(set(row["rawStatDifferences"]), {"storage"})
                for kind in ("rawFd", "rawPath"):
                    changed = set(row["rawStatDifferences"]["storage"][kind])
                    self.assertTrue(changed)
                    self.assertLessEqual(changed, {"size", "mtimeNs", "ctimeNs"})
            else:
                self.assertEqual(row["rawStatDifferences"], {})
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)
        self.finish()

    def test_real_colocated_quota_reserve_changes_directory_not_named_sources(self):
        self.reserve_control(colocated=True)

    def test_real_external_quota_reserve_preserves_all_captured_source_identities(self):
        self.reserve_control(colocated=False)

    def test_real_named_ledger_commit_and_parent_replacement_remain_detectable(self):
        # This is a disposable negative copy, not a new Complete publication.
        parent = json.loads((self.engine / "brain.json").read_bytes())
        ledger = NeuralConversationLedger(self.engine / "conversation.sqlite3", parent["brain_id"])
        self.stack.callback(ledger.close)
        self.open_sources()
        before, hashes = self.snapshot(), self.hashes()
        ledger.append("message", [{"id": "file-identity-controlled-new-row", "role": "user",
            "content": "owned negative file-identity control", "created_at": "2026-10-31T00:00:00Z"}])
        row = self.note("actual-named-ledger-commit", before, self.snapshot(), hashes)
        self.assertIn("conversation", row["differingFields"])
        self.assertNotEqual(row["namedHashesAfter"]["conversation.sqlite3"], hashes["conversation.sqlite3"])
        self.assertEqual(row["namedHashesAfter"]["brain.json"], hashes["brain.json"])
        before, hashes = self.snapshot(), self.hashes()
        parent["name"] = str(parent.get("name", "")) + " owned negative replacement"
        atomic_write_json(self.engine / "brain.json", parent)
        row = self.note("actual-named-parent-replacement", before, self.snapshot(), hashes)
        self.assertIn("parent", row["differingFields"])
        self.assertIn("inode", row["differingFields"]["parent"]["path"])
        self.assertNotEqual(row["namedHashesAfter"]["brain.json"], hashes["brain.json"])
        self.assertEqual(row["namedHashesAfter"]["conversation.sqlite3"], hashes["conversation.sqlite3"])
        self.finish()

    def test_directory_replacement_and_nondirectory_swap_cannot_match_held_directory(self):
        self.open_sources()
        before, hashes = self.snapshot(), self.hashes()
        displaced = self.storage / "original-engine-displaced"
        self.engine.rename(displaced)
        self.engine.mkdir()
        for name in self.originals:
            shutil.copy2(displaced / name, self.engine / name)
        row = self.note("actual-directory-replacement-same-named-bytes", before, self.snapshot(), hashes)
        self.assertEqual(row["namedHashesAfter"], hashes)
        self.assertEqual(set(row["differingFields"]["engine"]["path"]), {"inode"})
        self.assertNotIn("fd", row["differingFields"]["engine"])
        self.assertNotIn("storage", row["differingFields"])
        original_fd = Q._file_identity(os.fstat(self.descriptors["engine"]))
        self.assertNotEqual(original_fd, Q._file_identity(os.stat(self.engine, follow_symlinks=False)))

        self.engine.rename(self.storage / "replacement-engine-displaced")
        self.engine.touch()  # actual regular-file swap, only in this negative copy
        named_info = os.stat(self.engine, follow_symlinks=False)
        descriptor_info = os.fstat(self.descriptors["engine"])
        self.assertTrue(stat.S_ISREG(named_info.st_mode))
        self.assertTrue(stat.S_ISDIR(descriptor_info.st_mode))
        self.assertEqual(Q._file_identity(descriptor_info), original_fd)
        self.assertNotEqual(Q._file_identity(named_info), original_fd)
        self.trace.append({"phase": "actual-directory-to-regular-file-swap",
            "heldDirectoryIdentity": original_fd, "namedFileIdentity": Q._file_identity(named_info),
            "heldMode": descriptor_info.st_mode, "namedMode": named_info.st_mode,
            "fdVersusPathMatch": False})
        self.finish()
