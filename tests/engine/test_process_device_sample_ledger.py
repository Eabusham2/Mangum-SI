"""Tiny real SQLite metadata checks; no Torch, processes or brains run."""
import importlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
PACKAGE = "owned_process_device_ledger_data"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")


class ProcessDeviceLedgerDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-device-family-data-")
        self.addCleanup(self.temp.cleanup)
        self.pid, self.other, self.main = os.getpid(), os.getpid() + 1, os.getpid() + 100000
        self.session, self.actor = "11111111-1111-4111-8111-111111111111", "data-owner"
        self.now = 1_000_000_000_000
        self.env = patch.dict(os.environ, {"OMNI_MEMORY_OWNER_SESSION": self.session,
            "OMNI_MEMORY_OWNER_SCOPE": "brain-worker-family", "OMNI_MEMORY_BRAIN_OWNER_ID": self.actor,
            "OMNI_MEMORY_OWNER_PID": str(self.main)})
        self.env.start(); self.addCleanup(self.env.stop)
        self.ledger = L.SharedResourceLedger(Path(self.temp.name) / "quota.sqlite", now_ns=lambda: self.now)
        # This is a synthetic identity fixture, not an OS/process proof.
        self.ledger._device_process_birth_cache = "win32:111"
        with self.ledger._transaction() as db:
            db.execute("CREATE TABLE managed_process_sessions(session TEXT PRIMARY KEY,main_pid INTEGER,main_birth TEXT,collection_sequence INTEGER,sampled_at_ms INTEGER,payload_sha256 TEXT)")
            db.execute("CREATE TABLE managed_process_owners(session TEXT,owner TEXT)")
            db.execute("CREATE TABLE managed_process_inventory(session TEXT,owner TEXT,pid INTEGER,birth TEXT)")
            db.execute("INSERT INTO managed_process_sessions VALUES(?,?,?,?,?,?)", (self.session,self.main,"win32:999",1,100,"a"*64))
            db.execute("INSERT INTO managed_process_owners VALUES(?,?)", (self.session,self.actor))
            db.executemany("INSERT INTO managed_process_inventory VALUES(?,?,?,?)", [
                (self.session,self.actor,self.pid,"win32:111"), (self.session,self.actor,self.other,"win32:222")])
            db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
            db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", (self.actor,10000,10000,0,1,"auto",1,self.main,self.session))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", (self.actor,"mps:0","mps","ram:system",10000,1,1,self.main,self.session,"b"*64))

    def sample(self, value=100):
        return {"deviceId":"mps:0", "executionDevice":"mps", "memoryGroupId":"ram:system", "allocatedBytes":value,
            "observedNs":self.now, "usageScope":"process-driver", "measurementVerified":True}

    def record(self, value=100):
        grant = self.ledger.process_device_grants(self.actor)[0]
        self.ledger.record_process_device_sample(self.actor, self.sample(value), expected_grant=grant)
        return self.ledger.device_grant(self.actor,"mps")

    def second_report(self, value=200):
        with self.ledger._transaction() as db:
            row = list(db.execute("SELECT * FROM process_device_samples").fetchone())
            row[2],row[3],row[7] = self.other,"win32:222",value
            db.execute("INSERT INTO process_device_samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",row)

    def family(self, grant=None, sequence=1):
        return self.ledger.device_family_usage(self.actor,"mps", expected_grant=grant or self.ledger.device_grant(self.actor,"mps"),
            expected_inventory_sequence=sequence,expected_owned_pids=(self.pid,self.other))

    def test_real_metadata_round_trip_requires_all_live_process_reports(self):
        grant = self.record()
        with self.assertRaises(ValueError): self.family(grant)
        self.second_report()
        receipt = self.family(grant)
        self.assertEqual(receipt.allocated_bytes,300)
        self.assertEqual(receipt.owned_pids,tuple(sorted((self.pid,self.other))))
        self.assertEqual(receipt.source_kind,"process-driver")

    def test_optional_allocator_metadata_preserves_scope_under_real_grant_and_family_rows(self):
        for backend in ("npu", "tpu", "lpu", "xpu"):
            with self.ledger._transaction() as db:
                db.execute("DELETE FROM process_device_samples")
                db.execute("UPDATE active_runtime_devices SET device_id=?,execution_device=?,memory_group_id=?,shared_with_ram=0",
                    (backend + ":fixture", backend + ":0", backend + ":physical"))
            captured = self.ledger.process_device_grants(self.actor)[0]
            sample = {**self.sample(125), "deviceId": backend + ":fixture", "executionDevice": backend + ":0",
                "memoryGroupId": backend + ":physical", "usageScope": "process-allocator"}
            self.ledger.record_process_device_sample(self.actor, sample, expected_grant=captured)
            self.second_report(200)
            grant = self.ledger.device_grant(self.actor, backend + ":0")
            receipt = self.ledger.device_family_usage(self.actor, backend + ":0", expected_grant=grant,
                expected_inventory_sequence=1, expected_owned_pids=(self.pid, self.other))
            self.assertEqual(receipt.allocated_bytes, 325)
            self.assertEqual(receipt.source_kind, "process-allocator")
            with self.assertRaises(ValueError):
                self.ledger.record_process_device_sample(self.actor, {**sample, "usageScope": "process-driver"}, expected_grant=captured)

    def test_main_rss_sequence_can_advance_without_relabeling_sample_time(self):
        self.record(); self.second_report()
        with self.ledger._transaction() as db:
            db.execute("UPDATE managed_process_sessions SET collection_sequence=2,payload_sha256=?",("c"*64,))
        receipt = self.family(sequence=2)
        self.assertEqual(receipt.allocated_bytes,300)
        self.assertEqual(receipt.inventory_sequence,2)
        self.assertEqual(receipt.oldest_observed_ns,self.now)

    def test_birth_change_missing_member_stale_and_future_reports_do_not_become_zero(self):
        self.record(); self.second_report()
        self.now += 1_000_000_001
        with self.assertRaises(ValueError): self.family()
        self.now -= 1_000_000_001
        with self.ledger._transaction() as db:
            db.execute("UPDATE managed_process_inventory SET birth='win32:333' WHERE pid=?",(self.other,))
        with self.assertRaises(ValueError): self.family()
        with self.assertRaises(ValueError):
            self.ledger.record_process_device_sample(self.actor,{**self.sample(),"observedNs":self.now+1},
                expected_grant=self.ledger.device_grant(self.actor,"mps"))

    def test_captured_grant_and_actual_reporter_identity_cannot_be_rebound(self):
        grant = self.ledger.process_device_grants(self.actor)[0]
        with self.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_devices SET selection_sha256=?",("c"*64,))
        with self.assertRaises(ValueError):
            self.ledger.record_process_device_sample(self.actor,self.sample(),expected_grant=grant)
        self.ledger._device_process_birth_cache = "win32:444"
        with self.assertRaises(ValueError): self.ledger.process_device_grants(self.actor)
        with patch.dict(os.environ,{"OMNI_MEMORY_BRAIN_OWNER_ID":"another-actor"}):
            with self.assertRaises(ValueError): self.ledger.process_device_grants(self.actor)

    def test_retired_metadata_is_not_a_live_foreign_process_or_a_missing_live_record(self):
        self.record(); self.second_report()
        with self.ledger._transaction() as db:
            row = list(db.execute("SELECT * FROM process_device_samples LIMIT 1").fetchone())
            row[2] += 20
            db.execute("INSERT INTO process_device_samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",row)
        self.assertEqual(self.family().allocated_bytes,300)
        with self.assertRaises(ValueError):
            self.ledger.device_family_usage(self.actor,"mps",expected_grant=self.ledger.device_grant(self.actor,"mps"),
                expected_inventory_sequence=1,expected_owned_pids=(self.pid,self.other,self.other+50))

    def test_report_refresh_cannot_overwrite_a_newer_observation_or_claim_another_device(self):
        grant = self.record()
        with self.assertRaises(ValueError):
            self.ledger.record_process_device_sample(self.actor,{**self.sample(),"observedNs":self.now-1},expected_grant=grant)
        with self.assertRaises(ValueError):
            self.ledger.record_process_device_sample(self.actor,{**self.sample(),"deviceId":"mps:other"},expected_grant=grant)

    def test_device_rows_cannot_substitute_for_main_prepared_actor_custody(self):
        with self.ledger._transaction() as db:
            db.execute("DELETE FROM managed_process_owners")
        with self.assertRaises(ValueError): self.ledger.process_device_grants(self.actor)


if __name__ == "__main__": unittest.main()
