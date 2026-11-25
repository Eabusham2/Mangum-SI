"""Real tiny host SQLite stores and immutable streams, never a brain."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import torch

import test_ultra_host_activity_state as activity

Q = importlib.import_module(activity.PACKAGE + ".ultra_sqlite_state")
O = importlib.import_module(activity.PACKAGE + ".offload")
L = importlib.import_module(activity.PACKAGE + ".shared_resource_ledger")


class SqliteCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-ultra-sql-rows-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start(); self.addCleanup(self.environment.stop)
        self.ledger = L.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", ram_reserve_bytes=O.MIB,
            disk_reserve_bytes=O.MIB, shared_resource_owner_id="sql-fixture", shared_storage_pool_bytes=64 * O.MIB,
            shared_ledger=self.ledger, reading_provider=lambda: O.ResourceReading(2 * O.GIB,
                O.GIB, O.MIB, 100 * O.GIB, 90 * O.GIB))
        self.resources = activity.R.ResourceHooks(self.policy.reserve_ram)
        self.replay = O.DurableReplayBuffer(self.root / "replay.sqlite3", self.policy)
        self.working = O.PagedWorkingMemory(self.root / "working.sqlite3", self.policy)
        self.store = activity.S.UltraStateStore(self.root / "snapshot", "sql-fixture",
            metadata_budget_bytes=65536, payload_budget_bytes=10**7, chunk_bytes=4096,
            reserve=self.policy.reserve_ram, reserve_spill=self.policy.reserve_spill)
        self.addCleanup(self.store.close)

    def prepare(self):
        self.replay.append(torch.tensor([.5, 1., -0.0]))
        self.replay.append(torch.tensor([2., 3., 4.]))
        self.working.bind_activity_clock(lambda: 17.25, checkpoint_wall_at=12345.0)
        self.working.append(torch.tensor([.25, 2.5]), {"assemblyId": "original", "custom": "retain provenance"})
        self.working.persist_activity_baseline()

    def capture(self, owner, kind):
        with Q.sqlite_source_boundary(owner, kind, resources=self.resources, chunk_bytes=4096) as boundary:
            current = self.store.current_pointer()
            pointer = self.store.save(boundary.capture(), 3 if current is None else current.revision + 1,
                validate_source=boundary.validate)
        return self.store.load(pointer, lazy=True)

    def test_replay_and_working_restore_original_rows_highwater_and_activity_clock(self):
        self.prepare()
        replay_before, working_before = self.replay.checkpoint(), self.working.checkpoint()
        replay, working = self.capture(self.replay, "replay"), self.capture(self.working, "working")
        self.replay.append(torch.tensor([99.]))
        with self.working._connect() as connection:
            connection.execute("DELETE FROM working_pages")
        Q.restore_rows(self.replay, replay, resources=self.resources, reserve_spill=self.policy.reserve_spill)
        Q.restore_rows(self.working, working, resources=self.resources, reserve_spill=self.policy.reserve_spill)
        self.assertEqual(self.replay.checkpoint(), replay_before)
        self.assertEqual(self.working.checkpoint(), working_before)
        with self.working._connect() as connection:
            from_import = importlib.import_module(activity.PACKAGE + ".working_activity")
            self.assertEqual(from_import.read_activity_baseline(connection), {"activityAt": 17.25, "wallAt": 12345.0})
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_public_writes_are_immediately_readonly_and_reads_remain_available_inside_boundary(self):
        self.prepare()
        with Q.sqlite_source_boundary(self.replay, "replay", resources=self.resources) as boundary:
            self.assertEqual(len(self.replay), 2)
            with self.assertRaises(sqlite3.OperationalError): self.replay.append(torch.tensor([7.]))
            boundary.validate()
        with Q.sqlite_source_boundary(self.working, "working", resources=self.resources) as boundary:
            self.assertEqual(self.working.checkpoint()["count"], 1)
            with self.assertRaises(sqlite3.OperationalError): self.working.append(torch.ones(2), {"assemblyId": "bad"})
            boundary.validate()
        self.assertEqual(self.replay.checkpoint()["count"], 2)

    def test_final_validation_observes_external_writers_instead_of_comparing_saved_snapshot_to_itself(self):
        self.prepare()
        with Q.sqlite_source_boundary(self.replay, "replay", resources=self.resources) as boundary:
            with sqlite3.connect(self.replay.path) as external:
                external.execute("UPDATE replay SET created_at=created_at+1 WHERE sequence=1")
            with self.assertRaises(Q.UltraSqliteStateError): boundary.validate()

    def test_final_external_payload_growth_is_refused_before_sqlite_returns_unadmitted_blob(self):
        self.prepare()
        with Q.sqlite_source_boundary(self.replay, "replay", resources=self.resources) as boundary:
            with sqlite3.connect(self.replay.path) as external:
                external.execute("UPDATE replay SET payload=zeroblob(?) WHERE sequence=1", (boundary.max_row_bytes * 10,))
            with patch.object(boundary, "_scan", side_effect=AssertionError("unadmitted BLOB fetched")):
                with self.assertRaisesRegex(Q.UltraSqliteStateError, "admitted"):
                    boundary.validate()

    def test_tampered_row_bytes_are_rejected_before_any_destination_write(self):
        self.prepare()
        value = self.capture(self.replay, "replay")
        before = self.replay.checkpoint()
        value["rowSha256"] = "0" * 64
        with self.assertRaises(Q.UltraSqliteStateError):
            Q.restore_rows(self.replay, value, resources=self.resources, reserve_spill=self.policy.reserve_spill)
        self.assertEqual(self.replay.checkpoint(), before)

    def test_allocated_gaps_do_not_get_renumbered(self):
        self.prepare()
        with self.replay._connect() as connection:
            connection.execute("UPDATE sqlite_sequence SET seq=50 WHERE name='replay'")
        value = self.capture(self.replay, "replay")
        Q.restore_rows(self.replay, value, resources=self.resources, reserve_spill=self.policy.reserve_spill)
        self.assertEqual(self.replay.append(torch.ones(1)), 51)

    def test_counterfeit_or_expired_boundary_cannot_authorize_read_protection(self):
        self.prepare()
        self.replay.__dict__[Q._FENCE] = object()
        with self.assertRaises(Q.UltraSqliteStateError): self.replay._connect()
        self.replay.__dict__.pop(Q._FENCE)
        with Q.sqlite_source_boundary(self.replay, "replay", resources=self.resources) as boundary: pass
        with self.assertRaises(Q.UltraSqliteStateError): boundary.validate()

    def test_collective_sources_are_all_readonly_before_the_first_admission_callback(self):
        self.prepare()
        before = self.replay.checkpoint(), self.working.checkpoint()
        acquire, probes = type(self.resources).acquire, []
        def reserve(hooks, size, purpose):
            if hooks is self.resources and not probes:
                for owner, table in ((self.replay, "replay"), (self.working, "working_pages")):
                    with owner._connect() as connection:
                        with self.assertRaises(sqlite3.OperationalError):
                            connection.execute("DELETE FROM " + table)
                probes.append(True)
            return acquire(hooks, size, purpose)
        cohort = Q.SqliteSourceCohort(((self.replay, "replay"), (self.working, "working")), resources=self.resources)
        try:
            with patch.object(type(self.resources), "acquire", reserve): boundaries = cohort.enter()
            for boundary in boundaries: boundary.validate()
        finally: cohort.close()
        self.assertTrue(probes)
        self.assertEqual((self.replay.checkpoint(), self.working.checkpoint()), before)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_external_source_write_in_first_admission_is_refused_not_adopted(self):
        self.prepare()
        acquire, changed = type(self.resources).acquire, []
        def reserve(hooks, size, purpose):
            if hooks is self.resources and not changed:
                with sqlite3.connect(self.working.path) as connection:
                    connection.execute("UPDATE working_pages SET updated_at=updated_at+1")
                changed.append(True)
            return acquire(hooks, size, purpose)
        cohort = Q.SqliteSourceCohort(((self.replay, "replay"), (self.working, "working")), resources=self.resources)
        try:
            with patch.object(type(self.resources), "acquire", reserve):
                with self.assertRaisesRegex(Q.UltraSqliteStateError, "first admission"):
                    cohort.enter()
        finally: cohort.close()
        self.assertTrue(changed)
        self.assertNotIn(Q._FENCE, self.replay.__dict__)
        self.assertNotIn(Q._FENCE, self.working.__dict__)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_collective_cleanup_failure_retains_the_group_until_exact_retry(self):
        self.prepare()
        failures = [True]
        def release(token):
            if failures:
                failures.pop(); raise OSError("injected SQL source release refusal")
            token.release()
        resources = activity.R.ResourceHooks(self.policy.reserve_ram, release)
        cohort = Q.SqliteSourceCohort(((self.replay, "replay"), (self.working, "working")), resources=resources)
        cohort.enter()
        with self.assertRaises(Q.UltraSqliteCohortCleanupError) as caught: cohort.close()
        self.assertIs(caught.exception.retirement_owner, cohort)
        self.assertGreater(self.ledger.status()["ramEscrowBytes"], 0)
        cohort.close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)


if __name__ == "__main__": unittest.main()
