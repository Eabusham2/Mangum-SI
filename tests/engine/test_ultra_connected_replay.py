"""Actual tiny SQLite replay adoption; no neural constructor or capsule.

These controls exercise the new held native reader and coordinate write, not
the full private source/Complete/root reply protocol. That joined saved case
remains separately opt-in and source-sealed.
"""
from __future__ import annotations

import importlib
import json
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import test_ultra_sqlite_state as fixture


P = fixture.activity.PACKAGE
R = importlib.import_module(P + ".ultra_connected_runtime")
N = importlib.import_module(P + ".model")
B = importlib.import_module(P + ".brain")


class NativeConnectedReplayCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.case.prepare()
        self.source, self.resources = self.case.replay, self.case.resources
        self.target = fixture.O.DurableReplayBuffer(self.case.root / "target.sqlite3", self.case.policy)
        self.brain = SimpleNamespace(replay=self.target, resource_policy=self.case.policy,
            config=SimpleNamespace(idea_dim=7))
        for owner in (B.AdaptiveBrain, N.OmniDecoder):
            guard = patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden"))
            guard.start(); self.addCleanup(guard.stop)
        for name in ("get_rng_state", "set_rng_state"):
            guard = patch.object(torch, name, side_effect=AssertionError("process RNG forbidden"))
            guard.start(); self.addCleanup(guard.stop)

    @staticmethod
    def reference(boundary):
        return {"count": boundary.count, "highWaterId": boundary.high_water,
            "allocationSequence": boundary.sequence, "rowSha256": boundary.before[3]}

    def adopt(self, boundary, expected=None, **options):
        return R._adopt_held_replay(self.brain, boundary,
            self.reference(boundary) if expected is None else expected, "left", 2, 3,
            resources=self.resources, **options)

    def test_actual_live_rows_adopt_without_any_standalone_source_path_and_are_idempotent(self):
        before = self.source.checkpoint()
        with fixture.Q.sqlite_source_boundary(self.source, "replay", resources=self.resources) as boundary:
            self.assertEqual(self.adopt(boundary), 2)
            self.assertEqual(self.adopt(boundary), 2)
        self.assertEqual(len(self.target), 2)
        self.assertTrue(torch.equal(self.target[0], torch.tensor([0., 0., .5, 1., -0., 0., 0.])))
        self.assertTrue(torch.equal(self.target[1], torch.tensor([0., 0., 2., 3., 4., 0., 0.])))
        self.assertEqual(self.source.checkpoint(), before)
        self.assertEqual(self.case.ledger.status()["ramEscrowBytes"], 0)

    def test_new_finalization_delta_reads_wal_and_preserves_original_sequence_floor(self):
        # Keep a connection alive so new committed rows remain in the WAL.
        writer = self.source._connect()
        try:
            writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            floor = self.source.checkpoint()["highWaterId"]
            self.source.append(torch.tensor([7., 8., 9.]))
            with fixture.Q.sqlite_source_boundary(self.source, "replay", resources=self.resources) as boundary:
                self.assertEqual(self.adopt(boundary, after_sequence=floor), 1)
        finally: writer.close()
        self.assertEqual(len(self.target), 1)
        self.assertTrue(torch.equal(self.target[0], torch.tensor([0., 0., 7., 8., 9., 0., 0.])))

    def test_wrong_complete_binding_and_expired_or_counterfeit_boundaries_refuse_before_writes(self):
        with fixture.Q.sqlite_source_boundary(self.source, "replay", resources=self.resources) as boundary:
            expected = dict(self.reference(boundary), rowSha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "committed complete source"):
                self.adopt(boundary, expected)
            with self.assertRaisesRegex(ValueError, "committed complete source"):
                self.adopt(boundary, after_sequence=boundary.high_water + 1)
        with self.assertRaises(fixture.Q.UltraSqliteStateError): self.adopt(boundary)
        with self.assertRaisesRegex(ValueError, "distinct actual"):
            self.adopt(SimpleNamespace(), expected={})
        with self.assertRaisesRegex(ValueError, "actual deduplicated region"):
            R.adopt_source_replay(self.brain, SimpleNamespace(region_id="left"), "left", 2, 3)
        self.assertEqual(len(self.target), 0)

    def test_resource_callback_cannot_change_source_or_adopt_external_new_row_state(self):
        acquire, observed = type(self.resources).acquire, []
        def callback(hooks, size, purpose):
            if hooks is self.resources and "global-coordinate" in purpose:
                with self.assertRaises(sqlite3.OperationalError): self.source.append(torch.ones(3))
                observed.append(True)
            return acquire(hooks, size, purpose)
        with fixture.Q.sqlite_source_boundary(self.source, "replay", resources=self.resources) as boundary:
            with patch.object(type(self.resources), "acquire", callback): self.assertEqual(self.adopt(boundary), 2)
        self.assertTrue(observed)
        self.assertEqual(len(self.source), 2)
        with fixture.Q.sqlite_source_boundary(self.source, "replay", resources=self.resources) as boundary:
            disk = self.case.policy.require_disk
            changed = []
            def external(*args, **kwargs):
                if not changed:
                    with sqlite3.connect(self.source.path) as connection:
                        connection.execute("UPDATE replay SET created_at=created_at+1 WHERE sequence=1")
                    changed.append(True)
                return disk(*args, **kwargs)
            with patch.object(self.case.policy, "require_disk", external):
                with self.assertRaisesRegex(ValueError, "source changed"):
                    self.adopt(boundary)
        self.assertEqual(len(self.target), 2)

    def test_failed_scratch_release_keeps_exact_charge_for_retry_without_reapplying_rows(self):
        failures = [True]
        def release(token):
            if failures:
                failures.pop(); raise OSError("held replay scratch release")
            token.release()
        resources = fixture.activity.R.ResourceHooks(self.case.policy.reserve_ram, release)
        with fixture.Q.sqlite_source_boundary(self.source, "replay", resources=self.resources) as boundary:
            with self.assertRaisesRegex(OSError, "scratch release") as caught:
                R._adopt_held_replay(self.brain, boundary, self.reference(boundary), "left", 2, 3,
                    resources=resources)
            self.assertEqual(len(self.target), 2)
            self.assertGreater(self.case.ledger.status()["ramEscrowBytes"], 0)
            caught.exception.retirement_owner.release()
            self.assertEqual(self.adopt(boundary), 2)
        self.assertEqual(len(self.target), 2)
        self.assertEqual(self.case.ledger.status()["ramEscrowBytes"], 0)

    def working_target(self):
        target = fixture.O.PagedWorkingMemory(self.case.root / "target-working.sqlite3", self.case.policy)
        target.bind_activity_clock(lambda: 50., checkpoint_wall_at=20000.)
        self.brain.paged_working_memory = target
        return target

    def adopt_working(self, boundary, expected=None):
        return R._adopt_held_working(self.brain, boundary,
            self.reference(boundary) if expected is None else expected, "left", 3, 2,
            resources=self.resources, source_activity_now=17.25)

    def test_actual_cold_working_rows_and_recency_are_preserved_without_source_raw_file(self):
        target = self.working_target()
        before = self.case.working.checkpoint()
        with self.case.working._connect() as connection:
            original = connection.execute("SELECT updated_at FROM working_pages").fetchone()[0]
        with fixture.Q.sqlite_source_boundary(self.case.working, "working", resources=self.resources) as boundary:
            self.assertEqual(self.adopt_working(boundary), 1)
            self.assertEqual(self.adopt_working(boundary), 1)
        with target._connect() as connection:
            rows = list(connection.execute("SELECT sequence,page_id,assembly_id,metadata_json,sha256,dtype,shape_json,payload,updated_at FROM working_pages"))
        self.assertEqual(len(rows), 1)
        value, metadata = fixture.O.PagedWorkingMemory._decode_page_row(rows[0])
        self.assertTrue(torch.equal(value, torch.tensor([0., 0., 0., .25, 2.5, 0., 0.])))
        self.assertEqual(metadata["mergeRegionPath"], ["left"])
        self.assertEqual(metadata["activityUpdatedAt"], 50.)
        self.assertEqual(rows[0][8], original)
        self.assertEqual(self.case.working.checkpoint(), before)
        self.assertEqual(self.case.ledger.status()["ramEscrowBytes"], 0)

    def test_cold_working_binding_and_missing_exact_custody_refuse_instead_of_skipping_rows(self):
        target = self.working_target()
        with fixture.Q.sqlite_source_boundary(self.case.working, "working", resources=self.resources) as boundary:
            expected = dict(self.reference(boundary), rowSha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "committed complete source"):
                self.adopt_working(boundary, expected)
        with self.assertRaisesRegex(ValueError, "actual deduplicated region"):
            R.adopt_source_working_pages(self.brain, SimpleNamespace(region_id="left"), "left", 3, 2,
                source_activity_now=17.25)
        self.assertEqual(target.count(), 0)

    def test_cold_working_public_write_is_denied_in_first_row_scratch_admission(self):
        target = self.working_target()
        acquire, seen = type(self.resources).acquire, []
        def callback(hooks, size, purpose):
            if hooks is self.resources and "cold working bounded" in purpose:
                with self.assertRaises(sqlite3.OperationalError):
                    self.case.working.append(torch.zeros(2), {"assemblyId": "cannot-publish"})
                seen.append(True)
            return acquire(hooks, size, purpose)
        with fixture.Q.sqlite_source_boundary(self.case.working, "working", resources=self.resources) as boundary:
            with patch.object(type(self.resources), "acquire", callback):
                self.assertEqual(self.adopt_working(boundary), 1)
        self.assertTrue(seen)
        self.assertEqual(target.count(), 1)
        self.assertEqual(self.case.working.count(), 1)


class NativeConnectedSourceSqlCases(unittest.TestCase):
    """Actual issued copy/restore custody, not a counterfeit source adapter."""
    def setUp(self):
        self.components = importlib.import_module("test_ultra_connected_complete")
        self.case = self.components.ConnectedCompleteCases(
            methodName="test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        shell = self.case.shell
        def canonical_sql_shell(storage, brain_id, cfg):
            brain = shell(storage, brain_id, cfg)
            brain.replay = fixture.O.DurableReplayBuffer(brain.engine_path / "state" / "replay.sqlite3", self.case.policy)
            brain.replay.append(torch.tensor([.75]))
            brain.paged_working_memory = fixture.O.PagedWorkingMemory(
                brain.engine_path / "state" / "working-memory.sqlite3", self.case.policy)
            brain.paged_working_memory.bind_activity_clock(lambda: 12.5, checkpoint_wall_at=12345.)
            brain.paged_working_memory.append(torch.tensor([.25]), {"assemblyId": "native-cold", "provenance": "same-source"})
            return brain
        self.case.shell = canonical_sql_shell

    def test_actual_selected_complete_source_without_ingestion_jobs_restores_and_adopts_both_sql_owners(self):
        C, PP = self.components.single.C, self.components.PP
        original = self.case.fresh(self.case.root / "original-sql", "parent-sql")
        C.owned_complete_state(original).save_checkpoint()
        original_bytes = (original.engine_path / "brain.json").read_bytes()
        self.assertIsNone(json.loads(original_bytes)["ingestion_joint_generation"])
        global_engine = self.case.root / "destination" / "engine"
        global_engine.mkdir(parents=True)
        source = PP.stage_connected_parent_source(original.engine_path, global_engine, "left", policy=self.case.policy)
        self.case.sources.append(source)
        self.assertFalse((source.source_engine / "state" / "replay.sqlite3").exists())
        self.assertFalse((source.source_engine / "state" / "working-memory.sqlite3").exists())
        with patch.object(C, "load_complete_brain", self.case.private_component_loader), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG forbidden")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG forbidden")):
            source.restore()
        self.assertIsNone(source.brain.ingestion_joint_generation)
        target = SimpleNamespace(resource_policy=self.case.policy, config=SimpleNamespace(idea_dim=3),
            replay=fixture.O.DurableReplayBuffer(global_engine / "state" / "replay.sqlite3", self.case.policy),
            paged_working_memory=fixture.O.PagedWorkingMemory(global_engine / "state" / "working-memory.sqlite3", self.case.policy))
        target.paged_working_memory.bind_activity_clock(lambda: 50., checkpoint_wall_at=20000.)
        self.assertEqual(R.adopt_source_replay(target, source, "left", 1, 1), 1)
        self.assertTrue(torch.equal(target.replay[0], torch.tensor([0., .75, 0.])))
        self.assertEqual(R.adopt_source_working_pages(target, source, "left", 1, 1, source_activity_now=12.5), 1)
        with target.paged_working_memory._connect() as database:
            row = database.execute("SELECT sequence,page_id,assembly_id,metadata_json,sha256,dtype,shape_json,payload,updated_at FROM working_pages").fetchone()
        value, metadata = fixture.O.PagedWorkingMemory._decode_page_row(row)
        self.assertTrue(torch.equal(value, torch.tensor([0., .25, 0.])))
        self.assertEqual(metadata["provenance"], "same-source")
        self.assertEqual(metadata["activityUpdatedAt"], 50.)
        # Mutating reconstructed LIVE SQL cannot redefine the selected Store
        # generation or add a source row to an already validated merge.
        source.brain.replay.append(torch.tensor([9.]))
        with self.assertRaisesRegex(ValueError, "committed complete source"):
            R.adopt_source_replay(target, source, "left", 1, 1)
        self.assertEqual(len(target.replay), 1)
        self.assertEqual((original.engine_path / "brain.json").read_bytes(), original_bytes)


if __name__ == "__main__": unittest.main()
