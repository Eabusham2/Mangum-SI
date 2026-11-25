"""Two no-CAS preparation faults over genuine numeric publication custody.

Run only from the same coordinated source copy as the separate one-CAS
handoff control. Unreferenced sealed files are attempt evidence, NOT a saved
parent. No Brain/Decoder constructor, generation, finisher, training or effect.
"""
import importlib
import unittest
import weakref
from unittest.mock import patch

import test_chat_finalization_checkpoint_complete as fixture

Q, H, E, C = fixture.Q, fixture.H, fixture.E, fixture.C
U = importlib.import_module(fixture.P + ".ultra_execution_checkpoint")


class CheckpointPreparationFailureCases(unittest.TestCase):
    def setUp(self):
        self.actual = fixture.ActualCheckpointHandoffCases(
            methodName="test_numeric_host_preflight_has_no_published_capsule_or_model_work")
        self.actual.setUp(); self.addCleanup(self.actual.doCleanups)
        self.brain, self.scope, self.cursor = self.actual.brain, self.actual.scope, self.actual.cursor
        self.policy, self.context = self.actual.policy, self.actual.context
        self.reader, self.journal = self.scope.source_reader, self.context["before_parameters"]
        self.frontier = self.scope.publication_frontier()
        self.permit = None

    def lease_row(self, lease):
        with self.policy.shared_ledger._transaction() as database:
            return database.execute("SELECT token,bytes,state FROM leases WHERE token=?", (lease._lease.token,)).fetchone()

    def pending(self):
        reserve = self.policy.reserve_ram
        def deny(size, purpose, *args, **options):
            if purpose == "ordinary full-output predecode materialization":
                raise fixture.fixture.components.O.NeuralStateResourcePause("controlled pending original", {"paused": True})
            return reserve(size, purpose, *args, **options)
        with patch.object(self.policy, "reserve_ram", deny), self.assertRaises(Q.ChatOutputMaterializationPending):
            with Q.chat_output_materialization(self.brain, self.context, finalization_cursor=self.cursor):
                self.fail("no decode or output is admitted")
        self.permit = self.scope.permit

    def publication(self):
        store = E.ExecutionCheckpointStore(self.brain.engine_path, self.brain.brain_id, policy=self.policy)
        state = {"brainId": self.brain.brain_id, "turnId": self.cursor.turn_id,
            "lastStreamSequence": 0, "publishedText": "", "actions": [], "inbox": None}
        return U.pending_ultra_execution(store, self.brain, self.context, self.cursor, phase=C.PHASE,
            worker_state=state, journal=self.journal, continuation=self.cursor.continuation())

    def require_original(self, *, checkpoint_pending=False):
        self.assertTrue(self.scope.active); self.assertTrue(self.scope.pressure)
        self.assertIs(self.scope.permit, self.permit); self.assertIs(self.permit.finalization_cursor, self.cursor)
        self.assertIsNone(self.permit.lease); self.assertFalse(self.permit.allocated)
        self.assertIs(self.scope.source_reader, self.reader)
        self.assertNotEqual(self.reader._state, "closed"); self.assertFalse(self.cursor._closed)
        self.assertFalse(self.journal.closed); self.assertIs(self.cursor.context, self.context)
        self.assertIs(self.brain.__dict__[Q._REQUEST_SLOT], self.scope)
        self.assertIs(self.brain.__dict__[Q._FINALIZATION_SLOT], self.permit)
        self.assertIsNone(self.scope.result); self.assertIsNone(self.scope.custodian)
        self.assertEqual(self.scope.publication_frontier(), self.frontier)
        self.cursor.require(self.brain, self.context)
        self.assertFalse((self.brain.engine_path / "brain.json").exists())
        retained = Q.chat_output_retained_finalization_pending(self.scope, MemoryError("same actual failed preparation"))
        if checkpoint_pending:
            self.assertIs(type(retained), Q.ChatOutputCheckpointPending)
            self.assertFalse(retained.data["checkpointCommitKnown"])
            self.assertNotIn("sourcePreserved", retained.data)
        else:
            self.assertIs(type(retained), Q.ChatOutputMaterializationPending)
            self.assertIs(retained.finalization_cursor, self.cursor)
            self.assertTrue(retained.data["sourcePreserved"]); self.assertFalse(retained.data["committed"])
        self.assertIsNone(self.permit.lease)

    def test_preinsert_map_failure_abandons_only_extra_custody_without_closing_original_sources(self):
        self.pending()
        scope = self.scope
        class BeforeInsert(weakref.WeakKeyDictionary):
            def __setitem__(self, key, value):
                if key is scope: raise MemoryError("controlled preinsert allocation fault")
                return super().__setitem__(key, value)
        mapping = BeforeInsert()
        class ForeignKey: pass
        foreign, sentinel = ForeignKey(), object()
        mapping[foreign] = sentinel
        with self.policy.reserve_ram(1024, "unrelated no-CAS preparation reservation") as unrelated, \
                patch.object(Q, "_CHECKPOINTS", mapping), \
                patch.object(self.brain, "save", side_effect=AssertionError("no CAS in preparation control")):
            original_lease = self.lease_row(unrelated)
            with self.publication() as publication:
                owner = fixture.fixture.components.single.C.owned_complete_state(self.brain)
                with self.assertRaisesRegex(MemoryError, "preinsert allocation"):
                    H.prepare_finalization_checkpoint(publication, owner)
                self.assertIsNone(self.scope._checkpoint_preparation)
                self.assertNotIn(self.scope, mapping); self.assertIs(mapping[foreign], sentinel)
                self.assertNotIn(Q._CHECKPOINT_SLOT, self.brain.__dict__)
                self.assertNotIn("_finalization_checkpoint_candidate", owner.__dict__)
                self.assertNotIn("_finalization_checkpoint", publication.__dict__)
                self.assertFalse(publication._global_committed)
                self.assertIsNone(publication.record)
                self.assertTrue(publication.directory.exists())
                self.assertEqual(self.lease_row(unrelated), original_lease)
                Q.require_no_pending_chat_output_checkpoint(self.brain)
            self.require_original()

    def test_partial_real_map_removal_ack_loss_keeps_exact_preparation_until_only_its_abort_retry(self):
        self.pending()
        scope, issued = self.scope, []
        class PartialMap(weakref.WeakKeyDictionary):
            close_ack_lost = False
            def __setitem__(self, key, value):
                super().__setitem__(key, value)
                if key is scope:
                    issued.append(value)
                    raise MemoryError("controlled postinsert allocation fault")
            def pop(self, key, *args):
                value = super().pop(key, *args)
                if key is scope and not self.close_ack_lost:
                    self.close_ack_lost = True
                    raise OSError("controlled preparation removal acknowledgement lost")
                return value
        mapping = PartialMap()
        class ForeignKey: pass
        foreign, sentinel = ForeignKey(), object()
        mapping[foreign] = sentinel
        with self.policy.reserve_ram(1024, "unrelated partial-preparation reservation") as unrelated, \
                patch.object(Q, "_CHECKPOINTS", mapping), \
                patch.object(self.brain, "save", side_effect=AssertionError("no CAS in preparation control")):
            original_lease = self.lease_row(unrelated)
            with self.publication() as publication:
                complete = fixture.fixture.components.single.C.owned_complete_state(self.brain)
                with self.assertRaisesRegex(OSError, "removal acknowledgement") as failed:
                    H.prepare_finalization_checkpoint(publication, complete)
                held = issued[0]; receipt = failed.exception.retirement_owner
                self.assertIs(receipt, held.receipt); self.assertIs(type(receipt), H.UltraFinalizationCheckpointReceipt)
                self.assertIsInstance(failed.exception.__context__, MemoryError)
                self.assertFalse(failed.exception.checkpoint_committed)
                self.assertIs(self.scope._checkpoint_preparation, held)
                self.assertNotIn(self.scope, mapping); self.assertIs(mapping[foreign], sentinel)
                self.assertNotIn(Q._CHECKPOINT_SLOT, self.brain.__dict__)
                with self.assertRaises(Q.ChatOutputCheckpointPending) as status:
                    Q.require_no_pending_chat_output_checkpoint(self.brain)
                self.assertFalse(status.exception.data["checkpointCommitKnown"])
                self.assertFalse(status.exception.data["turnCommitted"])
                self.require_original(checkpoint_pending=True)
                # The unknown removal ACK owns exactly this preparation.
                # No new receipt, publication, quota, source close or CAS.
                with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("no new quota for abort retry")), \
                        patch.object(self.reader, "close", side_effect=AssertionError("original reader must remain open")), \
                        patch.object(self.cursor, "close", side_effect=AssertionError("original cursor must remain open")):
                    receipt.abandon_prepared()
                self.assertEqual(receipt._state, "abandoned")
                self.assertEqual(held.state, "aborted")
                self.assertIsNone(self.scope._checkpoint_preparation)
                self.assertNotIn(self.scope, mapping); self.assertIs(mapping[foreign], sentinel)
                self.assertNotIn("_finalization_checkpoint_candidate", complete.__dict__)
                self.assertFalse(publication._global_committed)
                self.assertIsNone(publication.record)
                self.assertTrue(publication.directory.exists())
                self.assertEqual(self.lease_row(unrelated), original_lease)
                Q.require_no_pending_chat_output_checkpoint(self.brain)
            self.require_original()


if __name__ == "__main__": unittest.main()
