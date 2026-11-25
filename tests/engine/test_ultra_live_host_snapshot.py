"""Same live host/SQLite rollback; no full brain or decoder constructors."""
from __future__ import annotations

from contextlib import ExitStack
import importlib
import unittest
from unittest.mock import patch

import torch
import test_ultra_connected_complete as fixture


P = fixture.P
H = importlib.import_module(P + ".ultra_live_host_snapshot")
N = importlib.import_module(P + ".ultra_native_neural_state")


class LiveHostCases(unittest.TestCase):
    def setUp(self):
        self.case = fixture.ConnectedCompleteCases(methodName="test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas")
        self.case.setUp(); self.addCleanup(self.case.doCleanups)
        self.brain = self.case.fresh(self.case.root / "live", "same-live", fixture.config(2))
        self.case.brain = self.brain
        self.owner = fixture.single.C.owned_complete_state(self.brain)
        self.accepted = fixture.single.CompleteStateCases.accepted_working(self.case)
        self.domain = self.brain._ultra_native_host.result.registry_domain
        self.closure = self.owner.neural._inspect()

    def snapshot(self, directory="live-before"):
        value = H.UltraLiveHostSnapshot(((self.brain, self.brain._ultra_native_host),), domains=self.closure.domains,
            resources=self.owner.resources.hooks(), directory=self.brain._live_paging_cache_directory / directory)
        self.addCleanup(value.close)
        value.prepare_accepted()
        with self.domain._execution_gate.exclusive("snapshot") as receipt:
            receipts = {id(self.domain): receipt}
            value.install_guards(receipts)
            with N._fenced(self.closure): value.capture_fenced(receipts)
        value.activate()
        return value

    def test_same_owner_host_private_rng_accepted_and_sql_restore_without_new_admission(self):
        brain = self.brain
        before = brain.liquid_state.clone(), brain.replay.checkpoint(), brain.paged_working_memory.checkpoint(), brain.conversation.integrity()
        source_state = self.accepted.activity.sessions.copy()
        rng = self.domain.generator.get_state().clone()
        revision = self.accepted.revision
        with self.domain._execution_gate.exclusive("slow"):
            value = self.snapshot()
            brain.liquid_state.add_(5)
            brain.messages.append({"id": "failed", "role": "brain", "content": "failed output", "created_at": "now"})
            brain.conversation.append("message", brain.messages)
            brain.replay.append(torch.tensor([99.]))
            brain.paged_working_memory.append(torch.tensor([99.]), {"id": "failed-page"})
            self.domain.generator.manual_seed(999)
            self.accepted.replace_recent((("changed", ((7, "c" * 64),)),))
            with self.domain._execution_gate.exclusive("restore") as receipt:
                receipts = {id(self.domain): receipt}
                plan = value.publication_plan(receipts)
                with patch.object(self.case.policy, "reserve_ram", side_effect=AssertionError("late RAM admission")), \
                        patch.object(self.case.policy, "reserve_spill", side_effect=AssertionError("late disk admission")):
                    plan.apply()
                    result = value.finish_recovery(receipts)
            self.assertTrue(value.restored)
            self.assertTrue(result["hostFieldsRewound"])
            self.assertIs(brain._ultra_working_continuation, self.accepted)
            self.assertEqual(self.accepted.revision, revision)
            self.assertTrue(torch.equal(self.domain.generator.get_state(), rng))
            self.assertTrue(torch.equal(brain.liquid_state, before[0]))
            with self.assertRaises(importlib.import_module(P + ".ultra_sqlite_state").UltraSqliteStateError):
                brain.replay.checkpoint()
            value.close(); value.close()
            self.assertEqual(brain.replay.checkpoint(), before[1])
            self.assertEqual(brain.paged_working_memory.checkpoint(), before[2])
            self.assertEqual(brain.conversation.integrity(), before[3])
            self.assertEqual(brain.messages, [])
            self.assertEqual(tuple(self.accepted.activity.sessions), tuple(source_state))
        self.assertNotIn(H._FIELD, brain.__dict__)

    def test_retirement_callbacks_cannot_mutate_any_public_history_or_accepted_owner(self):
        import sqlite3
        with self.domain._execution_gate.exclusive("slow"):
            value = self.snapshot()
            actual = value._lease.release
            calls = []
            def release():
                calls.append(True)
                with self.assertRaises(importlib.import_module(P + ".ultra_sqlite_state").UltraSqliteStateError):
                    self.brain.replay.append(torch.tensor([9.]))
                with self.assertRaises(sqlite3.OperationalError):
                    self.brain.conversation.append("message", [{"id": "callback", "content": "not admitted"}])
                with self.assertRaises(RuntimeError): self.accepted.replace_recent(())
                actual()
            with patch.object(value._lease, "release", release): value.accept()
            self.assertEqual(calls, [True])
            self.assertEqual(self.brain.conversation.summary()["totalEntries"], 0)
            value.close()

    def test_lost_cleanup_ack_retains_settled_fate_and_write_guards_until_retry(self):
        with self.domain._execution_gate.exclusive("slow"):
            value = self.snapshot()
            release = value._lease.release
            def lost():
                release()
                raise OSError("fixture lost final metadata release ACK")
            with patch.object(value._lease, "release", lost):
                with self.assertRaises(H.UltraLiveHostRecoveryRequired) as raised: value.accept()
            self.assertTrue(value.accepted)
            self.assertTrue(raised.exception.committed)
            self.assertIs(raised.exception.retirement_owner, value)
            self.assertEqual(self.accepted._phase, H._WORKING_GUARD)
            self.assertIs(self.brain.__dict__[H.HOST_FENCE], value)
            value.retry_cleanup(); value.close()
            self.assertIsNone(self.accepted._phase)
            self.assertNotIn(H.HOST_FENCE, self.brain.__dict__)

    def test_complete_group_admits_only_its_exact_live_beforeimage_activity(self):
        group_module = importlib.import_module(P + ".ultra_complete_group")
        with self.domain._execution_gate.exclusive("slow"):
            value = self.snapshot()
            candidate_ids = value.owned_activity_ids()
            self.assertEqual(len(candidate_ids), 1)
            with group_module.UltraCompleteStateGroup((self.owner,)) as group:
                self.assertTrue(candidate_ids <= group.activity_ids)
                self.assertIn(id(self.accepted.activity), group.activity_ids)
            value.accept(); value.close()

    def test_sql_retry_never_reapplies_host_fields_and_fresh_epoch_is_not_rewound(self):
        with self.domain._execution_gate.exclusive("slow"):
            value = self.snapshot()
            self.brain.liquid_state.add_(4)
            with self.domain._execution_gate.exclusive("restore") as receipt:
                receipts = {id(self.domain): receipt}
                plan = value.publication_plan(receipts); plan.apply()
                backup = value.records[0].sql_backups[1]
                original = backup.restore
                with patch.object(backup, "restore", side_effect=OSError("lost second SQL write")):
                    with self.assertRaisesRegex(OSError, "second SQL"): value.finish_recovery(receipts)
                self.assertTrue(value.fields_rewound)
                self.assertEqual(value._sql_index, 1)
                sentinel = self.brain.liquid_state
                with patch.object(plan, "apply", side_effect=AssertionError("host publication repeated")):
                    value.finish_recovery(receipts)
                self.assertIs(self.brain.liquid_state, sentinel)
            value.close()
            other = self.snapshot("fresh-refusal")
            self.accepted.epoch += 1
            with self.domain._execution_gate.exclusive("restore") as receipt:
                with self.assertRaisesRegex(ValueError, "Fresh"): other.publication_plan({id(self.domain): receipt})
            self.accepted.epoch -= 1
            other.accept(); other.close()

    def test_callback_mutation_refuses_capture_and_foreign_receipt_has_no_authority(self):
        value = H.UltraLiveHostSnapshot(((self.brain, self.brain._ultra_native_host),), domains=self.closure.domains,
            resources=self.owner.resources.hooks(), directory=self.brain._live_paging_cache_directory / "refused")
        self.addCleanup(value.close)
        real = self.case.policy.reserve_ram
        changed = []
        def mutate(size, label):
            if not changed:
                changed.append(True)
                self.brain.liquid_state.add_(1)
            return real(size, label)
        with self.domain._execution_gate.exclusive("slow"), patch.object(self.case.policy, "reserve_ram", mutate):
            with self.assertRaisesRegex(ValueError, "source changed"): value.prepare_accepted()
        self.assertNotIn(H._FIELD, self.brain.__dict__)
        with self.assertRaises((RuntimeError, ValueError)): value.install_guards({id(self.domain): object()})

    def test_first_resource_callback_cannot_retire_the_actual_accepted_source_lease(self):
        original = self.accepted._lease
        spans, revision = self.accepted.recent_spans, self.accepted.revision
        reserve = self.case.policy.reserve_ram
        attempted = []
        def callback(size, purpose):
            if not attempted:
                attempted.append(True)
                with self.assertRaises(RuntimeError):
                    self.accepted.replace_recent((("callback", ((9, "d" * 64),)),))
            return reserve(size, purpose)
        with self.domain._execution_gate.exclusive("slow"), patch.object(self.case.policy, "reserve_ram", callback):
            value = self.snapshot()
            self.assertEqual(attempted, [True])
            self.assertIs(self.accepted._lease, original)
            self.assertFalse(original.released)
            self.assertEqual((self.accepted.recent_spans, self.accepted.revision), (spans, revision))
            value.accept(); value.close()

    def test_real_live_capture_frontiers_advance_current_group_then_same_objects_rewind_on_abort(self):
        C = importlib.import_module(P + ".ultra_live_clock")
        T = importlib.import_module(P + ".ultra_temporal")
        clocks = C.UltraLiveObservationClocks(self.brain.brain_id, resources=self.owner.resources.hooks())
        self.brain._ultra_live_observation_clocks = clocks
        self.addCleanup(clocks.close)
        with clocks._phase():
            camera = clocks._session("camera")
            camera.admit(T.ObservationStamp("camera", 1, 100., 1.))
        original = clocks.snapshot()
        session = camera._sessions["camera"]
        group_module = importlib.import_module(P + ".ultra_complete_group")
        with self.domain._execution_gate.exclusive("slow"):
            value = self.snapshot()
            with clocks._phase():
                camera.admit(T.ObservationStamp("camera", 3, 101., 2.))
                camera.advance_internal(.5)
                microphone = clocks._session("microphone")
                microphone.admit(T.ObservationStamp("microphone", 0, 102., 3.))
            with group_module.UltraCompleteStateGroup((self.owner,)) as group:
                current = group.clock_source(self.owner).capture()
                self.assertEqual(current["sessions"][0]["clock"]["sessions"][0]["last_sequence"], 3)
                self.assertEqual(len(current["sessions"]), 2)
            # A partial source effect poisons further packets until the exact
            # enclosing all-host/neural/memory recovery rewinds that source.
            clocks._poisoned = True
            with self.domain._execution_gate.exclusive("restore") as receipt:
                receipts = {id(self.domain): receipt}
                plan = value.publication_plan(receipts)
                with patch.object(self.case.policy, "reserve_ram", side_effect=AssertionError("late clock RAM")), \
                        patch.object(self.case.policy, "reserve_spill", side_effect=AssertionError("late clock disk")):
                    plan.apply(); value.finish_recovery(receipts)
                with self.assertRaises(RuntimeError): clocks.snapshot()
            value.close()
        self.assertIs(self.brain._ultra_live_observation_clocks, clocks)
        self.assertIs(clocks._sessions["camera"][0], camera)
        self.assertIs(camera._sessions["camera"], session)
        self.assertEqual(clocks.snapshot(), original)
        self.assertFalse(clocks._poisoned)


if __name__ == "__main__": unittest.main()
