"""Native neural/memory/live-host/SQL rollback, no brain constructor/train."""
from __future__ import annotations

import importlib
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import test_ultra_complete_state as fixture


A = importlib.import_module(fixture.PACKAGE + ".ultra_slow_state_snapshot")
G = importlib.import_module(fixture.PACKAGE + ".ultra_substrate_mutation_group")
P = importlib.import_module(fixture.PACKAGE + ".ultra_substrate_paging")
L = importlib.import_module(fixture.PACKAGE + ".ultra_live_host_snapshot")
O = importlib.import_module(fixture.PACKAGE + ".offload")


class JointNativeFastSnapshotCases(unittest.TestCase):
    def setUp(self):
        case = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
        case.setUp(); self.addCleanup(case.doCleanups)
        self.case, self.brain, self.host = case, case.brain, case.host
        brain = self.brain
        brain.__dict__[fixture.C._OWNER_FIELD] = case.owner
        brain._live_paging_cache_directory = case.engine / ".fast-fixture"
        brain._live_paging_cache_directory.mkdir()
        brain.novelty_streak, brain.growth_pause = 0, None
        brain._connected_regions = None
        brain.replay = O.DurableReplayBuffer(case.engine / "replay.sqlite3", case.policy)
        brain.paged_working_memory = O.PagedWorkingMemory(case.engine / "working.sqlite3", case.policy)
        brain.replay.append(torch.tensor([.25, -0.]))
        brain.paged_working_memory.bind_activity_clock(lambda: 12.5, checkpoint_wall_at=1000.)
        brain.paged_working_memory.append(torch.tensor([.5, -0.]), {"id": "original"})
        brain.paged_working_memory.persist_activity_baseline()
        P.migrate_ultra_substrate_to_paged(brain.memory, brain._live_paging_cache_directory / "memory", reserve_spill=self.host.resources.reserve_spill)
        self.accepted = case.accepted_working()
        self.snapshot = None
        self.addCleanup(self.cleanup_snapshot)

    def cleanup_snapshot(self):
        snapshot = self.snapshot
        if snapshot is None or snapshot.closed: return
        if any(domain.execution_status()["recoveryRequired"] for domain in snapshot.closure.domains): snapshot.resume_recovery()
        elif not snapshot.recovery_restored and snapshot.memories is not None and not snapshot.memories.accepted:
            snapshot.restore(self.brain)
        snapshot.retry_cleanup(); snapshot.close()

    def capture(self):
        brain, host = self.brain, self.host
        directory = brain._live_paging_cache_directory
        group = G.UltraMemoryMutationGroup((brain.memory,), directory / "memory-before", reserve_spill=host.resources.reserve_spill)
        live = L.UltraLiveHostSnapshot(((brain, host),), domains=(host.result.registry_domain,), resources=host.resources.hooks(), directory=directory / "host-before")
        modules = {name: getattr(brain, name) for name in fixture.H.MODULE_NAMES}
        self.snapshot = A.UltraSlowStateSnapshot.capture(brain, modules=modules, resources=host.resources.hooks(),
            prepay_restore=True, _fast_memories=group, _fast_hosts=live)
        return self.snapshot, live

    def dirty(self):
        brain = self.brain
        brain.memory_bridge.owner.learn_from_gradient(torch.ones(1, 2), torch.full((1, 2), -200.))
        brain.memory.neurons.edit_by_id("original-neuron", lambda value: value.update(activation=.9))
        brain.liquid_state.fill_(17.)
        brain.counters["training_steps"] = 19
        brain.replay.append(torch.tensor([8.]))
        brain.paged_working_memory.append(torch.tensor([9.]), {"id": "uncommitted"})
        brain.conversation.append("message", [{"id": "uncommitted", "role": "human", "content": "inert fixture row"}])
        next(iter(self.accepted.activity.sessions.values())).cursor.states["V"]["activity"].add_(3.)

    def before(self):
        brain = self.brain
        return (brain.parameter_checksum(), P._full_digest(brain.memory), brain.liquid_state.clone(),
            brain.replay.checkpoint(), brain.paged_working_memory.checkpoint(), brain.conversation.summary(),
            self.accepted.revision, self.accepted.epoch,
            next(iter(self.accepted.activity.sessions.values())).cursor.states["V"]["activity"].clone())

    def assert_restored(self, before):
        brain = self.brain
        self.assertEqual(brain.parameter_checksum(), before[0])
        self.assertEqual(P._full_digest(brain.memory), before[1])
        torch.testing.assert_close(brain.liquid_state, before[2], rtol=0, atol=0)
        self.assertEqual((brain.replay.checkpoint(), brain.paged_working_memory.checkpoint(), brain.conversation.summary()), before[3:6])
        self.assertIs(brain._ultra_working_continuation, self.accepted)
        self.assertEqual((self.accepted.revision, self.accepted.epoch), before[6:8])
        torch.testing.assert_close(next(iter(self.accepted.activity.sessions.values())).cursor.states["V"]["activity"], before[8], rtol=0, atol=0)
        self.assertEqual(brain.counters["training_steps"], 0)

    def test_actual_all_family_fields_memory_accepted_and_three_sql_owners_restore_without_new_quota(self):
        before = self.before()
        with self.host.result.registry_domain.slow_transaction():
            snapshot, _live = self.capture()
            self.dirty()
            with patch.object(self.case.policy, "reserve_ram", side_effect=AssertionError("recovery admitted new RAM")), \
                    patch.object(self.case.policy, "reserve_spill", side_effect=AssertionError("recovery admitted new disk")):
                snapshot.restore(self.brain)
        self.assertTrue(snapshot.recovery_restored)
        self.assert_restored(before)

    def test_sql_fault_retains_actual_recovery_and_retries_only_sql_not_joint_field_swaps(self):
        before = self.before()
        with self.host.result.registry_domain.slow_transaction():
            snapshot, live = self.capture()
            self.dirty()
            apply, restore, calls = A._SlowPublication.apply, L._SqlBefore.restore, []
            def count(plan): calls.append(True); return apply(plan)
            def fail_second(backup):
                if backup.kind == "working" and live._sql_index == 1: raise OSError("inert second-database restore failure")
                return restore(backup)
            with patch.object(A._SlowPublication, "apply", new=count), patch.object(L._SqlBefore, "restore", new=fail_second):
                with self.assertRaises(Exception) as raised: snapshot.restore(self.brain)
                self.assertIs(raised.exception.recovery_owner, snapshot)
            self.assertTrue(live.fields_rewound)
            self.assertFalse(snapshot.recovery_restored)
            self.assertTrue(snapshot.inventory()["fieldsRewoundAwaitingSql"])
            self.assertTrue(self.host.result.registry_domain.execution_status()["recoveryRequired"])
            with patch.object(A._SlowPublication, "apply", side_effect=AssertionError("reapplied a consumed joint plan")), \
                    patch.object(self.case.policy, "reserve_ram", side_effect=AssertionError("retry admitted RAM")), \
                    patch.object(self.case.policy, "reserve_spill", side_effect=AssertionError("retry admitted disk")):
                snapshot.resume_recovery()
        self.assertEqual(len(calls), 1)
        self.assertTrue(live.restored)
        self.assertTrue(snapshot.recovery_restored)
        self.assert_restored(before)


if __name__ == "__main__": unittest.main()
