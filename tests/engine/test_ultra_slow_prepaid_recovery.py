"""Source-level prepaid rollback with real native owners and retained growth."""
from __future__ import annotations

import importlib
from types import SimpleNamespace
import unittest

import torch

import test_ultra_slow_state_snapshot as F

E = importlib.import_module(F.PACKAGE + ".ultra_native_execution")
GROW = importlib.import_module(F.PACKAGE + ".ultra_native_growth")
N = importlib.import_module(F.PACKAGE + ".ultra_native_neural_state")


class PrepaidSlowCases(unittest.TestCase):
    setUpClass = F.UltraSlowCases.setUpClass
    setUp = F.UltraSlowCases.setUp
    cleanup = F.UltraSlowCases.cleanup
    host = F.UltraSlowCases.host
    capture = F.UltraSlowCases.capture
    neural = staticmethod(F.UltraSlowCases.neural)
    mutate = staticmethod(F.UltraSlowCases.mutate)

    def actual_capture(self, host):
        host._live_paging_cache_directory = self.directory
        host.resource_policy = SimpleNamespace(reserve_spill=lambda *_: None)
        snapshot = F.H.capture(host, host.modules(full=True))
        self.snapshots.append(snapshot)
        return snapshot

    def test_actual_host_capture_prepares_complete_source_rollback_before_growth_and_rcc_denial(self):
        host, result = self.host(cortical=True)
        domain = result.registry_domain
        before, rng = self.neural(host), domain.generator.get_state().clone()
        snapshot = self.actual_capture(host)
        self.assertTrue(snapshot._prepaid_required)
        self.mutate(host, domain)
        with result.quiescent_growth(): host.decoder.grow_expert(); host.decoder.grow_depth(1)
        with torch.no_grad(): host.router.route(torch.ones(4), steps=2, learn=True)
        self.ledger.callback = lambda _size, _purpose: self.fail("rollback must perform no fresh RCC admission after source mutation")
        snapshot.restore(host)
        self.ledger.callback = None
        self.assertTrue(snapshot.recovery_restored)
        self.assertEqual(self.neural(host), before)
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))
        self.assertEqual((host.decoder.expert_count, len(host.decoder.blocks)), (0, 0))
        self.assertEqual(GROW.capture_growth_history(host.decoder)["constructionCounter"], 0)
        snapshot.finish_execution()

    def test_pending_canonical_owner_retirements_remain_owned_during_callback_free_source_rollback(self):
        host, result = self.host(cortical=True)
        domain, owner = result.registry_domain, host.memory_bridge.owner
        before = self.neural(host)
        snapshot = self.actual_capture(host)
        self.mutate(host, domain)
        with owner._mutation("fixture-pending-source-retirement", allow_pending=True):
            lease = owner.resources.acquire(8, "fixture retained canonical source lease")
            owner._retired_leases.append(N.projection.packed._OwnerRetirement(lease, b"old", 8))
        snapshot.restore(host)
        self.assertEqual(self.neural(host), before)
        self.assertEqual(owner.pending_retirements, 1)
        owner.retry_retired_leases()
        snapshot.finish_execution()

    def test_failed_guard_retains_actual_recovery_fence_and_detaches_ambient_finalizer_then_resumes(self):
        host, result = self.host(cortical=True)
        domain = result.registry_domain
        before = self.neural(host)
        lifetime = []
        token = F.L._LIFETIME.set(lifetime)
        try:
            snapshot = self.actual_capture(host)
            self.assertIn(snapshot, lifetime)
            self.mutate(host, domain)
            host.memory_bridge.owner.__dict__["_ultra_native_deferred_step"] = object()
            with self.assertRaisesRegex(ValueError, "unwind"): snapshot.restore(host)
            self.assertNotIn(snapshot, lifetime)
            self.assertIs(domain._execution_gate._recovery_owner, snapshot)
            self.assertFalse(snapshot.recovery_restored)
            snapshot.finish_execution()
            with self.assertRaises(E.UltraExecutionRecoveryRequired):
                with domain.execution_read(): self.fail("dirty source state cannot be read")
            with self.assertRaises(E.UltraExecutionRecoveryRequired): snapshot.close()
            host.memory_bridge.owner.__dict__.pop("_ultra_native_deferred_step")
            snapshot.resume_recovery()
            self.assertTrue(snapshot.recovery_restored)
            self.assertFalse(domain.execution_status()["recoveryRequired"])
            self.assertEqual(self.neural(host), before)
        finally:
            host.memory_bridge.owner.__dict__.pop("_ultra_native_deferred_step", None)
            F.L._LIFETIME.reset(token)

    def test_postpublication_retirement_failure_reports_baseline_committed_without_replaying_source(self):
        host, result = self.host(cortical=True)
        domain = result.registry_domain
        before = self.neural(host)
        snapshot = self.actual_capture(host)
        self.mutate(host, domain)
        with result.quiescent_growth(): host.decoder.grow_expert()
        lease = domain.resources.acquire(8, "fixture failing source retirement")
        domain._retired.append((lease, b"old", 8))
        self.ledger.fail_release = "fixture failing source retirement"
        try:
            with self.assertRaises(N.UltraNativeNeuralCleanupError) as caught: snapshot.restore(host)
            self.assertTrue(caught.exception.committed)
            self.assertTrue(snapshot.recovery_restored)
            self.assertEqual(caught.exception.receipt["sourceCommitted"], False)
            self.assertEqual(self.neural(host), before)
            self.assertEqual(host.decoder.expert_count, 0)
        finally: self.ledger.fail_release = None
        snapshot.retry_cleanup()
        snapshot.finish_execution()

    def test_failed_inner_batch_recovery_transfers_custody_to_full_source_baseline_before_ambient_close(self):
        host, result = self.host(cortical=True)
        domain = result.registry_domain
        before = self.neural(host)
        snapshot = self.actual_capture(host)
        self.mutate(host, domain)  # A previously committed batch of this source.
        with domain.execution_write() as receipt:
            inner = N.UltraNativeNeuralMutationSnapshot.capture_in_learning(tuple(host.modules(full=True).values()),
                {id(domain): receipt})
            host.memory_bridge.owner.__dict__["_ultra_native_deferred_step"] = object()
            with self.assertRaisesRegex(ValueError, "unwind"): inner.restore_in_learning({id(domain): receipt})
        with self.assertRaises(E.UltraExecutionRecoveryRequired) as caught: snapshot.restore(host)
        self.assertIs(caught.exception.recovery_owner, snapshot)
        self.assertIs(domain._execution_gate._recovery_owner, snapshot)
        snapshot.finish_execution()
        with self.assertRaises(E.UltraExecutionRecoveryRequired): snapshot.close()
        host.memory_bridge.owner.__dict__.pop("_ultra_native_deferred_step")
        snapshot.resume_recovery()
        self.assertTrue(snapshot.recovery_restored)
        self.assertTrue(inner._closed)
        self.assertEqual(self.neural(host), before)  # NOT the later inner prefix.

    def test_actual_same_pool_paged_source_recovers_original_bytes_without_materializing_cold_authority(self):
        host, result = self.host(paged=True, cortical=True)
        domain = result.registry_domain
        before = self.neural(host)
        snapshot = self.actual_capture(host)
        self.mutate(host, domain)
        with result.quiescent_growth(): host.decoder.grow_expert()
        self.ledger.callback = lambda _size, _purpose: (_ for _ in ()).throw(MemoryError("no new admission after source failure"))
        try:
            try: snapshot.restore(host)
            except N.UltraNativeNeuralCleanupError as error:
                # Cleanup can legitimately need resources after the complete
                # baseline is visible; its custody/commit flag must be exact.
                self.assertTrue(error.committed)
            self.assertTrue(snapshot.recovery_restored)
        finally: self.ledger.callback = None
        snapshot.retry_cleanup()
        self.assertEqual(self.neural(host), before)
        self.assertEqual(host.decoder.expert_count, 0)
        self.assertTrue(all(owner.paged_state_pool is self.pools[0] for owner in result.owners))
        snapshot.finish_execution()


if __name__ == "__main__": unittest.main()
