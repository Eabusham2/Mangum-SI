"""Prepaid exact mixed native rollback under a genuine held Ultra writer."""
from __future__ import annotations

import importlib
import unittest
from unittest.mock import patch

import torch

import test_ultra_native_neural_state as F

E = importlib.import_module(F.PACKAGE + ".ultra_native_execution")


class InLearningSnapshotCases(unittest.TestCase):
    setUpClass = F.JointNeuralCases.setUpClass
    setUp = F.JointNeuralCases.setUp
    cleanup = F.JointNeuralCases.cleanup
    fixture = F.JointNeuralCases.fixture
    alter = staticmethod(F.JointNeuralCases.alter)
    live = staticmethod(F.JointNeuralCases.live)

    def capture(self, result, receipt, **options):
        snapshot = F.N.UltraNativeNeuralMutationSnapshot.capture_in_learning((result.module,),
            {id(result.registry_domain): receipt}, **options)
        self.adapters.append(snapshot)
        return snapshot

    def test_actual_mixed_neural_and_private_rng_restore_has_no_postfailure_admission(self):
        result, _adapter, _store = self.fixture(cortical=True, tools=True)
        domain = result.registry_domain
        with domain.execution_write() as receipt:
            before, rng = self.live(result), domain.generator.get_state().clone()
            snapshot = self.capture(result, receipt)
            self.alter(result)
            result.module.tools.register_route("calendar", "read")
            torch.randint(0, 100, (3,), generator=domain.generator)
            held = dict(self.ledger.held)
            self.ledger.callback = lambda _size, _purpose: self.fail("restore must use its BEFORE-forward admitted candidates")
            snapshot.restore_in_learning({id(domain): receipt})
            self.ledger.callback = None
            self.assertTrue(snapshot.learning_restored)
            self.assertEqual(self.live(result), before)
            self.assertTrue(torch.equal(domain.generator.get_state(), rng))
            self.assertEqual(result.module.tools.route_keys.shape[0], 0)
            with self.assertRaisesRegex(ValueError, "one-shot"): snapshot.restore_in_learning({id(domain): receipt})

    def test_pending_old_retirement_queue_is_preserved_not_mistaken_for_dirty_authority(self):
        result, _adapter, _store = self.fixture(cortical=True)
        domain = result.registry_domain
        with domain.execution_write() as receipt:
            before = self.live(result)
            snapshot = self.capture(result, receipt)
            self.alter(result)
            owner = result.owners[0]
            with owner._mutation("fixture-old-cleanup", allow_pending=True) as capability:
                lease = owner.resources.acquire(8, "fixture retained old lease")
                owner._retired_leases.append(F.N.projection.packed._OwnerRetirement(lease, b"old", 8))
            snapshot.restore_in_learning({id(domain): receipt})
            self.assertEqual(self.live(result), before)
            self.assertEqual(owner.pending_retirements, 1)
            owner.retry_retired_leases()

    def test_guard_failure_keeps_exact_recovery_owner_blocks_reads_and_resumes_without_loss(self):
        result, _adapter, _store = self.fixture(cortical=True)
        domain = result.registry_domain
        with domain.execution_write() as receipt:
            before = self.live(result)
            snapshot = self.capture(result, receipt)
            self.alter(result)
            result.owners[0].__dict__["_ultra_native_deferred_step"] = object()
            with self.assertRaisesRegex(ValueError, "unwind"):
                snapshot.restore_in_learning({id(domain): receipt})
            result.owners[0].__dict__.pop("_ultra_native_deferred_step")
            self.assertFalse(snapshot.learning_restored)
            self.assertTrue(domain.execution_status()["recoveryRequired"])
        with self.assertRaises(E.UltraExecutionRecoveryRequired):
            with domain.execution_read(): self.fail("blocked state must not be read")
        with self.assertRaises(E.UltraExecutionRecoveryRequired): snapshot.close()
        snapshot.resume_recovery()
        self.assertEqual(self.live(result), before)
        self.assertFalse(domain.execution_status()["recoveryRequired"])

    def test_forged_or_stale_receipts_refuse_and_success_acknowledges_only_actual_writer(self):
        result, _adapter, _store = self.fixture(cortical=True)
        domain = result.registry_domain
        with domain.execution_write() as receipt:
            with self.assertRaises(ValueError): F.N.UltraNativeNeuralMutationSnapshot.capture_in_learning((result.module,), {})
            snapshot = self.capture(result, receipt)
            snapshot.accept_in_learning({id(domain): receipt})
            self.assertTrue(snapshot.learning_accepted)
        with self.assertRaises(RuntimeError): snapshot.accept_in_learning({id(domain): receipt})


if __name__ == "__main__": unittest.main()
