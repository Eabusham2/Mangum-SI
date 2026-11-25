"""Recent-source identity joins slow rollback without resetting accepted work."""
from __future__ import annotations

import importlib
import unittest

import torch

import test_ultra_slow_prepaid_recovery as F

W = importlib.import_module(F.F.PACKAGE + ".ultra_working_continuation")
RT = importlib.import_module(F.F.PACKAGE + ".ultra_native_cortical_runtime")


class SlowRecentCases(unittest.TestCase):
    setUpClass = F.PrepaidSlowCases.setUpClass
    setUp = F.PrepaidSlowCases.setUp
    cleanup = F.PrepaidSlowCases.cleanup
    host = F.PrepaidSlowCases.host
    capture = F.PrepaidSlowCases.capture
    actual_capture = F.PrepaidSlowCases.actual_capture
    neural = staticmethod(F.PrepaidSlowCases.neural)
    mutate = staticmethod(F.PrepaidSlowCases.mutate)

    def working(self, brain):
        owner = W.UltraWorkingContinuation(brain.decoder, owner_id="fixture:recent")
        self.addCleanup(owner.close)
        brain._ultra_working_continuation = owner
        values = tuple((token, W.source_token_id("fixture", "accepted", index, token))
            for index, token in enumerate(brain.recent_token_context))
        owner.replace_recent((("fast:admitted", values),))
        owner.activity = RT.UltraGenerationActivity(brain.decoder, invocation_id="fixture:accepted")
        source = owner.source(torch.tensor([brain.recent_token_context]), values, namespace="fixture:input")
        owner._requests.append(source)
        return owner

    def test_prepaid_recent_refs_tokens_activity_and_lease_swap_together_preserving_accepted_cursors(self):
        brain, result = self.host(cortical=True); domain = result.registry_domain
        owner = self.working(brain)
        spans, epoch, activity, requests = owner.recent_spans, owner.epoch, owner.activity, tuple(owner._requests)
        snapshot = self.actual_capture(brain)
        self.assertTrue(snapshot.inventory()["exactRecentSourceReferencesIncluded"])
        self.mutate(brain, domain)
        changed = tuple((token, W.source_token_id("fixture", "slow", index, token)) for index, token in enumerate(brain.recent_token_context))
        owner.replace_recent((("slow:temporary", changed),))
        revision = owner.revision
        self.ledger.callback = lambda _size, _label: self.fail("source recovery must use its prepaid recent metadata")
        snapshot.restore(brain)
        self.ledger.callback = None
        self.assertEqual(owner.recent_spans, spans)
        self.assertEqual(brain.recent_token_context, [1, 2, 3])
        self.assertEqual(tuple(owner.recent_pairs(brain.recent_token_context, brain.recent_token_activity)), spans[0][1])
        self.assertGreater(owner.revision, revision)
        self.assertEqual(owner.epoch, epoch)
        self.assertIs(owner.activity, activity)
        self.assertEqual(tuple(owner._requests), requests)
        snapshot.finish_execution()

    def test_recent_epoch_mismatch_pauses_without_undoing_explicit_fresh_boundary_or_losing_prepared_lease(self):
        brain, result = self.host(cortical=True)
        owner = self.working(brain)
        snapshot = self.actual_capture(brain)
        self.mutate(brain, result.registry_domain)
        epoch = owner.epoch
        owner.epoch += 1  # Deliberate raw-write counterexample, not a UI operation.
        with self.assertRaisesRegex(ValueError, "epoch"): snapshot.restore(brain)
        self.assertEqual(owner.epoch, epoch + 1)
        self.assertIsNotNone(snapshot._prepaid_recent.lease)
        snapshot.finish_execution()
        with self.assertRaises(F.E.UltraExecutionRecoveryRequired): snapshot.close()
        self.assertIsNotNone(snapshot._prepaid_recent.lease)
        owner.epoch = epoch  # Fixture repair permits checking retained resume.
        snapshot.resume_recovery()
        self.assertEqual(owner.recent_spans[0][0], "fast:admitted")

    def test_source_capture_resource_callback_cannot_mutate_recent_refs_before_joint_boundary(self):
        brain, _result = self.host(cortical=True)
        owner = self.working(brain)
        refusals = []
        def probe(_size, label):
            if label == "Ultra slow retained exact recent source references":
                with self.assertRaisesRegex(RuntimeError, "frozen"): owner.replace_recent(())
                refusals.append(True)
        self.ledger.callback = probe
        snapshot = self.actual_capture(brain)
        self.ledger.callback = None
        self.assertEqual(refusals, [True])
        snapshot.finish_execution()


if __name__ == "__main__": unittest.main()
