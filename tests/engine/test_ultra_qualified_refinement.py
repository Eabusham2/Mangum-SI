"""Actual tiny native forests; no brain/decoder construction or training."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import importlib
from unittest.mock import patch
import unittest

from . import test_ultra_native_connected as fixture


Q = importlib.import_module(fixture.PACKAGE + ".ultra_qualified_refinement")
M = importlib.import_module(fixture.PACKAGE + ".ultra_connections")


class QualifiedRevisionCases(unittest.TestCase):
    setUp = fixture.UltraNativeConnectedTests.setUp
    cleanup = fixture.UltraNativeConnectedTests.cleanup
    backend = fixture.UltraNativeConnectedTests.backend
    parent = fixture.UltraNativeConnectedTests.parent
    compose = fixture.UltraNativeConnectedTests.compose

    def connected(self, *, nested=False):
        parents = (self.parent("refine:left", "left"), self.parent("refine:right", "right"))
        inner = self.compose(parents)
        if not nested: return inner, None, parents[0].component.domain
        liquid = fixture.torch.tensor([[.1, -.2]], dtype=fixture.torch.float32)
        component = fixture.D.UltraConnectedComponent("nested", ("nested-parent",), inner,
            inner.learned_checksum(), hashlib.sha256(liquid.numpy().tobytes()).hexdigest())
        inherited = fixture.J.UltraNativeParent(component, fixture._config(2), liquid)
        return self.compose((inherited, self.parent("refine:new", "new"))), inner, parents[0].component.domain

    @staticmethod
    @contextmanager
    def slow(forest):
        with ExitStack() as scopes:
            for leaf in forest.domain.domains: scopes.enter_context(leaf.slow_transaction())
            yield

    def test_exact_nested_revision_publication_uses_existing_leases_without_refresh_or_admission(self):
        forest, inner, leaf = self.connected(nested=True)
        region = leaf.lifetime.cortical_regions[0]
        owner = region.projection_owners[0]
        original = owner.matrix
        candidate = original.apply_local_updates((M.UltraConnectionUpdate(0, 0, 1, 26, 0),))
        leases = (forest.domain._lease, inner.domain._lease)
        owners = forest.owners
        epoch = leaf._mutation_revision
        before = (forest.domain._registry_revision, inner.domain._registry_revision)
        with self.slow(forest), Q.qualified_refinement_revision(forest.decoder, leaf, region) as revision:
            revision.validate()
            with leaf._execution_gate.exclusive("restore"):
                revision.validate()
                with patch.object(self.ledger, "reserve", side_effect=AssertionError("post-swap resource admission")), \
                        patch.object(fixture.D.UltraCompositeDomain, "_rebuild", side_effect=AssertionError("topology rebuild")):
                    owner.__dict__["_matrix"] = candidate
                    leaf.__dict__["_mutation_revision"] = epoch + 1
                    revision.apply()
                    forest.domain._current(); inner.domain._current()
                    self.assertIs(forest.owners, owners)
                    self.assertEqual((forest.domain._lease, inner.domain._lease), leases)
                    self.assertEqual((forest.domain._registry_revision, inner.domain._registry_revision),
                        (before[0] + 1, before[1] + 1))
                    self.assertEqual(owner.matrix.contact(0, 0).strength, 26)
        self.assertTrue(revision.applied)
        forest.domain._current()

    def test_real_slow_receipts_are_required_and_nested_wrong_writer_is_refused(self):
        forest, _inner, leaf = self.connected()
        region = leaf.lifetime.cortical_regions[0]
        with self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "slow writer"):
            with Q.qualified_refinement_revision(forest.decoder, leaf, region): pass
        with self.slow(forest), Q.qualified_refinement_revision(forest.decoder, leaf, region) as revision:
            with leaf._execution_gate.exclusive("learning"):
                with self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "target restore"):
                    revision.validate()
            revision.validate()

    def test_failed_same_publication_rolls_back_nested_metadata_but_not_other_learned_work(self):
        forest, inner, leaf = self.connected(nested=True)
        region = leaf.lifetime.cortical_regions[0]
        other = next(domain for domain in forest.domain.domains if domain is not leaf)
        other_owner = other.lifetime.owners[0]
        changed = other_owner.matrix.apply_local_updates((M.UltraConnectionUpdate(0, 0, -1, 26, 0),))
        old = (forest.domain._bound_revisions, inner.domain._bound_revisions)
        epoch = leaf._mutation_revision
        with self.slow(forest), Q.qualified_refinement_revision(forest.decoder, leaf, region) as revision:
            with leaf._execution_gate.exclusive("restore"):
                # Separate valid learned work does not change owner geometry
                # or its independent leaf topology epoch, and is not ours to undo.
                other_owner.__dict__["_matrix"] = changed
                leaf.__dict__["_mutation_revision"] = epoch + 1
                revision.apply()
                leaf.__dict__["_mutation_revision"] = epoch
                revision.rollback()
                revision.rollback()
                self.assertIs(other_owner.matrix, changed)
                self.assertIs(forest.domain._bound_revisions, old[0])
                self.assertIs(inner.domain._bound_revisions, old[1])
                forest.domain._current()
        self.assertFalse(revision.applied)

    def test_partial_metadata_assignment_and_stale_view_or_geometry_refuse_safely(self):
        forest, inner, leaf = self.connected(nested=True)
        region = leaf.lifetime.cortical_regions[0]
        with self.slow(forest), Q.qualified_refinement_revision(forest.decoder, leaf, region) as revision:
            widths = forest.decoder.workspace_exchange.widths
            forest.decoder.workspace_exchange.widths = tuple(reversed(widths)) + (1,)
            try:
                with self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "geometry|views"):
                    revision.validate()
            finally: forest.decoder.workspace_exchange.widths = widths
            revision.validate()
            # Model an asynchronous exception between the two plain-dict
            # metadata stores, without adding a callback to production apply.
            record = next(record for record in revision._records if record.value is inner.domain)
            inner.domain.__dict__["_bound_revisions"] = record.new_bound
            revision.rollback()
            forest.domain._current(); inner.domain._current()

    def test_pressure_and_reentrant_admission_leave_every_revision_and_owner_unchanged(self):
        forest, _inner, leaf = self.connected()
        region = leaf.lifetime.cortical_regions[0]
        bound, epoch = forest.domain._bound_revisions, leaf._mutation_revision
        self.ledger.deny = "prepaid nonstructural"
        with self.slow(forest), self.assertRaises(fixture.T.UltraTemporalPause):
            with Q.qualified_refinement_revision(forest.decoder, leaf, region): pass
        self.ledger.deny = None
        self.assertIs(forest.domain._bound_revisions, bound)
        self.assertEqual(leaf._mutation_revision, epoch)
        calls = []
        def callback(purpose):
            if "prepaid nonstructural" in purpose:
                with self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "recursively"):
                    with Q.qualified_refinement_revision(forest.decoder, leaf, region): pass
                calls.append(True)
        self.ledger.callback = callback
        with self.slow(forest), Q.qualified_refinement_revision(forest.decoder, leaf, region) as revision:
            revision.validate()
        self.ledger.callback = None
        self.assertEqual(calls, [True])
        self.assertEqual(leaf._mutation_revision, epoch)

    def test_postpublication_cleanup_fault_retains_charge_and_never_rewinds_metadata(self):
        forest, _inner, leaf = self.connected()
        region = leaf.lifetime.cortical_regions[0]
        epoch = leaf._mutation_revision
        with self.slow(forest):
            revision = Q.qualified_refinement_revision(forest.decoder, leaf, region)
            revision.__enter__()
            leaf.__dict__["_mutation_revision"] = epoch + 1
            revision.apply()
            self.ledger.release_failure = "prepaid nonstructural"
            with self.assertRaises(Q.UltraQualifiedRefinementCleanupError) as raised:
                revision.close()
            self.assertIs(raised.exception.retirement_owner, revision)
            self.assertTrue(raised.exception.metadata_applied)
            self.assertTrue(revision.applied)
            forest.domain._current()
            self.assertTrue(any("prepaid nonstructural" in label for _size, label in self.ledger.held.values()))
            self.ledger.release_failure = None
            revision.retry_cleanup()
            self.assertEqual(leaf._mutation_revision, epoch + 1)

    def test_cached_cortical_owner_reorder_is_not_a_nonstructural_revision(self):
        forest, _inner, leaf = self.connected()
        region = leaf.lifetime.cortical_regions[0]
        original = region.projection_owners
        with self.slow(forest), Q.qualified_refinement_revision(forest.decoder, leaf, region) as revision:
            region.projection_owners = tuple(reversed(original))
            try:
                with self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "cached cortical"):
                    revision.validate()
            finally: region.projection_owners = original
            revision.validate()
        forest.domain._current()

    def test_exact_inverse_handoff_prepays_second_publication_under_same_original_slow_receipts(self):
        forest, inner, leaf = self.connected(nested=True)
        region = leaf.lifetime.cortical_regions[0]
        epoch, before_sha, after_sha = leaf._mutation_revision, "a" * 64, "b" * 64
        with self.slow(forest):
            with Q.qualified_refinement_revision(forest.decoder, leaf, region,
                    expected_sha=before_sha, target_sha=after_sha) as first:
                with leaf._execution_gate.exclusive("restore"):
                    first.validate()
                    leaf.__dict__["_mutation_revision"] = epoch + 1
                    first.apply()
                    advance = first.advance_receipt(before_sha256=before_sha, after_sha256=after_sha)
                    self.addCleanup(advance.close)
            self.assertTrue(any("prepaid nonstructural" in label for _size, label in self.ledger.held.values()))
            with self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "original owned slow binding"):
                with Q.qualified_refinement_revision(forest.decoder, leaf, region): pass
            with self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "inverse SHA"):
                with Q.qualified_refinement_revision(forest.decoder, leaf, region, advance=advance,
                        expected_sha=before_sha, target_sha=after_sha): pass
            with patch.object(self.ledger, "reserve", side_effect=AssertionError("late recovery metadata admission")), \
                    Q.qualified_refinement_revision(forest.decoder, leaf, region, advance=advance,
                        expected_sha=after_sha, target_sha=before_sha) as recovery:
                with leaf._execution_gate.exclusive("restore"):
                    recovery.validate()
                    with self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "borrowed"):
                        advance.close()
                    leaf.__dict__["_mutation_revision"] = epoch + 2
                    recovery.apply()
                    forest.domain._current(); inner.domain._current()
            self.assertEqual(leaf._mutation_revision, epoch + 2)
            self.assertTrue(advance._spent)
            advance.close(); advance.close()
        forest.domain._current()

    def test_advance_does_not_authorize_an_unrelated_new_slow_transaction(self):
        forest, _inner, leaf = self.connected()
        region = leaf.lifetime.cortical_regions[0]
        with self.slow(forest):
            with Q.qualified_refinement_revision(forest.decoder, leaf, region,
                    expected_sha="a" * 64, target_sha="b" * 64) as first:
                leaf.__dict__["_mutation_revision"] += 1
                first.apply()
                advance = first.advance_receipt(before_sha256="a" * 64, after_sha256="b" * 64)
                self.addCleanup(advance.close)
        with self.slow(forest), self.assertRaisesRegex(Q.UltraQualifiedRefinementError, "original actual slow"):
            with Q.qualified_refinement_revision(forest.decoder, leaf, region, advance=advance,
                    expected_sha="b" * 64, target_sha="a" * 64): pass
        advance.close()


if __name__ == "__main__": unittest.main()
