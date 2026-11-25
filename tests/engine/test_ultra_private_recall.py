"""Private readout over actual tiny native memory, never an app brain."""
import importlib
import unittest
from unittest.mock import patch

import torch

import test_ultra_substrate_activity as F

P = importlib.import_module(F.PACKAGE + ".ultra_private_recall")


class Cases(unittest.TestCase):
    def setUp(self):
        self.fixture = F.Cases()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def saved(self, source):
        return (source.generation_signature(), self.fixture.state(source),
                {name: source.__dict__.get(name) for name in (
                    "_paged_recall_graph", "_last_recall_paged_state", "_paged_idle_selector",
                    "_recall_graph_cache", "_weighted_representation_cache", "_growth_leases")},
                tuple(getattr(store, "_recall_graph_observer", None)
                      for store in (source.neurons, source.synapses)))

    def check_read(self, paged):
        source = self.fixture.owner()
        if paged:
            self.fixture.page(source)
        cue = source.vector_for_labels(["blue", "light"])
        expected = source.recall_vector(cue, workspace_slots=4, record_activity=False)[0]
        source.release_paged_recall_scratch()
        before, charges = self.saved(source), dict(self.fixture.held)
        private = P.UltraPrivateRecallOwner(source, lambda: False)
        try:
            actual = private.consume(cue, 4)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(self.saved(source), before)
            self.assertFalse(source._busy)
        finally:
            private.close()
        self.assertEqual(self.saved(source), before)
        self.assertEqual(self.fixture.held, charges)

    def test_resident_read_preserves_single_learned_and_attention_owners(self):
        self.check_read(False)

    def test_repeated_private_windows_reuse_the_resident_envelope(self):
        source = self.fixture.owner()
        private = P.UltraPrivateRecallOwner(source, lambda: False)
        try:
            private.consume(torch.ones(16), 4)
            admitted = sum(size for size, purpose in self.fixture.held.values()
                if purpose == "Ultra private recall scratch, not learned growth")
            for _ in range(3):
                private.consume(torch.ones(16), 4)
            self.assertEqual(sum(size for size, purpose in self.fixture.held.values()
                if purpose == "Ultra private recall scratch, not learned growth"), admitted)
        finally:
            private.close()

    def test_paged_read_preserves_single_learned_and_attention_owners(self):
        self.check_read(True)

    def test_cancellation_and_read_error_restore_all_original_references(self):
        source = self.fixture.owner()
        before, charges = self.saved(source), dict(self.fixture.held)
        private = P.UltraPrivateRecallOwner(source, lambda: True)
        try:
            with self.assertRaises(InterruptedError):
                private.consume(torch.ones(16), 4)
            self.assertEqual(self.saved(source), before)
        finally:
            private.close()
        self.assertEqual(self.fixture.held, charges)
        private = P.UltraPrivateRecallOwner(source, lambda: False)
        try:
            with patch.object(P.NeuralSubstrate, "recall_vector", side_effect=ValueError("read failed")):
                with self.assertRaisesRegex(ValueError, "read failed"):
                    private.consume(torch.ones(16), 4)
            self.assertEqual(self.saved(source), before)
        finally:
            private.close()
        self.assertEqual(self.fixture.held, charges)

    def test_failed_retirement_is_owned_and_retryable_without_stranding_live_state(self):
        source = self.fixture.owner()
        before, charges = self.saved(source), dict(self.fixture.held)
        private = P.UltraPrivateRecallOwner(source, lambda: False)
        private.consume(torch.ones(16), 4)
        lease = private._metadata
        with patch.object(lease, "release", side_effect=OSError("retirement failed")):
            with self.assertRaises(P.UltraPrivateRecallCleanupError) as caught:
                private.close()
        self.assertIs(caught.exception.retirement_owner, private)
        self.assertIn(private, P._RETAINED)
        self.assertEqual(self.saved(source), before)
        private.close()
        self.assertNotIn(private, P._RETAINED)
        self.assertEqual(self.fixture.held, charges)


if __name__ == "__main__":
    unittest.main()
