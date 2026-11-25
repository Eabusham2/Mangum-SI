"""Exact tiny native state frontier only; no brain/decoder ctor or training."""
import hashlib
import importlib
import unittest
from unittest.mock import patch

import test_ultra_complete_state as fixture

E = importlib.import_module(fixture.PACKAGE + ".ultra_evolution_frontier")
P = importlib.import_module(fixture.PACKAGE + ".ultra_substrate_paging")
B = importlib.import_module(fixture.PACKAGE + ".brain")


class UltraEvolutionFrontierTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.CompleteStateCases(methodName="test_global_parent_closes_actual_neural_memory_host_rows_and_never_reads_legacy_archives_or_rng")
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")):
            self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.brain = self.fixture.brain
        P.migrate_ultra_substrate_to_paged(self.brain.memory, self.fixture.root / "paged-native-memory",
            reserve_spill=self.fixture.policy.reserve_spill)

    def test_real_fenced_frontier_is_readonly_and_observes_host_context_credit_and_sql_changes(self):
        torch = fixture.torch
        process = torch.get_rng_state().clone()
        before = E.native_evolution_frontier(self.brain)
        self.assertEqual(E.native_evolution_frontier(self.brain), before)
        self.assertIsNone(self.fixture.owner.neural_store.current_pointer())
        self.brain.current_context["tokenCount"] += 1
        self.assertNotEqual(E.native_evolution_frontier(self.brain)["sha256"], before["sha256"])
        self.brain.current_context["tokenCount"] -= 1
        self.assertEqual(E.native_evolution_frontier(self.brain), before)
        self.brain.liquid_state[0, 0] = 9.
        self.assertNotEqual(E.native_evolution_frontier(self.brain)["sha256"], before["sha256"])
        self.brain.liquid_state[0, 0] = 0.
        self.brain.replay.append(torch.tensor([7., 8., 9.]))
        self.assertNotEqual(E.native_evolution_frontier(self.brain)["sha256"], before["sha256"])
        self.assertTrue(torch.equal(process, torch.get_rng_state()))

    def test_stream_framing_rejects_truncated_binary_and_distinguishes_shapes_and_signed_zero(self):
        S = importlib.import_module(fixture.PACKAGE + ".ultra_state_store")
        digest = hashlib.sha256()
        with self.assertRaises(ValueError): E._hash_value(digest, S.ByteSource(3, lambda: iter((b"ab",))))
        def framed(value):
            result = hashlib.sha256(); E._hash_value(result, value); return result.hexdigest()
        self.assertNotEqual(framed([b"ab", b"c"]), framed([b"a", b"bc"]))
        self.assertNotEqual(framed(0.), framed(-0.))
        self.assertNotEqual(framed([1, 2]), framed((1, 2)))


if __name__ == "__main__": unittest.main()
