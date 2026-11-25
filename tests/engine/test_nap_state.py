"""Current-state DATA and tiny module-binding components, not a brain run."""
import copy
import types
import unittest

import torch
from torch import nn

from omni_core.nap_memory import NapLowRankExpert, NapMemoryLevel
from omni_core.model import PackedAdaptiveBitLinear
from omni_core.nap_state import capture_nap_state, restore_nap_state, validate_nap_state, prefix_nap_states, ordinary_frozen_nap_modules


def tree():
    # A metadata-only module-tree fixture, not an OmniDecoder/AdaptiveBrain.
    decoder, block, ffn = nn.Module(), nn.Module(), nn.Module()
    decoder.blocks = nn.ModuleList([block]); block.feed_forward = ffn
    with torch.random.fork_rng():
        level = NapMemoryLevel(4, 2, 4)
        for _ in range(2):
            level.experts.append(NapLowRankExpert(4, 2))
            level.routes.append(PackedAdaptiveBitLinear(4, 1, bias=False))
    ffn.nap_levels = nn.ModuleList([level])
    return types.SimpleNamespace(decoder=decoder), level


class NapStateCases(unittest.TestCase):
    def test_capture_fresh_defaults_then_restore_inactive_slots_and_counters(self):
        fixture, level = tree()
        state = capture_nap_state(fixture)
        self.assertNotIn("_nap_memory_present", fixture.decoder.__dict__)
        self.assertEqual(state["feedForwards"][0]["levels"], [{"activeExperts": [0, 1],
            "observedTokens": 0, "lastUpdateTokens": 0, "resetCount": 0}])
        state["feedForwards"][0]["levels"][0] = dict(activeExperts=[0], observedTokens=12, lastUpdateTokens=8, resetCount=2)
        restore_nap_state(fixture, state)
        self.assertEqual((level.active_experts, level.observed_tokens, level.last_update_tokens, level.reset_count), ((0,), 12, 8, 2))
        self.assertEqual(capture_nap_state(fixture), state)
        self.assertIs(fixture.decoder.__dict__["_nap_memory_present"], True)

    def test_saved_contacts_never_default_missing_state_to_all_active(self):
        fixture, level = tree(); level.active_experts = (0,)
        before = capture_nap_state(fixture)
        with self.assertRaisesRegex(ValueError, "require their exact nap_state"):
            restore_nap_state(fixture, None)
        self.assertEqual(capture_nap_state(fixture), before)
        self.assertEqual(level.active_experts, (0,))

    def test_state_validation_rejects_extra_missing_invalid_and_future_frontiers_before_mutation(self):
        fixture, level = tree(); original = capture_nap_state(fixture)
        variants = []
        for field, value in (("activeExperts", []), ("activeExperts", [1]), ("activeExperts", [1, 0]), ("activeExperts", [0, 0]), ("activeExperts", [2]),
                             ("activeExperts", [True]), ("observedTokens", -1), ("lastUpdateTokens", 1),
                             ("resetCount", 1.5), ("resetCount", 1 << 53)):
            state = copy.deepcopy(original); state["feedForwards"][0]["levels"][0][field] = value; variants.append(state)
        state = copy.deepcopy(original); state["feedForwards"][0]["levels"][0]["unknown"] = 1; variants.append(state)
        state = copy.deepcopy(original); state["feedForwards"] = []; variants.append(state)
        for state in variants:
            with self.subTest(state=state), self.assertRaises(ValueError): restore_nap_state(fixture, state)
            self.assertEqual(capture_nap_state(fixture), original)
        self.assertNotIn("_nap_memory_present", fixture.decoder.__dict__)

    def test_merge_prefix_preserves_inactive_state_without_changing_source(self):
        fixture, level = tree(); level.active_experts = (0,); level.reset_count = 3
        source = capture_nap_state(fixture); before = copy.deepcopy(source)
        merged = prefix_nap_states((None, source))
        nested = prefix_nap_states((merged, None))
        path = "decoder.regions.0.decoder.regions.1.decoder.blocks.0.feed_forward"
        self.assertEqual(nested["feedForwards"][0]["modulePath"], path)
        self.assertEqual(nested["feedForwards"][0]["levels"][0]["activeExperts"], [0])
        self.assertEqual(nested["feedForwards"][0]["levels"][0]["resetCount"], 3)
        validate_nap_state(nested, {path: (2,)})
        self.assertEqual(source, before)

    def test_never_nap_tree_has_no_saved_state_or_extra_marker(self):
        fixture = types.SimpleNamespace(decoder=nn.Module())
        self.assertIsNone(capture_nap_state(fixture))
        self.assertIsNone(restore_nap_state(fixture, None))
        self.assertNotIn("_nap_memory_present", fixture.decoder.__dict__)

    def test_ordinary_exclusion_is_exact_receiving_subtree_and_lazy_without_marker(self):
        fixture, level = tree()
        self.assertEqual(ordinary_frozen_nap_modules(fixture.decoder), ())
        fixture.decoder.__dict__["_nap_memory_present"] = True
        modules = ordinary_frozen_nap_modules(fixture.decoder)
        self.assertEqual(set(modules), set(level.modules()))
        self.assertNotIn(fixture.decoder.blocks[0].feed_forward, modules)
        self.assertNotIn(fixture.decoder, modules)
        self.assertTrue(all(expert.a in modules and expert.b in modules for expert in level.experts))


if __name__ == "__main__": unittest.main()
