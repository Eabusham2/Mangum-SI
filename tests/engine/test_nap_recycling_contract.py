"""Constructor-free temporary-capacity lifecycle checks; no brain or learning."""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


PACKAGE = "_omni_nap_recycle_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
sys.modules[PACKAGE] = package
R = importlib.import_module(PACKAGE + ".nap_recycling")
P = importlib.import_module(PACKAGE + ".nap_evolution_proof")


class Level:
    def __init__(self):
        self.active_experts = (0, 1, 2)
        self.temporary_experts = (2,)
        self.reset_count = 0
        self.experts = [types.SimpleNamespace(a=object(), b=object()) for _ in range(3)]
        self.routes = [object() for _ in range(3)]

    def active_indices(self): return self.active_experts
    def temporary_indices(self): return self.temporary_experts


class NapRecyclingContractTests(unittest.TestCase):
    def capacity(self):
        level = Level()
        decoder = types.SimpleNamespace(blocks=[types.SimpleNamespace(feed_forward=types.SimpleNamespace(nap_levels=[level]))])
        capacity = object.__new__(R.NapTemporaryCapacity)
        capacity.brain, capacity.cancelled, capacity.generator = object(), None, None
        capacity.slots = [(decoder, 0, 0, 2, "basic", level, "decoder.blocks.0.feed_forward.nap_levels.0")]
        capacity.masked = capacity.recycled = capacity.transferred = False
        return capacity, level

    def test_transfer_precedes_reset_and_only_owned_sender_is_masked(self):
        capacity, level = self.capacity()
        calls = []
        def reset(_brain, _decoder, _ffn, _index, expert, _family, _generator, *, activate):
            self.assertEqual(expert, 2); self.assertFalse(activate)
            self.assertTrue(capacity.transferred)
            self.assertEqual(level.active_indices(), (0, 1))
            calls.append(expert)
            return {"record": {"expert": expert}}
        with patch.object(R, "_reset", reset):
            with self.assertRaises(RuntimeError): capacity.recycle()
            with capacity.prospective_student():
                self.assertEqual(level.active_indices(), (0, 1))
                with self.assertRaises(RuntimeError): capacity.recycle()
                self.assertEqual(calls, [])
                capacity.transfer_completed()
                result = capacity.recycle()
            self.assertEqual(level.active_indices(), (0, 1))
            self.assertEqual(calls, [2]); self.assertTrue(result["capacityRetainedForReuse"])
            self.assertFalse(result["extraRetentionGate"])

    def test_failed_transfer_restores_mask_without_reset(self):
        capacity, level = self.capacity()
        with patch.object(R, "_reset", side_effect=AssertionError("failed transfer cannot reset")):
            with self.assertRaisesRegex(ValueError, "injected transfer failure"):
                with capacity.prospective_student(): raise ValueError("injected transfer failure")
        self.assertEqual(level.active_indices(), (0, 1, 2)); self.assertFalse(capacity.recycled)

    def test_inactive_legacy_expert_is_not_owned_by_a_level_reset_counter(self):
        capacity, level = self.capacity()
        level.active_experts, level.reset_count = (0, 2), 100
        decoder = capacity.slots[0][0]
        with self.assertRaisesRegex(ValueError, "unowned"):
            R._reset(capacity.brain, decoder, 0, 0, 1, "basic", None, activate=True)
        self.assertEqual(level.active_indices(), (0, 2))
        self.assertEqual(level.temporary_indices(), (2,))

    def test_proof_rejects_permanent_base_and_preexisting_active_sender(self):
        path = "decoder.blocks.0.feed_forward"
        def geometry(active):
            return {"family": "basic", "legacyNapState": {"feedForwards": [
                {"modulePath": path, "levels": [{"activeExperts": active, "resetCount": 1,
                    "observedTokens": 0, "lastUpdateTokens": 0}]}]}}
        for expert in (0, 1):
            receipt = {"completed": True, "temporaryExpertsReset": 1,
                "records": [{"modulePath": path + ".nap_levels.0", "expert": expert,
                    "format": "omni-basic-nap-reset", "active": False, "fpWeightMaster": False}],
                "permanentBaseReset": False, "existingActiveExpertsReset": False,
                "capacityRetainedForReuse": True, "extraRetentionGate": False}
            with self.subTest(expert=expert), self.assertRaises(ValueError):
                P._recycling({"recycling": receipt}, geometry([0, 1]), geometry([0]))


if __name__ == "__main__": unittest.main()
