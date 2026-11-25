"""Pure RCC byte rules only; no neural import, device probe or model."""
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "demand_allocation.py"
spec = importlib.util.spec_from_file_location("omni_demand_allocation_data", PATH)
DATA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DATA)


def rule(**changes):
    values = dict(current_ceiling_bytes=1000, capacity_bytes=2000,
                  authorized_maximum_bytes=2000, required_bytes=900,
                  enabled=True, auto_increase=True)
    values.update(changes)
    return DATA.demand_allocation_increase(**values)


class DemandAllocationTests(unittest.TestCase):
    def test_exact_ninety_percent_adds_operating_headroom(self):
        actual = rule()
        self.assertEqual(actual["ceilingBytes"], 1020)
        self.assertEqual(actual["effectivePercent"], 51)
        self.assertEqual(actual["recommendedCeilingBytes"], 1001)
        self.assertTrue(actual["fitsSelectedMargin"])
        self.assertTrue(actual["raised"])
        self.assertFalse(actual["preferencesMutated"])

    def test_below_threshold_and_locked_manual_selection_do_not_grow(self):
        self.assertEqual(rule(required_bytes=899)["ceilingBytes"], 1000)
        actual = rule(auto_increase=False)
        self.assertEqual(actual["ceilingBytes"], 1000)
        self.assertFalse(actual["raised"])
        self.assertFalse(actual["fitsSelectedMargin"])

    def test_no_invented_authority_beyond_current_reviewed_grant(self):
        actual = rule(authorized_maximum_bytes=1000)
        self.assertEqual(actual["ceilingBytes"], 1000)
        self.assertTrue(actual["requiresReviewedGrant"])
        self.assertFalse(actual["fitsSelectedMargin"])

    def test_capacity_exhaustion_remains_a_real_refusal(self):
        actual = rule(capacity_bytes=1000, authorized_maximum_bytes=3000, required_bytes=950)
        self.assertEqual(actual["ceilingBytes"], 1000)
        self.assertTrue(actual["capacityInsufficient"])
        self.assertFalse(actual["fitsSelectedMargin"])

    def test_disabled_device_and_zero_demand_do_not_create_a_ceiling(self):
        self.assertEqual(rule(enabled=False)["ceilingBytes"], 0)
        self.assertFalse(rule(enabled=False)["raised"])
        self.assertEqual(rule(current_ceiling_bytes=0, required_bytes=0)["ceilingBytes"], 0)

    def test_occupied_drive_does_not_shrink_remembered_selection(self):
        actual = rule(capacity_bytes=500, authorized_maximum_bytes=1000, required_bytes=800)
        self.assertEqual(actual["ceilingBytes"], 1000)
        self.assertIsNone(actual["effectivePercent"])
        self.assertFalse(actual["raised"])

    def test_lowered_reviewed_grant_clamps_operations_without_resizing_state(self):
        actual = rule(authorized_maximum_bytes=500, required_bytes=600)
        self.assertEqual(actual["ceilingBytes"], 500)
        self.assertTrue(actual["grantBelowRememberedSelection"])
        self.assertFalse(actual["fitsSelectedMargin"])
        self.assertFalse(actual["preferencesMutated"])

    def test_non_divisible_capacity_rounds_up_not_below_target(self):
        actual = rule(current_ceiling_bytes=40, capacity_bytes=103,
                      authorized_maximum_bytes=103, required_bytes=44)
        self.assertGreater(actual["ceilingBytes"] * 9, 44 * 10)
        self.assertLessEqual(actual["ceilingBytes"], 103)

    def test_safe_integer_limits_stay_exact_and_report_unrepresentable_recommendation(self):
        actual = rule(current_ceiling_bytes=DATA.MAX_SAFE, capacity_bytes=DATA.MAX_SAFE,
                      authorized_maximum_bytes=DATA.MAX_SAFE, required_bytes=DATA.MAX_SAFE)
        self.assertEqual(actual["ceilingBytes"], DATA.MAX_SAFE)
        self.assertIsNone(actual["recommendedCeilingBytes"])
        self.assertTrue(actual["recommendedCeilingExceedsSafeInteger"])
        for invalid in (True, -1, 1.5, DATA.MAX_SAFE + 1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rule(required_bytes=invalid)


if __name__ == "__main__":
    unittest.main()
