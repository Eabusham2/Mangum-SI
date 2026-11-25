"""Actual immutable pool cache reclaim; no model, device or corpus."""
from __future__ import annotations

import unittest

from .test_ultra_torch_cortex import UltraTorchCortexTests as _Fixture, P, T


class UltraPoolCacheBudgetTests(unittest.TestCase):
    setUp = _Fixture.setUp
    cleanup = _Fixture.cleanup

    def matrix(self):
        value = P.UltraPagedConnectionMatrix.from_values(self.pool, 4, 16,
            (index % 3 - 1 for index in range(64)), (index % 26 + 1 for index in range(64)))
        self.readers.append(value)
        for row in range(4):
            for column in range(16): value.contact(row, column)
        self.assertGreater(self.pool.cached_bytes, 0)
        return value

    def test_rebudget_releases_real_cache_without_retiring_any_canonical_reader(self):
        matrix = self.matrix()
        before = matrix.contact(1, 7)
        pins = self.pool.pinned_readers
        result = self.pool.set_cache_budget(0)
        self.assertTrue(result["targetReached"])
        self.assertEqual(result["remainingBytes"], 0)
        self.assertGreater(result["freedBytes"], 0)
        self.assertEqual(self.pool.pinned_readers, pins)
        self.assertEqual(matrix.contact(1, 7), before)
        self.assertEqual(self.pool.cached_bytes, 0)

    def test_live_borrow_blocks_lower_ceiling_until_exact_borrow_ends(self):
        matrix = self.matrix()
        page = matrix._streams["signs"].pages[0]
        with self.pool.borrow(page):
            result = self.pool.set_cache_budget(0)
            self.assertFalse(result["targetReached"])
            self.assertGreater(result["remainingBytes"], 0)
            self.assertEqual(result["budgetBytes"], 96)
        result = self.pool.set_cache_budget(0)
        self.assertTrue(result["targetReached"])

    def test_release_failure_retains_cached_payload_charge_and_old_ceiling(self):
        matrix = self.matrix()
        self.ledger.release_failure = "bounded packed page read"
        before = self.pool.cached_bytes
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            self.pool.set_cache_budget(0)
        self.assertFalse(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, self.pool)
        self.assertEqual(self.pool.cache_bytes, 96)
        self.assertEqual(self.pool.cached_bytes, before)
        self.assertTrue(self.pool._retired_cache[0].data)
        self.ledger.release_failure = None
        self.pool.retry_cleanup()
        self.pool.set_cache_budget(0)
        self.assertEqual(matrix.contact(0, 0).strength, 1)

    def test_cancellation_is_between_cache_pages_and_cannot_inherit_mutation(self):
        matrix = self.matrix()
        errors = []
        def cancelled():
            try:
                with self.pool.transaction(): pass
            except RuntimeError: errors.append(1)
            return True
        before = self.pool.cached_bytes
        with self.assertRaises(InterruptedError): self.pool.set_cache_budget(0, cancelled=cancelled)
        self.assertTrue(errors)
        self.assertEqual(self.pool.cached_bytes, before)
        self.assertEqual(self.pool.cache_bytes, 96)
        self.assertEqual(matrix.contact(0, 0).strength, 1)


del _Fixture

if __name__ == "__main__": unittest.main()
