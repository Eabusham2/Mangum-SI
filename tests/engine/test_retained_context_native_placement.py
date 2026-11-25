"""Retained placement fallback with an actual selected-drive SQLite owner."""
import unittest
from unittest.mock import patch

import torch

from omni_core import working_attention_paging as W
from tests.engine.test_cold_kv_pair import bits, owned


@unittest.skipUnless(torch.backends.mps.is_available(), "native selected-drive M1 fixture")
class RetainedContextNativePlacementCases(unittest.TestCase):
    def test_unacknowledged_selected_spill_does_not_publish_a_second_host_page(self):
        self.exercise("ack")

    def test_acknowledged_selected_spill_refusal_keeps_original_tier_fallback(self):
        self.exercise("clean")

    def test_selected_spill_original_stop_stays_primary_over_unopened_ack_failure(self):
        self.exercise("stop")

    def exercise(self, fault):
        with owned(device="mps", selected=True, page_tokens=8, length=8, heads=1, width=8) as (pager, ledger, _):
            value = torch.arange(64, dtype=torch.float32).reshape(8, 8)
            size = value.numel() * value.element_size()
            expected = bits((value,))
            pager.resident_budget_bytes = size
            # The local selected drive and RAM admissions are native. An
            # unavailable zero-byte GPU entry only activates tier selection;
            # it never supplies an allocation or a second unified RAM pool.
            pager.configure_retained_context_pools([{"deviceId": "cuda:0", "memoryGroupId": "test:unavailable-device",
                "executionDevice": "cuda:0", "budgetBytes": 0, "computeTiering": {
                    "computeDevice": "mps", "effectiveCopyBytesPerSecond": 1., "hostEffectiveCopyBytesPerSecond": 2.}}])
            pager.scratch_budget_bytes = pager._allocated_spill_bytes
            reserve, release = pager.resource_policy.reserve_ram, ledger.release_unopened_spill
            check = pager._admit_write
            pauses, grants, attempts = [], [], []
            lost = OSError("original unopened selected spill ACK did not arrive")
            stop = InterruptedError("original Stop after issued selected placement")

            def ram(amount, purpose, **options):
                lease = reserve(amount, purpose, **options)
                if purpose == "working activity hot page":
                    grants.append(lease._lease.token)
                    if len(grants) == 1:
                        # Capacity changes only after the genuine host grant.
                        # The selected spill loan is then issued before the
                        # existing pager refuses its full spill pool.
                        pager.resident_budget_bytes = 0
                return lease

            def after_placement(*args, **options):
                if fault == "stop":
                    raise stop
                try:
                    return check(*args, **options)
                except W.NeuralStateResourcePause as error:
                    pauses.append(error)
                    raise

            def acknowledge(token, path):
                attempts.append((token, path))
                # Capacity can recover without acknowledging this old loan.
                pager.resident_budget_bytes = 2 * size
                if fault != "clean" and len(attempts) == 1:
                    raise lost
                return release(token, path)

            existing = set(pager._pages)
            try:
                with (patch.object(pager.resource_policy, "reserve_ram", ram),
                      patch.object(ledger, "release_unopened_spill", acknowledge),
                      patch.object(pager, "_admit_write", after_placement)):
                    if fault == "clean":
                        result = pager.save_page(value, retained_context=True)
                        self.assertEqual(set(pager._pages) - existing, {result})
                        self.assertEqual(bits((pager._pages[result].tensor,)), expected)
                        self.assertEqual(len(grants), 2)
                        self.assertEqual(len(attempts), 1)
                    else:
                        with self.assertRaises(InterruptedError if fault == "stop" else W.NeuralStateResourcePause) as caught:
                            pager.save_page(value, retained_context=True)
                        self.assertIs(caught.exception, stop if fault == "stop" else pauses[0])
                        self.assertIs(caught.exception.retirement_owner, pager)
                        self.assertIs(caught.exception.cleanup_error, lost)
                        self.assertEqual(len(grants), 1)
                        identifier, = set(pager._pages) - existing
                        page = pager._pages[identifier]
                        self.assertTrue(page.retire_unreturned)
                        self.assertEqual(bits((page.tensor,)), expected)
                        failed, = attempts
                        self.assertEqual(page.backing.native_lease.token, failed[0])
                        self.assertFalse(failed[1].exists())
                        with ledger._transaction() as db:
                            self.assertEqual(db.execute("SELECT state FROM leases WHERE token=?", (failed[0],)).fetchone(), ("pending",))
                        pager.release_page(identifier)
                        self.assertEqual(attempts, [failed, failed])
                    with ledger._transaction() as db:
                        self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (attempts[0][0],)).fetchone())
            finally:
                for identifier in tuple(set(pager._pages) - existing):
                    pager.release_page(identifier)
