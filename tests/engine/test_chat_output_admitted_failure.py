"""Admitted-but-uncommitted failure custody on a real tiny CPU cursor.

The existing fixture controls Main identity and resource readings. No brain
constructor, sampler, finalizer body, checkpoint CAS or desktop proof is used.
The real permit, cursor state transition, policy and SQLite leases are used.
"""
import importlib
import unittest

import test_chat_output_ram as fixture

O, P = fixture.O, fixture.P

READ = importlib.import_module("omni_core.chat_finalization_tensor_reader")


class AdmittedFinalizationFailureCases(unittest.TestCase):
    def setUp(self):
        self.actual = fixture.ChatOutputRamCases(
            methodName="test_actual_policy_increase_preserves_same_source_manager_reader_config_and_every_native_token")
        self.actual.setUp()
        self.addCleanup(self.actual.doCleanups)
        self.scope, self.cursor = self.actual.scope, self.actual.cursor
        self.permit = self.scope.permit

    def admit(self):
        self.permit.admit()
        self.actual.leases.append(self.permit.lease)  # Explicit fixture teardown, not a runtime receipt.
        self.assertIsNotNone(self.permit.lease)
        self.assertFalse(self.permit.allocated)
        return self.actual.tokens()

    def require_retained_unqualified(self, cause, tokens):
        retained = O.chat_output_retained_finalization_pending(self.scope, cause)
        self.assertIs(type(retained), READ.FinalizationReadNotQualified)
        self.assertIs(retained.retirement_owner, self.scope)
        self.assertIs(retained.operation_error, cause)
        self.assertIn(str(cause), str(retained))
        self.assertFalse(retained.data["sourcePreserved"])
        self.assertTrue(retained.data["originalOwnerRetained"])
        self.assertFalse(retained.data["committed"])
        self.assertNotIn("delivery", retained.data)
        self.assertTrue(self.scope.retirement_required)
        self.assertIsNone(self.scope.result)
        self.assertIsNone(self.scope.custodian)
        self.scope.leave()
        self.assertTrue(self.scope.active)
        self.assertIs(self.actual.brain.__dict__[O._REQUEST_SLOT], self.scope)
        self.assertIs(self.scope.permit, self.permit)
        self.assertEqual(self.actual.tokens(), tokens)

    def test_failed_cursor_after_real_admission_retains_original_error_not_a_retry_grant(self):
        tokens = self.admit()
        failure = P.NeuralStateResourcePause("controlled save paused at selected RAM ceiling", {"paused": True})
        with self.assertRaises(P.NeuralStateResourcePause):
            with self.cursor.finishing(self.actual.brain, self.actual.context):
                raise failure
        self.assertEqual(self.cursor._state, "failed")
        self.require_retained_unqualified(failure, tokens)
        with self.assertRaisesRegex(RuntimeError, "actual source recovery"):
            self.cursor.require(self.actual.brain, self.actual.context)

    def test_changed_admitted_source_cannot_be_reported_preserved(self):
        tokens = self.admit()
        self.actual.context["generated"].add_(1)
        failure = OSError("controlled failure after admitted source drift")
        self.require_retained_unqualified(failure, tokens)

    def test_intact_admitted_pending_cursor_keeps_same_lease_without_new_reservation(self):
        tokens = self.admit()
        retained = O.chat_output_retained_finalization_pending(self.scope, OSError("before finisher entry"))
        self.assertIs(type(retained), O.ChatOutputMaterializationPending)
        self.assertIs(retained.permit, self.permit)
        self.assertIs(retained.finalization_cursor, self.cursor)
        self.assertTrue(retained.data["sourcePreserved"])
        self.assertFalse(self.scope.retirement_required)
        self.assertEqual(self.actual.tokens(), tokens)
        self.assertIs(self.cursor.require_prepared_source_integrity(), self.cursor)


if __name__ == "__main__":
    unittest.main()
