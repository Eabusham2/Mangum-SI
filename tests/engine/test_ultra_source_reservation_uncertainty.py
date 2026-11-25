"""Real resource-only commit/return uncertainty; never construct a model.

The unknown pending row is deliberately preserved in an owned evidence
ledger. No fixture deletion or direct row removal is reported as recovery.
"""
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from omni_core import model as M, offload as O
from omni_core import ultra_native_brain_host as H
from omni_core import ultra_source_initialization as I
from omni_core.shared_resource_ledger import SharedAllocationLease, SharedResourceLedger
from test_ultra_source_initialization import valid_config


class SourceReservationUncertaintyCases(unittest.TestCase):
    def setUp(self):
        base = Path("/Users/eyadabushama/.codex/evidence")
        self.root = Path(tempfile.mkdtemp(prefix="omni-source-reservation-fate.", dir=base)).resolve()
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        self.owner_id = "source-reservation-fate-" + self.root.name.rsplit(".", 1)[-1]
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", execution_device="cpu",
            shared_resource_owner_id=self.owner_id, shared_storage_pool_bytes=64 * O.MIB,
            shared_ledger=self.ledger)
        self.assertIsNone(self.policy.reading_provider)
        self.config = valid_config()

    def rows(self):
        connection = sqlite3.connect(self.ledger.path.as_uri() + "?mode=ro", uri=True)
        try:
            return {row[0]: tuple(row[1:]) for row in connection.execute(
                "SELECT token,owner,kind,bytes,state,pid,session FROM leases ORDER BY token")}
        finally: connection.close()

    def record(self, value):
        value = {"scope": "resource-only; no host/decoder/factory/model", "ledger": str(self.ledger.path),
            "actor": self.owner_id, "pid": os.getpid(), "sourceGenerationExecuted": False,
            "actualStatfsFreeBytes": os.statvfs(self.root).f_bavail * os.statvfs(self.root).f_frsize,
            "rows": self.rows(), **value}
        # Assertion data only, never source/retirement authority.
        (self.root / "STATUS.json").write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
        print("SOURCE_RESERVATION_FATE " + json.dumps(value, sort_keys=True), flush=True)

    def test_actual_commit_before_wrapper_failure_preserves_unknown_owner_and_only_closes_known_custody(self):
        independent = self.policy.reserve_ram(4096, "separate actual known owner")
        self.addCleanup(independent.release)
        independent_token = independent._lease.token
        proof = I.source_initialization(self.config, self.policy, self.owner_id, self.root / "native-cache")
        observed = {}
        def fail_after_real_commit(inner, operation, status):
            self.assertIs(type(inner), SharedAllocationLease)
            self.assertIs(inner.ledger, self.ledger)
            row = self.rows()[inner.token]
            self.assertEqual(row[:4], (self.owner_id, "ram", 37, "pending"))
            self.assertEqual(operation, "fault after real ledger commit")
            self.assertTrue(status["ramAdmissionVerified"])
            error = OSError("actual ledger committed; policy lease-wrapper construction lost")
            error.retirement_owner = inner
            observed.update(inner=inner, error=error, committedRow=row)
            raise error
        with patch.object(H.UltraNativeBrainHost, "__init__", side_effect=AssertionError("no host")), \
                patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("no decoder")):
            with self.assertRaises(I.UltraSourceReservationUncertain) as failed:
                with proof:
                    metadata_token = proof._lease._lease.token
                    self.assertIn(metadata_token, self.rows())
                    # Instrument ONLY the wrapper construction after the
                    # genuine ledger reserve has committed and returned inner.
                    with patch.object(O, "_PolicyResourceLease", side_effect=fail_after_real_commit):
                        proof.reserve("ram", 37, "fault after real ledger commit")
        inner, operation = observed["inner"], observed["error"]
        self.assertIs(failed.exception.retirement_owner, proof)
        self.assertIs(failed.exception.operation_error, operation)
        self.assertIs(failed.exception.reservation_retirement_owner, inner)
        self.assertIs(proof._reservation_error, operation)
        self.assertIs(proof._reservation_retirement_owner, inner)
        self.assertTrue(proof._revoked)
        self.assertIsNone(proof._pending)
        self.assertIsNone(proof._lease)
        remaining = self.rows()
        self.assertNotIn(metadata_token, remaining)
        self.assertEqual(set(remaining), {independent_token, inner.token})
        self.assertEqual(remaining[inner.token], observed["committedRow"])
        for action in (proof.retry_cleanup, proof.close):
            with self.assertRaises(I.UltraSourceReservationUncertain) as again:
                action()
            self.assertIs(again.exception.operation_error, operation)
            self.assertIs(again.exception.reservation_retirement_owner, inner)
            self.assertEqual(self.rows(), remaining)
        with self.assertRaises(I.UltraSourceInitializationError): proof.reserve("ram", 1, "no new uncertain grant")
        self.assertEqual(self.rows(), remaining)
        # Only this independently known actual owner releases its own row.
        # The uncertain row is NOT released/deleted or claimed settled.
        independent.release()
        self.assertEqual(self.rows(), {inner.token: observed["committedRow"]})
        self.record({"case": "actual-commit-before-wrapper-failure", "status": "uncertainty-retained",
            "knownMetadataClosed": True, "independentOwnerClosed": True, "unknownReservationToken": inner.token,
            "unknownReservationBytes": 37, "unknownOwnerRetained": True, "cleanupClaimsSettled": False,
            "manualUnknownRowDeletion": False, "originalError": str(operation)})

    def test_actual_registered_zero_ram_ceiling_is_recoverable_pre_admission_not_uncertainty(self):
        self.ledger.register_owner(self.owner_id, 64 * O.MIB, ram_budget_bytes=0)
        proof = I.source_initialization(self.config, self.policy, self.owner_id, self.root / "native-cache")
        with patch.object(H.UltraNativeBrainHost, "__init__", side_effect=AssertionError("no host")), \
                patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("no decoder")):
            with self.assertRaises(O.NeuralStateResourcePause) as denied:
                with proof: self.fail("a real zero RAM ceiling cannot admit source metadata")
        self.assertNotIsInstance(denied.exception, I.UltraSourceReservationUncertain)
        self.assertIsNone(proof._reservation_error)
        self.assertIsNone(proof._reservation_retirement_owner)
        self.assertIsNone(proof._pending)
        self.assertIsNone(proof._lease)
        self.assertEqual(self.rows(), {})
        proof.retry_cleanup(); proof.close()
        self.assertEqual(self.rows(), {})
        self.record({"case": "actual-zero-ceiling-before-admission", "status": "recoverable-pause",
            "falseUncertainty": False, "outstandingRows": 0, "pause": str(denied.exception)})
