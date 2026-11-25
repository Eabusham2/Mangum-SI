"""Tiny native token history and actual SQLite escrow; no decoder/model."""
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

PACKAGE = "owned_response_history_fixture"
package = ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
sys.modules[PACKAGE] = package
H = importlib.import_module(PACKAGE + ".generation_history")
O = importlib.import_module(PACKAGE + ".offload")
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")

_DEVICE_SETTINGS = {"version": 1, "allocations": [], "allowStorageSpill": False,
                    "autoIncreaseStorage": False, "storageDirectories": []}


def rows(ledger):
    with ledger._transaction() as db:
        return dict(db.execute("SELECT token,bytes FROM leases WHERE kind='ram'"))


class ResponseHistoryRetirementCases(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), "actual Metal token storage required")
    def test_stop_during_device_admission_preserves_charged_history_retry(self):
        for lost_ack in (False, True):
            with self.subTest(lost_ack=lost_ack), TemporaryDirectory() as directory:
                ledger = L.SharedResourceLedger(Path(directory) / "quota.sqlite")
                policy = O.ResourcePolicy(directory, shared_ledger=ledger, execution_device="mps",
                    shared_resource_owner_id="response-history-fixture", device_resource_settings=_DEVICE_SETTINGS)
                history = H.GenerationHistoryAdmission(SimpleNamespace(resource_policy=policy))
                prompt = torch.tensor([[1]], dtype=torch.long, device="mps")
                frontier = torch.arange(65, dtype=torch.long, device="mps").reshape(1, 65)
                stop, refusal = InterruptedError("original selected-device Stop"), OSError("RAM release acknowledgement refused")
                checks, tokens, attempts = [], [], []
                release = ledger.release

                def admitted(device, size, operation, _host_status):
                    checks.append((device, size, operation))
                    outstanding = rows(ledger)
                    if len(checks) == 1:
                        self.assertEqual(len(outstanding), 1)
                        return
                    original_token = original.lease._lease.token
                    self.assertIn(original_token, outstanding)
                    (token,) = set(outstanding) - {original_token}
                    self.assertEqual(outstanding[token], 3 * 129 * 8 + 256 * 128 + 65536)
                    tokens.append(token)
                    raise stop

                def retire(token):
                    if tokens and tokens[-1] == token:
                        attempts.append(token)
                        if len(attempts) == 1:
                            if lost_ack:
                                release(token)
                            raise refusal
                    return release(token)

                try:
                    with patch.object(policy.device_resources, "require_device", side_effect=admitted), \
                            patch.object(ledger, "release", side_effect=retire):
                        history.ensure_next(prompt, 0, None)
                        history.bind(frontier)
                        original = history.current
                        original_token = original.lease._lease.token
                        with self.assertRaises(InterruptedError) as caught:
                            history.ensure_next(frontier, 64, None)
                        self.assertIs(caught.exception, stop)
                        pending = stop.generation_history_retirement_owner
                        self.assertIs(stop.generation_history_cleanup_error, refusal)
                        (same_token,) = tokens
                        self.assertEqual(pending.lease._lease.token, same_token)
                        self.assertIs(history.current, original)
                        self.assertEqual(history.capacity, 64)
                        self.assertFalse(history.closed)
                        self.assertEqual(checks, [
                            (str(prompt.device), 2 * 65 * 8, "growing response token history device allocation"),
                            (str(frontier.device), 2 * 129 * 8, "growing response token history device allocation")])
                        self.assertEqual(set(rows(ledger)), {original_token} if lost_ack else {original_token, same_token})
                        self.assertEqual(attempts, [same_token])
                        H.retry_generation_history_cleanup()
                        self.assertIsNone(pending.lease)
                        self.assertEqual(set(rows(ledger)), {original_token})
                        self.assertEqual(attempts, [same_token, same_token])
                finally:
                    history.close()
                    prompt = frontier = None
                    stop.__traceback__ = refusal.__traceback__ = None
                    H.retry_generation_history_cleanup()
                self.assertEqual(rows(ledger), {})

    def test_retirement_holder_preparation_precedes_original_ram_admission(self):
        with TemporaryDirectory() as directory:
            ledger = L.SharedResourceLedger(Path(directory) / "quota.sqlite")
            policy = O.ResourcePolicy(directory, shared_ledger=ledger, execution_device="cpu",
                shared_resource_owner_id="response-history-fixture")
            history = H.GenerationHistoryAdmission(SimpleNamespace(resource_policy=policy))
            fault = MemoryError("cannot allocate the response history holder")
            prepared = torch.tensor([[1]], dtype=torch.long)
            try:
                with patch.object(H, "_HistoryPromise", side_effect=fault), \
                        patch.object(policy, "reserve_ram", wraps=policy.reserve_ram) as reserve:
                    with self.assertRaises(MemoryError) as caught:
                        history.ensure_next(prepared, 0, None)
                    self.assertIs(caught.exception, fault)
                    reserve.assert_not_called()
                    self.assertEqual(rows(ledger), {})
                    self.assertIsNone(history.current)
                    self.assertEqual(history.capacity, 0)
            finally:
                history.close()
                # If run as a regression on old source, don't leak test escrow.
                for token in rows(ledger):
                    ledger.release(token)
