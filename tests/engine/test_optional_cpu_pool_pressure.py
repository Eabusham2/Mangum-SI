"""Actual admission retry body with metadata-only helpers; no Torch/brain."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
TREE = ast.parse((ROOT / "engine/omni_core/offload.py").read_text())
POLICY = next(node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == "ResourcePolicy")
METHOD = next(node for node in POLICY.body if isinstance(node, ast.FunctionDef) and node.name == "reserve_ram")


class Pause(RuntimeError):
    def __init__(self, message, status): super().__init__(message); self.status = status


class Lease:
    def __init__(self, lease, operation, status): self.lease, self.operation, self.status = lease, operation, status


class PressureHookCases(unittest.TestCase):
    def fixture(self, *, loaded=True, release=True, pressure=True, ledger_refusals=0):
        package, owner, status_calls, reserve_calls, reclaims = "inert_cpu_pressure", SimpleNamespace(), [], [], []
        pending = [pressure]
        def status(**arguments):
            status_calls.append(arguments)
            return {"memoryPressure": pending[0], "systemRamBudgetBytes": 1000,
                "admissionResidentMemoryBytes": 100, "ramAdmissionVerified": True,
                "separateOwnerMemoryAccounting": False}
        marker = object()
        def reserve(*args, **kwargs):
            reserve_calls.append((args, kwargs))
            if len(reserve_calls) <= ledger_refusals: raise Pause("inert ledger refusal", {})
            return marker
        def reclaim(policy):
            self.assertIs(policy, owner); reclaims.append(policy)
            if release: pending[0] = False
            return release
        modules = {package + ".cooperative_projection": SimpleNamespace(reclaim_optional_cpu_row_workers=reclaim)} if loaded else {}
        namespace = {"__package__": package, "sys": SimpleNamespace(modules=modules),
            "NeuralStateResourcePause": Pause, "SharedQuotaPause": Pause, "_PolicyResourceLease": Lease}
        exec(compile(ast.Module(body=[METHOD], type_ignores=[]), "actual-reserve-ram-body", "exec"), namespace)
        owner.status, owner.shared_resource_owner_id = status, "inert-owned-policy"
        owner._observed_memory_epoch = lambda _status: 7
        owner.shared_ledger = SimpleNamespace(reserve=reserve)
        return owner, namespace["reserve_ram"], status_calls, reserve_calls, reclaims, marker

    def test_loaded_helper_can_retire_idle_optional_stacks_before_one_fresh_sample(self):
        owner, reserve, statuses, ledger, reclaims, marker = self.fixture()
        result = reserve(owner, 16, "ordinary required allocation")
        self.assertIs(result.lease, marker)
        self.assertEqual((len(statuses), len(ledger), len(reclaims)), (2, 1, 1))
        self.assertTrue(all(value == {"estimated_ram_bytes": 16, "fresh_memory_sample": True} for value in statuses))
        self.assertEqual(result.operation, "ordinary required allocation")

    def test_missing_active_or_unacknowledged_helper_keeps_original_pause(self):
        for loaded, release in ((False, False), (True, False)):
            owner, reserve, statuses, ledger, reclaims, _marker = self.fixture(loaded=loaded, release=release)
            with self.assertRaises(Pause): reserve(owner, 16)
            self.assertEqual((len(statuses), len(ledger), len(reclaims)), (1, 0, int(loaded)))

    def test_ledger_refusal_unwinds_then_retirement_allows_only_one_retry(self):
        for refused, succeeds in ((1, True), (2, False)):
            owner, reserve, statuses, ledger, reclaims, marker = self.fixture(pressure=False, ledger_refusals=refused)
            if succeeds: self.assertIs(reserve(owner, 16).lease, marker)
            else:
                with self.assertRaises(Pause): reserve(owner, 16)
            self.assertEqual((len(statuses), len(ledger), len(reclaims)), (2, 2, 1))


if __name__ == "__main__": unittest.main()
