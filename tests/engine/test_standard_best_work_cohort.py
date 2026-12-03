"""Tiny real CPU mode/readback lifetimes, never a brain/model constructor."""
import ast
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch
from types import ModuleType, SimpleNamespace

import torch
import torch.utils._python_dispatch as dispatch

# Import only definition modules. The public package initializer imports the
# full Brain and its optional app dependencies, which this test never needs.
if "omni_core" not in sys.modules:
    package = ModuleType("omni_core")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
    sys.modules["omni_core"] = package

from omni_core.best_work_parallel import _join_forward_lanes
from omni_core.standard_best_work_cohort import (standard_mode_cohort, current_standard_source_lane,
    StandardTransferJoin, StandardCohortUnavailable)
from omni_core.standard_regional_tensor_read import StandardRegionalTensorReader, standard_source_read_fence


class Lease:
    def __init__(self, policy): self.policy, self.closed = policy, False; policy.live += 1
    def mark_allocated(self, _size): pass
    def release(self):
        if not self.closed: self.closed = True; self.policy.live -= 1


class Policy:
    def __init__(self): self.live = 0
    def reserve_ram(self, _size, _purpose): return Lease(self)


class StandardModeCohortTests(unittest.TestCase):
    def test_offhome_retained_pool_joins_real_transport_envelopes_and_grant_identity(self):
        grant = {"device_id": "cuda:fixture-physical", "memory_group_id": "cuda:fixture-physical",
            "epoch": 7, "selection_sha256": "selection"}
        budget = {"deviceId": grant["device_id"], "memoryGroupId": grant["memory_group_id"],
            "executionDevice": "cuda:2", "enabled": True, "capacityMeasured": True,
            "allocatorMeasurementVerified": True, "retainedStorageSupported": True}
        allocations, drains = [], []
        policy = SimpleNamespace(shared_resource_owner_id="fixture",
            shared_ledger=SimpleNamespace(device_grant=lambda _owner, _device: grant),
            device_budget=lambda _device, fresh: budget,
            require_device=lambda device, size, _purpose: allocations.append((device, size)))
        brain = SimpleNamespace(device="cpu", resource_policy=policy,
            working_attention_pager=SimpleNamespace(_retained_context_pools=(
                {"deviceId": grant["device_id"], "memoryGroupId": grant["memory_group_id"],
                 "executionDevice": "cuda:2", "pageBytes": 8192},)))
        joined = StandardTransferJoin(brain)
        self.assertEqual(joined.devices, ("cuda:2",))
        joined.admit(3, 4096)
        self.assertEqual(allocations, [("cuda:2", 3 * 8192)])
        with patch("omni_core.standard_best_work_cohort._synchronize", drains.append):
            joined.drain(); joined.drain()
        self.assertEqual(drains, ["cuda:2", "cuda:2"])
        grant["epoch"] += 1
        with self.assertRaises(StandardCohortUnavailable): joined.validate()

    def test_nested_fences_and_distinct_byte_workspaces_retire_before_delivery(self):
        policy = Policy()
        original = StandardRegionalTensorReader.allocate(policy)
        value = torch.arange(8, dtype=torch.int64).reshape(2, 4)
        expected, columns = original.digest(value), original.column_digests(value)
        barrier = threading.Barrier(2)
        workspaces, contexts = {}, []
        before = tuple(getattr(dispatch, name) for name in ("_is_in_torch_dispatch_mode",
            "_is_in_non_infra_torch_dispatch_mode", "_is_in_any_mode_without_ignore_compile_internals"))
        cohort = standard_mode_cohort(2, policy)
        def task(stopped, lane):
            with cohort.worker(lane, stopped, lambda: None):
                mode = current_standard_source_lane()
                contexts.append(mode)
                with standard_source_read_fence((value,)):
                    workspaces[lane] = mode.reader(original).buffer
                    barrier.wait(timeout=2)
                    self.assertEqual(original.digest(value), expected)
                    self.assertEqual(original.column_digests(value), columns)
                    with standard_source_read_fence((value,)):
                        with self.assertRaisesRegex(RuntimeError, "read-only"):
                            value.add_(1)
                    self.assertIs(current_standard_source_lane(), mode)
            return lane
        try:
            result, peak = _join_forward_lanes((task, task), width=2, cancelled=lambda: False, native_cohort=cohort)
            self.assertEqual((result, peak), ([0, 1], 2))
            self.assertIsNot(workspaces[0], workspaces[1])
            self.assertIsNot(workspaces[0], original.buffer)
            self.assertTrue(all(not mode.readers and mode.thread is None for mode in contexts))
            self.assertEqual(policy.live, 1)
            self.assertIsNone(current_standard_source_lane())
            self.assertEqual(tuple(getattr(dispatch, name) for name in ("_is_in_torch_dispatch_mode",
                "_is_in_non_infra_torch_dispatch_mode", "_is_in_any_mode_without_ignore_compile_internals")), before)
            self.assertEqual(original.digest(value), expected)
        finally:
            original.close()
        self.assertEqual(policy.live, 0)

    def test_source_reader_uses_only_cohort_aware_fences(self):
        source = (Path(__file__).resolve().parents[2] / "engine/omni_core/standard_regional_tensor_read.py").read_text()
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "_ReadOnly"]
        self.assertEqual(len(calls), 1)  # The unscoped serial branch only.


if __name__ == "__main__":
    unittest.main()
