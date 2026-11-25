"""NEW constructor-free disk arithmetic over actual ResourcePolicy method ASTs.

No engine package import, ResourcePolicy constructor, Brain, Source, model or
storage lease is created. Scalar readings here are test DATA, not live grants.
"""
import ast
import copy
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
GIB, MIB = 1024 ** 3, 1024 ** 2
SOURCE = ROOT / "engine/omni_core/offload.py"
TREE = ast.parse(SOURCE.read_text())
POLICY = next(node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == "ResourcePolicy")
METHODS = {node.name: node for node in POLICY.body if isinstance(node, ast.FunctionDef)}
STATIC = {"_adaptive_ram_reserve", "_adaptive_disk_reserve", "_adaptive_system_ram_share",
    "_admission_resident_memory", "_global_admission_resident_memory"}
BOUND = {"_system_ram_envelope", "status", "training_plan", "require_disk"}


def policy_arithmetic(*, free, reserve=0, total=128 * GIB):
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    nodes.extend(copy.deepcopy(node) for node in TREE.body if isinstance(node, ast.ClassDef)
        and node.name in {"ResourceReading", "NeuralStateResourcePause"})
    for name in sorted(STATIC | BOUND):
        node = copy.deepcopy(METHODS[name])
        node.decorator_list = []
        nodes.append(node)
    namespace = {"__name__": __name__, "__package__": "constructor_free_disk_arithmetic",
        "dataclass": dataclass, "math": math, "sys": sys, "os": os, "GIB": GIB, "MIB": MIB,
        "MIN_TRAINING_WINDOW_TOKENS": 64, "SEQUENTIAL_SCRATCH_CHUNK_BYTES": 8 * MIB}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(SOURCE), "exec"), namespace)
    reading = namespace["ResourceReading"](total_memory_bytes=8 * GIB,
        available_memory_bytes=7 * GIB, process_memory_bytes=128 * MIB,
        disk_total_bytes=total, disk_free_bytes=free)
    data = SimpleNamespace(configured_disk_reserve=reserve, configured_ram_reserve=0,
        configured_system_ram_share_percent=100., hardware_tier="personal", storage_bytes_per_second=0,
        _shared_ledger_instance=None, reading_provider=True, device_resources=None, execution_device=None,
        readings=lambda **_kwargs: reading)
    for name in STATIC:
        setattr(data, name, namespace[name])
    for name in BOUND:
        setattr(data, name, MethodType(namespace[name], data))
    return data, namespace["NeuralStateResourcePause"]


class NoForcedDiskReserveTests(unittest.TestCase):
    def setUp(self):
        # Pure arithmetic never opens the app's real shared-ledger database.
        isolated = patch.dict(os.environ, {}, clear=True)
        isolated.start()
        self.addCleanup(isolated.stop)

    def test_measured_free_bytes_not_a_fixed_or_percentage_watermark(self):
        for total in (0, 4 * GIB, 512 * GIB):
            data, paused = policy_arithmetic(free=64, total=total)
            self.assertEqual(data._adaptive_disk_reserve(total), 0)
            status = data.require_disk(64, "exact fit")
            self.assertEqual(status["projectedDiskFreeBytes"], 0)
            for key in ("diskReserveBytes", "mandatoryFreeDiskBytes", "desktopRecommendedFreeDiskBytes"):
                self.assertEqual(status[key], 0)
            self.assertFalse(status["paused"])
            with self.assertRaises(paused):
                data.require_disk(65, "one byte too large")
        data, paused = policy_arithmetic(free=0)
        self.assertFalse(data.require_disk(0, "no disk write")["diskPressure"])
        with self.assertRaises(paused):
            data.require_disk(1, "cannot write beyond actual free space")

    def test_explicit_reserve_is_honored_including_exact_fit(self):
        for reserve in (7, 20 * GIB):
            data, paused = policy_arithmetic(free=reserve + 4, reserve=reserve)
            status = data.require_disk(4, "fits alongside explicit reserve")
            self.assertEqual(status["diskReserveBytes"], reserve)
            self.assertEqual(status["projectedDiskFreeBytes"], reserve)
            self.assertFalse(status["diskPressure"])
            with self.assertRaises(paused):
                data.require_disk(5, "would cross explicit reserve")

    def test_training_scratch_uses_the_same_explicit_reserve(self):
        for reserve in (0, 1):
            data, _ = policy_arithmetic(free=64 * MIB, reserve=reserve)
            plan = data.training_plan(max_window_tokens=16, requested_batch_size=1,
                requested_gradient_accumulation=1, trainable_parameter_bytes=0,
                activation_bytes_per_token=1024)
            self.assertEqual(plan["scratch"]["budgetBytes"], 64 * MIB - reserve)
            self.assertEqual(plan["scratch"]["available"], reserve == 0)
            self.assertFalse(plan["pauseBeforeStep"])

    def test_external_default_and_existing_spill_guards_remain_explicit(self):
        config = ast.parse((ROOT / "engine/omni_core/config.py").read_text())
        settings = next(node for node in config.body if isinstance(node, ast.ClassDef) and node.name == "OmniConfig")
        field = next(node for node in settings.body if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name) and node.target.id == "disk_reserve_bytes")
        self.assertEqual(ast.literal_eval(field.value), 0)
        values = [value for node in ast.walk(settings) if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value == "disk_reserve_bytes"]
        self.assertEqual(len(values), 1)
        expression = compile(ast.Expression(body=copy.deepcopy(values[0])), "actual-config-disk-reserve", "eval")
        for raw, expected in (({}, 0), ({"diskReserveBytes": 37}, 37), ({"diskReserveBytes": 20 * GIB}, 20 * GIB)):
            self.assertEqual(eval(expression, {}, {"raw": raw}), expected)
        first = METHODS["reserve_spill"].body[0]
        self.assertIsInstance(first, ast.Assign)
        self.assertEqual(ast.unparse(first.value), "self.require_disk(estimated_bytes, operation)")
        self.assertTrue(any(isinstance(node, ast.Call) and ast.unparse(node.func) == "ledger.reserve"
            for node in ast.walk(METHODS["reserve_spill"])))


class AdditionalDiskFallbackTests(unittest.TestCase):
    @staticmethod
    def expression(node, values):
        return eval(compile(ast.Expression(body=copy.deepcopy(node)), "actual-disk-guard", "eval"), {}, values)

    def test_storage_probe_fallback_keeps_actual_byte_fit_and_explicit_reserve(self):
        tree = ast.parse((ROOT / "engine/omni_core/device_topology.py").read_text())
        measure = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_measure")
        reserve = next(node.value for node in ast.walk(measure) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "reserve" for target in node.targets)
            and isinstance(node.value, ast.IfExp))
        guard = next(node.test for node in ast.walk(measure) if isinstance(node, ast.If)
            and ast.unparse(node.test) == "usage.free - count < reserve")
        for configured in (None, 7):
            policy = None if configured is None else SimpleNamespace(configured_disk_reserve=configured,
                _adaptive_disk_reserve=lambda _total: 0)
            floor = self.expression(reserve, {"policy": policy, "usage": SimpleNamespace(total=4 * GIB)})
            self.assertEqual(floor, configured or 0)
            for free, expected in ((9 + floor, False), (8 + floor, True)):
                self.assertEqual(self.expression(guard, {"usage": SimpleNamespace(free=free), "count": 9,
                    "reserve": floor}), expected)

    def test_inspection_cache_fallback_requires_complete_payload_fit(self):
        tree = ast.parse((ROOT / "engine/omni_core/substrate_inspection.py").read_text())
        reserve = next(node.value for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "INSPECTION_DISK_RESERVE_BYTES" for target in node.targets))
        self.assertEqual(ast.literal_eval(reserve), 0)
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "ensure_adjacency_index")
        guard = next(node.test for node in ast.walk(function) if isinstance(node, ast.If)
            and ast.unparse(node.test) == "available - len(payload) >= INSPECTION_DISK_RESERVE_BYTES")
        self.assertTrue(self.expression(guard, {"available": 9, "payload": b"x" * 9,
            "INSPECTION_DISK_RESERVE_BYTES": 0}))
        self.assertFalse(self.expression(guard, {"available": 9, "payload": b"x" * 10,
            "INSPECTION_DISK_RESERVE_BYTES": 0}))

    def test_sparse_destination_keeps_double_write_and_actual_policy_field(self):
        tree = ast.parse((ROOT / "engine/worker_sparse_transfer.py").read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "WorkerSparseTransfer")
        scope = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "_sparse_scope")
        floor = next(node.value for node in ast.walk(scope) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "floor" for target in node.targets))
        guard = next(node.test for node in ast.walk(scope) if isinstance(node, ast.If)
            and ast.unparse(node.test) == "shutil.disk_usage(storage).free - size * 2 < floor")
        # Supply only measured-free DATA to the original arithmetic expression;
        # no hardware probe, sparse owner or storage path is opened by this test.
        arithmetic = copy.deepcopy(guard)
        arithmetic.left.left = ast.copy_location(ast.Name(id="available", ctx=ast.Load()), arithmetic.left.left)
        for configured in (0, 7, 20 * GIB):
            selected = self.expression(floor, {"policy": SimpleNamespace(configured_disk_reserve=configured)})
            self.assertEqual(selected, configured)
            for free, expected in ((18 + selected, False), (17 + selected, True)):
                self.assertEqual(self.expression(arithmetic, {"available": free, "size": 9, "floor": selected}), expected)
        self.assertTrue(any(isinstance(node, ast.Call) and ast.unparse(node) == "policy.require_disk(size * 2, label)"
            for node in ast.walk(scope)))


if __name__ == "__main__":
    unittest.main()
