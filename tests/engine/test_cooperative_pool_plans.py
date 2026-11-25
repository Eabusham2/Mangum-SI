"""Inert mixed-pool scheduling and exact CPU math; no SDKs or brains run."""
import ast
import itertools
import importlib
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from tests.engine.test_cooperative_projection import C, N, PACKAGE, FakeRunner, fixture, packed_forward_i8, policy_fixture


class CooperativePoolPlans(unittest.TestCase):
    names = ("cuda:0", "mps", "xpu:0", "npu:0", "tpu:0", "lpu:0", "graphnpu:intel:0")

    def setup_pool(self, names=None):
        names = self.names if names is None else names
        policy, owner, _ = policy_fixture()
        rows = []
        for index, name in enumerate(names):
            backend = "npu" if name.startswith("graphnpu:") else name.split(":", 1)[0]
            rows.append({"id": f"physical:opaque-{index}", "backend": backend, "executionDevice": name,
                "kind": "gpu" if backend in {"cuda", "mps", "xpu"} else backend,
                "memoryGroupId": f"physical:memory-{index}", "unifiedMemory": False, "totalBytes": 1 << 30,
                **({"projectionOnly": True} if name.startswith("graphnpu:") else {})})
        policy.device_resources.topology.return_value = {"devices": rows}
        policy.device_resources.settings["allocations"] = [{"deviceId": row["id"], "enabled": True} for row in rows]
        controller = C._Controller(policy)
        self.addCleanup(controller.close)
        return controller, policy, owner

    def test_every_type_can_win_alone_and_is_tried_before_mixed_groups(self):
        a, s, t = fixture(rows=9, width=37, batch=9)
        for winner in ("cpu",) + self.names:
            with self.subTest(winner=winner):
                controller, policy, owner = self.setup_pool()
                clock, observed = [0], []
                original = controller._run
                def timed(plan, axis, *args):
                    observed.append(tuple(piece[0] for piece in plan))
                    value = original(plan, axis, *args)
                    clock[0] += 20 if len(plan) == 1 and plan[0][0] == winner else 1000
                    return value
                with patch.multiple(C, _GpuRunner=FakeRunner, _OptionalRunner=FakeRunner, _GraphRunner=FakeRunner), \
                        patch.object(C, "_optional_identity", return_value=()), \
                        patch.object(C.time, "perf_counter_ns", side_effect=lambda: clock[0]), \
                        patch.object(controller, "_run", side_effect=timed):
                    actual = controller.execute(packed_forward_i8, a, s, t, 37, 9, owner, policy.device_resources, lambda: False)
                self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, t, 37, 9)))
                self.assertEqual(controller.last["selectedDevices"], [winner])
                first_mixed = next(i for i, group in enumerate(observed) if len(group) > 1)
                self.assertEqual(set(observed[:first_mixed]), {(name,) for name in ("cpu",) + self.names})
                self.assertEqual(set(controller.last["eligibleDevices"]), set(("cpu",) + self.names))

    def test_cpu_winner_resumes_incomplete_batches_until_all_subsets_considered(self):
        names = ("cpu",) + self.names
        controller, policy, owner = self.setup_pool()
        standard = importlib.import_module(PACKAGE + ".standard_measured_projection")
        adapter = standard._StandardSearch(policy)
        policy._standard_measured_projection = adapter
        self.addCleanup(adapter.close)
        a, s, t = fixture(rows=9, width=37, batch=9)
        model_source = Path(__file__).resolve().parents[2] / "engine/omni_core/model.py"
        node = next(value for value in ast.parse(model_source.read_text()).body
                    if isinstance(value, ast.FunctionDef) and value.name == "_native_packed_projection")
        namespace = {"__package__": PACKAGE, "torch": torch,
            "acceleration_enabled": importlib.import_module(PACKAGE + ".acceleration").acceleration_enabled}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual CPU-hint resumption seam", "exec"), namespace)
        clock, observed = [0], set()
        adapter.search.clock_ns = lambda: clock[0]
        original = adapter.search.execute
        def timed(**arguments):
            run = arguments["run"]
            def measured(plan, axis, stop):
                value = run(plan, axis, stop)
                observed.add(tuple(piece[0] for piece in plan))
                clock[0] += 100 if len(plan) == 1 and plan[0][0] == "cpu" else 200
                return value
            return original(**{**arguments, "run": measured})
        with patch.multiple(C, _GpuRunner=FakeRunner, _OptionalRunner=FakeRunner, _GraphRunner=FakeRunner), \
                patch.multiple(N, _ORIGINAL_STANDARD_I8_OPERATOR=packed_forward_i8, _ORIGINAL_STANDARD_I8_CODE=packed_forward_i8.__code__), \
                patch.multiple(standard, _GpuRunner=FakeRunner, _OptionalRunner=FakeRunner, _GraphRunner=FakeRunner), \
                patch.object(C, "_optional_identity", return_value=()), \
                patch.object(C.time, "perf_counter_ns", side_effect=lambda: clock[0]), \
                patch.object(adapter.search, "execute", side_effect=timed):
            for call in range(500):
                actual = namespace["_native_packed_projection"](packed_forward_i8, a, s, t, 37, 9, owner)
                self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, t, 37, 9)))
                if adapter.last["mixedSearchComplete"]:
                    break
                self.assertEqual(adapter.last["recalibrationCalls"], 4)
                self.assertEqual(owner._cooperative_cpu_projection["cadence"], 4)
                self.assertEqual(adapter.last["selectionScope"], "best-measured-so-far")
            else:
                self.fail("same-geometry incomplete sweep never resumed")
        expected = {group for size in range(2, len(names) + 1) for group in itertools.combinations(names, size)}
        self.assertEqual({group for group in observed if len(group) > 1}, expected)
        self.assertEqual(adapter.last["mixedGroupsVisited"], len(expected))
        self.assertEqual(adapter.last["mixedGroupsTotal"], len(expected))
        self.assertEqual(adapter.last["selectedDevices"], ["cpu"])
        self.assertGreater(call, 0)

    def test_single_row_single_sample_column_shards_preserve_uneven_tail_and_strengths(self):
        controller, policy, _ = self.setup_pool()
        controller.runners = {name: FakeRunner(policy, {"executionDevice": name}) for name in self.names}
        # Nine packed bytes across eight participants leaves an uneven final
        # three-column tail. There is no row/sample axis available to split.
        a, s, t = fixture(rows=1, width=35, batch=1)
        names = ("cpu",) + self.names
        for states in (None, t):
            for weights in (None, {name: index + 1 for index, name in enumerate(names)}):
                plan = C._partitions(names, (35 + 3) // 4, weights)
                actual = controller._dispatch(plan, "columns", packed_forward_i8, a, s, states, 35, 1, lambda: False)
                self.assertTrue(torch.equal(actual, packed_forward_i8(a, s, states, 35, 1)))
                self.assertEqual(actual.dtype, torch.int64)


if __name__ == "__main__":
    unittest.main()
