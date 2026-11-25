"""Actual-source constructor-free integration ordering; never creates a brain."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "engine/omni_core/brain.py"


class CooperativeBrainJoins(unittest.TestCase):
    def test_auto_intent_allows_sparse_defaults_but_never_overrides_architecture_or_manual_routes(self):
        tree = ast.parse(SOURCE.read_text())
        assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Attribute) and target.attr == "_cooperative_projection_auto" for target in node.targets)]
        self.assertEqual(len(assignments), 2)  # Constructor and replaced RCC policy.
        for assignment in assignments:
            expression = compile(ast.Expression(assignment.value), "actual cooperative Auto predicate", "eval")
            def enabled(device="auto", standard=True, allocations=(), regional=False, resources=True):
                config = SimpleNamespace(device=device, device_resource_settings=({"allocations": list(allocations),
                    "regionalExecution": {"enabled": regional}} if resources else None))
                return eval(expression, {"self": SimpleNamespace(_cooperative_standard_owner=standard, config=config), "config": config})
            self.assertTrue(enabled())
            self.assertTrue(enabled(allocations=[{"deviceId": "ram:system", "enabled": True}]))
            # Intent is not authority: actual defaults/disabled selections are
            # resolved against observed topology and Main grants downstream.
            self.assertTrue(enabled(allocations=[{"deviceId": "mps:0", "enabled": False}]))
            for options in ({"device": "cpu"}, {"standard": False}, {"regional": True}, {"resources": False}):
                self.assertFalse(enabled(**options))

    def test_old_resources_retire_before_mutating_config_and_keep_failed_owner_for_retry(self):
        tree = ast.parse(SOURCE.read_text())
        method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "update_config")
        statements = method.body
        start = next(index for index, node in enumerate(statements) if isinstance(node, ast.ImportFrom) and node.module == "native_auto_placement"
            and any(alias.name == "retire_native_auto_placement_probe" for alias in node.names))
        end = next(index for index in range(start, len(statements)) if isinstance(statements[index], ast.AnnAssign)
            and isinstance(statements[index].target, ast.Name) and statements[index].target.id == "changed")
        self.assertTrue(any("close_cooperative_projection" in ast.unparse(node) for node in statements[start:end]))
        self.assertTrue(any("close_graph_npu_runtimes" in ast.unparse(node) for node in statements[start:end]))
        mutation = ast.Expr(ast.Call(ast.Name("mutate", ast.Load()), [], []))
        function = ast.FunctionDef(name="boundary", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="raw")],
            kwonlyargs=[], kw_defaults=[], defaults=[]), body=statements[start:end] + [mutation], decorator_list=[])
        namespace = {"__name__": "omni_core.actual_cooperative_boundary", "__package__": "omni_core"}
        compiled = compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "actual pre-mutation resource boundary", "exec")
        exec(compiled, namespace)
        owner, events = object(), []
        namespace["mutate"] = lambda: events.append("mutated")
        with patch("omni_core.native_auto_placement.retire_native_auto_placement_probe", side_effect=lambda policy: events.append("probe")), \
                patch("omni_core.cooperative_projection.close_cooperative_projection", side_effect=RuntimeError("retirement ACK missing")) as retire, \
                patch("omni_core.graph_npu.close_graph_npu_runtimes") as graph:
            with self.assertRaisesRegex(RuntimeError, "retirement ACK"):
                namespace["boundary"](SimpleNamespace(resource_policy=owner), {"systemRamSharePercent": 40})
            retire.assert_called_once_with(owner); graph.assert_not_called(); self.assertEqual(events, ["probe"])


if __name__ == "__main__": unittest.main()
