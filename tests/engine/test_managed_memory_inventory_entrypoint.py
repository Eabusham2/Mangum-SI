"""AST-only helper boundary: no imports of the worker, model or OS adapters."""
import ast
from pathlib import Path
import unittest


ROOT = (Path(__file__).resolve().parents[2] / "engine")


class ManagedInventoryEntrypoint(unittest.TestCase):
    def test_packaged_dispatch_exits_before_neural_imports(self):
        worker = ast.parse((ROOT / "worker.py").read_text(encoding="utf8"))
        dispatch = [index for index, node in enumerate(worker.body)
                    if isinstance(node, ast.If) and any(isinstance(child, ast.Constant)
                        and child.value == "--managed-memory-inventory" for child in ast.walk(node.test))]
        self.assertEqual(len(dispatch), 1)
        branch = worker.body[dispatch[0]]
        self.assertTrue(any(isinstance(node, ast.ImportFrom) and node.module == "managed_memory_inventory"
                            for node in branch.body))
        self.assertTrue(any(isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                            and isinstance(node.exc.func, ast.Name) and node.exc.func.id == "SystemExit"
                            for node in branch.body))
        neural = [index for index, node in enumerate(worker.body)
                  if isinstance(node, ast.Import) and any(alias.name == "torch" for alias in node.names)]
        self.assertTrue(neural)
        self.assertLess(dispatch[0], neural[0])

    def test_inventory_module_has_no_neural_or_process_memory_dependency(self):
        module = ast.parse((ROOT / "managed_memory_inventory.py").read_text(encoding="utf8"))
        imported = []
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                imported.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append((node.module or "").split(".")[0])
        self.assertFalse(set(imported) & {"torch", "omni_core", "process_memory_helper", "worker"})
        self.assertLessEqual(set(imported), {"__future__", "ctypes", "json", "os", "re", "sys", "time",
                                           "dataclasses", "functools", "pathlib", "typing"})


if __name__ == "__main__":
    unittest.main()
