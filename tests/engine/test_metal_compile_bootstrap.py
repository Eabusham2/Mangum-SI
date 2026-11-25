"""Worker-source bootstrap checks with inert imports; no Torch/neural runtime."""
import ast
from pathlib import Path
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ast.parse((ROOT / "engine/worker.py").read_text())


def installer_block():
    return next(node for node in SOURCE.body if isinstance(node, ast.If)
        and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
            and child.func.attr == "install_owned_metal_compile_recorder" for child in ast.walk(node)))


class BootstrapCases(unittest.TestCase):
    def test_installs_after_torch_before_first_package_import_and_after_stdlib_only_exits(self):
        block = installer_block()
        torch_import = next(node for node in SOURCE.body if isinstance(node, ast.Import)
            and any(name.name == "torch" for name in node.names))
        first_core = min(node.lineno for node in SOURCE.body if isinstance(node, ast.ImportFrom)
            and node.module.startswith("omni_core"))
        self.assertLess(torch_import.lineno, block.lineno)
        self.assertLess(block.end_lineno, first_core)
        for flag in ("--process-memory-helper", "--managed-memory-inventory"):
            exit_block = next(node for node in SOURCE.body if isinstance(node, ast.If)
                and any(isinstance(child, ast.Constant) and child.value == flag for child in ast.walk(node.test)))
            self.assertLess(exit_block.end_lineno, torch_import.lineno)

    def test_neural_only_bootstrap_passes_real_entry_without_compiling_or_probing(self):
        block = ast.fix_missing_locations(ast.Module(body=[installer_block()], type_ignores=[]))
        for role in ("neural", " NEURAL ", "inspection", "catalog", "invalid"):
            calls, torch, modules = [], object(), {}
            class Loader:
                def exec_module(self, module):
                    calls.append("metadata-exec")
                    module.install_owned_metal_compile_recorder = lambda value, **kw: calls.append((value, kw))
            spec = types.SimpleNamespace(name="_omni_owned_metal_compile_bootstrap", loader=Loader())
            utilities = types.SimpleNamespace(spec_from_file_location=lambda *_args: spec,
                module_from_spec=lambda _spec: types.ModuleType(spec.name))
            namespace = {"__name__": "__main__", "os": types.SimpleNamespace(environ={"OMNI_WORKER_ROLE": role}), "torch": torch,
                "sys": types.SimpleNamespace(modules=modules), "importlib": types.SimpleNamespace(util=utilities),
                "WORKER_DIR": ROOT / "engine"}
            exec(compile(block, "inert-owned-math-bootstrap", "exec"), namespace)
            if role.strip().lower() == "neural":
                self.assertEqual(calls, ["metadata-exec", (torch, {"worker_role": "neural"})])
                self.assertEqual(list(modules), [spec.name])
            else:
                self.assertEqual(calls, []); self.assertEqual(modules, {})

    def test_imported_worker_does_not_claim_an_early_compile_origin(self):
        block = ast.fix_missing_locations(ast.Module(body=[installer_block()], type_ignores=[]))
        # No importlib/sys/path is supplied: the import context must not even
        # enter the owned entrypoint's metadata loader.
        namespace = {"__name__": "embedded_worker", "os": types.SimpleNamespace(environ={"OMNI_WORKER_ROLE": "neural"})}
        exec(compile(block, "inert-unknown-worker-import", "exec"), namespace)

    def test_frozen_workers_include_metadata_source_for_early_file_loader(self):
        self.assertIn('--add-data "${REPO_ROOT}/engine/omni_core/metal_compile_mode.py:omni_core"',
            (ROOT / "scripts/build-engine-posix.sh").read_text())
        self.assertIn("engine\\omni_core\\metal_compile_mode.py');omni_core", (ROOT / "scripts/build-engine.ps1").read_text())


if __name__ == "__main__":
    unittest.main()
