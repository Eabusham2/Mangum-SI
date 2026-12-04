"""Normal-build source DATA contracts; stdlib/temp fixtures, never Omni imports."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("_omni_source_contract_component", ROOT / "scripts/engine-source-contract.py")
C = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C)


class EngineSourceContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-source-contract-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.engine, self.worker = self.root / "engine", self.root / "worker"
        self.engine.mkdir()
        self.put("omni_core/__init__.py", "raise RuntimeError('fixture package must never import')\n")
        self.put("omni_core/model.py", "raise RuntimeError('fixture model must never import')\n")
        self.put("cache_auth_bootstrap.py", "# exact root bootstrap\n")
        self.put("managed_memory_inventory.py", "# exact root managed inventory\n")
        self.put("device_usage_scope.py", "# exact root device scope\n")
        self.put("accelerator_bootstrap.py", "# exact root accelerator bootstrap\n")
        self.put("omni_core/execution_compatibility.py", "def capture_execution_compatibility(device):\n    source_names = ('model.py', 'kernels/tiny.metal', '../cache_auth_bootstrap.py', '../managed_memory_inventory.py')\n    if device:\n        source_names += ('standard_readiness.json',)\n")
        self.put("omni_core/ultra_execution_compatibility.py", "ULTRA_EXECUTION_SOURCES = ('model.py', '../device_usage_scope.py')\n")
        self.put("omni_core/native_speed_profile_runtime.py", "_SOURCES = ('model.py', '../accelerator_bootstrap.py')\n")
        self.put("omni_core/basic_execution_state.py", "def basic_projection_runtime_binding(policy):\n    sources = ('model.py',)\n")
        self.put("omni_core/basic_measured_projection.py", "def basic_measured_runtime_binding(policy):\n    sources = ('model.py',)\n")
        self.put("omni_core/kernels/tiny.metal", "// original tiny kernel\n")
        self.put("omni_core/standard_readiness.json", '{"version":1}\n')

    def put(self, name, body):
        path = self.engine / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        return path

    def package(self):
        data = C.collect_source_data(self.engine, self.root / "work" / C.MANIFEST_NAME)
        internal = self.worker / "_internal"
        for source, destination in data:
            target = internal / destination / Path(source).name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        contract = C.source_contract(self.engine)
        for name in contract["document"]["required"]:
            if name not in contract["document"]["pythonSources"]:
                target = internal / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.engine / name, target)
        return data, internal

    def test_deterministic_regular_sources_and_literal_closed_paths_without_importing_engine(self):
        imported_before = {name for name in sys.modules if name == "omni_core" or name.startswith("omni_core.")}
        self.put("omni_core/tests/unused.py", "raise RuntimeError('test must not ship')\n")
        self.put("omni_core/__pycache__/unused.py", "raise RuntimeError('cache must not ship')\n")
        self.put("omni_core/.private/unused.py", "raise RuntimeError('hidden must not ship')\n")
        outside = self.root / "private.py"
        outside.write_text("# not an engine input\n")
        try:
            (self.engine / "omni_core/link.py").symlink_to(outside)
            (self.engine / "omni_core/linkdir").symlink_to(outside.parent, target_is_directory=True)
        except (OSError, NotImplementedError):
            pass
        first = C.source_contract(self.engine)
        self.assertEqual(first, C.source_contract(self.engine))
        self.assertEqual(first["document"]["pythonSources"], sorted(first["document"]["pythonSources"]))
        encoded = json.dumps(first)
        for forbidden in (str(self.root), "unused.py", "link.py", "linkdir", "private.py"):
            self.assertNotIn(forbidden, encoded)
        self.assertIn("cache_auth_bootstrap.py", first["document"]["required"])
        self.assertIn("omni_core/kernels/tiny.metal", first["document"]["required"])
        self.assertIn("omni_core/standard_readiness.json", first["document"]["required"])
        self.assertEqual({name for name in sys.modules if name == "omni_core" or name.startswith("omni_core.")}, imported_before)

    def test_hook_data_and_complete_packaged_closure_match_captured_inputs(self):
        data, internal = self.package()
        result = C.verify_source_data(self.engine, self.worker)
        self.assertEqual(result["pythonSources"], 11)
        self.assertEqual(result["requiredPaths"], 7)
        self.assertEqual(len(result["inputSha256"]), 64)
        self.assertEqual(data[-1][1], ".")
        self.assertTrue((internal / C.MANIFEST_NAME).is_file())
        self.assertNotIn(str(self.root), (internal / C.MANIFEST_NAME).read_text())

    def test_exact_fixed_root_helpers_ship_at_root_with_captured_bytes_and_hashes(self):
        expected_roots = {"cache_auth_bootstrap.py", "managed_memory_inventory.py",
            "device_usage_scope.py", "accelerator_bootstrap.py"}
        self.assertEqual(set(C._ROOT_SOURCES), expected_roots)
        data, internal = self.package()
        contract = C.source_contract(self.engine)["document"]
        destinations = {Path(source).name: destination for source, destination in data}
        for name in expected_roots:
            body = (self.engine / name).read_bytes()
            self.assertEqual(destinations[name], ".")
            self.assertIn(name, contract["pythonSources"])
            self.assertIn(name, contract["required"])
            self.assertEqual(contract["files"][name], {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()})
            self.assertEqual((internal / name).read_bytes(), body)
        C.verify_source_data(self.engine, self.worker)

    def test_root_files_are_not_swept_and_only_exact_fixed_parent_references_are_allowed(self):
        for name in ("worker.py", "unrelated.py", "tests/unused.py", "__pycache__/unused.py", ".private.py"):
            self.put(name, "# outside the explicit root helper list\n")
        contract = C.source_contract(self.engine)["document"]
        for name in ("worker.py", "unrelated.py", "tests/unused.py", "__pycache__/unused.py", ".private.py"):
            self.assertNotIn(name, contract["pythonSources"])
            self.assertNotIn(name, contract["files"])
        for reference in ("../worker.py", "../unrelated.py", "../tests/unused.py",
                "..//device_usage_scope.py", ".././device_usage_scope.py", "../../outside.py",
                "../subdir/device_usage_scope.py", "../device_usage_scope.py/extra", "..\\device_usage_scope.py"):
            self.put("omni_core/execution_compatibility.py",
                "def capture_execution_compatibility(device):\n    source_names = (" + repr(reference) + ",)\n")
            with self.subTest(reference=reference), self.assertRaisesRegex(ValueError, "unsafe relative path"):
                C.source_contract(self.engine)

    def test_each_root_helper_missing_or_tampered_package_bytes_fails_verification(self):
        _data, internal = self.package()
        for name in C._ROOT_SOURCES:
            path = internal / name
            original = path.read_bytes()
            path.unlink()
            with self.subTest(name=name, fate="missing"), self.assertRaises((ValueError, OSError)):
                C.verify_source_data(self.engine, self.worker)
            path.write_bytes(original + b"# tampered root helper\n")
            with self.subTest(name=name, fate="tampered"), self.assertRaisesRegex(ValueError, "Packaged source bytes"):
                C.verify_source_data(self.engine, self.worker)
            path.write_bytes(original)

    def test_fixed_root_helpers_must_be_original_regular_files_not_links_or_directories(self):
        outside = self.root / "outside-helper.py"
        outside.write_text("# readable bytes do not confer source custody\n")
        links_supported = True
        for name in C._ROOT_SOURCES:
            path, original = self.engine / name, (self.engine / name).read_bytes()
            path.unlink()
            with self.subTest(name=name, fate="missing"), self.assertRaises((ValueError, OSError)):
                C.source_contract(self.engine)
            path.mkdir()
            with self.subTest(name=name, fate="directory"), self.assertRaises(ValueError):
                C.source_contract(self.engine)
            path.rmdir()
            if links_supported:
                try: path.symlink_to(outside)
                except (OSError, NotImplementedError): links_supported = False
                else:
                    with self.subTest(name=name, fate="link"), self.assertRaises(ValueError):
                        C.source_contract(self.engine)
                    path.unlink()
            path.write_bytes(original)

    def test_missing_source_or_changed_packaged_source_is_not_accepted(self):
        _data, internal = self.package()
        path = internal / "omni_core/model.py"
        original = path.read_bytes()
        path.unlink()
        with self.assertRaises((ValueError, OSError)):
            C.verify_source_data(self.engine, self.worker)
        path.write_bytes(original + b"# changed\n")
        with self.assertRaisesRegex(ValueError, "Packaged source bytes"):
            C.verify_source_data(self.engine, self.worker)

    def test_source_tree_changes_after_hook_capture_fail_build(self):
        self.package()
        self.put("omni_core/model.py", "# changed after analysis\n")
        with self.assertRaisesRegex(ValueError, "captured normal-build input"):
            C.verify_source_data(self.engine, self.worker)

    def test_guarded_read_preserves_crlf_and_ctrl_z_in_windows_binary_mode(self):
        path = self.engine / "dependency-qualification.json"
        original = b'{\r\n  "qualified": true\r\n}\r\n\x1aafter-control-z\r\n'
        path.write_bytes(original)
        native_binary = getattr(os, "O_BINARY", 0)
        binary_flag = native_binary or 0x8000
        native_open, native_read = os.open, os.read
        text_handles = set()

        def windows_open(selected, flags):
            # Keep real descriptors/stat checks; emulate only CRT translation
            # on hosts without Windows' O_BINARY flag.
            fd = native_open(selected, flags if native_binary else flags & ~binary_flag)
            if not flags & binary_flag:
                text_handles.add(fd)
            return fd

        def windows_read(fd, size):
            body = native_read(fd, size)
            return body.split(b"\x1a", 1)[0].replace(b"\r\n", b"\n") if fd in text_handles else body

        with patch.object(os, "O_BINARY", binary_flag, create=True), \
                patch.object(os, "open", side_effect=windows_open), \
                patch.object(os, "read", side_effect=windows_read):
            captured = C._read(path)
        self.assertEqual(captured, original)
        self.assertEqual(hashlib.sha256(captured).hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest())

    def test_missing_kernel_or_readiness_closure_is_not_masked_by_python_data(self):
        _data, internal = self.package()
        (internal / "omni_core/kernels/tiny.metal").unlink()
        with self.assertRaises((ValueError, OSError)):
            C.verify_source_data(self.engine, self.worker)

    def test_extra_raw_module_or_changed_manifest_is_not_an_exact_build_contract(self):
        _data, internal = self.package()
        extra = internal / "omni_core/unexpected.py"
        extra.write_text("# unrelated unsealed source\n")
        with self.assertRaisesRegex(ValueError, "coverage"):
            C.verify_source_data(self.engine, self.worker)
        extra.unlink()
        path = internal / C.MANIFEST_NAME
        value = json.loads(path.read_text())
        value["inputSha256"] = "0" * 64
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "captured normal-build input"):
            C.verify_source_data(self.engine, self.worker)

    def test_required_symlink_and_other_parent_traversal_fail_closed(self):
        outside = self.root / "outside.py"
        outside.write_text("# same readable bytes are not custody\n")
        target = self.engine / "omni_core/model.py"
        target.unlink()
        try:
            target.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("fixture symlink creation unavailable")
        with self.assertRaises(ValueError):
            C.source_contract(self.engine)
        target.unlink()
        self.put("omni_core/model.py", "# restored fixture\n")
        self.put("omni_core/execution_compatibility.py", "def capture_execution_compatibility(device):\n    source_names = ('../../outside.py',)\n")
        with self.assertRaisesRegex(ValueError, "unsafe relative path"):
            C.source_contract(self.engine)

    def test_dynamic_source_declaration_requires_an_explicit_build_contract_update(self):
        self.put("omni_core/execution_compatibility.py", "def capture_execution_compatibility(device):\n    source_names = ('model.py',)\n    source_names.extend(device)\n")
        with self.assertRaisesRegex(ValueError, "dynamic mutation"):
            C.source_contract(self.engine)

    def test_real_hook_uses_only_repo_source_data_and_keeps_default_pyz_mode(self):
        scripts = self.root / "scripts"
        hook = scripts / "pyinstaller-hooks/hook-omni_core.py"
        hook.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/engine-source-contract.py", scripts / "engine-source-contract.py")
        shutil.copyfile(ROOT / "scripts/pyinstaller-hooks/hook-omni_core.py", hook)
        pyinstaller, config = types.ModuleType("PyInstaller"), types.ModuleType("PyInstaller.config")
        pyinstaller.__path__ = []
        config.CONF = {"workpath": str(self.root / "hook-work")}
        with patch.dict(sys.modules, {"PyInstaller": pyinstaller, "PyInstaller.config": config}):
            spec = importlib.util.spec_from_file_location("_omni_test_build_hook", hook)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        self.assertFalse(hasattr(module, "module_collection_mode"))
        self.assertFalse(hasattr(module, "hiddenimports"))
        self.assertIn("omni_core._native_draft_copy", getattr(module, "excludedimports", []))
        self.assertEqual(module.datas[-1][1], ".")
        self.assertTrue((self.root / "hook-work" / C.MANIFEST_NAME).is_file())


if __name__ == "__main__":
    unittest.main()
