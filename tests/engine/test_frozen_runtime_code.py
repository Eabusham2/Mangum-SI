"""Artifact identity metadata only; no engine/worker/model/Torch execution."""
import hashlib
import importlib.util
import json
import os
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "engine/omni_core/frozen_runtime_code.py"
SPEC = importlib.util.spec_from_file_location("_omni_frozen_runtime_code_component", SOURCE)
F = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(F)


class FrozenLoader:
    pass


class Archive:
    pass


class FrozenRuntimeCodeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-frozen-code-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.internal = self.root / "_internal"
        self.internal.mkdir()
        self.executable = self.root / "omni-engine"
        self.prefix = b"inert-executable-prefix"
        self.executable.write_bytes(self.prefix + b"PYZ\0" + importlib.util.MAGIC_NUMBER + b"inert-archive-bytes")
        self.archive = Archive()
        self.archive._filename, self.archive._start_offset = str(self.executable), len(self.prefix)
        self.archive.toc = {F.__name__: (0, 0, 1)}
        self.loader = FrozenLoader()
        self.loader.name = self.loader._pyz_entry_name = F.__name__
        self.loader._pyz_archive = self.archive
        self.importers = types.SimpleNamespace(PyiFrozenLoader=FrozenLoader, pyz_archive=self.archive)
        self.runtime = types.SimpleNamespace(frozen=True, _MEIPASS=str(self.internal), executable=str(self.executable), platform=sys.platform,
            modules={"pyimod02_importers": self.importers, "pyimod01_archive": types.SimpleNamespace(ZlibArchiveReader=Archive)})
        self.patches = [patch.object(F, "sys", self.runtime), patch.object(F, "__loader__", self.loader),
            patch.object(F, "__spec__", types.SimpleNamespace(name=F.__name__, loader=self.loader))]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        F._artifact_sha.cache_clear()

    def test_unfrozen_is_none_but_partial_or_unknown_frozen_layout_is_not(self):
        F.sys = types.SimpleNamespace()
        self.assertIsNone(F.capture_frozen_runtime_code())
        F.sys = types.SimpleNamespace(frozen=False, _MEIPASS=str(self.internal))
        with self.assertRaises(ValueError):
            F.capture_frozen_runtime_code()
        F.sys = self.runtime
        self.runtime._MEIPASS = str(self.root)
        with self.assertRaisesRegex(ValueError, "one-directory"):
            F.capture_frozen_runtime_code()

    def test_embedded_archive_binds_actual_executable_bytes_and_relative_location(self):
        value = F.capture_frozen_runtime_code()
        digest = hashlib.sha256(self.executable.read_bytes()).hexdigest()
        self.assertEqual(value["executable"]["sha256"], digest)
        self.assertEqual(value["pyz"]["sha256"], digest)
        self.assertEqual(value["pyz"]["offset"], len(self.prefix))
        self.assertEqual(value["pyz"]["location"], "embedded-executable")
        self.assertNotIn(str(self.root), json.dumps(value))
        self.assertEqual(F.capture_frozen_runtime_code(), value)
        self.assertGreater(F._artifact_sha.cache_info().hits, 0)

    def test_external_pyz_must_be_the_exact_live_internal_archive(self):
        self.runtime.platform = "linux"  # Explicit inert POSIX layout, including on Windows test hosts.
        archive = self.internal / "PYZ.pyz"
        archive.write_bytes(b"PYZ\0" + importlib.util.MAGIC_NUMBER + b"different-actual-pyz")
        self.archive._filename, self.archive._start_offset = str(archive), 0
        value = F.capture_frozen_runtime_code()
        self.assertEqual(value["pyz"]["location"], "internal-pyz")
        self.assertEqual(value["pyz"]["path"], "_internal/PYZ.pyz")
        self.assertNotEqual(value["executable"]["sha256"], value["pyz"]["sha256"])
        outside = self.root / "outside.pyz"
        shutil.copyfile(archive, outside)
        self.archive._filename = str(outside)
        with self.assertRaisesRegex(ValueError, "outside"):
            F.capture_frozen_runtime_code()

    def test_windows_external_pyz_fails_closed_even_with_a_warm_same_size_hash(self):
        archive = self.internal / "PYZ.pyz"
        archive.write_bytes(b"PYZ\0" + importlib.util.MAGIC_NUMBER + b"original")
        self.archive._filename, self.archive._start_offset = str(archive), 0
        self.runtime.platform = "linux"
        F.capture_frozen_runtime_code()  # Warm the ordinary stat-keyed file hash.
        stamp = archive.stat()
        archive.write_bytes(b"PYZ\0" + importlib.util.MAGIC_NUMBER + b"modified")
        os.utime(archive, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.runtime.platform = "win32"
        with self.assertRaisesRegex(ValueError, "external PYZ on Windows"):
            F.capture_frozen_runtime_code()

    def test_mutated_loader_runtime_links_are_all_revalidated_after_hashing(self):
        archive_module = self.runtime.modules["pyimod01_archive"]
        mutations = [
            ("spec-loader", lambda changes: changes.enter_context(patch.object(F.__spec__, "loader", object()))),
            ("spec-name", lambda changes: changes.enter_context(patch.object(F.__spec__, "name", "other.module"))),
            ("loader-name", lambda changes: changes.enter_context(patch.object(self.loader, "name", "other.module"))),
            ("loader-entry", lambda changes: changes.enter_context(patch.object(self.loader, "_pyz_entry_name", "other.module"))),
            ("loader-class", lambda changes: changes.enter_context(patch.object(self.importers, "PyiFrozenLoader", type("OtherLoader", (), {})))),
            ("archive-mapping", lambda changes: changes.enter_context(patch.dict(self.runtime.modules, {"pyimod01_archive": types.SimpleNamespace(ZlibArchiveReader=Archive)}))),
            ("archive-class", lambda changes: changes.enter_context(patch.object(archive_module, "ZlibArchiveReader", type("OtherArchive", (), {})))),
            ("archive-toc", lambda changes: changes.enter_context(patch.object(self.archive, "toc", dict(self.archive.toc)))),
            ("archive-own-entry", lambda changes: changes.enter_context(patch.dict(self.archive.toc, {F.__name__: (0, 99, 2)}))),
            ("runtime-frozen", lambda changes: changes.enter_context(patch.object(self.runtime, "frozen", False))),
            ("runtime-internal", lambda changes: changes.enter_context(patch.object(self.runtime, "_MEIPASS", str(self.root)))),
            ("runtime-executable", lambda changes: changes.enter_context(patch.object(self.runtime, "executable", str(self.root / "other")))),
            ("runtime-platform", lambda changes: changes.enter_context(patch.object(self.runtime, "platform", "changed-platform"))),
            ("runtime-modules", lambda changes: changes.enter_context(patch.object(self.runtime, "modules", dict(self.runtime.modules)))),
        ]
        original = F._artifact_sha
        for label, mutate in mutations:
            with self.subTest(link=label), ExitStack() as changes:
                mutated = False
                def changed(*args):
                    nonlocal mutated
                    result = original(*args)
                    if not mutated:
                        mutated = True
                        mutate(changes)
                    return result
                with patch.object(F, "_artifact_sha", side_effect=changed):
                    with self.assertRaisesRegex(ValueError, "changed during capture"):
                        F.capture_frozen_runtime_code()

    def test_detached_or_replaced_loader_archive_never_borrows_an_ordinary_path(self):
        self.loader._pyz_archive = Archive()
        with self.assertRaisesRegex(ValueError, "live PYZ loader"):
            F.capture_frozen_runtime_code()
        self.loader._pyz_archive = self.archive
        self.loader._pyz_entry_name = "another.module"
        with self.assertRaisesRegex(ValueError, "live PYZ loader"):
            F.capture_frozen_runtime_code()

    def test_changed_artifact_invalidates_cached_hash_and_bad_header_fails(self):
        first = F.capture_frozen_runtime_code()
        self.executable.write_bytes(self.executable.read_bytes() + b"changed")
        self.assertNotEqual(F.capture_frozen_runtime_code()["executable"]["sha256"], first["executable"]["sha256"])
        self.archive._start_offset += 1
        with self.assertRaisesRegex(ValueError, "PYZ header"):
            F.capture_frozen_runtime_code()

    def test_symlink_archive_is_not_accepted_even_when_its_bytes_match(self):
        link = self.internal / "linked.pyz"
        actual = self.internal / "actual.pyz"
        actual.write_bytes(b"PYZ\0" + importlib.util.MAGIC_NUMBER + b"archive")
        try:
            link.symlink_to(actual)
        except (OSError, NotImplementedError):
            self.skipTest("fixture symlink creation unavailable")
        self.archive._filename, self.archive._start_offset = str(link), 0
        with self.assertRaisesRegex(ValueError, "links"):
            F.capture_frozen_runtime_code()

    def test_opened_descriptor_closes_when_fstat_raises(self):
        expected = F._stamp(self.executable.stat())
        real_close = F.os.close
        with patch.object(F.os, "fstat", side_effect=OSError("lost fstat")), patch.object(F.os, "close", wraps=real_close) as close:
            with self.assertRaisesRegex(OSError, "lost fstat"):
                F._open_unchanged(self.executable, expected)
        self.assertEqual(close.call_count, 1)

    def test_live_archive_change_during_hashing_is_not_a_stable_identity(self):
        original = F._artifact_sha
        def changed(*args):
            result = original(*args)
            self.archive._start_offset += 1
            return result
        with patch.object(F, "_artifact_sha", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "changed during capture"):
                F.capture_frozen_runtime_code()

    def module_origin(self, *, package=False):
        name = "inert_package.native_metadata"
        relative = os.path.join(*name.split("."), "__init__.py") if package else os.path.join(*name.split(".")) + ".py"
        module = types.ModuleType(name)
        loader = FrozenLoader()
        loader.name = loader._pyz_entry_name = name
        loader._pyz_archive, loader.path, loader._is_package = self.archive, str(self.internal / relative), package
        spec = importlib.machinery.ModuleSpec(name, loader, is_package=package, origin=loader.path)
        spec.has_location = True
        module.__loader__, module.__spec__, module.__file__ = loader, spec, loader.path
        self.runtime.modules[name] = module
        self.archive.toc[name] = (int(package), 0, 1)
        code = compile("def metadata(): return 1\n", relative, "exec").co_consts[0]
        return module, code

    def test_relative_code_origin_requires_same_live_pyz_loader_for_module_and_package(self):
        for package in (False, True):
            with self.subTest(package=package):
                module, code = self.module_origin(package=package)
                self.assertTrue(F.frozen_module_code_origins(((module, code),)))
                self.assertFalse(Path(code.co_filename).is_absolute())
                self.assertNotEqual(module.__file__, code.co_filename)
                self.assertFalse(F.frozen_module_code_origins(((module, code.replace(co_filename="../native_metadata.py")),)))

    def test_relative_origin_never_accepts_sidecar_or_detached_target_loader_links(self):
        module, code = self.module_origin()
        mutations = [
            ("sidecar", module, "__file__", str(self.internal / "native_metadata.py")),
            ("loader", module, "__loader__", FrozenLoader()),
            ("spec-loader", module.__spec__, "loader", FrozenLoader()),
            ("spec-origin", module.__spec__, "origin", str(self.internal / "native_metadata.py")),
            ("entry-name", module.__loader__, "_pyz_entry_name", "another.module"),
            ("archive", module.__loader__, "_pyz_archive", Archive()),
            ("path", module.__loader__, "path", str(self.internal / "native_metadata.py")),
            ("package", module.__loader__, "_is_package", True),
        ]
        for label, owner, field, value in mutations:
            with self.subTest(link=label), patch.object(owner, field, value):
                self.assertFalse(F.frozen_module_code_origins(((module, code),)))
        with patch.dict(self.archive.toc, {module.__name__: (0, 0, 0)}):
            self.assertFalse(F.frozen_module_code_origins(((module, code),)))

    def test_relative_origin_rechecks_target_links_after_artifact_observation(self):
        module, code = self.module_origin()
        original, calls = F.capture_frozen_runtime_code, 0
        def changed():
            nonlocal calls
            value = original(); calls += 1
            if calls == 2: module.__loader__.path += ".replaced"
            return value
        with patch.object(F, "capture_frozen_runtime_code", side_effect=changed):
            self.assertFalse(F.frozen_module_code_origins(((module, code),)))


class FrozenRuntimeCodeLoaderSmoke(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("OMNI_FROZEN_CODE_SMOKE") == "1", "opt-in tiny stdlib-only PyInstaller 6.21 loader fixture")
    def test_actual_pinned_frozen_loader_and_embedded_pyz_without_engine_or_torch(self):
        import PyInstaller
        self.assertEqual(PyInstaller.__version__, "6.21.0")
        with tempfile.TemporaryDirectory(prefix="omni-frozen-code-smoke-") as directory:
            root = Path(directory).resolve()
            shutil.copyfile(SOURCE, root / "frozen_runtime_code.py")
            (root / "probe.py").write_text("import json\nimport frozen_runtime_code as F\n"
                "value=F.capture_frozen_runtime_code()\n"
                "value['relativeModuleCodeOrigin']=F.frozen_module_code_origins(((F,F._stamp.__code__),))\n"
                "value['relativeCodeFilename']=F._stamp.__code__.co_filename\n"
                "value['forgedRelativeOrigin']=F.frozen_module_code_origins(((F,F._stamp.__code__.replace(co_filename='../frozen_runtime_code.py')),))\n"
                "print(json.dumps(value, sort_keys=True))\n")
            environment = {**os.environ, "PYINSTALLER_CONFIG_DIR": str(root / "cache"), "PYTHONPATH": "", "PYTHONHOME": ""}
            built = subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--log-level", "ERROR", "--name", "omni-engine",
                "--distpath", str(root / "dist"), "--workpath", str(root / "work"), "--specpath", str(root / "spec"),
                "--paths", str(root), "--exclude-module", "torch", "--exclude-module", "omni_core", str(root / "probe.py")],
                cwd=root, env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(built.returncode, 0, built.stderr[-4000:])
            amount = sum(path.lstat().st_size for path in root.rglob("*") if path.is_file() and not path.is_symlink())
            self.assertLess(amount, 100 * 1024 * 1024)
            executable = root / "dist/omni-engine" / ("omni-engine.exe" if os.name == "nt" else "omni-engine")
            observed = subprocess.run([str(executable)], cwd=root, env=environment, capture_output=True, text=True, timeout=15)
            self.assertEqual(observed.returncode, 0, observed.stderr[-4000:])
            value = json.loads(observed.stdout)
            self.assertEqual(value["format"], "omni-frozen-runtime-code")
            self.assertEqual(value["pyz"]["location"], "embedded-executable")
            self.assertEqual(value["executable"]["sha256"], hashlib.sha256(executable.read_bytes()).hexdigest())
            self.assertTrue(value["relativeModuleCodeOrigin"])
            self.assertEqual(value["relativeCodeFilename"], "frozen_runtime_code.py")
            self.assertFalse(value["forgedRelativeOrigin"])
            self.assertFalse(any(path.name == "omni_core" or path.name == "torch" for path in (root / "dist").rglob("*")))


if __name__ == "__main__":
    unittest.main()
