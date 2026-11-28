"""Verify the separate Mini build and package custody without a model."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

from .test_native_kernel_packaging_integrity import dylib


ROOT = Path(__file__).resolve().parents[2]
BUILDER = "build-mini-native-kernels.py"
SOURCE = "mini_littlebit.cpp"
STEM = "omni_mini_littlebit_kernel"
MANIFEST = "mini-littlebit-manifest.json"
FORMAT = "omni-mini-littlebit-native-kernel"
SUFFIX = {"darwin": ".dylib", "linux": ".so", "win32": ".dll"}[sys.platform]
COMMON_FIELDS = {"abi", "architecture", "file", "format", "platform", "sha256", "sourceSha256", "version"}
MACHO_FIELDS = {"machoPayloadVersion", "machoPayloadSha256"}
SOURCE_FIXTURE = b"""
#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
EXPORT int omni_mini_littlebit_kernel_abi() { return 1; }
EXPORT int omni_mini_littlebit_linear_f64_v1() { return 0; }
"""


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _module(filename):
    spec = importlib.util.spec_from_file_location(filename, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MiniNativeKernelPackagingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="omni-mini-package-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def _new_module(self, directory):
        (directory / "native").mkdir(parents=True)
        (directory / "kernels").mkdir()
        (directory / "kernels" / SOURCE).write_bytes(SOURCE_FIXTURE)
        return directory

    def _run_builder(self, script, *arguments):
        return subprocess.run([sys.executable, "-I", "-B", str(script), *map(str, arguments)],
            cwd=self.root, text=True, capture_output=True, timeout=150)

    def test_compiles_and_probes_only_the_explicit_mini_pair(self):
        if sys.platform == "win32" and not os.environ.get("CXX") and not shutil.which("cl"):
            self.skipTest("portable test requires a C++ compiler in the active Windows environment")
        if sys.platform != "win32" and not (os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")):
            self.skipTest("portable test requires a C++17 compiler")

        # Use the production toolchain and a two-export, non-neural fixture.
        # Keep the compiler source and frozen worker wholly inside the temp root.
        builder_source = ROOT / "scripts" / BUILDER
        self.assertTrue(builder_source.is_file(), "the separate Mini builder is required")
        script_directory = self.root / "scripts"
        script_directory.mkdir()
        for filename in (BUILDER, "build-native-kernels.py", "native_kernel_integrity.py"):
            shutil.copyfile(ROOT / "scripts" / filename, script_directory / filename)
        script = script_directory / BUILDER
        compiled_core = self._new_module(self.root / "engine/omni_core")
        native = compiled_core / "native"
        library = native / (STEM + SUFFIX)
        manifest = native / MANIFEST
        unrelated = native / "manifest.json"
        unrelated.write_bytes(b"an unrelated kernel's manifest")
        self.assertNotEqual(self._run_builder(script).returncode, 0)
        result = self._run_builder(script, "--output-directory", native)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(manifest.read_bytes())
        self.assertEqual(json.loads(result.stdout), receipt)
        self.assertEqual(set(receipt), COMMON_FIELDS | (MACHO_FIELDS if sys.platform == "darwin" else set()))
        self.assertEqual({key: receipt[key] for key in ("abi", "file", "format", "platform", "version")},
            {"abi": 1, "file": library.name, "format": FORMAT, "platform": sys.platform, "version": 1})
        if sys.platform != "win32":
            self.assertEqual(receipt["architecture"], {"aarch64": "arm64", "amd64": "x86_64"}.get(
                platform.machine().lower(), platform.machine().lower()))
        self.assertEqual(receipt["sha256"], _sha(library.read_bytes()))
        self.assertEqual(receipt["sourceSha256"], _sha(SOURCE_FIXTURE))
        self.assertEqual({path.name for path in native.iterdir()}, {library.name, manifest.name, unrelated.name})
        self.assertEqual(unrelated.read_bytes(), b"an unrelated kernel's manifest")

        worker = self.root / "omni-engine"
        frozen_core = self._new_module(worker / "_internal/omni_core")
        frozen_native = frozen_core / "native"
        for artifact in (library, manifest):
            shutil.copyfile(artifact, frozen_native / artifact.name)
        verify = lambda: self._run_builder(script, "--verify-worker-root", worker)
        verified = verify()
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertEqual(json.loads(verified.stdout), receipt)
        frozen_source = frozen_core / "kernels" / SOURCE
        frozen_source.write_bytes(SOURCE_FIXTURE + b"// changed in package\n")
        self.assertNotEqual(verify().returncode, 0)
        frozen_source.write_bytes(SOURCE_FIXTURE)
        (frozen_native / MANIFEST).write_text(json.dumps({**receipt, "scratchDoubles": 10}), encoding="utf-8")
        self.assertNotEqual(verify().returncode, 0)
        (frozen_native / MANIFEST).write_bytes(manifest.read_bytes())
        (frozen_native / library.name).write_bytes(library.read_bytes() + b"tampered")
        self.assertNotEqual(verify().returncode, 0)

        # A successful compiler exit is insufficient when an export is absent.
        prior = manifest.read_bytes(), library.read_bytes()
        (compiled_core / "kernels" / SOURCE).write_bytes(SOURCE_FIXTURE.replace(
            b"omni_mini_littlebit_linear_f64_v1", b"omni_unrelated_export"))
        rejected = self._run_builder(script, "--output-directory", native)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("omni_mini_littlebit_linear_f64_v1", rejected.stderr)
        self.assertEqual((manifest.read_bytes(), library.read_bytes()), prior)

    def test_mac_two_copy_preflight_refuses_foreign_payload_before_resealing(self):
        integrity = _module("native_kernel_integrity.py")
        finalizer = _module("finalize-native-kernel-manifest.py")
        name = STEM + ".dylib"
        app = self.root / "Mini fixture.app"
        resources = app / "Contents/Resources"
        modules = [self._new_module(resources / module)
            for module in ("engine/omni_core", "engine-runtime/_internal/omni_core")]
        compiled = self._new_module(self.root / "compiled/omni_core")
        # Synthetic Mach-O keeps the real validator runnable even on non-macOS.
        original = dylib(library_name=name, cpu=0x1000007)
        renamed_and_signed = dylib(library_name=name, cpu=0x1000007, relocated=True, signed=True)
        payload = integrity.macho_payload(None, raw=original, library_name=name)
        receipt = {"abi": 1, "architecture": "x86_64", "file": name, "format": FORMAT, "platform": "darwin",
            "sha256": _sha(original), "sourceSha256": _sha(SOURCE_FIXTURE), "version": 1,
            "machoPayloadVersion": 1, "machoPayloadSha256": payload["sha256"]}
        for module in [compiled, *modules]:
            (module / "native" / name).write_bytes(original if module == compiled else renamed_and_signed)
            (module / "native" / MANIFEST).write_text(json.dumps(receipt), encoding="utf-8")

        finalize = lambda: finalizer.finalize_mini_littlebit(compiled, modules, app, "x86_64")
        update = modules[0] / "native" / MANIFEST
        second = modules[1] / "native" / name
        invalid = bytearray(renamed_and_signed)
        invalid[512] ^= 1
        second.write_bytes(invalid)
        with self.assertRaisesRegex(ValueError, "machine payload"):
            finalize()
        self.assertEqual(json.loads(update.read_bytes()), receipt)
        second.write_bytes(renamed_and_signed)
        with self.assertRaisesRegex(ValueError, "architecture"):
            finalizer.finalize_mini_littlebit(compiled, modules, app, "arm64")
        self.assertEqual(json.loads(update.read_bytes()), receipt)

        final = finalize()
        self.assertEqual(final, [{"architecture": "x86_64", "compiledPayloadUnchanged": True,
            "sha256": _sha(renamed_and_signed), "sourceSha256": _sha(SOURCE_FIXTURE)}] * 2)
        for module in modules:
            self.assertEqual(json.loads((module / "native" / MANIFEST).read_bytes()),
                {**receipt, "sha256": _sha(renamed_and_signed)})

        # Intel's optional driver is part of the same signed dylib, but the
        # raw Metal program it JITs is also a source dependency of that pair.
        bridge, shader = b"bridge fixture", b"shader fixture"
        closure = b"".join(len(body).to_bytes(8, "big") + body for body in (bridge, shader))
        for module in [compiled, *modules]:
            (module / "kernels/mini_littlebit_metal_host.mm").write_bytes(bridge)
            (module / "kernels/mini_littlebit_metal_fp64.metal").write_bytes(shader)
            path = module / "native" / MANIFEST
            path.write_text(json.dumps({**json.loads(path.read_bytes()), "metalSourceSha256": _sha(closure)}), encoding="utf-8")
        self.assertEqual(finalize(), final)
        (modules[1] / "kernels/mini_littlebit_metal_fp64.metal").write_bytes(b"foreign shader")
        with self.assertRaisesRegex(ValueError, "source"):
            finalize()


if __name__ == "__main__":
    unittest.main()
