"""Separate ABI2 build/load custody, no Torch, worker, brain or package build."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import test_native_kernel_packaging_integrity as Existing

ROOT = Path(__file__).resolve().parents[2]
P = "owned_ultra_packaging_only"
package = types.ModuleType(P); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[P] = package
K = __import__(P + ".ultra_native_kernel", fromlist=["ultra_native_kernel"])
spec = importlib.util.spec_from_file_location("owned_ultra_kernel_builder", ROOT / "scripts/build-ultra-native-kernels.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)


class UltraKernelPackagingCases(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ultra-kernel-custody-")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_unbuilt_developer_reference_is_explicit_but_packaged_absence_refuses(self):
        self.assertIsNone(K._load_packaged_ultra_kernel(self.root, required=False))
        with self.assertRaisesRegex(RuntimeError, "Packaged Ultra CPU kernel is missing"):
            K._load_packaged_ultra_kernel(self.root, required=True)

    def test_abi2_macho_custody_never_accepts_the_legacy_library_identity(self):
        raw = Existing.dylib(library_name="omni_ultra_packed_kernel.dylib")
        identity = Existing.I.macho_payload("unused", raw=raw, library_name="omni_ultra_packed_kernel.dylib")
        changed = Existing.dylib(signed=True, relocated=True, library_name="omni_ultra_packed_kernel.dylib")
        self.assertEqual(identity["sha256"], Existing.I.macho_payload("unused", raw=changed,
            library_name="omni_ultra_packed_kernel.dylib")["sha256"])
        with self.assertRaisesRegex(ValueError, "foreign library"):
            Existing.I.macho_payload("unused", raw=raw)

    def test_actual_tiny_abi2_build_and_loader_preserve_abi1_artifacts(self):
        native, source = self.root / "native", self.root / "kernels"
        native.mkdir(); source.mkdir()
        prior = b"ordinary ABI1 manifest stays unchanged\n"
        (native / "manifest.json").write_bytes(prior)
        shutil.copy2(ROOT / "engine/omni_core/kernels/ultra_weighted_ternary.cpp", source)
        manifest = B.build(native)
        self.assertEqual((native / "manifest.json").read_bytes(), prior)
        self.assertEqual(manifest["abi"], 2)
        self.assertEqual(json.loads((native / "ultra-manifest.json").read_text()), manifest)
        kernel = K._load_packaged_ultra_kernel(self.root, required=True)
        matrix = K.UltraConnectionMatrix.from_values(1, 2, (1, -1), (26, 16))
        self.assertEqual(kernel.forward(matrix, [[2, 3]], dtype="i8"), [[4]])
        altered = dict(manifest, abi=1)
        (native / "ultra-manifest.json").write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "ABI/platform/source identity"):
            K._load_packaged_ultra_kernel(self.root, required=True)
        (native / "ultra-manifest.json").write_text(json.dumps(manifest))
        with (source / "ultra_weighted_ternary.cpp").open("ab") as stream: stream.write(b"\n// changed source\n")
        with self.assertRaisesRegex(ValueError, "exact current source"):
            K._load_packaged_ultra_kernel(self.root, required=True)

    def test_abi2_signed_copy_reseals_only_its_exact_compiled_profile(self):
        module = self.root / "module"
        (module / "native").mkdir(parents=True); (module / "kernels").mkdir()
        source = module / "kernels/ultra_weighted_ternary.cpp"; source.write_bytes(b"tiny owned source")
        library = module / "native/omni_ultra_packed_kernel.dylib"
        raw = Existing.dylib(library_name=library.name); library.write_bytes(raw)
        payload = Existing.I.macho_payload(library, library_name=library.name)
        manifest = {"abi": 2, "platform": "darwin", "architecture": payload["architecture"],
            "sourceSha256": hashlib.sha256(source.read_bytes()).hexdigest(), "sha256": hashlib.sha256(raw).hexdigest(),
            "file": library.name, "machoPayloadVersion": 1, "machoPayloadSha256": payload["sha256"]}
        pointer = module / "native/ultra-manifest.json"; pointer.write_text(json.dumps(manifest))
        compiled = Existing.I.checked_compiled_manifest(module, abi=2)
        library.write_bytes(Existing.dylib(signed=True, relocated=True, library_name=library.name))
        report = Existing.I.finalize_manifest(module, self.root, compiled_manifest=compiled, abi=2)
        self.assertTrue(report["compiledPayloadUnchanged"])
        self.assertEqual(json.loads(pointer.read_text())["sha256"], hashlib.sha256(library.read_bytes()).hexdigest())
        self.assertFalse((module / "native/manifest.json").exists())
        with self.assertRaises(ValueError): Existing.I.finalize_manifest(module, self.root, compiled_manifest=compiled, abi=True)

    def test_actual_primary_abi2_loader_runs_the_batched_integer_primitive_without_state_changes(self):
        kernel = K._load_packaged_ultra_kernel(ROOT / "engine/omni_core", required=True)
        rows, width, samples = 3, 17, 5
        matrix = K.UltraConnectionMatrix.from_values(rows, width,
            ((i % 3) - 1 for i in range(rows * width)),
            ((i % 26) + 1 for i in range(rows * width)),
            (i % 16 for i in range(rows * width)))
        identity = matrix.identity()
        values = [[(i * 17 + sample * 31) % 256 - 128 for i in range(width)] for sample in range(samples)]
        self.assertEqual(kernel.forward(matrix, values, dtype="i8"), matrix.forward(values))
        self.assertEqual(matrix.identity(), identity)


if __name__ == "__main__": unittest.main()
