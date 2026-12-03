"""Build-only signing/custody checks on owned tiny temporary bundle copies."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("owned_vulkan_packaging_integrity", ROOT / "scripts/packed_vulkan_integrity.py")
I = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(I)
BUILD_SPEC = importlib.util.spec_from_file_location("owned_vulkan_builder", ROOT / "scripts/build-packed-vulkan-kernels.py")
B = importlib.util.module_from_spec(BUILD_SPEC); BUILD_SPEC.loader.exec_module(B)
LINUX = B._LINUX_ARTIFACTS


class LinuxVulkanBuildCustody(unittest.TestCase):
    """Host-independent loader selection contracts, not a Linux hardware run."""

    @staticmethod
    def elf(path, architecture):
        header = bytearray(64)
        header[:7] = b"\x7fELF\x02\x01\x01"
        header[16:18] = (3).to_bytes(2, "little")
        header[18:20] = LINUX._ELF_ARCH[architecture].to_bytes(2, "little")
        path.write_bytes(header)

    def test_discovery_anchors_a_unique_matching_elf_in_system_roots(self):
        with tempfile.TemporaryDirectory(prefix="omni-linux-vulkan-custody-") as folder:
            root = Path(folder).resolve()
            first, second, outside = (root / name for name in ("first", "second", "outside"))
            for path in (first, second, outside): path.mkdir()
            real = first / "libvulkan.so.1.3.296"
            alias = first / B.LINUX_RUNTIME
            alias.symlink_to(real.name)
            self.elf(real, "x86_64")
            foreign = outside / B.LINUX_RUNTIME
            self.elf(foreign, "x86_64")
            with patch.object(LINUX, "_SYSTEM_LIB_DIRS", (first, second)), \
                    patch.object(LINUX, "_root_owned_path", return_value=True), \
                    patch.dict(os.environ, {"LD_LIBRARY_PATH": str(outside)}):
                self.assertEqual(LINUX.linux_system_loader("x86_64"), real)
                self.assertIsNone(LINUX.linux_system_loader("aarch64"))
                self.assertIsNone(LINUX._checked_linux_loader(foreign, "x86_64"))
                second_alias = second / B.LINUX_RUNTIME
                second_alias.symlink_to(foreign)
                self.assertIsNone(LINUX._checked_linux_loader(second_alias, "x86_64"))
                second_alias.unlink()
                second_alias.symlink_to(real)
                self.assertEqual(LINUX.linux_system_loader("x86_64"), real)  # Same real inode.
                second_alias.unlink()
                self.elf(second_alias, "x86_64")
                self.assertIsNone(LINUX.linux_system_loader("x86_64"))  # Ambiguous loaders decline.
            with patch.object(LINUX, "_SYSTEM_LIB_DIRS", (first,)), patch.object(LINUX, "_root_owned_path", return_value=False):
                self.assertIsNone(LINUX._checked_linux_loader(alias, "x86_64"))

    def test_missing_installed_loader_makes_no_candidate_output(self):
        with tempfile.TemporaryDirectory(prefix="omni-linux-vulkan-unavailable-") as folder:
            destination = Path(folder) / "native"
            with patch.object(LINUX, "linux_system_loader", return_value=None), self.assertRaises(B.LinuxBuildUnavailable):
                B.build_linux(destination)
            self.assertFalse(destination.exists())

    def test_only_current_discrete_main_grant_supplies_the_physical_uuid(self):
        gpu = "GPU-10111213-1415-1617-1819-1a1b1c1d1e1f"
        identifier, execution = "cuda:" + gpu, "cuda:7"
        grant = dict(device_id=identifier, execution_device=execution, memory_group_id=identifier)
        row = dict(id=identifier, executionDevice=execution, memoryGroupId=identifier, backend="cuda", unifiedMemory=False)
        self.assertEqual(LINUX.selected_discrete_uuid(grant, row), bytes(range(16, 32)))
        self.assertEqual(LINUX.selected_discrete_uuid({**grant, "physicalDeviceUuid": gpu}, row), bytes(range(16, 32)))
        for changes in ({"physicalDeviceUuid": gpu[:-1] + "0"}, {"execution_device": "cuda:0"},
                        {"memory_group_id": "ram:system"}, {"device_id": execution}):
            self.assertIsNone(LINUX.selected_discrete_uuid({**grant, **changes}, row))
        self.assertIsNone(LINUX.selected_discrete_uuid(grant, {**row, "unifiedMemory": True}))
        self.assertIsNone(LINUX.selected_discrete_uuid(grant, {**row, "backend": "mps"}))

    def test_only_exact_closed_bundle_yields_the_actual_system_loader(self):
        with tempfile.TemporaryDirectory(prefix="omni-linux-vulkan-integrity-") as folder:
            root = Path(folder).resolve()
            kernels, native = root / "kernels", root / "native"
            kernels.mkdir(); native.mkdir()
            for name in B.SOURCES: shutil.copy2(ROOT / "engine/omni_core/kernels" / name, kernels / name)
            binary = native / LINUX.LINUX_LIBRARY
            shader = native / LINUX.LINUX_SHADER
            pointer = native / LINUX.LINUX_MANIFEST
            loader = root / LINUX.LINUX_RUNTIME
            self.elf(binary, "x86_64"); self.elf(loader, "x86_64")
            with loader.open("ab") as stream: stream.write(b"actual distro file bytes")
            shader.write_bytes(b"\x03\x02\x23\x07" + bytes(16))
            manifest = dict(format="omni-vulkan-packed-integer-linux", version=1, abi=1, backend="vulkan",
                physicalBinding="exact-main-physical-device-uuid", platform="linux", architecture="x86_64",
                file=binary.name, shader=shader.name, runtime=LINUX.LINUX_RUNTIME, runtimePolicy="trusted-system-loader",
                operations=["standard16-i8-to-cpu-i64"], deviceQualificationPerformed=False, fixedBufferBytes=2097152,
                sourceSha256=B.source_identity(kernels), sha256=B.digest(binary), shaderSha256=B.digest(shader),
                buildRuntimeSha256="0" * 64, compiler="fixture", shaderCompiler="fixture")
            def verify(): return LINUX.verify_linux_bundle(root, "x86_64", source_identity=B.source_identity)
            with patch.object(LINUX, "linux_system_loader", return_value=loader):
                pointer.write_text(json.dumps(manifest))
                bundle = verify()
                self.assertEqual((bundle.binary, bundle.loader, bundle.fingerprint[3]), (binary, loader, B.digest(loader)))
                resources = root / "resources"
                frozen = resources / "engine-runtime/_internal/omni_core"
                for copy in (resources / "engine/omni_core", frozen):
                    shutil.copytree(native, copy / "native")
                    shutil.copytree(kernels, copy / "kernels")
                packaged = runpy.run_path(str(ROOT / "scripts/checks/verify-mini-vulkan-package.py"))["verify"]
                self.assertEqual(packaged(resources, "linux", "x64")["shaderSha256"], manifest["shaderSha256"])
                alternate = frozen / "native" / shader.name
                alternate.write_bytes(b"\x03\x02\x23\x07" + bytes(20))
                (frozen / "native" / pointer.name).write_text(json.dumps({**manifest, "shaderSha256": B.digest(alternate)}))
                with self.assertRaisesRegex(ValueError, "package receipts differ"):
                    packaged(resources, "linux", "x64")
                for changes in ({"runtime": "../libvulkan.so.1"}, {"architecture": "aarch64"},
                                {"sha256": "1" * 64}, {"deviceQualificationPerformed": True}):
                    pointer.write_text(json.dumps({**manifest, **changes}))
                    with self.assertRaises(ValueError): verify()
                pointer.write_text(json.dumps(manifest))
                shader.write_bytes(b"\x03\x02\x23\x07" + bytes(20))
                with self.assertRaises(ValueError): verify()
                shader.unlink(); shader.symlink_to(loader)
                with self.assertRaises(ValueError): verify()


class WindowsVulkanBuildCustody(unittest.TestCase):
    @staticmethod
    def pe(path, machine):
        image = bytearray(90)
        image[:2] = b"MZ"
        image[60:64] = (64).to_bytes(4, "little")
        image[64:68] = b"PE\0\0"
        image[68:70] = machine.to_bytes(2, "little")
        image[86:88] = (0x2000).to_bytes(2, "little")
        image[88:90] = b"\x0b\x02"
        path.write_bytes(image)

    def test_offline_windows_package_requires_the_exact_shim_arch_but_not_a_gpu_loader(self):
        with tempfile.TemporaryDirectory(prefix="omni-windows-vulkan-integrity-") as folder:
            root = Path(folder).resolve()
            native, kernels = root / "native", root / "kernels"
            native.mkdir(); kernels.mkdir()
            for name in B.SOURCES: shutil.copy2(ROOT / "engine/omni_core/kernels" / name, kernels / name)
            binary, shader = native / LINUX.WINDOWS_LIBRARY, native / LINUX.WINDOWS_SHADER
            self.pe(binary, 0x8664)
            shader.write_bytes(b"\x03\x02\x23\x07" + bytes(16))
            manifest = dict(format="omni-vulkan-packed-integer-windows", version=1, abi=1, backend="vulkan",
                platform="windows", architecture="amd64", physicalBinding="exact-main-physical-device-uuid",
                file=binary.name, shader=shader.name, runtime=LINUX.WINDOWS_RUNTIME, runtimePolicy="trusted-system-loader",
                operations=["mini-packed-i64-to-cpu-i64"], deviceQualificationPerformed=False, fixedBufferBytes=2097152,
                sourceSha256=B.source_identity(kernels), sha256=B.digest(binary), shaderSha256=B.digest(shader),
                compiler="fixture", shaderCompiler="fixture")
            pointer = native / LINUX.WINDOWS_MANIFEST
            pointer.write_text(json.dumps(manifest))
            with patch.object(LINUX, "windows_system_loader", return_value=None):
                def verify(*, require_loader=True):
                    return LINUX.verify_windows_bundle(root, "amd64", source_identity=B.source_identity, require_loader=require_loader)
                bundle = verify(require_loader=False)
                self.assertEqual(bundle.fingerprint[:3], tuple(manifest[name] for name in ("sourceSha256", "sha256", "shaderSha256")))
                self.assertIsNone(bundle.loader)
                with self.assertRaises(ValueError): verify()
                self.pe(binary, 0xaa64)  # A worker shim (unlike System32's loader) cannot be another ABI.
                pointer.write_text(json.dumps({**manifest, "sha256": B.digest(binary)}))
                with self.assertRaises(ValueError): verify(require_loader=False)


class VulkanPackagingCustody(unittest.TestCase):
    def setUp(self):
        requested = os.environ.get("OMNI_TEST_VULKAN_DIRECTORY")
        if sys.platform != "darwin" or not requested:
            self.skipTest("explicit normal-builder Mach-O bundle required")
        if Path(requested).resolve() != (ROOT / "engine/omni_core/native").resolve():
            self.skipTest("signing custody requires the current normal primary bundle")
        self.compiled = I.checked_compiled_manifest(ROOT / "engine/omni_core")
        if self.compiled is None: self.skipTest("Vulkan adapter is not built")
        self.directory = tempfile.TemporaryDirectory(prefix="omni-vulkan-package-custody-")
        self.addCleanup(self.directory.cleanup)
        self.package = Path(self.directory.name)
        self.module = self.package / "_internal/omni_core"
        native, sources = self.module / "native", self.module / "kernels"
        native.mkdir(parents=True); sources.mkdir()
        for name in I.SOURCES:
            shutil.copy2(ROOT / "engine/omni_core/kernels" / name, sources / name)
        for name in (I.POINTER, *(self.compiled[key] for key in ("file", "runtime", "shader", "license"))):
            shutil.copy2(ROOT / "engine/omni_core/native" / name, native / name)

    def finalize(self):
        return I.finalize_manifest(self.module, self.package, compiled_manifest=self.compiled)

    def test_unmodified_compiler_artifacts_keep_their_exact_source_and_payload(self):
        result = self.finalize()
        self.assertTrue(result["compiledPayloadUnchanged"])
        self.assertEqual(result["sha256"], self.compiled["sha256"])
        self.assertEqual(result["runtimeSha256"], self.compiled["runtimeSha256"])
        self.assertEqual(I.checked_compiled_manifest(self.module), self.compiled)

    def test_ad_hoc_signatures_reseal_only_the_same_compiled_machine_payload(self):
        for key in ("file", "runtime"):
            subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(self.module / "native" / self.compiled[key])],
                check=True, capture_output=True, timeout=15)
        result = self.finalize()
        self.assertTrue(result["compiledPayloadUnchanged"])
        current = json.loads((self.module / "native" / I.POINTER).read_text())
        self.assertEqual(current["sha256"], I.digest(self.module / "native" / current["file"]))
        self.assertEqual(current["runtimeSha256"], I.digest(self.module / "native" / current["runtime"]))
        self.assertEqual(current["machoPayloadSha256"], self.compiled["machoPayloadSha256"])
        self.assertEqual(current["runtimeMachOPayloadSha256"], self.compiled["runtimeMachOPayloadSha256"])

    def test_changed_machine_code_cannot_be_blessed_as_a_signing_change(self):
        for key in ("file", "runtime"):
            path = self.module / "native" / self.compiled[key]
            original = path.read_bytes()
            changed = bytearray(original); changed[4096] ^= 1; path.write_bytes(changed)
            try:
                with self.assertRaises(ValueError): self.finalize()
            finally:
                path.write_bytes(original)

    def test_shader_license_and_source_changes_cannot_be_resealed(self):
        paths = [self.module / "native" / self.compiled[key] for key in ("shader", "license")]
        paths.append(self.module / "kernels" / I.SOURCES[0])
        for path in paths:
            original = path.read_bytes(); path.write_bytes(original + b"x")
            try:
                with self.assertRaises(ValueError): self.finalize()
            finally:
                path.write_bytes(original)

    def test_even_identical_external_symlink_bytes_have_no_package_custody(self):
        path = self.module / "native" / self.compiled["runtime"]
        path.unlink()
        path.symlink_to(ROOT / "engine/omni_core/native" / self.compiled["runtime"])
        with self.assertRaises(ValueError): self.finalize()


if __name__ == "__main__": unittest.main()
