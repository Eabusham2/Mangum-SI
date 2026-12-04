"""Pure lock/parser fixtures; never install dependencies or build a worker."""

import importlib.util
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
from time import monotonic
import unittest
from pathlib import Path
from unittest.mock import patch


REPOSITORY = Path(__file__).resolve().parents[2]
INSTALLER_PATH = REPOSITORY / "scripts" / "install-engine-lock.py"
SPEC = importlib.util.spec_from_file_location("omni_engine_lock_fixture", INSTALLER_PATH)
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)
CUDA_SPEC = importlib.util.spec_from_file_location("omni_cuda_packaging_fixture", REPOSITORY / "scripts" / "build-mini-cuda-kernel.py")
CUDA_BUILD = importlib.util.module_from_spec(CUDA_SPEC)
CUDA_SPEC.loader.exec_module(CUDA_BUILD)
STAGE_SPEC = importlib.util.spec_from_file_location("omni_cuda_stage_fixture", REPOSITORY / "scripts" / "stage-mini-cuda-sidecar.py")
CUDA_STAGE = importlib.util.module_from_spec(STAGE_SPEC)
STAGE_SPEC.loader.exec_module(CUDA_STAGE)


def cuda_desktop_fixture(root, platform, architecture, payload, *, toolkit="12.8"):
    resources = root / "resources"
    cores = (resources / "engine/omni_core", resources / "engine-runtime/_internal/omni_core")
    for core in cores:
        (core / "native").mkdir(parents=True)
        (core / "kernels").mkdir()
        for source in CUDA_BUILD.SOURCES:
            shutil.copyfile(CUDA_BUILD.KERNELS / source, core / "kernels" / source)
    (resources / "licenses").mkdir()
    stage = root / "compiler-stage"
    stage.mkdir()
    name = "omni_mini_littlebit_cuda_f64" + (".dll" if platform == "win32" else ".so")
    spark = toolkit == "13.4"
    (stage / name).write_bytes(payload)
    receipt = {"file": name, "platform": platform, "architecture": architecture, "version": 1, "abi": 1,
               "format": "omni-mini-cuda-f64-kernel", "backend": "cuda", "sm": "121" if spark else None,
               "operations": ["mini-littlebit-ordered-f64"], "kernelDynamicDeviceAllocations": False,
               "sha256": hashlib.sha256(payload).hexdigest(), "sourceSha256": CUDA_BUILD.source_identity(cores[0] / "kernels"),
               "compiler": f"Cuda compilation tools, release {toolkit}, V{toolkit}.{92 if spark else 93}", "deviceQualificationPerformed": False}
    (stage / "mini-cuda-f64-manifest.json").write_text(json.dumps(receipt), encoding="utf-8")
    (stage / f"NVIDIA-CUDA-{toolkit}-LICENSE.txt").write_bytes(b"fixture license")
    return resources, cores, stage, receipt, payload


def linux_cuda_desktop_fixture(root, architecture, elf_machine):
    # A synthetic ELF header checks machine evidence without loading an executable.
    payload = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 3, elf_machine, 1,
                          0, 0, 0, 0, 64, 0, 0, 0, 0, 0)
    return cuda_desktop_fixture(root, "linux", architecture, payload)


def pe_fixture(machine, *, dll):
    dos = bytearray(64)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, len(dos))
    optional = b"\x0b\x02" + bytes(238)
    coff = struct.pack("<HHIIIHH", machine, 0, 0, 0, 0, len(optional), 0x2002 if dll else 0x0002)
    return bytes(dos) + b"PE\0\0" + coff + optional


class EngineSchemaLockContractFixtures(unittest.TestCase):
    def test_cuda_device_guards_compile_without_legacy_properties_and_refuse_query_failures(self):
        compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        if not compiler:
            self.skipTest("host CUDA guard fixture needs a C++17 compiler")
        source = (CUDA_BUILD.KERNELS / "mini_littlebit_cuda_f64.cu").read_text(encoding="utf-8")
        start = source.index("namespace {", source.index("#ifdef OMNI_MINI_DIRECT_CUDA"))
        guards = source[start:source.index("MINI_CUDA_EXPORT int omni_mini_cuda_direct_open(")]
        start = source.index("MINI_CUDA_EXPORT int omni_mini_cuda_direct_unified_uuid(")
        guards += source[start:source.index("MINI_CUDA_EXPORT int omni_mini_cuda_direct_open_unified(")]
        fixture = r'''
#include <cstdint>
#include <cstddef>
#include <cstring>
#define MINI_CUDA_EXPORT extern "C"
#ifdef WINDOWS_FIXTURE
#undef __linux__
#define _WIN32
#define OMNI_MINI_WINDOWS_UNIFIED_CUDA
#else
#undef _WIN32
#define __linux__
#endif
constexpr int cudaSuccess = 0, cudaComputeModeProhibited = 2, cudaDevAttrComputeMode = 20;
struct cudaDeviceProp {
    struct { char bytes[16]; } uuid;
    char luid[8]; unsigned luidDeviceNodeMask = 1;
    int integrated = 0, tccDriver = 0, major = 12;
#if CUDART_VERSION < 13000
    int computeMode = 0;
#endif
};
int mode = 0, query_error = 0;
cudaDeviceProp physical{};
int cudaDeviceGetAttribute(int* output, int attribute, int index) {
    if (attribute != cudaDevAttrComputeMode || index != 3) return 1;
    *output = mode; return query_error;
}
int cudaGetDeviceProperties(cudaDeviceProp* output, int) {
    *output = physical;
#if CUDART_VERSION < 13000
    output->computeMode = mode;
#endif
    return 0;
}
int cudaRuntimeGetVersion(int* output) { *output = CUDART_VERSION; return 0; }
int cudaDriverGetVersion(int* output) { *output = CUDART_VERSION; return 0; }
int cudaGetDeviceCount(int* output) { *output = 4; return 0; }
namespace windows_budget {
struct Reading { uint64_t budget = 100, used = 0; };
bool native_arm64_host() { return true; }
bool read_local_budget(const char*, unsigned, Reading&) { return true; }
}
'''
        checks = r'''
int main() {
    std::memset(physical.uuid.bytes, 1, 16);
    for (int scenario = 0; scenario < 3; ++scenario) {
        mode = scenario == 1 ? cudaComputeModeProhibited : 0;
        query_error = scenario == 2;
        char output[16]; std::memset(output, 7, 16);
        physical.integrated = 0;
        if ((omni_mini_cuda_direct_uuid(3, output) == 0) != (scenario == 0)) return 1;
        if (output[0] != (scenario == 0 ? 1 : 7)) return 2;
        physical.integrated = 1; std::memset(output, 7, 16);
        if ((omni_mini_cuda_direct_unified_uuid(3, output) == 0) != (scenario == 0)) return 3;
        if (output[0] != (scenario == 0 ? 1 : 7)) return 4;
    }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "cuda-device-guards.cpp"
            path.write_text(fixture + guards + checks, encoding="utf-8")
            deadline = monotonic() + 60
            for version, windows in ((13040, True), (13040, False), (12080, False)):
                with self.subTest(cuda=version, windows=windows):
                    binary = root / ("guards.exe" if sys.platform == "win32" else "guards")
                    command = [compiler, "-std=c++17", f"-DCUDART_VERSION={version}"]
                    if windows:
                        command.append("-DWINDOWS_FIXTURE")
                    # Keep compiler/linker byproducts in the owned fixture tree.
                    # Allow bounded startup without consuming the 120s suite cap.
                    compiled = subprocess.run([*command, str(path), "-o", str(binary)], cwd=root,
                                              capture_output=True, text=True, timeout=min(45, max(0.1, deadline - monotonic())))
                    self.assertEqual(compiled.returncode, 0, compiled.stderr)
                    subprocess.run([str(binary)], cwd=root, check=True, timeout=5)

    def test_windows_x64_python_selects_x64_lock_when_os_reports_arm64(self):
        with patch.object(INSTALLER.sys, "platform", "win32"), \
                patch.object(INSTALLER.platform, "machine", return_value="ARM64"), \
                patch.object(sysconfig, "get_platform", return_value="win-amd64"):
            self.assertEqual(INSTALLER.current_target(), "windows-x86_64")

    def test_native_arm64_uses_source_recipe_and_unsupported_windows_abis_are_rejected(self):
        for abi, error in (("win-arm64", "Native Windows ARM64 uses scripts/prepare-windows-arm64-runtime"),
                           ("win32", "Unsupported engine lock target")):
            with self.subTest(abi=abi), patch.object(INSTALLER.sys, "platform", "win32"), \
                    patch.object(INSTALLER.platform, "machine", return_value="AMD64"), \
                    patch.object(sysconfig, "get_platform", return_value=abi):
                with self.assertRaisesRegex(RuntimeError, error):
                    INSTALLER.current_target()

    def test_all_reviewed_schema_pins_and_wheel_hashes_match_every_target(self):
        INSTALLER.verify_all_locks()
        self.assertEqual(sum(len(values) for values in INSTALLER.TARGET_PACKAGES.values()), 159)
        for target in INSTALLER.TARGET_PACKAGES:
            with self.subTest(target=target):
                pins = INSTALLER.parse_lock(INSTALLER.lock_path(target))
                for name in (*INSTALLER.SCHEMA_UNIVERSAL_WHEEL_HASHES, "rpds-py"):
                    self.assertEqual(pins[name], INSTALLER.COMMON_PINS[name])

    def test_substituted_universal_schema_hash_is_rejected_even_if_well_formed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "macos-arm64-py311.lock"
            source = INSTALLER.lock_path("macos-arm64").read_text(encoding="utf8")
            path.write_text(source.replace(INSTALLER.SCHEMA_UNIVERSAL_WHEEL_HASHES["jsonschema"], "0" * 64), encoding="utf8")
            with self.assertRaisesRegex(RuntimeError, "reviewed macos-arm64 schema wheel for jsonschema"):
                INSTALLER.parse_lock(path)

    def test_other_architecture_rpds_wheel_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "windows-x86_64-py311.lock"
            source = INSTALLER.lock_path("windows-x86_64").read_text(encoding="utf8")
            path.write_text(source.replace(
                INSTALLER.SCHEMA_RPDS_WHEEL_HASHES["windows-x86_64"],
                INSTALLER.SCHEMA_RPDS_WHEEL_HASHES["macos-arm64"],
            ), encoding="utf8")
            with self.assertRaisesRegex(RuntimeError, "reviewed windows-x86_64 schema wheel for rpds-py"):
                INSTALLER.parse_lock(path)

    def test_unreviewed_optional_format_dependency_is_not_part_of_worker_closure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "linux-x86_64-py311.lock"
            source = INSTALLER.lock_path("linux-x86_64").read_text(encoding="utf8")
            path.write_text(source + "fqdn==1.5.1 --hash=sha256:" + "0" * 64 + "\n", encoding="utf8")
            with self.assertRaisesRegex(RuntimeError, "package closure changed"):
                INSTALLER.parse_lock(path)

    def test_cuda128_uses_an_explicit_target_lock_without_changing_cpu(self):
        for target in ("linux-x86_64", "windows-x86_64"):
            with self.subTest(target=target):
                cpu = INSTALLER.parse_lock(INSTALLER.lock_path(target))
                cuda = INSTALLER.parse_lock(INSTALLER.lock_path(target, "cuda128"))
                self.assertEqual(cpu["torch"], "2.10.0+cpu")
                self.assertEqual(cuda["torch"], "2.10.0+cu128")
                self.assertTrue(all(cuda[name] == version for name, version in cpu.items() if name != "torch"))
                self.assertEqual("triton" in cuda, target.startswith("linux-"))
        with self.assertRaisesRegex(RuntimeError, "cuda128.*not available"):
            INSTALLER.lock_path("linux-aarch64", "cuda128")

    def test_cuda_lock_rejects_substituted_valid_looking_wheel_hash(self):
        original = INSTALLER.lock_path("linux-x86_64", "cuda128")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / original.name
            lines = original.read_text(encoding="utf8").splitlines()
            rows = [line.rsplit(":", 1)[0] + ":" + "0" * 64 if line.startswith("cuda-bindings==") else line for line in lines]
            path.write_text("\n".join(rows) + "\n", encoding="utf8")
            with self.assertRaisesRegex(RuntimeError, "reviewed .*cuda128 wheel closure"):
                INSTALLER.parse_lock(path)

    def test_cuda_worker_cannot_turn_a_missing_stage_into_cpu_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            distribution = Path(directory)
            stage = distribution / "not-staged"
            with self.assertRaisesRegex(ValueError, "needs its selected compiler stage"):
                CUDA_BUILD.verify_worker(distribution, stage, required_toolkit="12.8")
            self.assertFalse(CUDA_BUILD.verify_worker(distribution, stage, expect_absent=True)["built"])
            stage.mkdir()
            with self.assertRaisesRegex(ValueError, "default worker must not contain"):
                CUDA_BUILD.verify_worker(distribution, stage, expect_absent=True)

    def test_cuda_sidecar_seals_both_desktop_workers_without_cuda_torch(self):
        for architecture, machine in (("x86_64", 62), ("aarch64", 183)):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as directory, \
                    patch.object(CUDA_BUILD.sys, "platform", "linux"), \
                    patch.object(CUDA_BUILD.platform, "machine", return_value=architecture):
                resources, cores, stage, receipt, payload = linux_cuda_desktop_fixture(Path(directory).resolve(), architecture, machine)
                self.assertEqual(CUDA_BUILD.stage_desktop_package(resources, stage)["manifest"], receipt)
                for core in cores:
                    self.assertEqual((core / "native" / receipt["file"]).read_bytes(), payload)
                self.assertEqual((resources / "licenses/NVIDIA-CUDA-12.8-LICENSE.txt").read_bytes(), b"fixture license")
                self.assertTrue(CUDA_BUILD.verify_desktop_package(resources, stage)["sourceAndFrozenCopiesVerified"])
                with self.assertRaises(FileExistsError):
                    CUDA_BUILD.stage_desktop_package(resources, stage)
                (cores[1] / "native" / receipt["file"]).write_bytes(payload + b"modified")
                with self.assertRaisesRegex(ValueError, "changed the selected artifact bytes"):
                    CUDA_BUILD.verify_desktop_package(resources, stage)

    def test_linux_arm_cuda_sidecar_rejects_a_resealed_x64_elf_before_copy(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(CUDA_BUILD.sys, "platform", "linux"), \
                patch.object(CUDA_BUILD.platform, "machine", return_value="aarch64"):
            resources, cores, stage, _, _ = linux_cuda_desktop_fixture(Path(directory).resolve(), "aarch64", 62)
            with self.assertRaisesRegex(ValueError, "ELF.*architecture"):
                CUDA_BUILD.stage_desktop_package(resources, stage)
            for core in cores:
                self.assertEqual(list((core / "native").iterdir()), [])

    def test_linux_cuda_static_linker_searches_component_and_full_toolkit_library_layouts(self):
        # Omitting nvcc's -L option reproduces CI's missing cudadevrt/cudart_static
        # failure: LD_LIBRARY_PATH alone serves the loader, not the static linker.
        class CompileBoundary(Exception):
            pass

        for architecture, library_directory in (("x86_64", "lib"), ("aarch64", "lib"), ("x86_64", "lib64")):
            with self.subTest(architecture=architecture, library_directory=library_directory), \
                    tempfile.TemporaryDirectory() as directory, \
                    patch.object(CUDA_BUILD.sys, "platform", "linux"), \
                    patch.object(CUDA_BUILD.platform, "machine", return_value=architecture):
                root = Path(directory).resolve()
                compiler = root / "toolkit/bin/nvcc"
                compiler.parent.mkdir(parents=True)
                library = root / "toolkit" / library_directory
                library.mkdir()

                def stop_at_compile(command, **options):
                    self.assertEqual(command[0], str(compiler))
                    self.assertIn("-L" + str(library), command)
                    self.assertEqual(command[command.index("--cudart") + 1], "static")
                    self.assertIn(str(library), options["env"]["LD_LIBRARY_PATH"].split(CUDA_BUILD.os.pathsep))
                    raise CompileBoundary

                with patch.object(CUDA_BUILD, "_compiler_version", return_value="Cuda compilation tools, release 12.8, V12.8.93"), \
                        patch.object(CUDA_BUILD.subprocess, "run", side_effect=stop_at_compile):
                    with self.assertRaises(CompileBoundary):
                        CUDA_BUILD.build(str(compiler), root / "out", None, required_toolkit="12.8", direct=True)
                self.assertFalse((root / "out").exists())

    def test_windows_arm64_cuda_uses_x64_pe_and_a_spark_compiler_profile(self):
        for machine in (0x8664, 0xAA64):
            with self.subTest(machine=machine), tempfile.TemporaryDirectory() as directory, \
                    patch.object(CUDA_BUILD.sys, "platform", "win32"), \
                    patch.object(CUDA_BUILD.platform, "machine", return_value="ARM64"), \
                    patch.object(sysconfig, "get_platform", return_value="win-amd64"):
                resources, cores, stage, receipt, payload = cuda_desktop_fixture(Path(directory).resolve(), "win32", "amd64",
                    pe_fixture(machine, dll=True), toolkit="13.4")
                worker = resources / "engine-runtime/omni-engine.exe"
                worker.write_bytes(pe_fixture(0x8664, dll=False))
                if machine == 0xAA64:
                    with self.assertRaisesRegex(ValueError, "x64 PE"):
                        CUDA_BUILD.stage_desktop_package(resources, stage, desktop_arch="arm64")
                    self.assertTrue(all(not any((core / "native").iterdir()) for core in cores))
                    continue
                verified = CUDA_BUILD.stage_desktop_package(resources, stage, desktop_arch="arm64")
                self.assertEqual(verified["manifest"], receipt)
                self.assertEqual(verified["workerArchitecture"], "x64")
                self.assertEqual(verified["desktopArchitecture"], "arm64")
                for core in cores:
                    self.assertEqual((core / "native" / receipt["file"]).read_bytes(), payload)
                self.assertTrue((resources / "licenses/NVIDIA-CUDA-13.4-LICENSE.txt").is_file())
                worker.write_bytes(pe_fixture(0xAA64, dll=False))
                with self.assertRaisesRegex(ValueError, "x64 PE"):
                    CUDA_BUILD.verify_desktop_package(resources, stage, desktop_arch="arm64")

    def test_native_windows_arm64_sidecar_matches_both_real_pe_machine_fields(self):
        for dll_machine, worker_machine, expected in (
                (0xAA64, 0xAA64, True), (0x8664, 0xAA64, False), (0xAA64, 0x8664, False)):
            with self.subTest(dll=dll_machine, worker=worker_machine), tempfile.TemporaryDirectory() as directory, \
                    patch.object(CUDA_BUILD.sys, "platform", "win32"), \
                    patch.object(sysconfig, "get_platform", return_value="win-arm64"):
                resources, cores, stage, receipt, payload = cuda_desktop_fixture(Path(directory).resolve(), "win32", "arm64",
                    pe_fixture(dll_machine, dll=True), toolkit="13.4")
                (resources / "engine-runtime/omni-engine.exe").write_bytes(pe_fixture(worker_machine, dll=False))
                if not expected:
                    with self.assertRaisesRegex(ValueError, "ARM64 PE"):
                        CUDA_BUILD.stage_desktop_package(resources, stage, desktop_arch="arm64")
                    self.assertTrue(all(not any((core / "native").iterdir()) for core in cores))
                    continue
                result = CUDA_BUILD.stage_desktop_package(resources, stage, desktop_arch="arm64")
                self.assertEqual(result["workerArchitecture"], "arm64")
                self.assertEqual(result["desktopArchitecture"], "arm64")
                self.assertEqual(result["manifest"], receipt)
                self.assertFalse(result["deviceQualificationPerformed"])
                for core in cores:
                    self.assertEqual((core / "native" / receipt["file"]).read_bytes(), payload)
                self.assertEqual(CUDA_BUILD.verify_desktop_package(resources, stage, desktop_arch="arm64"), result)

    def test_native_windows_arm64_sidecar_starts_at_the_pinned_native_toolkit_boundary(self):
        class DownloadBoundary(Exception):
            pass

        def stop_at_download(target, artifact, directory):
            self.assertEqual(target, "windows-arm64")
            self.assertEqual(artifact, ("cuda_nvcc-windows-arm64-13.4.92-archive.zip", 30382921,
                "8ca6e46052dba9e1a3e72d071ce83079e7edf70020f94eac54de55689b0d2141"))
            raise DownloadBoundary

        for process_arch in ("win-arm64", "win-amd64"):
            with self.subTest(process_arch=process_arch), tempfile.TemporaryDirectory() as directory, \
                    patch.object(CUDA_STAGE.sys, "platform", "win32"), \
                    patch.object(CUDA_STAGE.platform, "machine", return_value="ARM64"), \
                    patch.object(sysconfig, "get_platform", return_value=process_arch), \
                    patch.object(CUDA_STAGE.sys, "argv", ["stage-mini-cuda-sidecar.py", "--profile",
                        "windows-arm64-native-spark", "--output-directory", str(Path(directory) / "out")]), \
                    patch.object(CUDA_STAGE, "_download", side_effect=stop_at_download) as network:
                if process_arch == "win-arm64":
                    with self.assertRaises(DownloadBoundary):
                        CUDA_STAGE.main()
                else:
                    with self.assertRaises(SystemExit):
                        CUDA_STAGE.main()
                    network.assert_not_called()

    def test_linux_arm_cuda_sidecar_download_uses_the_native_sbsa_archive(self):
        # Stop at the first network boundary: no network, toolchain, or GPU in this fixture.
        class DownloadBoundary(Exception):
            pass

        def stop_at_download(url, *, timeout):
            self.assertEqual(url, "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-sbsa/"
                                 "cuda_nvcc-linux-sbsa-12.8.93-archive.tar.xz")
            raise DownloadBoundary

        for architecture in ("aarch64", "arm64"):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as directory, \
                    patch.object(CUDA_STAGE.sys, "platform", "linux"), \
                    patch.object(CUDA_STAGE.platform, "machine", return_value=architecture), \
                    patch.object(CUDA_STAGE.sys, "argv", ["stage-mini-cuda-sidecar.py", "--output-directory", str(Path(directory) / "out")]), \
                    patch.object(CUDA_STAGE, "urlopen", side_effect=stop_at_download):
                with self.assertRaises(DownloadBoundary):
                    CUDA_STAGE.main()


if __name__ == "__main__":
    unittest.main()
