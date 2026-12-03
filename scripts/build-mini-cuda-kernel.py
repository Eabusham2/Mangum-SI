"""Build and package an optional Mini binary for runtime CUDA qualification.

The builder does not start CUDA work. An artifact is not evidence that the
operation matches the CPU reference or runs faster on a particular device.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile

KERNELS = Path(__file__).resolve().parents[1] / "engine/omni_core/kernels"
SOURCES = ("mini_littlebit_cuda_arithmetic.h", "mini_littlebit_cuda_f64.cu", "mini_littlebit_cuda_windows_budget.h")
LIBRARIES = ("omni_mini_littlebit_cuda_f64.so", "omni_mini_littlebit_cuda_f64.dll")
MANIFEST = "mini-cuda-f64-manifest.json"
NVIDIA_LICENSE = "NVIDIA-CUDA-12.8-LICENSE.txt"
NVIDIA_SPARK_LICENSE = "NVIDIA-CUDA-13.4-LICENSE.txt"
DIRECT_EXPORTS = ("omni_mini_cuda_direct_abi", "omni_mini_cuda_direct_devices", "omni_mini_cuda_direct_uuid",
                  "omni_mini_cuda_direct_open", "omni_mini_cuda_direct_project", "omni_mini_cuda_direct_close")
LINUX_DIRECT_EXPORTS = (*DIRECT_EXPORTS, "omni_mini_cuda_direct_unified_uuid", "omni_mini_cuda_direct_open_unified")
WINDOWS_SPARK_DIRECT_EXPORTS = (*LINUX_DIRECT_EXPORTS, "omni_mini_cuda_direct_windows_budget")
DIRECT_GPU_TARGETS = ("60", "70", "75", "80", "86", "89", "90", "100", "120")
LINUX_ELF_MACHINES = {"amd64": 62, "x86_64": 62, "aarch64": 183, "arm64": 183}
WINDOWS_PE_MACHINES = {"amd64": (0x8664, "x64"), "x86_64": (0x8664, "x64"), "arm64": (0xAA64, "ARM64")}


def source_identity(kernels=KERNELS):
    result = hashlib.sha256()
    for name in SOURCES:
        result.update(name.encode("ascii") + b"\0")
        result.update((kernels / name).read_bytes())
    return result.hexdigest()


def _require_toolkit(version, toolkit):
    expected = re.escape(toolkit)
    patch = "92" if toolkit == "13.4" else "[0-9]+"
    if not isinstance(version, str) or not re.search(
            rf"^Cuda compilation tools, release {expected}, V{expected}\.{patch}\s*$", version, re.MULTILINE):
        raise RuntimeError(f"The selected CUDA worker needs an actual nvcc release {toolkit} compiler.")


def _compiler_version(compiler, toolkit, environment=None):
    version = subprocess.check_output([compiler, "--version"], text=True, timeout=15, env=environment).strip()
    if not version or len(version) > 2048:
        raise RuntimeError("Invalid CUDA compiler version evidence")
    if toolkit is not None:
        _require_toolkit(version, toolkit)
    return version


def _windows_build_environment():
    # The release runner is not guaranteed to enter a VS Developer prompt.
    # Reuse the packed-worker compiler discovery without exporting its env.
    source = Path(__file__).with_name("build-native-kernels.py")
    spec = importlib.util.spec_from_file_location("omni_cuda_build_host_compiler", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.windows_msvc_environment(module.runtime_architecture())


def _require_static_cudart(binary, environment):
    # Link-time imports must not require either a toolkit runtime or an NVIDIA
    # driver on CPU-only hosts. The CUDA Runtime may discover the driver later.
    tool = "dumpbin" if sys.platform == "win32" else "readelf"
    command = shutil.which(tool, path=environment.get("PATH"))
    if command is None:
        raise RuntimeError(f"The direct Mini CUDA build needs its host {tool} dependency inspector")
    options = ["/nologo", "/dependents"] if sys.platform == "win32" else ["--dynamic"]
    imports = subprocess.check_output([command, *options, str(binary)], env=environment, text=True, timeout=15)
    if re.search(r"(?:cudart[^\s]*\.dll|nvcuda\.dll|libcuda(?:rt)?\.so)", imports, re.IGNORECASE):
        raise RuntimeError("The direct Mini CUDA library imports a dynamically linked CUDA runtime or driver")


def _runtime_architecture():
    if sys.platform == "win32":
        # On Arm64, platform.machine() can describe the OS, not the x64 worker.
        return sysconfig.get_platform().lower().removeprefix("win-")
    return platform.machine().lower()


def build(compiler, destination, sm, *, required_toolkit=None, direct=False):
    if sys.platform not in ("linux", "win32"):
        raise RuntimeError("Use a supported CUDA build host (Linux or Windows).")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a fresh destination for the unqualified Mini CUDA sidecar.")
    spark = required_toolkit == "13.4"
    architecture = _runtime_architecture()
    if spark and (sys.platform != "win32" or architecture not in WINDOWS_PE_MACHINES or not direct or sm != "121"):
        raise RuntimeError("The Windows on Arm CUDA profile needs a direct SM121 x64 or native ARM64 build")
    native_windows_arm = sys.platform == "win32" and architecture == "arm64"
    if native_windows_arm:
        if not spark:
            raise RuntimeError("The native Windows ARM64 sidecar needs the pinned CUDA 13.4 direct Spark profile")
        _file_seal(Path(compiler).absolute(), 64 * 1024 * 1024, pe_dll=False, pe_architecture=architecture)
    name = "omni_mini_littlebit_cuda_f64" + (".dll" if sys.platform == "win32" else ".so")
    environment = _windows_build_environment() if sys.platform == "win32" else os.environ.copy()
    cuda_root = Path(compiler).parent.parent
    if sys.platform != "win32":
        # NVIDIA's component archive lays out lib/, the full Toolkit lib64/.
        library_paths = [str(cuda_root / name) for name in ("lib", "lib64") if (cuda_root / name).is_dir()]
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (*library_paths, environment.get("LD_LIBRARY_PATH"))))
    version = _compiler_version(compiler, required_toolkit, environment)
    before = source_identity()
    with tempfile.TemporaryDirectory(prefix="omni-mini-cuda-build-") as temporary:
        binary = Path(temporary) / name
        command = [compiler, "-O3", "--std=c++17", "--shared", "--cudart", "static" if direct else "shared",
                   "--fmad=false", "--ftz=false"]
        if native_windows_arm:
            # MSVC discovery already selected the process's native ARM64 target.
            command.append("--use-local-env")
        if direct:
            # Isolated CPU-Torch host-transfer ABI; never shares Torch's stream.
            command.append("-DOMNI_MINI_DIRECT_CUDA")
            if sm is None:
                # Native images for supported desktop generations, with
                # forward-compatible PTX for devices not covered by a cubin.
                command.extend(f"--generate-code=arch=compute_{target},code=sm_{target}" for target in DIRECT_GPU_TARGETS)
                command.append("--generate-code=arch=compute_60,code=compute_60")
        if sys.platform != "win32":
            # The component archives use lib/, unlike nvcc's default lib64/.
            # LD_LIBRARY_PATH cannot resolve the static cudart/cudadevrt archives.
            command.extend("-L" + path for path in library_paths)
            command.append("-Xcompiler=-fPIC")
        if sm is not None:
            command.append("--gpu-architecture=sm_" + sm)
        command += [str(KERNELS / SOURCES[1]), "-o", str(binary)]
        subprocess.run(command, cwd=temporary, check=True, timeout=90, env=environment)
        if native_windows_arm:
            _file_seal(binary.resolve(strict=True), 64 * 1024 * 1024, pe_dll=True, pe_architecture=architecture)
        if direct:
            _require_static_cudart(binary, environment)
        # Only inspect exports. No dispatch or qualification occurs here.
        probe = ("import ctypes,os,sys; "
            "dll_dir=os.add_dll_directory(sys.argv[2]) if sys.platform=='win32' and sys.argv[2] else None; "
            "lib=ctypes.CDLL(sys.argv[1]); "
            "f=lib.omni_mini_cuda_f64_abi; f.argtypes=[]; f.restype=ctypes.c_int; "
            "assert f()==1; getattr(lib,'omni_mini_cuda_packed_f64_v1')")
        if direct:
            exports = WINDOWS_SPARK_DIRECT_EXPORTS if spark else LINUX_DIRECT_EXPORTS if sys.platform == "linux" else DIRECT_EXPORTS
            probe += (f"; [getattr(lib,name) for name in {exports!r}]; "
                "f=lib.omni_mini_cuda_direct_abi; f.argtypes=[]; f.restype=ctypes.c_int; assert f()==1")
        # The direct binary must load without the build-only CUDA libraries on
        # its search path. Neither ABI inspection calls a driver/device API.
        probe_environment = os.environ.copy() if direct else environment
        subprocess.run([sys.executable, "-I", "-c", probe, str(binary), "" if direct else str(cuda_root / "bin")],
                       check=True, timeout=15, env=probe_environment)
        if before != source_identity():
            raise RuntimeError("Mini CUDA kernel sources changed during the build")
        manifest = {"format": "omni-mini-cuda-f64-kernel", "version": 1, "abi": 1, "backend": "cuda",
            "platform": sys.platform, "architecture": architecture, "file": name, "sm": sm,
            "operations": ["mini-littlebit-ordered-f64"], "sourceSha256": before,
            "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "compiler": version,
            "deviceQualificationPerformed": False, "kernelDynamicDeviceAllocations": False}
        # The explicit new directory avoids replacing any installed library
        # or qualification receipt. A failed copy cannot publish a manifest.
        destination.mkdir(mode=0o700)
        with binary.open("rb") as origin, (destination / name).open("xb") as target:
            shutil.copyfileobj(origin, target, 65536)
            target.flush()
            os.fsync(target.fileno())
        with (destination / "mini-cuda-f64-manifest.json").open("x", encoding="utf-8") as target:
            json.dump(manifest, target, sort_keys=True)
            target.write("\n")
            target.flush()
            os.fsync(target.fileno())
    return manifest


def _require_windows_pe(stream, size, *, dll, architecture):
    machine, label = WINDOWS_PE_MACHINES[architecture]
    dos = stream.read(64)
    offset = int.from_bytes(dos[0x3C:0x40], "little")
    invalid = f"Mini CUDA requires matching {label} PE bytes for the selected Windows artifact"
    if dos[:2] != b"MZ" or not 64 <= offset <= size - 26:
        raise ValueError(invalid)
    stream.seek(offset)
    header = stream.read(26)
    characteristics = int.from_bytes(header[22:24], "little")
    optional_size = int.from_bytes(header[20:22], "little")
    if (header[:6] != b"PE\0\0" + machine.to_bytes(2, "little") or header[24:26] != b"\x0b\x02" or not characteristics & 2
            or bool(characteristics & 0x2000) != dll or not 2 <= optional_size <= size - offset - 24):
        raise ValueError(invalid)
    stream.seek(0)


def _file_seal(path, maximum, *, elf_machine=None, pe_dll=None, pe_architecture=None):
    def stamp(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or path.resolve(strict=True) != path or not 0 < before.st_size <= maximum:
        raise ValueError("Mini CUDA packaging requires its exact bounded regular artifact")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if stamp(os.fstat(stream.fileno())) != stamp(before):
            raise ValueError("Mini CUDA artifact changed before verification")
        if elf_machine is not None:
            header = stream.read(20)
            if header[:7] != b"\x7fELF\x02\x01\x01" or header[16:20] != b"\x03\x00" + elf_machine.to_bytes(2, "little"):
                raise ValueError("Mini CUDA ELF shared library does not match the package architecture")
            digest.update(header)
        if pe_dll is not None:
            if pe_architecture not in WINDOWS_PE_MACHINES:
                raise ValueError("Mini CUDA Windows verification requires an explicit worker architecture")
            _require_windows_pe(stream, before.st_size, dll=pe_dll, architecture=pe_architecture)
        for part in iter(lambda: stream.read(65536), b""):
            digest.update(part)
        if stamp(os.fstat(stream.fileno())) != stamp(before) or stamp(path.lstat()) != stamp(before):
            raise ValueError("Mini CUDA artifact changed during verification")
    return digest.hexdigest()


def _verify_cuda_runtime(root):
    if sys.platform == "win32":
        required = ("torch/lib/torch_cuda.dll", "torch/lib/cudart64_12.dll")
    else:
        # These are Torch 2.10.0's Linux _preload_cuda_deps directories,
        # not arbitrary libraries a build host happened to have on PATH.
        required = ("torch/lib/libtorch_cuda.so", "nvidia/cuda_runtime/lib/libcudart.so.12", *(
            f"nvidia/{package}/lib/{name}.so.*[0-9]" for package, name in (
                ("cublas", "libcublas"), ("cudnn", "libcudnn"), ("cuda_nvrtc", "libnvrtc"),
                ("cuda_nvrtc", "libnvrtc-builtins"), ("cuda_cupti", "libcupti"), ("cufft", "libcufft"),
                ("curand", "libcurand"), ("nvjitlink", "libnvJitLink"), ("cusparse", "libcusparse"),
                ("cusparselt", "libcusparseLt"), ("cusolver", "libcusolver"), ("nccl", "libnccl"),
                ("nvshmem", "libnvshmem_host"), ("cufile", "libcufile"))))
    for pattern in required:
        if not any(path.is_file() and path.resolve(strict=True).is_relative_to(root) and path.stat().st_size
                   for path in root.glob(pattern)):
            raise ValueError(f"The cuda128 frozen worker is missing {pattern}.")


def _artifact_names(directory):
    return {name for name in (*LIBRARIES, MANIFEST) if os.path.lexists(directory / name)}


def _compiler_pair(core, staged_directory, required_toolkit, *, desktop=False):
    stage = Path(staged_directory).absolute()
    if stage.is_symlink() or not stage.is_dir() or stage.resolve(strict=True) != stage:
        raise ValueError("Mini CUDA compiler stage must be its original directory")
    name = LIBRARIES[1] if sys.platform == "win32" else LIBRARIES[0]
    architecture = _runtime_architecture()
    allowed_architectures = LINUX_ELF_MACHINES if sys.platform == "linux" else (
        WINDOWS_PE_MACHINES if required_toolkit == "13.4" else ("amd64", "x86_64"))
    license_name = NVIDIA_SPARK_LICENSE if required_toolkit == "13.4" else NVIDIA_LICENSE
    staged_names = {name, MANIFEST, license_name} if desktop else {name, MANIFEST}
    if sys.platform not in ("linux", "win32") or set(os.listdir(stage)) != staged_names:
        raise ValueError("Mini CUDA compiler stage must contain its exact platform binary/manifest pair")
    if desktop and architecture not in allowed_architectures:
        raise ValueError("Mini CUDA compiler stage has an unsupported desktop architecture")
    expected_manifest = _file_seal(stage / MANIFEST, 16 * 1024)
    # A matching JSON label alone is insufficient: bind the actual Linux
    # ELF machine to the native packaging host before copying the payload.
    elf_machine = LINUX_ELF_MACHINES.get(architecture) if desktop and sys.platform == "linux" else None
    expected_binary = _file_seal(stage / name, 64 * 1024 * 1024, elf_machine=elf_machine,
                                 pe_dll=True if desktop and sys.platform == "win32" else None,
                                 pe_architecture=architecture)
    manifest = json.loads((stage / MANIFEST).read_bytes())
    if (_file_seal(stage / MANIFEST, 16 * 1024) != expected_manifest or manifest.get("file") != name
            or manifest.get("platform") != sys.platform or manifest.get("architecture") != architecture
            or manifest.get("sha256") != expected_binary or manifest.get("deviceQualificationPerformed") is not False
            or manifest.get("format") != "omni-mini-cuda-f64-kernel" or manifest.get("backend") != "cuda"
            or manifest.get("version") != 1 or manifest.get("abi") != 1
            or manifest.get("operations") != ["mini-littlebit-ordered-f64"]
            or manifest.get("kernelDynamicDeviceAllocations") is not False):
        raise ValueError("Packaged Mini CUDA manifest does not describe the current unqualified artifact")
    for source in SOURCES:
        if _file_seal(core / "kernels" / source, 65536) != _file_seal(KERNELS / source, 65536):
            raise ValueError("Packaged Mini CUDA changed its native kernel source closure")
    if manifest.get("sourceSha256") != source_identity(core / "kernels"):
        raise ValueError("Packaged Mini CUDA source differs from the compiler receipt")
    if required_toolkit is not None:
        _require_toolkit(manifest.get("compiler"), required_toolkit)
    if desktop and manifest.get("sm") != ("121" if required_toolkit == "13.4" else None):
        raise ValueError("Mini CUDA compiler artifact does not match its selected desktop GPU target")
    return stage, name, manifest, expected_manifest, expected_binary


def _verify_pair(core, staged_directory, required_toolkit, *, desktop=False):
    _stage, name, manifest, expected_manifest, expected_binary = _compiler_pair(
        core, staged_directory, required_toolkit, desktop=desktop)
    native = core / "native"
    if _artifact_names(native) != {name, MANIFEST}:
        raise ValueError("Packaged Mini CUDA is missing its exact selected binary/manifest pair")
    if (_file_seal(native / MANIFEST, 16 * 1024) != expected_manifest or
            _file_seal(native / name, 64 * 1024 * 1024) != expected_binary):
        raise ValueError("Packaged Mini CUDA changed the selected artifact bytes")
    return {"built": True, "verified": True, "manifest": manifest, "manifestSha256": expected_manifest,
            "deviceQualificationPerformed": False}


def verify_worker(worker_root, staged_directory, *, required_toolkit=None, expect_absent=False):
    """Compare the frozen pair to the exact selected compiler output; no load or probes."""
    internal = Path(worker_root).resolve(strict=True) / "_internal"
    core = internal / "omni_core"
    packaged = _artifact_names(core / "native")
    if expect_absent and (packaged or os.path.lexists(staged_directory)):
        raise ValueError("The default worker must not contain a staged or packaged Mini CUDA artifact.")
    if not os.path.lexists(staged_directory):
        if required_toolkit is not None:
            raise ValueError("The cuda128 worker needs its selected compiler stage.")
        if packaged:
            raise ValueError("Packaged Mini CUDA contains an artifact not selected for this build")
        return {"built": False, "verified": True}
    result = _verify_pair(core, staged_directory, required_toolkit)
    if required_toolkit is not None:
        _verify_cuda_runtime(internal)
    return result


def _desktop_package_roots(resources):
    resources = Path(resources).resolve(strict=True)
    return (resources / "engine/omni_core", resources / "engine-runtime/_internal/omni_core"), resources / "licenses"


def _desktop_profile(resources, desktop_arch):
    architecture = _runtime_architecture()
    worker = architecture
    worker = "arm64" if worker in {"aarch64", "arm64"} else "x64" if worker in {"amd64", "x86_64"} else None
    shell = worker if desktop_arch is None else desktop_arch
    if sys.platform == "win32" and architecture in WINDOWS_PE_MACHINES and (
            worker == "x64" and shell in {"x64", "arm64"} or worker == shell == "arm64"):
        _file_seal(Path(resources).resolve(strict=True) / "engine-runtime/omni-engine.exe", 64 * 1024 * 1024,
                   pe_dll=False, pe_architecture=architecture)
        if shell == "arm64":
            return shell, worker, "13.4", NVIDIA_SPARK_LICENSE
    elif sys.platform != "linux" or worker is None or shell != worker:
        raise ValueError("Mini CUDA requires a matching Linux worker or an exact Windows shell/worker pair")
    return shell, worker, "12.8", NVIDIA_LICENSE


def verify_desktop_package(resources, staged_directory, *, desktop_arch=None):
    """Verify both worker copies, not drivers, hardware, or arithmetic."""
    shell, worker, toolkit, license_name = _desktop_profile(resources, desktop_arch)
    cores, licenses = _desktop_package_roots(resources)
    results = [_verify_pair(core, staged_directory, toolkit, desktop=True) for core in cores]
    license_digest = _file_seal(Path(staged_directory).absolute() / license_name, 1024 * 1024)
    if _file_seal(licenses / license_name, 1024 * 1024) != license_digest:
        raise ValueError("Packaged Mini CUDA changed its NVIDIA runtime license")
    if results[0] != results[1]:
        raise ValueError("Packaged Mini CUDA source and frozen worker copies differ")
    return {**results[0], "sourceAndFrozenCopiesVerified": True, "nvidiaLicenseSha256": license_digest,
            "desktopArchitecture": shell, "workerArchitecture": worker, "toolkitVersion": toolkit}


def stage_desktop_package(resources, staged_directory, *, desktop_arch=None):
    _, _, toolkit, license_name = _desktop_profile(resources, desktop_arch)
    cores, licenses = _desktop_package_roots(resources)
    natives = [core / "native" for core in cores]
    destinations = [*natives, licenses]
    if any(path.resolve(strict=True) != path for path in destinations):
        raise ValueError("Packaged Mini CUDA destinations must not be linked directories")
    if any(_artifact_names(native) for native in natives) or any(os.path.lexists(licenses / name) for name in (NVIDIA_LICENSE, NVIDIA_SPARK_LICENSE)):
        raise FileExistsError("Packaged desktop already contains a Mini CUDA artifact")
    for core in cores:
        stage, name, *_receipt = _compiler_pair(core, staged_directory, toolkit, desktop=True)
    _file_seal(stage / license_name, 1024 * 1024)
    copies = [(native, (name, MANIFEST)) for native in natives] + [(licenses, (license_name,))]
    for folder, filenames in copies:
        for filename in filenames:
            with (stage / filename).open("rb") as origin, (folder / filename).open("xb") as target:
                shutil.copyfileobj(origin, target, 65536)
    return verify_desktop_package(resources, staged_directory, desktop_arch=desktop_arch)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-directory", type=Path)
    action.add_argument("--verify-worker-root", type=Path)
    action.add_argument("--stage-desktop-package", type=Path, metavar="RESOURCES")
    action.add_argument("--verify-desktop-package", type=Path, metavar="RESOURCES")
    action.add_argument("--check-toolkit", choices=("12.8",))
    parser.add_argument("--staged-directory", type=Path, help="original compiler output for worker verification")
    parser.add_argument("--desktop-arch", choices=("x64", "arm64"), help="desktop shell architecture, distinct from the Windows worker")
    parser.add_argument("--if-available", action="store_true")
    parser.add_argument("--sm", help="Optional real target compute capability, e.g. 89")
    parser.add_argument("--require-toolkit", choices=("12.8",))
    parser.add_argument("--expect-absent", action="store_true", help="reject any Mini CUDA artifact in the default worker")
    arguments = parser.parse_args()
    desktop = arguments.stage_desktop_package or arguments.verify_desktop_package
    if desktop is not None:
        if (arguments.staged_directory is None or arguments.if_available or arguments.sm is not None
                or arguments.expect_absent or arguments.require_toolkit is not None):
            parser.error("Desktop sidecar custody requires its original --staged-directory and no build options")
        operation = stage_desktop_package if arguments.stage_desktop_package is not None else verify_desktop_package
        print(json.dumps(operation(desktop, arguments.staged_directory, desktop_arch=arguments.desktop_arch), sort_keys=True))
        return
    if arguments.desktop_arch is not None:
        parser.error("--desktop-arch is only used for desktop sidecar staging or verification")
    if arguments.verify_worker_root is not None:
        if (arguments.staged_directory is None or arguments.if_available or arguments.sm is not None
                or arguments.expect_absent and arguments.require_toolkit is not None):
            parser.error("Worker verification needs its original --staged-directory and no build options")
        result = verify_worker(arguments.verify_worker_root, arguments.staged_directory,
            required_toolkit=arguments.require_toolkit, expect_absent=arguments.expect_absent)
        print(json.dumps(result, sort_keys=True))
        return
    if arguments.staged_directory is not None or arguments.expect_absent:
        parser.error("--staged-directory and --expect-absent are only used for worker verification")
    if (arguments.check_toolkit is not None and (arguments.require_toolkit is not None or arguments.sm is not None)
            or arguments.if_available and (arguments.check_toolkit is not None or arguments.require_toolkit is not None)):
        parser.error("A required CUDA toolkit cannot be treated as optional")
    if arguments.sm is not None and re.fullmatch(r"[1-9][0-9]{1,2}", arguments.sm) is None:
        parser.error("--sm must be a two- or three-digit compute capability")
    setting = os.environ.get("OMNI_CUDA_COMPILER") or "nvcc"
    compiler = shutil.which(setting)
    if compiler is None:
        if not arguments.if_available:
            parser.error("Mini CUDA qualification needs the real nvcc compiler")
        print(json.dumps({"built": False, "reason": "vendor-compiler-unavailable"}, sort_keys=True))
        return
    if arguments.if_available and sys.platform not in ("linux", "win32"):
        print(json.dumps({"built": False, "reason": "unsupported-cuda-build-platform"}, sort_keys=True))
        return
    compiler = str(Path(compiler).resolve())
    if arguments.check_toolkit is not None:
        _compiler_version(compiler, arguments.check_toolkit)
        return
    manifest = build(compiler, arguments.output_directory, arguments.sm, required_toolkit=arguments.require_toolkit)
    print(json.dumps({"built": True, "manifest": manifest}, sort_keys=True))


if __name__ == "__main__":
    main()
