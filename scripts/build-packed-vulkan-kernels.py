"""Package the original Vulkan packed operator and its installed SDK runtime.

No hardware/model is run. The optional macOS adapter binds an already selected
MPS physical GPU; this is not Vulkan-only discovery or whole-brain placement.
Linux and Windows build UUID-bound shims against the system-loader contract.
The package never ships their loader or qualifies a user's physical GPU.
Missing SDK/compiler dependencies leave every established route unchanged.
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("packed_vulkan_integer.h", "packed_vulkan_integer.comp", "packed_vulkan_integer.cpp")
LIBRARY, SHADER, RUNTIME = "omni_vulkan_packed_integer.dylib", "packed_vulkan_integer.spv", "libMoltenVK.dylib"
LICENSE = "MoltenVK-LICENSE.txt"
LINUX_LIBRARY, LINUX_SHADER = "omni_vulkan_packed_integer.so", "packed_vulkan_integer_linux.spv"
LINUX_MANIFEST, LINUX_RUNTIME = "vulkan-integer-linux-manifest.json", "libvulkan.so.1"
_LINUX_EXPORTS = ("omni_vulkan_integer_create_linux_uuid", "omni_vulkan_integer_linux_uuid",
    "omni_vulkan_integer_project", "omni_vulkan_integer_poll", "omni_vulkan_integer_destroy",
    "omni_vulkan_integer_allocated_bytes")
_MINI_EXPORTS = tuple("omni_mini_vulkan_" + name for name in ("query", "create", "inspect", "project_i64"))
_SPEC = importlib.util.spec_from_file_location("omni_linux_vulkan_build_artifacts",
    ROOT / "engine/omni_core/linux_vulkan_artifacts.py")
_LINUX_ARTIFACTS = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_LINUX_ARTIFACTS)


class LinuxBuildUnavailable(RuntimeError): pass


class WindowsBuildUnavailable(RuntimeError): pass


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16384), b""):
            value.update(block)
    return value.hexdigest()


def source_identity(directory):
    value = hashlib.sha256()
    for name in SOURCES:
        value.update(name.encode("ascii") + b"\0")
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(16384), b""):
                value.update(block)
    return value.hexdigest()


def dependencies(sdk_root=None, glslang=None):
    sdk = Path(sdk_root or os.environ.get("OMNI_VULKAN_SDK", os.environ.get("VULKAN_SDK", "/opt/homebrew")))
    compiler = os.environ.get("CXX") or shutil.which("clang++")
    glslang = glslang or os.environ.get("OMNI_GLSLANG") or shutil.which("glslangValidator") or shutil.which("glslang")
    include = sdk / "include"
    driver = next((path for path in (sdk / "dynamic/dylib/macOS" / RUNTIME, sdk / "lib" / RUNTIME)
        if path.is_file()), None)
    license_path = next((path for path in (sdk / "LICENSE", sdk.parent / "LICENSE",
        sdk / "share/licenses/molten-vk/LICENSE") if path.is_file()), None)
    return compiler, glslang, include, driver, license_path


def _publish(destination, files):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for source in files:  # Publish the manifest last.
        target = destination / source.name
        staging = target.with_name(target.name + ".next")
        with staging.open("xb") as outgoing, source.open("rb") as incoming:
            shutil.copyfileobj(incoming, outgoing); outgoing.flush(); os.fsync(outgoing.fileno())
        staging.replace(target)


def _check_system_shim(binary, exports):
    subprocess.run([sys.executable, "-I", "-B", "-c", "import ctypes,sys; l=ctypes.CDLL(sys.argv[1]); "
        "l.omni_vulkan_integer_abi.restype=ctypes.c_int; assert l.omni_vulkan_integer_abi()==1; "
        "assert all(callable(getattr(l,n)) for n in sys.argv[2:])", str(binary), *exports], check=True, timeout=15)


def _compile_system_shader(glslang, kernels, shader):
    subprocess.run([glslang, "-V", "--target-env", "vulkan1.1", "-I" + str(kernels),
        str(kernels / SOURCES[1]), "-o", str(shader)], check=True, timeout=30)
    with shader.open("rb") as stream: body = stream.read(65537)
    if not 20 <= len(body) <= 65536 or len(body) % 4 or body[:4] != b"\x03\x02\x23\x07":
        raise RuntimeError("Vulkan shader is not the bounded SPIR-V contract")


def build_linux(destination, *, sdk_root=None, glslang=None):
    arch = platform.machine().lower()
    sdk = Path(sdk_root or os.environ.get("OMNI_VULKAN_SDK", os.environ.get("VULKAN_SDK", "/usr")))
    compiler = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
    glslang = glslang or os.environ.get("OMNI_GLSLANG") or shutil.which("glslangValidator") or shutil.which("glslang")
    include, loader = sdk / "include", _LINUX_ARTIFACTS.linux_system_loader(arch)
    if not compiler or not glslang or loader is None or not (include / "vulkan/vulkan.h").is_file():
        raise LinuxBuildUnavailable("Linux Vulkan needs a unique system loader for this architecture, Vulkan headers and glslang")
    kernels = ROOT / "engine/omni_core/kernels"
    source_hash, loader_hash = source_identity(kernels), digest(loader)
    versions = tuple(subprocess.check_output([tool, "--version"], text=True, timeout=10).strip()
        for tool in (compiler, glslang))
    if max(map(len, versions)) > 2048:
        raise RuntimeError("Vulkan compiler identity exceeds the closed metadata envelope")
    with tempfile.TemporaryDirectory(prefix="omni-linux-packed-vulkan-build-") as temporary:
        build_dir = Path(temporary)
        binary, shader = build_dir / LINUX_LIBRARY, build_dir / LINUX_SHADER
        _compile_system_shader(glslang, kernels, shader)
        subprocess.run([compiler, "-std=c++17", "-O3", "-shared", "-fPIC", "-fvisibility=hidden", "-pthread",
            "-I" + str(include), str(kernels / SOURCES[2]), "-ldl", "-o", str(binary)], check=True, timeout=60)
        if not _LINUX_ARTIFACTS.elf_shared_object(binary, arch):
            raise RuntimeError("Linux Vulkan builder emitted the wrong ELF architecture")
        # Verify the exact Linux C ABI without opening the loader or allocating
        # a physical GPU. Driver/window qualification belongs to runtime.
        _check_system_shim(binary, (*_LINUX_EXPORTS, *_MINI_EXPORTS))
        if (source_identity(kernels) != source_hash or _LINUX_ARTIFACTS.linux_system_loader(arch) != loader
                or digest(loader) != loader_hash):
            raise RuntimeError("Linux Vulkan source or system loader changed during compilation")
        # Different build hosts may have different distro loaders. Record the
        # observed file, but never bundle it or use its path as a run-time grant.
        manifest = {"format": "omni-vulkan-packed-integer-linux", "version": 1, "abi": 1,
            "backend": "vulkan", "physicalBinding": "exact-main-physical-device-uuid", "platform": "linux",
            "architecture": arch, "file": LINUX_LIBRARY, "shader": LINUX_SHADER, "runtime": LINUX_RUNTIME,
            "runtimePolicy": "trusted-system-loader", "buildRuntimeSha256": loader_hash,
            "operations": ["standard16-i8-to-cpu-i64"], "sourceSha256": source_hash,
            "sha256": digest(binary), "shaderSha256": digest(shader), "compiler": versions[0],
            "shaderCompiler": versions[1], "deviceQualificationPerformed": False, "fixedBufferBytes": 2097152}
        path = build_dir / LINUX_MANIFEST
        with path.open("x", encoding="utf-8") as stream: json.dump(manifest, stream, sort_keys=True); stream.write("\n")
        _publish(destination, (binary, shader, path))
    return manifest


def build_windows(destination, *, sdk_root=None, glslang=None):
    import sysconfig

    arch = sysconfig.get_platform().removeprefix("win-")
    sdk_value = sdk_root or os.environ.get("OMNI_VULKAN_SDK") or os.environ.get("VULKAN_SDK")
    include = Path(sdk_value) / "Include" if sdk_value else None
    sdk_shader = Path(sdk_value) / "Bin" / "glslangValidator.exe" if sdk_value else None
    glslang = (glslang or os.environ.get("OMNI_GLSLANG") or
        (str(sdk_shader) if sdk_shader and sdk_shader.is_file() else None) or shutil.which("glslangValidator") or shutil.which("glslang"))
    if not glslang or include is None or not (include / "vulkan/vulkan.h").is_file() or arch not in _LINUX_ARTIFACTS._PE_ARCH:
        raise WindowsBuildUnavailable("Windows Mini Vulkan needs the Vulkan SDK headers and glslang plus an x64/ARM64 C++ build environment")
    compiler_spec = importlib.util.spec_from_file_location("omni_vulkan_msvc", Path(__file__).with_name("build-native-kernels.py"))
    native_builder = importlib.util.module_from_spec(compiler_spec); compiler_spec.loader.exec_module(native_builder)
    environment = native_builder.windows_msvc_environment("x86_64" if arch == "amd64" else arch)
    compiler = shutil.which("cl", path=environment.get("PATH"))
    output = subprocess.run([compiler], env=environment, timeout=10, capture_output=True, text=True, errors="replace")
    compiler_version = next((line.strip() for line in (output.stderr + "\n" + output.stdout).splitlines() if line.strip()), "")
    shader_version = subprocess.check_output([glslang, "--version"], text=True, timeout=10).strip()
    if not all(0 < len(version) <= 2048 for version in (compiler_version, shader_version)):
        raise RuntimeError("Windows Vulkan compiler identity exceeds the closed metadata envelope")
    kernels = ROOT / "engine/omni_core/kernels"
    source_hash = source_identity(kernels)
    with tempfile.TemporaryDirectory(prefix="omni-windows-packed-vulkan-build-") as temporary:
        work = Path(temporary)
        binary = work / _LINUX_ARTIFACTS.WINDOWS_LIBRARY
        shader = work / _LINUX_ARTIFACTS.WINDOWS_SHADER
        _compile_system_shader(glslang, kernels, shader)
        compile_args = ["/nologo", "/std:c++17", "/O2", "/EHsc", "/MT", "/LD", "/I" + str(include),
            "/Fe:" + str(binary), str(kernels / SOURCES[2])]
        subprocess.run([compiler, *compile_args], cwd=work, env=environment, check=True, timeout=60)
        if not _LINUX_ARTIFACTS.pe_shared_object(binary, arch):
            raise RuntimeError("Windows Vulkan builder emitted the wrong PE architecture")
        _check_system_shim(binary, (*_MINI_EXPORTS, "omni_vulkan_integer_destroy", "omni_vulkan_integer_allocated_bytes"))
        if source_identity(kernels) != source_hash:
            raise RuntimeError("Windows Vulkan source changed during compilation")
        manifest = {"format": "omni-vulkan-packed-integer-windows", "version": 1, "abi": 1,
            "backend": "vulkan", "physicalBinding": "exact-main-physical-device-uuid", "platform": "windows",
            "architecture": arch, "file": binary.name, "shader": shader.name, "runtime": _LINUX_ARTIFACTS.WINDOWS_RUNTIME,
            "runtimePolicy": "trusted-system-loader", "operations": ["mini-packed-i64-to-cpu-i64"], "sourceSha256": source_hash,
            "sha256": digest(binary), "shaderSha256": digest(shader), "compiler": compiler_version, "shaderCompiler": shader_version,
            "deviceQualificationPerformed": False, "fixedBufferBytes": 2097152}
        pointer = work / _LINUX_ARTIFACTS.WINDOWS_MANIFEST
        with pointer.open("x", encoding="utf-8") as stream: json.dump(manifest, stream, sort_keys=True); stream.write("\n")
        _publish(destination, (binary, shader, pointer))
    return manifest


def build(destination, *, sdk_root=None, glslang=None):
    if sys.platform == "linux": return build_linux(destination, sdk_root=sdk_root, glslang=glslang)
    if sys.platform == "win32": return build_windows(destination, sdk_root=sdk_root, glslang=glslang)
    compiler, glslang, include, driver, license_path = dependencies(sdk_root, glslang)
    if sys.platform != "darwin" or not compiler or not glslang or driver is None or license_path is None or not (include / "vulkan/vulkan.h").is_file():
        raise RuntimeError("Vulkan selected-Metal adapter needs the installed official MoltenVK headers/runtime and glslang")
    directory = ROOT / "engine/omni_core/kernels"
    source_hash = source_identity(directory)
    compiler_version = subprocess.check_output([compiler, "--version"], text=True, timeout=10).strip()
    shader_version = subprocess.check_output([glslang, "--version"], text=True, timeout=10).strip()
    if max(len(compiler_version), len(shader_version)) > 2048:
        raise RuntimeError("Vulkan compiler identity exceeds the closed metadata envelope")
    with tempfile.TemporaryDirectory(prefix="omni-packed-vulkan-build-") as temporary:
        temp = Path(temporary)
        subprocess.run([glslang, "-V", "--target-env", "vulkan1.1", "-I" + str(directory),
            str(directory / SOURCES[1]), "-o", str(temp / SHADER)], check=True, timeout=30)
        subprocess.run([compiler, "-std=c++17", "-O3", "-dynamiclib", "-fPIC", "-Wl,-adhoc_codesign", "-I" + str(include),
            str(directory / SOURCES[2]), "-framework", "Metal", "-framework", "Foundation", "-o", str(temp / LIBRARY)],
            check=True, timeout=60)
        subprocess.run([sys.executable, "-I", "-c", "import ctypes,sys; l=ctypes.CDLL(sys.argv[1]); "
            "l.omni_vulkan_integer_abi.restype=ctypes.c_int; assert l.omni_vulkan_integer_abi()==1", str(temp / LIBRARY)],
            check=True, timeout=15)
        # Ship only the actual worker architecture. This is an offline lipo
        # slice, not a precision/kernel transformation or runtime SDK install.
        architectures = subprocess.check_output(["/usr/bin/lipo", "-archs", str(driver)], text=True, timeout=10).split()
        machine = platform.machine().lower()
        if machine not in architectures: raise RuntimeError("MoltenVK runtime lacks the actual build architecture")
        if len(architectures) == 1:
            shutil.copy2(driver, temp / RUNTIME)
        else:
            subprocess.run(["/usr/bin/lipo", str(driver), "-thin", machine, "-output", str(temp / RUNTIME)], check=True, timeout=15)
        shutil.copy2(license_path, temp / LICENSE)
        if source_identity(directory) != source_hash:
            raise RuntimeError("Vulkan projection source changed during compilation")
        manifest = {"format": "omni-vulkan-packed-integer", "version": 1, "abi": 1,
            "backend": "vulkan", "physicalBinding": "mps-single-metal-registry-id",
            "platform": sys.platform, "architecture": platform.machine().lower(),
            "file": LIBRARY, "shader": SHADER, "runtime": RUNTIME, "license": LICENSE,
            "operations": ["standard16-i8-to-cpu-i64"], "sourceSha256": source_hash,
            "sha256": digest(temp / LIBRARY), "shaderSha256": digest(temp / SHADER), "runtimeSha256": digest(temp / RUNTIME),
            "licenseSha256": digest(temp / LICENSE),
            "compiler": compiler_version, "shaderCompiler": shader_version,
            "deviceQualificationPerformed": False, "fixedBufferBytes": 2097152}
        spec = importlib.util.spec_from_file_location("omni_vulkan_build_integrity", Path(__file__).with_name("packed_vulkan_integrity.py"))
        integrity = importlib.util.module_from_spec(spec); spec.loader.exec_module(integrity)
        manifest.update(integrity.payload_fields(temp / LIBRARY, temp / RUNTIME))
        destination = Path(destination).resolve(); destination.mkdir(parents=True, exist_ok=True)
        for name in (LIBRARY, SHADER, RUNTIME, LICENSE):
            staging = destination / (name + ".next")
            with staging.open("xb") as target, (temp / name).open("rb") as source:
                shutil.copyfileobj(source, target); target.flush(); os.fsync(target.fileno())
            staging.replace(destination / name)
        pointer = destination / "vulkan-integer-manifest.json"
        staging = pointer.with_suffix(".json.next")
        with staging.open("x", encoding="utf-8") as target:
            json.dump(manifest, target, sort_keys=True); target.write("\n"); target.flush(); os.fsync(target.fileno())
        staging.replace(pointer)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-root", type=Path)
    parser.add_argument("--glslang")
    parser.add_argument("--output-directory", type=Path, default=ROOT / "engine/omni_core/native")
    parser.add_argument("--if-available", action="store_true")
    options = parser.parse_args()
    if sys.platform in ("linux", "win32"):
        try: manifest = build(options.output_directory, sdk_root=options.sdk_root, glslang=options.glslang)
        except (LinuxBuildUnavailable, WindowsBuildUnavailable):
            if not options.if_available: raise
            system = "windows" if sys.platform == "win32" else "linux"
            print(json.dumps({"vulkanIntegerBuild": {"built": False, "reason": system + "-vulkan-system-kit-unavailable",
                "existingGpuPathUnchanged": True}}, sort_keys=True))
        else: print(json.dumps({"vulkanIntegerBuild": {"built": True, "manifest": manifest}}, sort_keys=True))
        return
    compiler, glslang, include, driver, license_path = dependencies(options.sdk_root, options.glslang)
    if options.if_available and (sys.platform != "darwin" or not compiler or not glslang or driver is None or license_path is None
            or not (include / "vulkan/vulkan.h").is_file()):
        print(json.dumps({"vulkanIntegerBuild": {"built": False, "reason": "selected-metal-sdk-unavailable",
            "existingGpuPathUnchanged": True}}, sort_keys=True))
        return
    print(json.dumps({"vulkanIntegerBuild": {"built": True, "manifest": build(options.output_directory,
        sdk_root=options.sdk_root, glslang=options.glslang)}}, sort_keys=True))


if __name__ == "__main__": main()
