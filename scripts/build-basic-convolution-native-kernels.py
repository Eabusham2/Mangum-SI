"""Explicit caller-owned TEMP-only Basic convolution ABI6 build.

No implicit output/default install path, Torch/model/Worker, old ABI build,
CI/package/release or download. Runtime loading never invokes this script.
The caller must create and later retire its empty temporary output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _temporary_destination(destination, root):
    supplied = Path(destination)
    if supplied.is_symlink() or not supplied.is_dir():
        raise ValueError("Basic convolution build requires an existing plain caller-owned temporary directory")
    resolved = supplied.resolve()
    temporary_root = Path(tempfile.gettempdir()).resolve()
    installed = (root / "engine/omni_core/native").resolve()
    if (resolved == temporary_root or not resolved.is_relative_to(temporary_root)
            or resolved == installed or resolved.is_relative_to(root) or any(resolved.iterdir())):
        raise ValueError("Basic convolution build refuses nonempty, checkout or non-temporary output paths")
    return resolved


def build(destination):
    root = Path(__file__).resolve().parents[1]
    destination = _temporary_destination(destination, root)
    helper = _module("omni_basic_convolution_platform", root / "scripts/build-native-kernels.py")
    source = root / "engine/omni_core/kernels/basic_convolution.cpp"
    architecture = helper.runtime_architecture()
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    name = "omni_basic_radix3_convolution_kernel" + suffix
    environment, compiler = dict(os.environ), os.environ.get("CXX")
    if sys.platform == "win32" and (not compiler or Path(compiler).name.lower() in {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}):
        environment = helper.windows_msvc_environment(architecture)
        compiler = compiler or shutil.which("cl", path=environment.get("PATH"))
    else:
        compiler = compiler or next((shutil.which(value) for value in ("clang++", "g++") if shutil.which(value)), None)
    if not compiler:
        raise RuntimeError("Basic convolution kernel requires an actual C++17 compiler")
    owned = tempfile.TemporaryDirectory(prefix="omni-basic-convolution-compile-")
    try:
        output = Path(owned.name) / name
        if Path(compiler).name.lower() in {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}:
            command = [compiler, "/nologo", "/O2", "/std:c++17", "/EHsc", "/fp:strict", "/MT", "/LD", str(source),
                "/link", "/OUT:" + str(output), "/MACHINE:" + ("X64" if architecture == "x86_64" else "ARM64")]
        else:
            command = [compiler, "-O3", "-std=c++17", "-ffp-contract=off", "-shared", str(source), "-o", str(output)]
            if sys.platform != "win32":
                command.insert(1, "-fPIC")
            if sys.platform == "darwin":
                command.append("-Wl,-adhoc_codesign")
        subprocess.run(command, cwd=owned.name, env=environment, check=True, timeout=120)
        probe = ("import ctypes,sys; p=ctypes.CDLL(sys.argv[1]); "
            "p.omni_basic_radix3_convolution_kernel_abi.restype=ctypes.c_int; "
            "assert p.omni_basic_radix3_convolution_kernel_abi()==6; [getattr(p,n) for n in "
            "('omni_basic_radix3_convolution_forward_f32','omni_basic_radix3_convolution_input_gradient_f32',"
            "'omni_basic_radix3_convolution_derivative_group_f32','omni_basic_radix3_convolution_forward_f32_literal',"
            "'omni_basic_radix3_convolution_derivative_group_f32_literal')]")
        subprocess.run([sys.executable, "-I", "-c", probe, str(output)], env=environment, check=True, timeout=30)
        manifest = {"format": "omni-basic-convolution-native-kernel", "version": 1, "abi": 6, "file": name,
            "platform": sys.platform, "architecture": architecture, "sourceSha256": _sha(source), "sha256": _sha(output),
            "scratchBytes": 160, "scratchAlignment": 4, "canonicalFormat": "omni-basic-radix3-g128-f16", "canonicalVersion": 1,
            "geometryWords": 25, "geometryVersion": 1}
        if sys.platform == "darwin":
            integrity = _module("omni_basic_convolution_integrity", root / "scripts/native_kernel_integrity.py")
            payload = integrity.macho_payload(output, library_name=name)
            if payload["architecture"] != architecture:
                raise RuntimeError("Basic convolution compiler emitted a foreign process architecture")
            manifest.update(machoPayloadVersion=1, machoPayloadSha256=payload["sha256"])
        # Exclusive new files only: this slice never replaces installed/old artifacts.
        with (destination / name).open("xb") as target, output.open("rb") as origin:
            shutil.copyfileobj(origin, target, length=65536)
            target.flush()
            os.fsync(target.fileno())
        with (destination / "basic-convolution-manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return manifest
    finally:
        helper.cleanup_owned_kernel_directory(owned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", required=True, type=Path)
    print(json.dumps(build(parser.parse_args().output_directory), sort_keys=True))
