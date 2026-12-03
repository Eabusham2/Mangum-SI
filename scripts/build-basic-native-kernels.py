"""Build only the separate Basic CPU ABI3 library into an EXPLICIT directory.

No Torch/model/Worker/package/CI invocation, download or old-kernel mutation.
Component tests supply their own TemporaryDirectory. Runtime loading never
calls this script. Existing ABI1/ABI2 sources, artifacts/manifests stay separate.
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
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""): digest.update(block)
    return digest.hexdigest()


def verify_library(path, environment):
    probe = ("import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); "
        "lib.omni_basic_radix3_kernel_abi.restype=ctypes.c_int; "
        "assert lib.omni_basic_radix3_kernel_abi()==3, 'Basic kernel ABI mismatch'; "
        "[getattr(lib,n) for n in ('omni_basic_radix3_validate','omni_basic_radix3_forward_f32',"
        "'omni_basic_radix3_input_gradient_f32','omni_basic_radix3_forward_f32_literal',"
        "'omni_basic_radix3_input_gradient_f32_literal')]")
    subprocess.run([sys.executable, "-I", "-c", probe, str(path)], env=environment, check=True, timeout=30)


def build(destination):
    root = Path(__file__).resolve().parents[1]
    helper = _module("omni_basic_build_platform", root / "scripts/build-native-kernels.py")
    source = root / "engine/omni_core/kernels/basic_radix3.cpp"
    architecture = helper.runtime_architecture()
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    name = "omni_basic_radix3_kernel" + suffix
    environment, compiler = dict(os.environ), os.environ.get("CXX")
    if sys.platform == "win32" and (not compiler or Path(compiler).name.lower() in {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}):
        environment = helper.windows_msvc_environment(architecture)
        compiler = compiler or shutil.which("cl", path=environment.get("PATH"))
    else:
        compiler = compiler or next((shutil.which(value) for value in ("clang++", "g++") if shutil.which(value)), None)
    if not compiler: raise RuntimeError("The Basic CPU component build requires a C++17 compiler")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    owned = tempfile.TemporaryDirectory(prefix="omni-basic-kernel-build-")
    try:
        output = Path(owned.name) / name
        if Path(compiler).name.lower() in {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}:
            command = [compiler, "/nologo", "/O2", "/std:c++17", "/EHsc", "/fp:strict", "/MT", "/LD", str(source),
                "/link", "/OUT:" + str(output), "/MACHINE:" + ("X64" if architecture == "x86_64" else "ARM64")]
        else:
            command = [compiler, "-O3", "-std=c++17", "-ffp-contract=off", "-shared", str(source), "-o", str(output)]
            if sys.platform != "win32": command.insert(1, "-fPIC")
            if sys.platform == "darwin": command.append("-Wl,-adhoc_codesign")
        subprocess.run(command, cwd=owned.name, env=environment, check=True, timeout=120)
        verify_library(output, environment)
        manifest = {"format": "omni-basic-native-kernel", "version": 1, "abi": 3,
            "platform": sys.platform, "architecture": architecture, "sourceSha256": _sha(source),
            "sha256": _sha(output), "file": name, "scratchBytes": 160, "scratchAlignment": 4}
        if sys.platform == "darwin":
            integrity = _module("omni_basic_build_integrity", root / "scripts/native_kernel_integrity.py")
            payload = integrity.macho_payload(output, library_name=name)
            if payload["architecture"] != architecture: raise RuntimeError("Basic compiler produced a foreign process architecture")
            manifest.update(machoPayloadVersion=1, machoPayloadSha256=payload["sha256"])
        staged = destination / (name + ".next")
        with staged.open("xb") as target, output.open("rb") as origin:
            shutil.copyfileobj(origin, target, length=65536)
            target.flush(); os.fsync(target.fileno())
        staged.replace(destination / name)
        pointer = destination / "basic-manifest.json"
        temporary = pointer.with_name(pointer.name + ".next")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, sort_keys=True); stream.write("\n")
            stream.flush(); os.fsync(stream.fileno())
        temporary.replace(pointer)
        return manifest
    finally:
        helper.cleanup_owned_kernel_directory(owned)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path, required=True,
        help="Explicit build output; component checks use an owned temporary directory")
    print(json.dumps(build(parser.parse_args().output_directory), sort_keys=True))


if __name__ == "__main__": main()
