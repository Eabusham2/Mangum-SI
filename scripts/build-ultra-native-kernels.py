"""Build the separate packed26 ABI2 library, never the neural engine/package.

The ordinary ABI1 builder and manifest remain byte-for-byte independent.
Runtime loading never invokes this build tool or downloads a library.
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


def verify_library(path, environment):
    probe = (
        "import ctypes,sys; library=ctypes.CDLL(sys.argv[1]); "
        "library.omni_ultra_packed_kernel_abi.restype=ctypes.c_int; "
        "assert library.omni_ultra_packed_kernel_abi()==2, 'Ultra packed kernel ABI mismatch'; "
        "[getattr(library,name) for name in "
        "('omni_ultra26_validate','omni_ultra26_forward_i8','omni_ultra26_forward_f32',"
        "'omni_ultra26_forward_f64','omni_ultra26_input_gradient_f32','omni_ultra26_input_gradient_f64',"
        "'omni_ultra26_forward_i8_literal','omni_ultra26_forward_f32_literal','omni_ultra26_forward_f64_literal')]"
    )
    subprocess.run([sys.executable, "-I", "-c", probe, str(path)], env=environment, check=True, timeout=30)


def build(destination):
    root = Path(__file__).resolve().parents[1]
    helper = _module("omni_ultra_build_platform", root / "scripts/build-native-kernels.py")
    source = root / "engine/omni_core/kernels/ultra_weighted_ternary.cpp"
    architecture = helper.runtime_architecture()
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    name = "omni_ultra_packed_kernel" + suffix
    compiler = os.environ.get("CXX")
    environment = dict(os.environ)
    if sys.platform == "win32" and (not compiler or Path(compiler).name.lower() in {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}):
        environment = helper.windows_msvc_environment(architecture)
        compiler = compiler or shutil.which("cl", path=environment.get("PATH"))
    else:
        compiler = compiler or next((shutil.which(item) for item in ("clang++", "g++") if shutil.which(item)), None)
    if not compiler:
        raise RuntimeError("The Ultra packed kernel build requires a C++17 compiler.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    owned = tempfile.TemporaryDirectory(prefix="omni-ultra-kernel-build-")
    try:
        output = Path(owned.name) / name
        if Path(compiler).name.lower() in {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}:
            command = [compiler, "/nologo", "/O2", "/std:c++17", "/EHsc", "/MT", "/LD", str(source),
                "/link", "/OUT:" + str(output), "/MACHINE:" + ("X64" if architecture == "x86_64" else "ARM64")]
        else:
            command = [compiler, "-O3", "-std=c++17", "-shared", str(source), "-o", str(output)]
            if sys.platform != "win32": command.insert(1, "-fPIC")
            if sys.platform == "darwin": command.append("-Wl,-adhoc_codesign")
        subprocess.run(command, cwd=owned.name, env=environment, check=True, timeout=120)
        verify_library(output, environment)
        manifest = {"abi": 2, "platform": sys.platform, "architecture": architecture,
            "sourceSha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "file": name}
        if sys.platform == "darwin":
            integrity = _module("omni_ultra_build_integrity", root / "scripts/native_kernel_integrity.py")
            payload = integrity.macho_payload(output, library_name=name)
            if payload["architecture"] != architecture:
                raise ValueError("Ultra packed kernel compiler produced the wrong architecture")
            manifest.update(machoPayloadVersion=1, machoPayloadSha256=payload["sha256"])
        # Publish only verified bytes. A crash between these independent
        # replacements fails integrity closed instead of accepting an old hash.
        staged = destination / (name + ".next")
        shutil.copy2(output, staged)
        staged.replace(destination / name)
        pointer = destination / "ultra-manifest.json"
        temporary = pointer.with_name("ultra-manifest.json.next")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2); stream.write("\n")
        temporary.replace(pointer)
        return manifest
    finally:
        helper.cleanup_owned_kernel_directory(owned)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path,
        default=Path(__file__).resolve().parents[1] / "engine/omni_core/native")
    print(json.dumps(build(parser.parse_args().output_directory)))


if __name__ == "__main__": main()
