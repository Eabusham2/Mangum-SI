"""Build ONLY the separate Basic gain ABI5 into an explicit temp/install path.

No Torch/model/Worker/CI/package/download/old ABI artifact operation. Runtime
loading never invokes this script. Tests supply their own owned directory.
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
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""): digest.update(block)
    return digest.hexdigest()


def build(destination):
    root = Path(__file__).resolve().parents[1]
    helper = _module("omni_basic_gains_platform", root / "scripts/build-native-kernels.py")
    source, architecture = root / "engine/omni_core/kernels/basic_gains.cpp", helper.runtime_architecture()
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    name, environment, compiler = "omni_basic_radix3_gains_kernel" + suffix, dict(os.environ), os.environ.get("CXX")
    if sys.platform == "win32" and (not compiler or Path(compiler).name.lower() in {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}):
        environment = helper.windows_msvc_environment(architecture)
        compiler = compiler or shutil.which("cl", path=environment.get("PATH"))
    else: compiler = compiler or next((shutil.which(value) for value in ("clang++", "g++") if shutil.which(value)), None)
    if not compiler: raise RuntimeError("Basic gain kernel requires an actual C++17 compiler")
    destination = Path(destination).resolve(); destination.mkdir(parents=True, exist_ok=True)
    owned = tempfile.TemporaryDirectory(prefix="omni-basic-gain-build-")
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
        probe = ("import ctypes,sys; p=ctypes.CDLL(sys.argv[1]); p.omni_basic_radix3_gains_kernel_abi.restype=ctypes.c_int; "
            "assert p.omni_basic_radix3_gains_kernel_abi()==5; [getattr(p,n) for n in "
            "('omni_basic_radix3_rms_forward_f32','omni_basic_radix3_rms_backward_f32','omni_basic_radix3_scalar_forward_f32',"
            "'omni_basic_radix3_scalar_backward_f32','omni_basic_radix3_rms_gain_gradient_f32')]")
        subprocess.run([sys.executable, "-I", "-c", probe, str(output)], env=environment, check=True, timeout=30)
        manifest = {"format": "omni-basic-gain-native-kernel", "version": 1, "abi": 5, "file": name,
            "platform": sys.platform, "architecture": architecture, "sourceSha256": _sha(source), "sha256": _sha(output),
            "scratchBytes": 160, "scratchAlignment": 4, "canonicalFormat": "omni-basic-radix3-g128-f16", "canonicalVersion": 1, "math": "basic-cpu-f64-statistics-f32-output-v1"}
        if sys.platform == "darwin":
            integrity = _module("omni_basic_gains_integrity", root / "scripts/native_kernel_integrity.py")
            payload = integrity.macho_payload(output, library_name=name)
            if payload["architecture"] != architecture: raise RuntimeError("Basic gain compiler emitted a foreign process architecture")
            manifest.update(machoPayloadVersion=1, machoPayloadSha256=payload["sha256"])
        temporary = destination / (name + ".next")
        with temporary.open("xb") as target, output.open("rb") as origin:
            shutil.copyfileobj(origin, target, length=65536); target.flush(); os.fsync(target.fileno())
        temporary.replace(destination / name)
        pointer = destination / "basic-gains-manifest.json"; temporary = pointer.with_name(pointer.name + ".next")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, sort_keys=True); stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(pointer)
        return manifest
    finally: helper.cleanup_owned_kernel_directory(owned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--output-directory", required=True, type=Path)
    print(json.dumps(build(parser.parse_args().output_directory), sort_keys=True))

