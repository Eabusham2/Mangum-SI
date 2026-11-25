"""Build optional fixed-scratch CUDA/HIP packed kernels ahead of packaging.

No brain/model or GPU kernel is run. Runtime never invokes this builder.
--if-available leaves the established same-device Torch implementation intact
when a vendor compiler is absent; it does not claim a native binary exists.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("packed_device_integer.h", "packed_device_integer.cu")


def source_identity(directory):
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode("ascii") + b"\0")
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()


def compiler_for(backend):
    setting = os.environ.get("OMNI_" + backend.upper() + "_COMPILER")
    return setting or shutil.which("nvcc" if backend == "cuda" else "hipcc")


def build(backend, destination, compiler=None):
    if backend not in {"cuda", "hip"}: raise ValueError("packed device backend must be cuda or hip")
    compiler = compiler or compiler_for(backend)
    if not compiler: raise RuntimeError("optional " + backend + " kernel needs its real ahead-of-time vendor compiler")
    directory = ROOT / "engine/omni_core/kernels"
    source = directory / SOURCES[1]
    source_hash = source_identity(directory)
    suffix = ".dll" if sys.platform == "win32" else ".so"
    name = "omni_" + backend + "_packed_integer" + suffix
    version = subprocess.check_output([compiler, "--version"], text=True, timeout=15).strip()
    if len(version) > 2048:
        raise RuntimeError("packed device compiler identity exceeds its bounded runtime metadata")
    with tempfile.TemporaryDirectory(prefix="omni-packed-device-build-") as temporary:
        output = Path(temporary) / name
        if backend == "cuda":
            command = [compiler, "-O3", "--std=c++17", "--shared", "--cudart", "shared"]
            if sys.platform != "win32": command += ["-Xcompiler=-fPIC"]
        else:
            command = [compiler, "-O3", "-std=c++17", "-shared", "-x", "hip"]
            if sys.platform != "win32": command += ["-fPIC"]
        command += [str(source), "-o", str(output)]
        subprocess.run(command, cwd=temporary, check=True, timeout=120)
        # Constant ABI/backend functions only: no numerical qualification or
        # kernel launch. Loading a vendor-linked library can initialize that
        # vendor's runtime; this is an offline packaging operation, not a
        # resource-free live-app probe.
        probe = ("import ctypes,sys; l=ctypes.CDLL(sys.argv[1]); "
            "l.omni_packed_device_integer_abi.restype=ctypes.c_int; "
            "l.omni_packed_device_integer_backend.restype=ctypes.c_int; "
            "assert l.omni_packed_device_integer_abi()==1; "
            "assert l.omni_packed_device_integer_backend()==int(sys.argv[2]); "
            "getattr(l,'omni_packed_device_integer_tile')")
        subprocess.run([sys.executable, "-I", "-c", probe, str(output), "1" if backend == "cuda" else "2"],
            check=True, timeout=30)
        if source_identity(directory) != source_hash:
            raise RuntimeError("packed device kernel source changed during compilation")
        manifest = {"format": "omni-packed-device-integer", "version": 1, "abi": 1, "backend": backend,
            "platform": sys.platform, "architecture": platform.machine().lower(), "file": name,
            "operations": ["standard16-i8-to-i64"],
            "sourceSha256": source_hash, "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "compiler": version, "deviceQualificationPerformed": False, "runtimeToolchainRequired": False,
            "kernelDynamicDeviceAllocations": False, "sharedScratchBytesPerBlock": 256 if backend == "cuda" else 16}
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        staged = destination / (name + ".next")
        with staged.open("xb") as target, output.open("rb") as origin:
            shutil.copyfileobj(origin, target)
            target.flush(); os.fsync(target.fileno())
        staged.replace(destination / name)
        pointer = destination / (backend + "-integer-manifest.json")
        staged_pointer = pointer.with_name(pointer.name + ".next")
        with staged_pointer.open("x", encoding="utf-8") as target:
            json.dump(manifest, target, sort_keys=True); target.write("\n")
            target.flush(); os.fsync(target.fileno())
        staged_pointer.replace(pointer)
        return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cuda", "hip"))
    parser.add_argument("--output-directory", type=Path, default=ROOT / "engine/omni_core/native")
    parser.add_argument("--if-available", action="store_true")
    options = parser.parse_args()
    if options.backend is None and not options.if_available:
        parser.error("choose --backend or use --if-available for normal packaging")
    results = []
    for backend in (options.backend,) if options.backend else ("cuda", "hip"):
        compiler = compiler_for(backend)
        if compiler is None and options.if_available:
            results.append({"backend": backend, "built": False, "reason": "vendor-compiler-unavailable",
                "existingGpuPathUnchanged": True})
            continue
        results.append({"backend": backend, "built": True, "manifest": build(backend, options.output_directory, compiler)})
    print(json.dumps({"packedDeviceIntegerBuilds": results}, sort_keys=True))


if __name__ == "__main__": main()
