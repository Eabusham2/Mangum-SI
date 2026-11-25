"""Build/verify the optional Apple-arm64 Standard CPU SwiGLU artifact pair."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import native_kernel_integrity as integrity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verify-if-present", action="store_true")
    args = parser.parse_args()
    directory = args.output_directory.resolve()
    supported = sys.platform == "darwin" and platform.machine() == "arm64"
    present = integrity.swiglu_pair_present(directory)
    if not supported:
        if present:
            raise ValueError("Standard CPU SwiGLU compiler pair is Apple arm64 only")
        return
    module = Path(__file__).resolve().parents[1] / "engine/omni_core"
    if args.verify_if_present and not present:
        return
    if args.verify_only or args.verify_if_present:
        integrity.checked_compiled_manifest(module, swiglu=True, directory=directory)
        return

    source = module / "kernels" / integrity.SWIGLU_SOURCE
    stock = module / "kernels/weighted_ternary.cpp"
    compiler = os.environ.get("CXX") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required to build Standard CPU SwiGLU")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="omni-standard-cpu-swiglu-build-") as temporary:
        library = Path(temporary) / integrity.SWIGLU_LIBRARY
        subprocess.run([compiler, "-O3", "-std=c++17", "-fPIC", "-ffp-contract=off", "-shared",
            str(source), "-o", str(library)], check=True, timeout=120)
        probe = ("import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); "
            "assert lib.omni_standard_cpu_swiglu_abi()==1; "
            "lib.omni_standard_cpu_swiglu_bind_i8; lib.omni_weighted_ternary_forward_swiglu_up_f32; "
            "lib.omni_swiglu_activation_f32; lib.omni_swiglu_stock_value_mul_f32")
        subprocess.run([sys.executable, "-I", "-c", probe, str(library)], check=True, timeout=30)
        payload = integrity.macho_payload(library, library_name=library.name)
        if payload["architecture"] != "arm64":
            raise ValueError("Standard CPU SwiGLU compiler produced a wrong architecture")
        manifest = {"format": integrity.SWIGLU_FORMAT, "abi": 1, "platform": "darwin", "architecture": "arm64",
            "file": library.name, "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "sourceSha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "stockSourceSha256": hashlib.sha256(stock.read_bytes()).hexdigest(),
            "machoPayloadVersion": 1, "machoPayloadSha256": payload["sha256"]}
        new_library = directory / (library.name + ".next")
        new_manifest = directory / (integrity.SWIGLU_MANIFEST + ".next")
        with new_library.open("xb") as target, library.open("rb") as current:
            shutil.copyfileobj(current, target)
        new_library.chmod(0o755)
        with new_manifest.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
        new_library.replace(directory / library.name)
        new_manifest.replace(directory / integrity.SWIGLU_MANIFEST)
    integrity.checked_compiled_manifest(module, swiglu=True, directory=directory)


if __name__ == "__main__":
    main()
