"""Build or verify the separate Darwin-arm64 Basic CPU worker image.

This builder neither replaces the stock ABI3 nor enables worker selection.
Normal worker builds may stage the checked pair at the canonical build path.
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


def _module(name):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location("_basic_cpu_worker_" + path.stem.replace("-", "_"), path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


_PACK = _module("build-basic-family-native-kernels.py")
_PLATFORM = _module("build-native-kernels.py")
_MACHO = _module("native_kernel_integrity.py")
_ROOT = Path(__file__).resolve().parents[1]
_CORE = _ROOT / "engine/omni_core"
_LIBRARY = _MACHO.BASIC_CPU_WORKER_LIBRARY
_MANIFEST = _MACHO.BASIC_CPU_WORKER_MANIFEST
_ABI = "omni_basic_radix3_workers_kernel_abi"
_FORWARD = "omni_basic_radix3_forward_workers_f32"
_SOURCE, _STOCK = _MACHO.BASIC_CPU_WORKER_SOURCE, _MACHO.BASIC_CPU_WORKER_STOCK_SOURCE


def _target(destination):
    destination = Path(destination).absolute()
    present = _MACHO.basic_cpu_worker_pair_present(destination)
    supported = sys.platform == "darwin" and _PLATFORM.runtime_architecture() == "arm64"
    if present and not supported:
        raise ValueError("A foreign Basic CPU worker pair is present; use a separate target staging directory")
    return destination, present, supported


def _probe(directory):
    arguments = [(str(directory), "basic_cpu_worker_kernel", "load_basic_cpu_worker_kernel")]
    subprocess.run([sys.executable, "-I", "-B", "-c", _PACK._PROBE, str(_CORE), json.dumps(arguments)],
                   check=True, timeout=30)


def _collect(directory):
    manifest = _MACHO.checked_compiled_manifest(_CORE, basic_cpu_workers=True, directory=directory)
    files = {_LIBRARY: _PACK._read(directory / _LIBRARY, 2 * 1024 * 1024),
             _MANIFEST: _PACK._read(directory / _MANIFEST, 16384)}
    if (json.loads(files[_MANIFEST]) != manifest or hashlib.sha256(files[_LIBRARY]).hexdigest() != manifest["sha256"]):
        raise ValueError("Basic CPU worker compiler pair changed across verification")
    return manifest, files


def _verify_stable(directory, files):
    if any(_PACK._read(directory / name, len(raw)) != raw for name, raw in files.items()):
        raise ValueError("Basic CPU worker compiler pair changed across its loader probe")


def build(destination, *, engine_build=False):
    destination, _present, supported = _target(destination)
    canonical = _CORE / "native"
    if engine_build and (destination != canonical or destination.resolve() != canonical):
        raise ValueError("Engine build must stage Basic CPU workers in its exact canonical native directory")
    if not engine_build and destination.resolve().is_relative_to(_CORE):
        raise ValueError("Basic CPU worker component build requires separate staging, not engine/omni_core")
    if not supported:
        return {"available": False}
    compiler = os.environ.get("CXX") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Basic CPU worker image requires a Darwin C++17 compiler")
    sources = {name: _PACK._read(_CORE / "kernels" / name, 512 * 1024) for name in (_SOURCE, _STOCK)}
    with tempfile.TemporaryDirectory(prefix="omni-basic-cpu-worker-image-") as directory:
        temporary = Path(directory)
        for name, raw in sources.items():
            with (temporary / name).open("xb") as stream:
                stream.write(raw)
        image = temporary / _LIBRARY
        subprocess.run([compiler, "-arch", "arm64", "-fPIC", "-O3", "-std=c++17", "-ffp-contract=off",
                        "-fvisibility=hidden", "-shared", "-pthread", "-Wl,-exported_symbol,_" + _ABI,
                        "-Wl,-exported_symbol,_" + _FORWARD, str(temporary / _SOURCE), "-o", str(image)],
                       cwd=temporary, check=True, timeout=120)
        raw = _PACK._read(image, 2 * 1024 * 1024)
        payload = _MACHO.macho_payload(image, raw=raw, library_name=image.name)
        if payload["architecture"] != "arm64":
            raise ValueError("Basic CPU worker compiler returned a foreign image")
        manifest = {"format": _MACHO.BASIC_CPU_WORKER_FORMAT, "version": 1, "abi": 1, "stockAbi": 3,
            "platform": "darwin", "architecture": "arm64", "file": _LIBRARY,
            "sha256": hashlib.sha256(raw).hexdigest(), "sourceSha256": hashlib.sha256(sources[_SOURCE]).hexdigest(),
            "stockSourceSha256": hashlib.sha256(sources[_STOCK]).hexdigest(),
            "machoPayloadVersion": 1, "machoPayloadSha256": payload["sha256"]}
        metadata = (json.dumps(manifest, sort_keys=True) + "\n").encode("utf-8")
        with (temporary / _MANIFEST).open("xb") as stream:
            stream.write(metadata)
        checked, files = _collect(temporary)
        _probe(temporary)
        _verify_stable(temporary, files)
        if any(_PACK._read(_CORE / "kernels" / name, 512 * 1024) != data for name, data in sources.items()):
            raise ValueError("Basic CPU worker sources changed across the loader probe")
        _PACK._stage(destination, files)
    return {"available": True, "compiled": checked}


def verify(destination):
    destination, present, supported = _target(destination)
    if not supported:
        return {"available": False}
    if not present:
        raise ValueError("Packaged Darwin arm64 worker lost its Basic CPU worker compiler pair")
    manifest, files = _collect(destination)
    _probe(destination)
    _verify_stable(destination, files)
    return {"available": True, "compiled": manifest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--verify-only", action="store_true")
    actions.add_argument("--engine-build", action="store_true")
    options = parser.parse_args()
    result = (verify(options.output_directory) if options.verify_only else
              build(options.output_directory, engine_build=options.engine_build))
    print(json.dumps(result, sort_keys=True))
