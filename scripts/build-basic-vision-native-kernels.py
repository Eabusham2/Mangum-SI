"""Build or verify the separate Darwin-arm64 Basic ABI6 vision pair."""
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


_SCRIPTS = Path(__file__).resolve().parent
_CORE = _SCRIPTS.parent / "engine/omni_core"


def _module(filename):
    spec = importlib.util.spec_from_file_location("_basic_vision_" + filename.replace("-", "_"), _SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PACK = _module("build-basic-family-native-kernels.py")
_MACHO = _module("native_kernel_integrity.py")
_PLATFORM = _module("build-native-kernels.py")
_ABI_EXPORT = "omni_basic_radix3_convolution_vision_kernel_abi"
_FORWARD_EXPORT = "omni_basic_radix3_convolution_vision_forward_f32"


def _target(destination):
    destination = Path(destination).absolute()
    present = _MACHO.vision_pair_present(destination)
    supported = sys.platform == "darwin" and _PLATFORM.runtime_architecture() == "arm64"
    if present and not supported:
        raise ValueError("A foreign Basic vision pair is present; use a separate target staging directory")
    return destination, present, supported


def _absent():
    return {"available": False}


def _probe(directory):
    arguments = [(str(directory), "basic_convolution_kernel", "load_basic_convolution_vision_kernel")]
    subprocess.run([sys.executable, "-I", "-B", "-c", _PACK._PROBE, str(_CORE), json.dumps(arguments)],
                   check=True, timeout=30)


def _collect(directory):
    manifest = _MACHO.checked_compiled_manifest(_CORE, abi=6, vision=True, directory=directory)
    files = {_MACHO.VISION_LIBRARY: _PACK._read(directory / _MACHO.VISION_LIBRARY),
             _MACHO.VISION_MANIFEST: _PACK._read(directory / _MACHO.VISION_MANIFEST, 16384)}
    if (json.loads(files[_MACHO.VISION_MANIFEST]) != manifest
            or hashlib.sha256(files[_MACHO.VISION_LIBRARY]).hexdigest() != manifest["sha256"]):
        raise ValueError("Basic vision compiler pair changed across verification")
    return manifest, files


def build(destination):
    destination, _present, supported = _target(destination)
    if not supported:
        return _absent()
    compiler = os.environ.get("CXX") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Basic vision forward needs an ahead-of-time Darwin C++17 compiler")
    stock_name = "basic_convolution.cpp"
    names = (_MACHO.VISION_SOURCE, stock_name)
    sources = {name: _PACK._read(_CORE / "kernels" / name) for name in names}
    with tempfile.TemporaryDirectory(prefix="omni-basic-vision-") as temporary:
        scratch = Path(temporary)
        for name, raw in sources.items():
            with (scratch / name).open("xb") as stream:
                stream.write(raw)
        library = scratch / _MACHO.VISION_LIBRARY
        subprocess.run([compiler, "-arch", "arm64", "-fPIC", "-O3", "-std=c++17", "-ffp-contract=off",
                        "-fvisibility=hidden", "-shared", "-Wl,-exported_symbol,_" + _ABI_EXPORT,
                        "-Wl,-exported_symbol,_" + _FORWARD_EXPORT,
                        str(scratch / _MACHO.VISION_SOURCE), "-o", str(library)],
                       cwd=scratch, check=True, timeout=120)
        probe = ("import ctypes,sys; image=ctypes.CDLL(sys.argv[1]); abi=getattr(image,sys.argv[2]); "
                 "abi.argtypes=[]; abi.restype=ctypes.c_int; assert abi()==6; getattr(image,sys.argv[3])")
        subprocess.run([sys.executable, "-I", "-B", "-c", probe, str(library), _ABI_EXPORT, _FORWARD_EXPORT],
                       check=True, timeout=30)
        raw = _PACK._read(library)
        payload = _MACHO.macho_payload(library, raw=raw, library_name=library.name)
        if payload["architecture"] != "arm64":
            raise ValueError("Basic vision compiler emitted a foreign architecture")
        manifest = {"format": _MACHO.VISION_FORMAT, "version": 1, "abi": 6, "file": library.name,
            "platform": "darwin", "architecture": "arm64", "sha256": hashlib.sha256(raw).hexdigest(),
            "sourceSha256": hashlib.sha256(sources[_MACHO.VISION_SOURCE]).hexdigest(),
            "stockSourceSha256": hashlib.sha256(sources[stock_name]).hexdigest(),
            "machoPayloadVersion": 1, "machoPayloadSha256": payload["sha256"],
            "scratchBytes": 160, "scratchAlignment": 4, "canonicalFormat": "omni-basic-radix3-g128-f16",
            "canonicalVersion": 1, "geometryWords": 25, "geometryVersion": 1}
        with (scratch / _MACHO.VISION_MANIFEST).open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, sort_keys=True)
            stream.write("\n")
        checked, files = _collect(scratch)
        _probe(scratch)
        for name, content in files.items():
            if _PACK._read(scratch / name) != content:
                raise ValueError("Basic vision artifact changed across its loader probe")
        _PACK._stage(destination, files)
    return {"available": True, "compiled": checked}


def verify(destination):
    destination, present, supported = _target(destination)
    if not supported:
        return _absent()
    if not present:
        raise ValueError("Packaged Darwin arm64 worker lost its Basic vision compiler pair")
    checked, files = _collect(destination)
    _probe(destination)
    for name, content in files.items():
        if _PACK._read(destination / name) != content:
            raise ValueError("Basic vision artifact changed across its loader probe")
    return {"available": True, "compiled": checked}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    print(json.dumps((verify if options.verify_only else build)(options.output_directory), sort_keys=True))
