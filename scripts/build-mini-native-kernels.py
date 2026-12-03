"""Build or verify the separate Mini LittleBit CPU library, without Torch."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile


def _module(name):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location("_mini_build_" + path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PLATFORM = _module("build-native-kernels.py")
_INTEGRITY = _module("native_kernel_integrity.py")
_CORE = Path(__file__).resolve().parents[1] / "engine/omni_core"
_SOURCE = _INTEGRITY.MINI_LITTLEBIT_SOURCE
_MANIFEST = _INTEGRITY.MINI_LITTLEBIT_MANIFEST
_MSVC = {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}
_SUFFIX = {"darwin": ".dylib", "linux": ".so", "win32": ".dll"}
_SOURCE_LIMIT = 512 * 1024
_LIBRARY_LIMIT = 4 * 1024 * 1024
_MANIFEST_LIMIT = 16384


def _name():
    if sys.platform not in _SUFFIX:
        raise ValueError("Mini LittleBit native packages support macOS, Linux and Windows")
    return _INTEGRITY.MINI_LITTLEBIT_STEM + _SUFFIX[sys.platform]


def _plain(info, *, directory=False):
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    return kind(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _read(path, limit):
    before = path.lstat()
    if not _plain(before) or not 0 < before.st_size <= limit:
        raise ValueError(f"Mini LittleBit requires a bounded regular file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        raw = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
    if (len(raw) != before.st_size or not os.path.samestat(before, after)
            or before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns
            or after != path.lstat()):
        raise ValueError(f"Mini LittleBit input changed across verification: {path.name}")
    return raw


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _receipt(library, raw, source, architecture, metal_sources=()):
    manifest = {"format": _INTEGRITY.MINI_LITTLEBIT_FORMAT, "version": 1, "abi": 1, "file": library.name,
        "platform": sys.platform, "architecture": architecture, "sha256": _sha(raw), "sourceSha256": _sha(source)}
    if sys.platform == "darwin":
        payload = _INTEGRITY.macho_payload(library, raw=raw, library_name=library.name)
        if payload["architecture"] != architecture:
            raise ValueError("Mini LittleBit compiler emitted a foreign architecture")
        manifest.update(machoPayloadVersion=1, machoPayloadSha256=payload["sha256"])
    if metal_sources:
        if sys.platform != "darwin" or architecture != "x86_64":
            raise ValueError("Mini direct Metal is limited to the Intel macOS package")
        manifest["metalSourceSha256"] = _INTEGRITY.mini_metal_source_sha256(metal_sources)
    return manifest


def _toolchain(architecture):
    compiler = os.environ.get("CXX")
    environment = dict(os.environ)
    if sys.platform == "win32" and (not compiler or Path(compiler).name.lower() in _MSVC):
        environment = _PLATFORM.windows_msvc_environment(architecture)
        compiler = compiler or shutil.which("cl", path=environment.get("PATH"))
    else:
        compiler = compiler or shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("Mini LittleBit requires a C++17 compiler")
    # Do not let implicit driver options override the explicit strict FP flags.
    environment = {key: value for key, value in environment.items()
        if key.upper() not in {"CL", "_CL_", "CCC_OVERRIDE_OPTIONS"}}
    return compiler, environment


def _compile(compiler, environment, source, library, architecture, metal_host=None):
    if sys.platform == "win32" and Path(compiler).name.lower() in _MSVC:
        command = [compiler, "/nologo", "/O2", "/std:c++17", "/EHsc", "/fp:strict", "/MT", "/LD", str(source),
            "/link", "/OUT:" + str(library), "/MACHINE:" + ("X64" if architecture == "x86_64" else "ARM64")]
    else:
        command = [compiler, "-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-shared"]
        if sys.platform != "win32":
            command.append("-fPIC")
        if sys.platform == "darwin":
            command.extend(["-arch", architecture, "-Wl,-headerpad_max_install_names", "-Wl,-adhoc_codesign"])
        command.append(str(source))
        if metal_host is not None:
            command.extend(["-fobjc-arc", str(metal_host), "-framework", "Foundation", "-framework", "Metal"])
        command.extend(["-o", str(library)])
    subprocess.run(command, cwd=library.parent, env=environment, check=True, timeout=120)


def _probe(library, environment=None, *, metal=False):
    # A separate isolated process drops the DLL before staging/removal and
    # proves the target bitness, dynamic dependencies, ABI and required symbol.
    script = """
import ctypes, sys
library = ctypes.CDLL(sys.argv[1])
abi = library.omni_mini_littlebit_kernel_abi
abi.argtypes = []
abi.restype = ctypes.c_int
if abi() != 1:
    raise RuntimeError("Mini LittleBit kernel ABI mismatch")
getattr(library, "omni_mini_littlebit_linear_f64_v1")
if sys.argv[2] == "metal":
    abi = library.omni_mini_metal_abi_v1
    abi.argtypes, abi.restype = [], ctypes.c_int
    if abi() != 1:
        raise RuntimeError("Mini direct Metal ABI mismatch")
    for name in ("observe", "create", "destroy", "arena", "free_arena", "project"):
        getattr(library, "omni_mini_metal_" + name + "_v1")
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(library), "metal" if metal else "cpu"],
        env=environment, check=True, timeout=30)


def _stage(destination, files):
    def safe_targets():
        for name in files:
            try:
                info = (destination / name).lstat()
            except FileNotFoundError:
                continue
            if not _plain(info):
                raise ValueError("Mini LittleBit will not replace a redirected artifact")

    destination.mkdir(parents=True, exist_ok=True)
    if not _plain(destination.lstat(), directory=True):
        raise ValueError("Mini LittleBit requires a plain output directory")
    safe_targets()
    with tempfile.TemporaryDirectory(prefix=".mini-littlebit-stage-", dir=destination) as working:
        staged = Path(working)
        for name, raw in files.items():
            with (staged / name).open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        safe_targets()
        # Publish the binding last. An interruption between replacements is
        # an invalid pair, never permission to trust unmatched library bytes.
        for name in files:
            (staged / name).replace(destination / name)


def build(destination, *, include_intel_metal=False):
    name, architecture = _name(), _PLATFORM.runtime_architecture()
    source_path = _CORE / "kernels" / _SOURCE
    source = _read(source_path, _SOURCE_LIMIT)
    metal_inputs = (tuple(source_path.with_name(name) for name in _INTEGRITY.MINI_LITTLEBIT_METAL_SOURCES)
                    if include_intel_metal and sys.platform == "darwin" and architecture == "x86_64" else ())
    metal_sources = tuple(_read(path, 65536) for path in metal_inputs)
    compiler, environment = _toolchain(architecture)
    owned = tempfile.TemporaryDirectory(prefix="omni-mini-littlebit-build-")
    try:
        directory = Path(owned.name).resolve()
        library, input_path = directory / name, directory / _SOURCE
        input_path.write_bytes(source)
        metal_host = None
        if metal_sources:
            metal_host = directory / metal_inputs[0].name
            metal_host.write_bytes(metal_sources[0])
        _compile(compiler, environment, input_path, library, architecture, metal_host)
        raw = _read(library, _LIBRARY_LIMIT)
        manifest = _receipt(library, raw, source, architecture, metal_sources)
        _probe(library, environment, metal=bool(metal_sources))
        if (_read(library, _LIBRARY_LIMIT) != raw or _read(input_path, _SOURCE_LIMIT) != source
                or _read(source_path, _SOURCE_LIMIT) != source
                or metal_sources and (_read(metal_host, 65536) != metal_sources[0]
                    or tuple(_read(path, 65536) for path in metal_inputs) != metal_sources)):
            raise ValueError("Mini LittleBit inputs or compiler output changed across the loader probe")
        encoded = (json.dumps(manifest, sort_keys=True) + "\n").encode("utf-8")
        _stage(Path(destination).absolute(), {name: raw, _MANIFEST: encoded})
        return manifest
    finally:
        _PLATFORM.cleanup_owned_kernel_directory(owned)


def _collect(core, name, architecture):
    source_path, library = core / "kernels" / _SOURCE, core / "native" / name
    metadata = library.with_name(_MANIFEST)
    inputs = ((source_path, _SOURCE_LIMIT), (library, _LIBRARY_LIMIT), (metadata, _MANIFEST_LIMIT))
    for path, _limit in inputs:
        if path.resolve(strict=True) != path:
            raise ValueError("Mini LittleBit verification requires contained package paths")
    snapshots = [_read(path, limit) for path, limit in inputs]
    source, raw, recorded = snapshots
    actual = json.loads(recorded)
    metal_sources = ()
    if type(actual) is dict and "metalSourceSha256" in actual:
        extra = tuple(source_path.with_name(name) for name in _INTEGRITY.MINI_LITTLEBIT_METAL_SOURCES)
        if any(path.resolve(strict=True) != path for path in extra):
            raise ValueError("Mini Metal verification requires contained package paths")
        metal_sources = tuple(_read(path, 65536) for path in extra)
        inputs += tuple((path, 65536) for path in extra)
        snapshots += metal_sources
    expected = _receipt(library, raw, source, architecture, metal_sources)
    if (type(actual) is not dict or actual != expected
            or any(type(actual[key]) is not type(value) for key, value in expected.items())):
        raise ValueError("Mini LittleBit manifest does not bind the exact artifact and source")
    return actual, library, inputs, snapshots


def verify_worker(worker_root):
    name, architecture = _name(), _PLATFORM.runtime_architecture()
    compiled, *_ = _collect(_CORE, name, architecture)
    core = Path(worker_root).resolve(strict=True) / "_internal/omni_core"
    packaged, library, inputs, snapshots = _collect(core, name, architecture)
    expected = {**compiled, "sha256": packaged["sha256"]} if sys.platform == "darwin" else compiled
    if packaged != expected:
        raise ValueError("Mini LittleBit frozen worker differs from its compiler pair")
    _probe(library, metal="metalSourceSha256" in packaged)
    if any(_read(path, limit) != expected for (path, limit), expected in zip(inputs, snapshots)):
        raise ValueError("Mini LittleBit frozen worker pair changed across the loader probe")
    return packaged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-directory", type=Path, help="stage the two compiler artifacts in this directory")
    action.add_argument("--verify-worker-root", type=Path, help="verify the frozen worker against the canonical build")
    parser.add_argument("--include-intel-metal", action="store_true", help="include the direct projection bridge in a Darwin x86_64 build")
    args = parser.parse_args()
    result = build(args.output_directory, include_intel_metal=args.include_intel_metal) if args.output_directory is not None else verify_worker(args.verify_worker_root)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
