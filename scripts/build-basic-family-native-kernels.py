"""Stage verified stock Basic ABI3/4/5/6 build artifacts, not a brain or release.

Each original builder gets a fresh private external directory. Only its known
library/manifest pair may be published, after all four stock loaders accept
the exact files in a separate stdlib-only process. The output is build staging,
not a live install directory; signing/resealing remains a separate build step.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from typing import NamedTuple


_ROOT = Path(__file__).resolve().parents[1]
_CORE = _ROOT / "engine/omni_core"


class _Kernel(NamedTuple):
    abi: int
    producer: str
    source: str
    stem: str
    manifest: str
    loader_module: str
    loader: str


_KERNELS = (
    _Kernel(3, "build-basic-native-kernels.py", "basic_radix3.cpp", "omni_basic_radix3_kernel",
        "basic-manifest.json", "basic_native_kernel", "load_basic_native_kernel"),
    _Kernel(4, "build-basic-table-native-kernels.py", "basic_tables.cpp", "omni_basic_radix3_tables_kernel",
        "basic-tables-manifest.json", "basic_table_kernel", "load_basic_table_kernel"),
    _Kernel(5, "build-basic-gain-native-kernels.py", "basic_gains.cpp", "omni_basic_radix3_gains_kernel",
        "basic-gains-manifest.json", "basic_gain_kernel", "load_basic_gain_kernel"),
    _Kernel(6, "build-basic-convolution-native-kernels.py", "basic_convolution.cpp", "omni_basic_radix3_convolution_kernel",
        "basic-convolution-manifest.json", "basic_convolution_kernel", "load_basic_convolution_kernel"),
)


def _module(name):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location("_basic_family_" + path.stem.replace("-", "_"), path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def _ordinary(info, *, directory=False):
    check = stat.S_ISDIR if directory else stat.S_ISREG
    return check(info.st_mode) and not (getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
        getattr(info, "st_file_attributes", 0))


def _read(path, limit=None):
    before = path.lstat()
    if not _ordinary(before) or limit is not None and before.st_size > limit:
        raise ValueError(f"Basic family requires a plain artifact of the expected extent: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if _stamp(os.fstat(stream.fileno())) != _stamp(before):
            raise ValueError(f"Basic family artifact changed before verification: {path.name}")
        raw = stream.read(before.st_size + 1)
        if (len(raw) != before.st_size or _stamp(os.fstat(stream.fileno())) != _stamp(before)
                or _stamp(path.lstat()) != _stamp(before)):
            raise ValueError(f"Basic family artifact changed during verification: {path.name}")
    return raw


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _suffix():
    return ".dylib" if sys.platform == "darwin" else ".dll" if sys.platform == "win32" else ".so"


def _collect(directories):
    integrity = _module("native_kernel_integrity.py") if sys.platform == "darwin" else None
    reports, files = {}, {}
    for kernel, directory in zip(_KERNELS, directories, strict=True):
        if not _ordinary(directory.lstat(), directory=True):
            raise ValueError("Basic family requires a plain artifact directory")
        name = kernel.stem + _suffix()
        library = directory / name
        raw = _read(library)
        metadata = _read(directory / kernel.manifest, 16384)
        recorded = json.loads(metadata.decode("utf-8"))
        source = _read(_CORE / "kernels" / kernel.source)
        if (type(recorded) is not dict or type(recorded.get("abi")) is not int or recorded["abi"] != kernel.abi
                or recorded.get("file") != name or recorded.get("sourceSha256") != _sha(source)
                or recorded.get("sha256") != _sha(raw)):
            raise ValueError(f"Basic ABI{kernel.abi} manifest does not bind its exact stock source/artifact")
        if integrity is not None:
            payload = integrity.macho_payload(library, raw=raw, library_name=name)
            if (recorded.get("architecture") != payload["architecture"]
                    or recorded.get("machoPayloadSha256") != payload["sha256"]):
                raise ValueError(f"Basic ABI{kernel.abi} Mach-O payload differs from its compiler declaration")
        files[name], files[kernel.manifest] = raw, metadata
        reports[str(kernel.abi)] = recorded
    return reports, files


_PROBE = r"""
import importlib
import json
import sys
import types

package = types.ModuleType('_omni_basic_family_probe')
package.__path__ = [sys.argv[1]]
sys.modules[package.__name__] = package
for directory, module_name, loader_name in json.loads(sys.argv[2]):
    module = importlib.import_module(package.__name__ + '.' + module_name)
    if getattr(module, loader_name)(directory) is None:
        raise RuntimeError('verified Basic family member was not loaded')
if any(name == 'torch' or name.startswith('torch.') for name in sys.modules):
    raise RuntimeError('Basic artifact verification must remain stdlib-only')
"""


def _verified_pairs(directories):
    reports, files = _collect(directories)
    arguments = [(str(directory), kernel.loader_module, kernel.loader)
        for kernel, directory in zip(_KERNELS, directories, strict=True)]
    # The stock loaders check closed metadata, ABI values and every required
    # export without running a model or any arithmetic over operands.
    subprocess.run([sys.executable, "-I", "-B", "-c", _PROBE, str(_CORE), json.dumps(arguments)], check=True, timeout=30)
    for kernel, directory in zip(_KERNELS, directories, strict=True):
        for name in (kernel.stem + _suffix(), kernel.manifest):
            if _read(directory / name) != files[name]:
                raise ValueError(f"Basic family artifact changed across its stock loader probe: {name}")
    return {"format": "omni-basic-family-native-kernels", "version": 1, "artifacts": reports}, files


def _plain_targets(destination, files):
    for name in files:
        try:
            info = (destination / name).lstat()
        except FileNotFoundError:
            continue
        if not _ordinary(info):
            raise ValueError(f"Basic family will not replace a redirected output: {name}")


def _stage(destination, files):
    destination.mkdir(parents=True, exist_ok=True)
    if not _ordinary(destination.lstat(), directory=True):
        raise ValueError("Basic family output must be a plain staging directory")
    _plain_targets(destination, files)
    with tempfile.TemporaryDirectory(prefix=".omni-basic-family-stage-", dir=destination) as temporary:
        staging = Path(temporary)
        for name, raw in files.items():
            with (staging / name).open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        _plain_targets(destination, files)
        for name in files:
            (staging / name).replace(destination / name)


def build(destination):
    destination = Path(destination).absolute()
    temp_root = Path(tempfile.gettempdir()).resolve()
    if temp_root.is_relative_to(_ROOT):
        raise ValueError("Basic family requires an external temporary build root")
    with tempfile.TemporaryDirectory(prefix="omni-basic-family-", dir=temp_root) as temporary:
        root, directories = Path(temporary), []
        for kernel in _KERNELS:
            scratch = root / f"abi{kernel.abi}"
            scratch.mkdir()
            _module(kernel.producer).build(scratch)
            directories.append(scratch)
        report, files = _verified_pairs(directories)
        _stage(destination, files)
    return report


def verify(destination):
    report, _files = _verified_pairs([Path(destination).absolute()] * len(_KERNELS))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    operation = verify if args.verify_only else build
    print(json.dumps(operation(args.output_directory), sort_keys=True))
