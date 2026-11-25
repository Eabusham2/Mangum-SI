"""Stage the optional Zig PCM24 byte conversion; no runtime compiler needed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from native_kernel_integrity import ZIG_PCM24_LIBRARY, ZIG_PCM24_RECEIPT, macho_payload


def build(output):
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 11, 9)):
        return None
    zig = shutil.which("zig")
    if zig is None:
        return None  # Ordinary worker package and exact Python fallback remain available.
    clang = shutil.which("clang")
    include = Path(sysconfig.get_path("include"))
    if clang is None or not (include / "Python.h").is_file():
        raise RuntimeError("Zig PCM24 needs clang and the selected Python headers")
    source = Path(__file__).resolve().parents[1] / "engine/omni_core/kernels"
    output = output.absolute()
    receipt = output.with_name(ZIG_PCM24_RECEIPT)
    if output.name != ZIG_PCM24_LIBRARY or output.is_symlink() or receipt.is_symlink():
        raise ValueError("Use a regular _native_zig_pcm24.so staging destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="omni-zig-pcm24-", dir=output.parent) as work:
        image, obj = Path(work) / output.name, Path(work) / "pcm24.o"
        subprocess.run([zig, "build-obj", "-O", "ReleaseFast", "-fPIC", "-target", "aarch64-macos.11.0",
            f"-femit-bin={obj}", str(source / "native_zig_pcm24.zig")], check=True, timeout=45)
        subprocess.run([clang, "-arch", "arm64", "-std=c11", "-O3", "-mmacosx-version-min=11.0",
            "-fvisibility=hidden", "-bundle", "-undefined", "dynamic_lookup", "-I", str(include),
            "-Wl,-headerpad,0x200", "-Wl,-exported_symbol,_PyInit__native_zig_pcm24", str(source / "native_zig_pcm24.c"), str(obj),
            "-o", str(image)], check=True, timeout=25)
        subprocess.run([sys.executable, "-I", "-B", "-c", """
import importlib.util, struct, sys
spec = importlib.util.spec_from_file_location('_native_zig_pcm24', sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.ABI == 1
assert mod.decode(bytes.fromhex('000080ffff7f')) == struct.pack('<ff', -1, 8388607 / 8388608)
assert mod.decode(b'x') is None
""", str(image)], check=True, timeout=10)
        payload = macho_payload(image, library_name=image.name)
        if payload["architecture"] != "arm64":
            raise ValueError("Zig PCM24 worker was compiled for a different architecture")
        record = Path(work) / ZIG_PCM24_RECEIPT
        record.write_text(json.dumps({"abi": 1, "file": image.name, "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            "machoPayloadSha256": payload["sha256"]}, sort_keys=True), encoding="utf-8")
        os.replace(image, output)
        os.replace(record, receipt)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result = build(parser.parse_args().output)
    if result is not None:
        print(result)
