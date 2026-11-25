"""Stage the optional bounded Standard CPU column-label extension."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile


def build(output):
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 11, 9)):
        return None
    compiler = shutil.which("clang")
    include = Path(sysconfig.get_path("include"))
    if compiler is None or not (include / "Python.h").is_file():
        raise RuntimeError("Standard column batch needs clang and the selected Python headers")
    source = Path(__file__).resolve().parents[1] / "engine/omni_core/kernels/standard_column_batch.c"
    output = output.absolute()
    if output.name != "_standard_column_batch.so" or output.is_symlink():
        raise ValueError("Use a regular _standard_column_batch.so staging destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="omni-standard-column-batch-", dir=output.parent) as work:
        image = Path(work) / output.name
        subprocess.run([compiler, "-arch", "arm64", "-std=c11", "-O3", "-fvisibility=hidden",
            "-mmacosx-version-min=11.0", "-bundle", "-undefined", "dynamic_lookup", "-I", str(include),
            "-Wl,-exported_symbol,_PyInit__standard_column_batch", str(source), "-o", str(image)],
            check=True, timeout=60)
        subprocess.run([sys.executable, "-I", "-B", "-c", """
import hashlib, importlib.util, struct, sys
spec = importlib.util.spec_from_file_location('_standard_column_batch', sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.ABI == 1
raw = struct.pack('<qqqq', 0, 260, -(1 << 63), (1 << 63) - 1)
header = b"((1,), 'torch.int64')"
assert mod.labels(memoryview(raw)) == tuple(hashlib.sha256(header + raw[i:i+8]).hexdigest() for i in range(0,len(raw),8))
""", str(image)], check=True, timeout=30)
        os.replace(image, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result = build(parser.parse_args().output)
    if result is not None:
        print(result)
