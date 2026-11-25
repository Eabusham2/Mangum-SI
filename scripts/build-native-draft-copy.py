"""Stage the optional CPython extension for the exact bounded copy proposer."""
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
        raise RuntimeError("Native draft copy needs clang and the selected Python headers")
    source = Path(__file__).resolve().parents[1] / "engine/omni_core/kernels/native_draft_copy.c"
    output = output.absolute()
    if output.name != "_native_draft_copy.so" or output.is_symlink():
        raise ValueError("Use a regular _native_draft_copy.so staging destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="omni-native-draft-copy-", dir=output.parent) as work:
        image = Path(work) / output.name
        subprocess.run([compiler, "-arch", "arm64", "-std=c11", "-O3", "-fvisibility=hidden",
            "-mmacosx-version-min=11.0", "-bundle", "-undefined", "dynamic_lookup", "-I", str(include),
            "-Wl,-exported_symbol,_PyInit__native_draft_copy", str(source), "-o", str(image)],
            check=True, timeout=60)
        subprocess.run([sys.executable, "-I", "-B", "-c", """
import importlib.util, sys
spec = importlib.util.spec_from_file_location('_native_draft_copy', sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.ABI == 1
assert mod.lookup((7, 8, 9, 7, 8), 2, 2) == ((9, 7),)
assert mod.lookup((7, True, 7), 2, 2) == ()
""", str(image)], check=True, timeout=30)
        os.replace(image, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result = build(parser.parse_args().output)
    if result is not None:
        print(result)
