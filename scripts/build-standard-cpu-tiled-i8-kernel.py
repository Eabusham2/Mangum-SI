"""Stage the optional Standard Darwin arm64 prefill and decode i8 library."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


NAME = "omni_standard_cpu_tiled_i8.dylib"
EXPORTS = ("omni_standard_cpu_tiled_i8_abi", "omni_standard_cpu_tiled_i8_scratch",
    "omni_standard_cpu_tiled_i8_forward", "omni_standard_cpu_decode_i8")
PROBE = """
import ctypes as c
import subprocess
import sys

lib = c.CDLL(sys.argv[1])
abi = lib.omni_standard_cpu_tiled_i8_abi
abi.argtypes, abi.restype = [], c.c_int
scratch = lib.omni_standard_cpu_tiled_i8_scratch
scratch.argtypes, scratch.restype = [], c.c_size_t
forward = lib.omni_standard_cpu_tiled_i8_forward
forward.argtypes = [c.c_void_p] * 3 + [c.c_int64] * 3 + [c.c_void_p] * 2
forward.restype = c.c_int
assert abi() == 1 and scratch() == 425984
batch, width, rows = 8, 512, 64
x = (c.c_int8 * (batch * width))(*(-128 + i for i in range(batch) for _ in range(width)))
sign = (c.c_uint8 * (rows * width // 4))(*([0xAA] * (rows * width // 4)))
state = (c.c_uint8 * (rows * width))(*([255] * (rows * width)))
y = (c.c_int64 * (batch * rows))()
buffer = (c.c_float * (scratch() // c.sizeof(c.c_float)))()
assert forward(x, sign, state, batch, width, rows, y, buffer) == 0
assert all(v == (-128 + i // rows) * 16 * width for i, v in enumerate(y))
before = bytes(y)
sign[0] = 0xFF
assert forward(x, sign, state, batch, width, rows, y, buffer) == 10 and bytes(y) == before

decode = lib.omni_standard_cpu_decode_i8
decode.argtypes, decode.restype = forward.argtypes[:-1], c.c_int
brand = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
    text=True, capture_output=True, timeout=10)
# Other build hosts verify the export but do not execute the M1 specialization.
if brand.returncode == 0 and brand.stdout.strip() == "Apple M1":
    for width, rows in ((2048, 64), (672, 64), (2016, 2)):
        x = (c.c_int8 * width)(*([-128] * width))
        sign = (c.c_uint8 * (rows * width // 4))(*([0xAA] * (rows * width // 4)))
        state = (c.c_uint8 * (rows * width))(*([255] * (rows * width)))
        y = (c.c_int64 * rows)()
        assert decode(x, sign, state, 1, width, rows, y) == 0
        assert all(v == -128 * 16 * width for v in y)
        before = bytes(y)
        if width % 64:
            assert decode(x, sign, state, 1, width, rows - 1, y) == 10 and bytes(y) == before
        sign[-1] = 0xFF
        assert decode(x, sign, state, 1, width, rows, y) == 10 and bytes(y) == before

"""


def _major(version):
    first = version.partition(".")[0]
    return int(first) if first.isdecimal() else 0


def _sdk():
    if sys.platform != "darwin" or platform.machine() != "arm64" or _major(platform.mac_ver()[0]) < 15:
        return None
    xcrun = ["xcrun", "--sdk", "macosx"]
    try:
        version = subprocess.check_output(xcrun + ["--show-sdk-version"], text=True, timeout=15).strip()
        if _major(version) < 15:
            return None
        return subprocess.check_output(xcrun + ["--show-sdk-path"], text=True, timeout=15).strip()
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def build(output):
    sdk = _sdk()
    if not sdk:
        return None
    sources = Path(__file__).resolve().parents[1] / "engine/omni_core/kernels"
    source = sources / "standard_cpu_tiled_i8.cpp"
    decode_source = sources / "standard_cpu_decode_i8.cpp"
    output = output.absolute()
    if output.name != NAME or output.is_symlink() or (output.exists() and not output.is_file()):
        raise ValueError(f"Use a regular {NAME} staging destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="omni-standard-tiled-i8-", dir=output.parent) as work:
        image = Path(work) / NAME
        decode_object = Path(work) / "standard_cpu_decode_i8.o"
        export_flags = [f"-Wl,-exported_symbol,_{symbol}" for symbol in EXPORTS]
        compiler = ["xcrun", "--sdk", "macosx", "clang++", "-isysroot", sdk, "-arch", "arm64",
            "-std=c++17", "-O3", "-fvisibility=hidden", "-ffp-contract=off", "-mmacosx-version-min=15.0"]
        subprocess.run([*compiler, "-mcpu=apple-m1", "-c", str(decode_source), "-o", str(decode_object)],
            check=True, timeout=60)
        subprocess.run([*compiler, "-dynamiclib", "-framework", "Accelerate", *export_flags,
            str(source), str(decode_object), "-o", str(image)],
            check=True, timeout=60)
        subprocess.run([sys.executable, "-I", "-B", "-c", PROBE, str(image)], check=True, timeout=30)
        os.replace(image, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    result = build(parser.parse_args().output)
    if result is not None:
        print(result)
