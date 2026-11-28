"""Exercise the exact shared CUDA arithmetic on the host; no GPU simulation."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection


KERNELS = Path(__file__).resolve().parents[2] / "engine/omni_core/kernels"
BUILDER = KERNELS.parents[2] / "scripts/build-mini-cuda-kernel.py"
HOST_PROBE = r"""
#include "mini_littlebit_cuda_arithmetic.h"
using namespace omni_mini_cuda;
extern "C" int host_probe(const uint8_t* packed, uint64_t bytes, uint32_t m, uint32_t n, uint32_t r,
    uint32_t residual, uint32_t batch, const double* input, uint64_t in_count, double* out, uint64_t out_count,
    double* scratch, uint64_t scratch_count, uint32_t* status) {
    Geometry g{};
    if (!layout(g, bytes, m, n, r, residual, batch, in_count, out_count, scratch_count)) return 1;
    if (!disjoint_buffers(g, packed, input, out, scratch, status)) return 2;
    uint32_t errors = 0;
    for (uint64_t i=0; i<g.scaled_count; ++i) scratch[i] = scale_one(g, packed, input, i, errors);
    double* latent = scratch + g.scaled_count;
    for (uint64_t i=0; i<g.latent_count; ++i) latent[i] = latent_one(g, packed, scratch, i, errors);
    for (uint64_t i=0; i<g.output_count; ++i) out[i] = output_one(g, packed, latent, i, errors);
    *status = errors;
    return 0;
}
"""


@pytest.fixture(scope="module")
def host_probe(tmp_path_factory):
    cc = shutil.which("clang++") or shutil.which("g++")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("requires the ordinary local C++ toolchain for host arithmetic only")
    home = tmp_path_factory.mktemp("mini-cuda-arithmetic-host")
    source = home / "probe.cpp"
    source.write_text(HOST_PROBE, encoding="utf-8")
    lib = home / ("probe.dylib" if sys.platform == "darwin" else "probe.so")
    subprocess.run([cc, "-O2", "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared",
        "-I", str(KERNELS), str(source), "-o", str(lib)], check=True, timeout=16, capture_output=True, text=True)
    native = ctypes.CDLL(str(lib)).host_probe
    p, u, q = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
    native.argtypes, native.restype = [p, u, q, q, q, q, q, p, u, p, u, p, u, p], ctypes.c_int
    return native


def _call(native, layout, packed, rows, *, short_scratch=False, alias=False):
    m, n, r = layout.rows, layout.cols, layout.ranks[0]
    paths, batch = len(layout.ranks), len(rows)
    source = (ctypes.c_double * (batch * n))(*(x for row in rows for x in row))
    work = (ctypes.c_double * (batch * paths * (n + r)))()
    out = (ctypes.c_double * (batch * m))(*([2.125] * (batch * m)))
    status = ctypes.c_uint32(0xFFFFFFFF)
    result = native(ctypes.c_char_p(packed), len(packed), m, n, r, (r if paths == 2 else 0), batch,
        source, len(source), source if alias else out, len(out), work, len(work) - int(short_scratch), ctypes.byref(status))
    return result, status.value, bytes(out)


def test_exact_shared_cuda_arithmetic_keeps_order_residual_and_padded_signs(host_probe):
    layout = MiniLayout(3, 7, (1, 1))
    plus, minus = (1,) * 7, (-1,) * 7
    paths = (MiniPath((1.0, 2.0 ** -24, -0.0), (1.,) * 7, (.5,), (1, -1, -1), plus),
        MiniPath((-.5, 1.0, 0.0), (1., 1., 1., 2.0 ** -24, 0., -1., .75), (1.,), (-1, -1, 1), minus))
    packed = pack_payload(layout, paths)
    rows = ((2.0 ** 53, 1., -2.0 ** 53, -0.0, 2.0 ** -1074, -3., -.75),
            (-0.0,) * 7, (2.0 ** -1022, 2.0 ** -1074, 1., -1., -2., -.25, 1.5))
    reference = PackedMiniProjection(layout, packed)
    expected = b"".join(struct.pack("<3d", *reference.forward(row)) for row in rows)
    assert _call(host_probe, layout, packed, rows) == (0, 0, expected)


def test_bad_buffers_and_noncanonical_device_inputs_are_refused(host_probe):
    layout = MiniLayout(3, 3, (1,))
    packed = pack_payload(layout, (MiniPath((1.,) * 3, (1.,) * 3, (1.,), (1,) * 3, (1,) * 3),))
    rows = ((1., 2., 3.),)
    untouched = struct.pack("<3d", 2.125, 2.125, 2.125)
    assert _call(host_probe, layout, packed, rows, short_scratch=True) == (1, 0xFFFFFFFF, untouched)
    assert _call(host_probe, layout, packed, rows, alias=True) == (2, 0xFFFFFFFF, untouched)
    damaged = packed[:-1] + bytes([packed[-1] | 0x80])
    result, status, _ = _call(host_probe, layout, damaged, rows)
    assert result == 0 and status & 1
    result, status, _ = _call(host_probe, layout, packed, ((float("inf"), 0., 0.),))
    assert result == 0 and status & 2


def test_optional_build_refuses_to_publish_a_cuda_artifact_without_vendor_tools(tmp_path):
    output = tmp_path / "unqualified"
    env = {**os.environ, "PATH": ""}
    env.pop("OMNI_CUDA_COMPILER", None)
    result = subprocess.run([sys.executable, str(BUILDER), "--if-available", "--output-directory", str(output)],
        check=True, text=True, capture_output=True, env=env, timeout=8)
    assert json.loads(result.stdout) == {"built": False, "reason": "vendor-compiler-unavailable"}
    assert not output.exists()


def test_cuda_kernel_bitwise_on_a_real_optional_device(tmp_path):
    import torch

    compiler = os.environ.get("OMNI_CUDA_COMPILER") or shutil.which("nvcc")
    if not compiler or not torch.version.cuda or not torch.cuda.is_available():
        pytest.skip("requires nvcc and a real CUDA device; the host tests do not qualify GPU dispatch")
    output = tmp_path / "optional-device"
    major, minor = torch.cuda.get_device_capability()
    receipt = subprocess.run([sys.executable, str(BUILDER), "--output-directory", str(output), "--sm", f"{major}{minor}"], check=True,
        text=True, capture_output=True, timeout=120)
    manifest = json.loads(receipt.stdout)["manifest"]
    library = output / manifest["file"]
    assert hashlib.sha256(library.read_bytes()).hexdigest() == manifest["sha256"]
    assert manifest["operations"] == ["mini-littlebit-ordered-f64"] and not manifest["deviceQualificationPerformed"]
    f = ctypes.CDLL(str(library)).omni_mini_cuda_packed_f64_v1
    p, u, q = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
    f.argtypes, f.restype = [p, u, q, q, q, q, q, p, u, p, u, p, u, p, p], ctypes.c_int
    layout = MiniLayout(3, 5, (1, 1))
    packed = pack_payload(layout, (MiniPath((1., .5, -0.), (1.,) * 5, (1.,), (1, -1, 1), (1,) * 5),
        MiniPath((1.0, -1.0, 0.0), (1.,) * 5, (2.0 ** -24,), (1, -1, 1), (-1,) * 5)))
    rows = ((2.0 ** 53, 1., -2.0 ** 53, 2.0 ** -1074, -1.), (-0., -0., -1., 0., 2.0 ** -1022))
    projection = PackedMiniProjection(layout, packed)
    expected = b"".join(struct.pack("<3d", *projection.forward(row)) for row in rows)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        weights = torch.tensor(list(packed), dtype=torch.uint8, device="cuda")
        source = torch.tensor(rows, dtype=torch.float64, device="cuda")
        values = torch.empty((2, 3), dtype=torch.float64, device="cuda")
        scratch = torch.empty(2 * 2 * (5 + 1), dtype=torch.float64, device="cuda")
        status = torch.empty(1, dtype=torch.int32, device="cuda")
        result = f(weights.data_ptr(), len(packed), 3, 5, 1, 1, 2,
            source.data_ptr(), source.numel(), values.data_ptr(), values.numel(),
            scratch.data_ptr(), scratch.numel(), status.data_ptr(), stream.cuda_stream)
        stream.synchronize()
        assert result == status.item() == 0
        assert values.cpu().numpy().tobytes() == expected
