"""Actual old/new Ultra floating primitive A/B/A; no brain/model run."""
import hashlib
import importlib
import json
import statistics
import sys
import time
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2] / "engine/omni_core"
PACKAGE = "owned_ultra_float_benchmark"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = namespace
MODE = importlib.import_module(PACKAGE + ".metal_compile_mode")
MODE.install_owned_metal_compile_recorder(torch)


def measure():
    source = (ROOT / "kernels/ultra_weighted_ternary.metal").read_text()
    library = torch.mps.compile_shader(source)
    rows = []
    for samples, outputs, width in ((1, 32, 256), (8, 32, 256), (128, 32, 256), (128, 32, 252), (128, 7, 256), (64, 32, 64)):
        activity = ((torch.arange(samples * width).remainder(19).float() - 9) / 8).reshape(samples, width).to("mps")
        signs = torch.full((outputs, (width * 2 + 7) // 8), 170, dtype=torch.uint8, device="mps")
        stride = (width * 5 + 7) // 8
        code = sum(25 << (5 * index) for index in range(8)).to_bytes(5, "little")
        raw = bytearray((code * ((width + 7) // 8))[:stride] * outputs)
        gains = torch.frombuffer(raw, dtype=torch.uint8).reshape(outputs, stride).to("mps")
        shape = torch.tensor([width, outputs, samples], dtype=torch.int32, device="mps")
        old = torch.empty((samples, outputs), dtype=torch.float32, device="mps"); new = torch.empty_like(old)
        def ordinary(): library.ultra26_forward_f32(old, activity, signs, gains, shape, threads=old.numel())
        def grouped(): library.ultra26_forward_f32_grouped(new, activity, signs, gains, shape, threads=new.numel())
        ordinary(); grouped(); torch.mps.synchronize()
        if not torch.equal(old.cpu().view(torch.int32), new.cpu().view(torch.int32)):
            raise RuntimeError("grouped kernel changed original Metal float bits")
        def timed(function):
            torch.mps.synchronize(); started = time.perf_counter_ns()
            for _repeat in range(8): function()
            torch.mps.synchronize(); return (time.perf_counter_ns() - started) / 8
        controls = [(timed(ordinary), timed(grouped), timed(ordinary)) for _round in range(3)]
        rows.append({"shape": [samples, outputs, width],
            "ordinaryMedianUs": statistics.median([v for a, _b, c in controls for v in (a, c)]) / 1000,
            "groupedMedianUs": statistics.median([b for _a, b, _c in controls]) / 1000,
            "minimumPairedSpeedRatio": min(min(a, c) / b for a, b, c in controls), "bitwiseIdentical": True})
    if source != (ROOT / "kernels/ultra_weighted_ternary.metal").read_text():
        raise RuntimeError("shader changed during benchmark")
    return {"scope": "Ultra floating packed-projection kernel, not CPU packing/gather/repeated contacts/store or whole brain",
        "sourceSha256": hashlib.sha256(source.encode()).hexdigest(), "torch": str(torch.__version__),
        "witnessedSafeCompile": MODE.witnessed_safe_metal_compile(torch), "rows": rows,
        "brainOrModelRun": False, "universalSpeedupClaimed": False}


if __name__ == "__main__": print(json.dumps(measure(), indent=2))
