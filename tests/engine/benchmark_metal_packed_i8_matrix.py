"""Paired packed-i8 primitive timings, never model/brain inference or training."""
import argparse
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
PACKAGE = "owned_metal_matrix_benchmark"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = namespace
MATRIX = importlib.import_module(PACKAGE + ".metal_packed_i8_matrix")


def measure(codec="standard16", *, rounds=3, repeats=4):
    if not torch.backends.mps.is_available(): raise RuntimeError("actual Metal hardware is required")
    filename = "weighted_ternary.metal" if codec == "standard16" else "ultra_weighted_ternary.metal"
    source = (ROOT / "kernels" / filename).read_text()
    library = torch.mps.compile_shader(source)
    rows = []
    for samples, outputs, width in ((32, 64, 64), (32, 256, 4096), (64, 512, 4096), (64, 1024, 8192)):
        activity = torch.ones((samples, width), dtype=torch.int8, device="mps")
        signs = torch.full((outputs, (width + 3) // 4), 170, dtype=torch.uint8, device="mps")
        if codec == "standard16":
            strengths = torch.full((outputs, width), 15, dtype=torch.uint8, device="mps")
            shape = torch.tensor([width, outputs, 1], dtype=torch.int32, device="mps")
            baseline = library.packed_forward_i8
            expected = width * 16
        else:
            pattern = sum(25 << (5 * column) for column in range(8)).to_bytes(5, "little")
            raw = bytearray(pattern * (width // 8) * outputs)
            strengths = torch.frombuffer(raw, dtype=torch.uint8).reshape(outputs, width * 5 // 8).to("mps")
            shape = torch.tensor([width, outputs, samples], dtype=torch.int32, device="mps")
            baseline = library.ultra26_forward_i8
            expected = width * 26
        output = torch.empty((samples, outputs), dtype=torch.int64, device="mps")
        def ordinary(): baseline(output, activity, signs, strengths, shape, threads=output.numel() * 128, group_size=128)
        def matrix(): MATRIX.dispatch_matrix_i8(output, activity, signs, strengths, width, outputs, codec=codec)
        ordinary(); matrix(); torch.mps.synchronize()
        if not bool((output.cpu() == expected).all()): raise RuntimeError("matrix primitive changed the integer output")
        def timed(function):
            torch.mps.synchronize(); started = time.perf_counter_ns()
            for _repeat in range(repeats): function()
            torch.mps.synchronize()
            return (time.perf_counter_ns() - started) / repeats
        controls = [(timed(ordinary), timed(matrix), timed(ordinary)) for _round in range(rounds)]
        if not bool((output.cpu() == expected).all()): raise RuntimeError("baseline primitive changed the integer output")
        rows.append({"shape": [samples, outputs, width], "ordinaryMedianUs": statistics.median([v for a, _b, c in controls for v in (a, c)]) / 1000,
            "matrixMedianUs": statistics.median([b for _a, b, _c in controls]) / 1000,
            "minimumPairedSpeedRatio": min(min(a, c) / b for a, b, c in controls), "exactIntegerOutput": True})
    if source != (ROOT / "kernels" / filename).read_text(): raise RuntimeError("baseline source changed during measurement")
    return {"scope": "same-output-buffer packed-i8 Metal primitive including host dispatch/completion, not whole-brain TPS",
        "codec": codec, "torch": str(torch.__version__), "baselineSourceSha256": hashlib.sha256(source.encode()).hexdigest(),
        "matrixSourceSha256": MATRIX.MATRIX_SHADER_SHA256, "rounds": rounds, "repeatsPerLeg": repeats, "rows": rows,
        "wholeBrainOrModelRun": False, "universalSpeedupClaimed": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--codec", choices=("standard16", "ultra26"), default="standard16")
    options = parser.parse_args()
    print(json.dumps(measure(options.codec), indent=2))
