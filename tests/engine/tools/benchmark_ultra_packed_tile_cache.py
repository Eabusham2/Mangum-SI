"""Repeat-use actual owned MPS projection A/B/A; no full model/brain."""
from contextlib import closing
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_ultra_packed_tile_cache import PackedTileResidencyCases, CACHE, GROUPED


def measure():
    case = PackedTileResidencyCases("runTest")
    rows = []
    source = Path(__file__).resolve().parents[3] / "engine/omni_core/ultra_packed_tile_cache.py"
    initial_source = source.read_bytes()
    try:
        case.setUp()
        for outputs, width, samples in ((35, 259, 3), (64, 1024, 8)):
            matrix = case.fixture(outputs, width)
            owner = case.owner(matrix, scale=.25)
            incoming = case.device([[(index % 17 - 8) / 8 for index in range(width)] for _sample in range(samples)])
            def project(ordinary):
                with closing(owner.capture_projection()) as snapshot:
                    if ordinary:
                        with patch.object(CACHE, "_binding", return_value=None):
                            return owner.project(incoming, snapshot)
                    return owner.project(incoming, snapshot)
            def retire():
                CACHE.retire_owner_packed_tiles(owner)
                case.allocator.reclaim_for_context("mps", 0)
            def timed(ordinary):
                torch.mps.synchronize(); started = time.perf_counter_ns()
                result = project(ordinary)
                torch.mps.synchronize()
                return time.perf_counter_ns() - started, result
            controls = []
            with patch.object(GROUPED, "maybe_grouped_float_forward", return_value=False):
                for _round in range(3):
                    retire(); project(True)  # Exclude cold/custody setup.
                    before, expected = timed(True)
                    project(False)  # Fill only through the ordinary production path.
                    candidate, actual = timed(False)
                    if not torch.equal(actual.cpu().view(torch.int32), expected.cpu().view(torch.int32)):
                        raise RuntimeError("resident packed bytes changed production projection bits")
                    retire(); project(True)
                    after, repeated = timed(True)
                    if not torch.equal(repeated.cpu().view(torch.int32), expected.cpu().view(torch.int32)):
                        raise RuntimeError("ordinary A/B/A projection changed")
                    controls.append((before, candidate, after))
            rows.append({"shape": [samples, outputs, width],
                "ordinaryMedianMs": statistics.median([value for a, _b, c in controls for value in (a, c)]) / 1e6,
                "packedResidentMedianMs": statistics.median([b for _a, b, _c in controls]) / 1e6,
                "minimumPairedSpeedRatio": min(min(a, c) / b for a, b, c in controls),
                "bitwiseIdentical": True, "originalGpuMathUnchanged": True})
        if source.read_bytes() != initial_source: raise RuntimeError("packed cache source changed during benchmark")
        return {"scope": "tiny repeated owned projection including existing RAM/device admission, packing, transfers, GPU math and epilogue",
            "sourceSha256": hashlib.sha256(initial_source).hexdigest(), "rows": rows,
            "torch": str(torch.__version__), "brainModelTrainingOrProviderRun": False,
            "wholeBrainThroughputMeasured": False, "coldFirstUseSpeedupClaimed": False}
    finally:
        case.doCleanups()


if __name__ == "__main__": print(json.dumps(measure(), indent=2))
