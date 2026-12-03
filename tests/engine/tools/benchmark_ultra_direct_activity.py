"""Complete tiny owned projections: old gather versus direct source reads."""
import hashlib
from contextlib import closing
import json
import statistics
import sys
import time
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_ultra_direct_activity import DirectActivityCases, DIRECT, D, ACTIVITY, GROUPED


def measure(*, shapes=((3, 35, 259), (129, 35, 259), (8, 64, 1024))):
    root = Path(__file__).resolve().parents[3] / "engine/omni_core"
    names = set(name + ".py" for name in DIRECT._BASE_SOURCES)
    names.update(("ultra_direct_activity.py", "exact_prefix_reuse.py", "execution_instrumentation.py", "metal_compile_mode.py",
        "owner_process_inventory.py", "device_family_accounting.py", "../managed_memory_inventory.py",
        "../device_usage_scope.py", "../accelerator_bootstrap.py"))
    sources = {name: (root / name).read_bytes() for name in sorted(names)}
    case = DirectActivityCases("runTest")
    rng = torch.get_rng_state().clone()
    rows = []
    try:
        case.setUp()
        for samples, outputs, width in shapes:
            owner = case.owner(case.fixture(outputs, width), scale=.125)
            cpu = ((torch.arange(samples * width).remainder(17).float() - 8) / 8).reshape(samples, width)
            incoming = case.allocator.from_cpu(cpu, device="mps", purpose="caller-owned direct projection benchmark activity")
            def timed(ordinary):
                torch.mps.synchronize(); started = time.perf_counter_ns()
                result = case.project(owner, incoming, ordinary=ordinary)
                torch.mps.synchronize()
                return time.perf_counter_ns() - started, result
            case.project(owner, incoming, ordinary=True)
            case.project(owner, incoming)  # Cold library/packed residence excluded equally.
            controls = []
            for _round in range(3):
                before, expected = timed(True)
                candidate, actual = timed(False)
                after, repeated = timed(True)
                for value in (actual, repeated):
                    if not torch.equal(value.cpu().view(torch.uint8), expected.cpu().view(torch.uint8)):
                        raise RuntimeError("direct activity changed original gathered projection bits")
                controls.append((before, candidate, after))
            rows.append({"shape": [samples, outputs, width],
                "ordinaryGatherMedianMs": statistics.median([v for a, _b, c in controls for v in (a, c)]) / 1e6,
                "directSourceMedianMs": statistics.median([b for _a, b, _c in controls]) / 1e6,
                "minimumPairedSpeedRatio": min(min(a, c) / b for a, b, c in controls), "bitwiseIdentical": True,
                "rawNs": controls,
                "medianPairedSpeedRatio": statistics.median(min(a, c) / b for a, b, c in controls),
                "packedResidencyWarmForBoth": True, "originalScalarSumAndEpilogue": True,
                "incumbentGroupedPreferences": [{"samples": key[-3], "rows": key[-2], "columns": key[-1],
                    "grouped": value[0]} for key, value in GROUPED._PREFERENCES.items()]})
            with closing(owner.capture_projection()) as snapshot, ACTIVITY.UltraDeviceActivity(case.allocator):
                with DIRECT.direct_activity(case.allocator, incoming, 0, min(samples, 128), 0, min(width, 256),
                        storage=D._storage, methods=(D._gather, D._offsets, D._storage, D._typed_source),
                        original=D._DIRECT_ACTIVITY_METHODS, enabled=True, current_owner=owner, snapshot=snapshot) as direct:
                    rows[-1]["directEligible"] = direct is not None
        if any((root / name).read_bytes() != content for name, content in sources.items()):
            raise RuntimeError("direct source implementation changed during controls")
        if not torch.equal(rng, torch.get_rng_state()): raise RuntimeError("projection qualification changed CPU RNG")
        return {"scope": "complete tiny owned MPS projection versus actual original gather/grouped incumbent; guards/admission/epilogue included",
            "sourceSha256": {name: hashlib.sha256(content).hexdigest() for name, content in sources.items()},
            "torch": str(torch.__version__), "torchGit": torch.version.git_version, "rows": rows,
            "originalGatherReferenceNoHelperPatch": True, "actualOsRcc": True, "cpuRngUnchanged": True,
            "brainModelTrainingOrProviderRun": False,
            "wholeBrainThroughputMeasured": False, "universalOrColdSpeedupClaimed": False}
    finally: case.doCleanups()


if __name__ == "__main__": print(json.dumps(measure(), indent=2))
