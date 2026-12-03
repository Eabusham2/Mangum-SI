"""Tiny A/B/A packed-byte staging only; no model/brain/Torch computation."""
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_ultra_packed_slices import C, P, SLICE, fixture, legacy_tile


def paired(ordinary, optimized, *, rounds=3):
    left, right = ordinary(), optimized()
    if (left.signs, left.strengths, left.resistance) != (right.signs, right.strengths, right.resistance):
        raise RuntimeError("packed slice changed authoritative bytes")
    def timed(function):
        started = time.perf_counter_ns(); value = function(); elapsed = time.perf_counter_ns() - started
        return elapsed, value
    controls = []
    for _round in range(rounds):
        before, _a = timed(ordinary); candidate, _b = timed(optimized); after, _c = timed(ordinary)
        controls.append((before, candidate, after))
    return {"ordinaryMedianMs": statistics.median([v for a, _b, c in controls for v in (a, c)]) / 1e6,
        "packedMedianMs": statistics.median([b for _a, b, _c in controls]) / 1e6,
        "minimumPairedSpeedRatio": min(min(a, c) / b for a, b, c in controls), "byteIdentical": True}


def measure():
    matrix, rows = fixture(65, 1027), []
    for column, columns in ((256, 256), (7, 256), (771, 256)):
        result = paired(lambda: legacy_tile(matrix, 1, 32, column, columns),
            lambda: SLICE.resident_base_tile(matrix, 1, 32, column, columns))
        rows.append({"storage": "resident", "slice": [1, 32, column, columns], **result})
    with tempfile.TemporaryDirectory(prefix="ultra-packed-stage-benchmark-") as folder:
        pool = P.UltraPagePool(Path(folder).resolve() / "pages", "packed-staging-fixture", page_bytes=256, cache_bytes=65536)
        resident = fixture(7, 67)
        paged = P.UltraPagedConnectionMatrix.from_resident(pool, resident)
        try:
            with pool._temporary(1 << 20, "existing caller-admitted projection staging window"):
                result = paired(lambda: legacy_tile(paged, 1, 5, 7, 49),
                    lambda: paged._resident_base_tile(1, 5, 7, 49))
            rows.append({"storage": "verified-paged", "slice": [1, 5, 7, 49], **result})
        finally:
            paged.close(); pool.retry_cleanup(); pool.close()
    source = Path(__file__).resolve().parents[3] / "engine/omni_core/ultra_packed_slices.py"
    return {"scope": "packed immutable tile staging; legacy comparator already uses current fast validation",
        "sourceSha256": hashlib.sha256(source.read_bytes()).hexdigest(), "rows": rows,
        "brainModelOrTorchRun": False, "wholeBrainSpeedMeasured": False}


if __name__ == "__main__": print(json.dumps(measure(), indent=2))
