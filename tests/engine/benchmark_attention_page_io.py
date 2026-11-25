"""Paired bounded cold-KV IO timings; no attention/model/brain execution."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
import types
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2] / "engine/omni_core"
PACKAGE = "owned_attention_io_benchmark"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = namespace
A = importlib.import_module(PACKAGE + ".working_attention_paging")
R = importlib.import_module(PACKAGE + ".paged_read_session")


class Lease:
    def __init__(self, policy, size): self.policy, self.size, self.closed = policy, size, False
    def __enter__(self): return self
    def __exit__(self, *_): self.release()
    def mark_allocated(self, _size): pass
    def release(self):
        if not self.closed: self.closed = True; self.policy.active -= self.size


class Policy:
    def __init__(self): self.active, self.peak = 0, 0
    def status(self, **_kwargs):
        return {"ramAdmissionVerified": True, "availableMemoryBytes": 1 << 30,
            "ramReserveBytes": 0, "systemRamBudgetBytes": 1 << 30, "admissionResidentMemoryBytes": 0}
    def reserve_ram(self, size, _purpose):
        self.active += size; self.peak = max(self.peak, self.active)
        return Lease(self, size)


def measure(*, rounds=3, repeats=2):
    rows = []
    with tempfile.TemporaryDirectory(prefix="attention-kv-io-benchmark-") as directory:
        policy = Policy()
        pager = A.WorkingAttentionPager(Path(directory), resident_budget_bytes=0,
            scratch_budget_bytes=8 << 20, device_tile_budget_bytes=16 << 20,
            resource_policy=policy, page_tokens=256)
        source = torch.arange(256 * 1024, dtype=torch.float32).reshape(1, 1, 256, 1024)
        keys, values = pager.sequence(source), pager.sequence(source.flip(-1))
        try:
            for tokens in (16, 64):
                def read_pass(kept):
                    digest = hashlib.sha256()
                    scope = R.ReadSession((), activity_pagers=(pager,)) if kept else nullcontext()
                    with scope:
                        for start in range(0, 256, tokens):
                            for sequence in (keys, values):
                                tile = sequence.read(start, start + tokens, torch.device("cpu"))
                                digest.update(memoryview(tile.contiguous().view(torch.uint8).numpy()))
                    return digest.hexdigest()

                def double_copy(_self, handle, count):
                    # The exact former bytes -> bytearray allocation. All
                    # descriptor/digest/source checks stay identical here.
                    return bytearray(handle.read(count))

                expected = read_pass(False)
                read_pass(True)  # Excluded page verification / filesystem warmup.
                policy.peak = policy.active
                opened = {}
                original_open = A.os.open
                for kept in (False, True):
                    with patch.object(A.os, "open", wraps=original_open) as opening:
                        if read_pass(kept) != expected: raise RuntimeError("KV read bytes changed")
                        opened["kept" if kept else "ordinary"] = opening.call_count

                def timed(kept):
                    start = time.perf_counter_ns()
                    for _ in range(repeats):
                        if kept:
                            observed = read_pass(True)
                        else:
                            with patch.object(A.WorkingAttentionPager, "_read_activity_bytes", double_copy):
                                observed = read_pass(False)
                        if observed != expected: raise RuntimeError("paired KV byte digest changed")
                    return (time.perf_counter_ns() - start) / repeats

                controls = [(timed(False), timed(True), timed(False)) for _ in range(rounds)]
                rows.append({"fragmentTokens": tokens, "bytesPerFragment": tokens * 1024 * 4,
                    "automaticDescriptorWindowEligible": 256 >= 8 * tokens,
                    "bytesPerPass": source.numel() * source.element_size() * 2,
                    "ordinaryMedianMilliseconds": statistics.median([v for a, _b, c in controls for v in (a, c)]) / 1e6,
                    "keptSingleBufferMedianMilliseconds": statistics.median([b for _a, b, _c in controls]) / 1e6,
                    "minimumPairedRatio": min(min(a, c) / b for a, b, c in controls),
                    "openedFilesPerPass": opened, "orderedByteSha256": expected})
        finally:
            keys.close(); values.close(); pager.close()
        if policy.active != 0: raise RuntimeError("KV IO reservation survived its operation")
    return {"scope": "independent-open/double-copy vs two-owned-FD/single-buffer KV reads with identical descriptor+digest checks",
        "componentOnly": True, "modelOrBrainRun": False, "attentionArithmeticBenchmarked": False,
        "wholeBrainSpeedClaimed": False, "filesystemCacheWarmedEqually": True,
        "wholeProcessRssMeasured": False, "universalSpeedupClaimed": False,
        "rounds": rounds, "repeatsPerLeg": repeats, "retainedDescriptorSlots": R._ACTIVITY_FILE_SLOTS,
        "metadataRamEnvelopeBytes": R._ACTIVITY_FILE_METADATA_BYTES,
        "peakWarmIoRamReservationBytes": policy.peak, "rows": rows}


if __name__ == "__main__": print(json.dumps(measure(), indent=2))
