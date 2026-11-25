"""Isolated real-clock pure-component bank cost, never a model/decoder.

Uses actual native16 GlobalWorkspace + DecoderBlock components on MPS,
existing RCC/pager/byte reader, and the production bank transport methods.
No queue capability is fabricated or production lookup entered. This closed
single-submitter subprocess is a COMPONENT benchmark, not app throughput.
"""
from __future__ import annotations

from contextlib import ExitStack
import gc
import importlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.engine import test_standard_regional as F


PACKAGE = F.PACKAGE
N = F.N
M = importlib.import_module(PACKAGE + ".mps_prefix_feature_bank")
O = importlib.import_module(PACKAGE + ".offload")
D = importlib.import_module(PACKAGE + ".device_resources")
W = importlib.import_module(PACKAGE + ".working_attention_paging")
S = importlib.import_module(PACKAGE + ".standard_regional_tensor_read")
K = importlib.import_module(PACKAGE + ".packed_native_kernel")


def clock(): torch.mps.synchronize(); return time.perf_counter_ns()


def benchmark(tokens, width, *, chunk_tokens=None):
    chunk_tokens = tokens if chunk_tokens is None else int(chunk_tokens)
    with ExitStack() as held:
        held.enter_context(patch.dict(os.environ, {}, clear=True))
        directory = Path(held.enter_context(tempfile.TemporaryDirectory(prefix="omni-MPS-prefix-cost-")))
        policy = O.ResourcePolicy(directory, execution_device="mps", disk_reserve_bytes=0,
            shared_resource_owner_id="MPS-component-cost", shared_storage_pool_bytes=32 * O.MIB)
        policy.device_resources = D.DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=policy)
        status = policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            raise RuntimeError("actual RAM admission cannot qualify this tiny benchmark")
        pager = W.WorkingAttentionPager(directory / "pages", resource_policy=policy,
            resident_budget_bytes=2 * O.MIB, scratch_budget_bytes=8 * O.MIB,
            device_tile_budget_bytes=O.MIB, compute_device=torch.device("mps"))
        reader = S.StandardRegionalTensorReader.allocate(policy)
        held.callback(reader.close); held.callback(pager.close)
        lease = policy.reserve_ram(8 * O.MIB, "isolated native component/transfer envelope")
        held.callback(lease.release)
        with N.native_packed_initialization(torch.Generator().manual_seed(7)):
            workspace = N.GlobalWorkspace(width, 8, iterations=1).to("mps").eval()
            block = N.DecoderBlock(SimpleNamespace(d_model=width, n_heads=4, d_ff=width * 2,
                max_seq_len=tokens, dropout=0.)).to("mps").eval()
        hidden = torch.randn((1, tokens, width), generator=torch.Generator().manual_seed(17)).to("mps")
        window = torch.arange(tokens, dtype=torch.long, device="mps").reshape(1, -1)
        lease.mark_allocated(sum(value.numel() * value.element_size() for owner in (workspace, block)
            for value in owner.buffers()) + hidden.numel() * hidden.element_size() + window.numel() * window.element_size())
        gpu_sources = tuple(value for owner in (workspace, block) for value in owner.buffers()) + (hidden, window)
        bindings = tuple(S._binding(value) for value in gpu_sources)
        ops = object.__new__(M.MpsPrefixOps)
        # Byte-bank adapter only: there is no Brain/Decoder or lookup authority.
        ops.policy, ops.pager, ops.window, ops.cue = policy, pager, window, None
        ops.mode, ops.reader, ops.resources, ops.allocator = "standard", reader, None, None
        ops.source = ("closed-component-bytes-only", chunk_tokens)
        def validate():
            if tuple(S._binding(value) for value in gpu_sources) != bindings:
                raise RuntimeError("component source changed during cost observation")
            if threading.enumerate() != [threading.current_thread()]:
                raise RuntimeError("isolated component process acquired an unknown Python submitter")
        def pure():
            views, rows, attention = [], [], None
            for start in range(0, tokens, chunk_tokens):
                incoming = hidden[:, start:start + chunk_tokens]
                summary = (workspace.causal_summaries(incoming, _inference_cache=views) if start == 0
                    else workspace.causal_step(incoming, views))
                context = incoming + .125 * summary
                output, attention = block.forward_cached(context, attention)
                rows.append((start, output, context))
            return rows, N._DecoderInferenceCache(tokens, (), views, [attention], None, None, None)
        def reference():
            started = clock(); marker = M._Markers(policy)
            marker.begin(); rows, cache = pure()
            compute, marker_overhead = marker.finish(); marker.close()
            total = clock() - started
            # This statistic is recomputed by the current trial even on a
            # cache hit. Do not count it as saved pure compute, but include
            # its actual snapshot/restore custody in the bank cost below.
            for _position, output, _context in rows:
                contribution = output.sum(dim=1)
                cache.hidden_sum = contribution if cache.hidden_sum is None else cache.hidden_sum + contribution
            return rows, cache, compute, max(marker_overhead, total - compute)
        def forbidden(*_args): raise AssertionError("CPU neural arithmetic forbidden")
        native = SimpleNamespace(**{name: forbidden for name in ("omni_weighted_ternary_forward_i8",
            "omni_weighted_ternary_input_gradient_f32", "omni_weighted_ternary_forward_f32", "omni_weighted_ternary_forward_f64")})
        with torch.no_grad(), pager.activate(), patch.object(K, "_library", return_value=native), S.standard_source_read_fence(gpu_sources):
            validate()
            warm, cache = pure(); torch.mps.synchronize(); cache.close()
            del warm, cache
            wave_started = clock()
            rows, cache, reference_a, marker_cost = reference()
            expected = torch.cat([output.cpu() for _position, output, _context in rows], dim=1)
            started = clock()
            bank = M.MpsFeatureBank(ops, tokens)
            for position, output, context in rows: bank.append(position, output, context, None)
            token_copy, token_owner = ops.copy_tensor(window)
            fork = ops.fork(cache)
            proof = ops.proof(fork.cache), bank.proof(ops=ops)
            validate(); cache.close(); rows.clear(); del output, context, cache
            setup = clock() - started + marker_cost
            restored = image = None
            try:
                started = clock(); validate()
                if not ops.equal_tokens(token_copy, window) or proof != (ops.proof(fork.cache), bank.proof(ops=ops)):
                    raise RuntimeError("component bank lost its exact byte proof")
                restored = ops.fork(fork.cache, restore=True)
                image = bank.materialize(ops=ops)
                actual = torch.cat([values[0].cpu() for _position, _count, values in image.rows], dim=1)
                if not torch.equal(actual, expected): raise RuntimeError("restored MPS component bytes differ")
                del actual
                validate()
                restore = clock() - started
            finally:
                started = clock()
                if image is not None: image.close()
                if restored is not None: restored.close()
                bank.close(); fork.close(); token_owner.release()
                del token_copy
                gc.collect()
                cleanup = clock() - started
            cached_wave = clock() - wave_started
            # Actual two-component baseline: two requested complete prefixes
            # retain their independent caches until the wave closes. No
            # theoretical amortization or copied neural work is counted.
            baseline_started = clock(); originals = []
            for _ in range(2): originals.append(pure())
            pure_done = clock()
            reference_b = (pure_done - baseline_started) // 2
            for original_rows, original_cache in originals:
                actual = torch.cat([value.cpu() for _position, value, _context in original_rows], dim=1)
                if not torch.equal(actual, expected): raise RuntimeError("A/B/A changed actual native component output")
                original_cache.close(); original_rows.clear()
            originals.clear(); del actual, original_rows, original_cache
            baseline_wave = clock() - baseline_started
            validate()
        reference_ns, overhead = min(reference_a, reference_b), setup + restore + cleanup
        result = dict(tokens=tokens, width=width, device="mps", sameBytes=True,
            components=["native16 GlobalWorkspace", "native16 DecoderBlock"],
            referenceBeforeNs=reference_a, referenceAfterNs=reference_b,
            captureAndProofNs=setup, restoreAndProofNs=restore, cleanupNs=cleanup,
            completeOverheadNs=overhead, measuredGate=M.common._worth_reusing(reference_ns, overhead),
            observedComponentRatio=(reference_ns / overhead if overhead else None),
            chunkTokens=chunk_tokens, twoComponentBaselineWaveNs=baseline_wave,
            twoComponentCachedWaveNs=cached_wave, twoComponentWaveRatio=baseline_wave / cached_wave,
            scope="isolated component; no Brain/Decoder/Worker or typed-cortex throughput claim")
        hidden = window = gpu_sources = workspace = block = ops = None
        gc.collect(); torch.mps.synchronize()
        return result


if __name__ == "__main__":
    if not torch.backends.mps.is_available(): raise SystemExit("MPS unavailable")
    for tokens, width in ((128, 32), (256, 64)):
        print(json.dumps(benchmark(tokens, width), sort_keys=True), flush=True)
