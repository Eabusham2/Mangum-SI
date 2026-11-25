"""Actual M1 Metal portable-lookahead comparison, without a brain constructor.

Uses the production verifier/sampler, native packed operators and paged K/V.
This is a bounded non-cortical decoder component, not Ultra or app throughput.
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import torch

from omni_core import model
from omni_core.generation_invocation import GenerationInvocation
from omni_core.native_token_sampling import sample_native_token
from omni_core.offload import MIB, ResourcePolicy
from omni_core.packed_native_kernel import _metal_library
from omni_core.portable_lookahead import NativeLookaheadRound, byte_proposal
from omni_core.utf8_text_boundary import Utf8TextBoundary
from omni_core.working_attention_paging import WorkingAttentionPager


def _bits(value):
    return value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _receipt(logits, cache, picked, score, entropy, generator, boundary):
    def workspace(value):
        return _bits(value if isinstance(value, torch.Tensor) else value.restore(torch.device("cpu")))

    return (_bits(logits), _bits(cache.neural_state), _bits(cache.hidden_sum),
            tuple(workspace(value) for row in cache.workspace for value in (row.queries, row.mass, row.weighted_values)),
            tuple(_bits(value.read(0, cache.length, torch.device("cpu"))) for row in cache.attention
                  for value in (row.key, row.value)),
            picked, struct.pack("dd", score, entropy), _bits(generator.get_state()),
            boundary.remaining, boundary.minimum, boundary.maximum, boundary.ended)


@torch.no_grad()
def benchmark():
    if not torch.backends.mps.is_available():
        return {"available": False, "reason": "no physical Metal device"}
    if _metal_library() is None:
        return {"available": False, "reason": "native packed Metal library unavailable"}
    width, device = 32, torch.device("mps")
    with TemporaryDirectory(prefix="omni-portable-mps-lookahead-") as temporary:
        folder = Path(temporary)
        settings = {"version": 1, "allocations": [{"deviceId": name, "enabled": True,
            "mode": "auto", "percent": 100, "autoIncrease": False} for name in ("ram:system", "mps:0")],
            "allowStorageSpill": False, "autoIncreaseStorage": False, "storageDirectories": []}
        policy = ResourcePolicy(folder, execution_device="mps", disk_reserve_bytes=0,
            shared_resource_owner_id="mps-portable-lookahead", shared_storage_pool_bytes=8 * MIB,
            device_resource_settings=settings)
        pager = WorkingAttentionPager(folder / "attention", resident_budget_bytes=2 * MIB,
            scratch_budget_bytes=2 * MIB, device_tile_budget_bytes=MIB, resource_policy=policy,
            compute_device=device, page_tokens=4)
        try:
            decoder = object.__new__(model.OmniDecoder)
            torch.nn.Module.__init__(decoder)
            decoder.config = SimpleNamespace(d_model=width, d_ff=width * 2, n_heads=4, vocab_size=261,
                max_seq_len=16, dropout=0., gradient_checkpointing=False)
            decoder.native_core_pager = None
            with model.native_packed_initialization(torch.Generator().manual_seed(11)):
                decoder.embedding = model.PackedAdaptiveTernaryEmbedding(261, width, padding_idx=0)
                decoder.global_workspace = model.GlobalWorkspace(width, 4, iterations=1)
                decoder.workspace_strength = model.PackedAdaptiveTernaryScalar(.12)
                decoder.memory_projection = model.PackedAdaptiveBitLinear(width, width)
                decoder.memory_strength = model.PackedAdaptiveTernaryScalar(.15)
                decoder.blocks = torch.nn.ModuleList([model.DecoderBlock(decoder.config)])
                decoder.experts = torch.nn.ModuleList()
                decoder.expert_prototypes = torch.nn.ModuleList()
                decoder.final_norm = model.RMSNorm(width)
                decoder.language_head = model.PackedAdaptiveBitLinear(width, 261, bias=True)
            byte_a = ord("A") + 3
            decoder.language_head.fill_ternary_(0)
            bias = torch.zeros((1, 261), dtype=torch.int8)
            bias[0, byte_a] = 1
            decoder.language_head._packed_forward_bias.copy_(model.pack_ternary_weight(bias))
            decoder.configure_working_attention(pager)
            decoder.eval().to(device)
            prefix = torch.tensor([[1, byte_a, byte_a, byte_a, byte_a]], device=device)

            def run(staged):
                frame = GenerationInvocation((("decoder", decoder),))
                cache = prepared = None
                window = prefix
                generator = torch.Generator(device=device).manual_seed(17)
                boundary = Utf8TextBoundary()
                receipts, proof_ns = [], 0
                with frame.activate():
                    try:
                        logits, cache = decoder._generation_step(window, None, None)

                        def sample(logits, remaining):
                            token, score, entropy = sample_native_token(logits, generator, temperature=.9,
                                top_k=1, noise=.01, text_boundaries=[boundary], remaining_tokens=remaining)
                            picked = int(token.item())
                            return token, picked, score, entropy

                        token, picked, _, _ = sample(logits, 3)
                        torch.mps.synchronize()
                        start = time.perf_counter_ns()
                        if staged:
                            draft = byte_proposal(window, boundary, 3)
                            assert draft == (byte_a, byte_a) and draft[0] == picked
                            prepared = NativeLookaheadRound(decoder, window, None, cache, draft, lambda: False,
                                                             reserve=policy.reserve_ram)
                        boundary.accept(picked)
                        for remaining in (2, 1):
                            window = torch.cat((window, token), dim=1)
                            prior = cache
                            if prepared is None:
                                logits, cache = decoder._generation_step(window, None, prior)
                            else:
                                logits, cache, _ = prepared.take(window, prior)
                                prior.close()
                            assert logits.device.type == "mps" and cache.hidden_sum.device.type == "mps"
                            token, picked, score, entropy = sample(logits, remaining)
                            boundary.accept(picked)
                            end_sample = time.perf_counter_ns()
                            receipts.append(_receipt(logits, cache, picked, score, entropy, generator, boundary))
                            proof_ns += time.perf_counter_ns() - end_sample
                    finally:
                        if prepared is not None: prepared.close()
                        if cache is not None: cache.close()
                        frame.close_ultra_activity()
                        torch.mps.synchronize()
                return (time.perf_counter_ns() - start - proof_ns) / 1e6, tuple(receipts)

            expected = run(False)[1]
            timings = []
            for _ in range(2):
                bracket = []
                for staged in (False, True, False):
                    timing, result = run(staged)
                    assert result == expected, "Metal lookahead changed logits, state, cache or sampling"
                    bracket.append(timing)
                timings.append(bracket)
            ratios = [min(a, c) / b for a, b, c in timings]
            return {"available": True, "evidence": "actual MPS packed decoder component, no cortical Ultra",
                "ordinaryStagedOrdinaryMs": timings, "speedupRatios": ratios, "measuredWin": min(ratios) > 1.05,
                "exactLogitsCacheNeuralStateScoresRngAndUtf8": True, "preparedRowsConsumed": 2}
        finally:
            pager.close()
            torch.mps.set_per_process_memory_fraction(1.)


if __name__ == "__main__":
    print(json.dumps(benchmark(), sort_keys=True))
