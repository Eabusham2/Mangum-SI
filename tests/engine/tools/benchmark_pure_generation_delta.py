"""Full cached pure-DATA component cost; no complete Brain/Decoder constructor.

Uses the existing width64/vocab261 actual-RCC fixed-operator fixture. Includes
ordinary initial prefill/sample, favorable context-copy proposal, pure feature
preparation, all real targets/commits/native samples and complete cleanup.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
import time

import torch
from . import benchmark_staged_readout as B


W = importlib.import_module(B.P + ".working_attention_paging")
DELTA = importlib.import_module(B.P + ".pure_generation_delta")


def factory(decoder, policy, tokenizer, owners, held):
    pager = W.WorkingAttentionPager(policy.probe_path / "delta-pages", resource_policy=policy,
        resident_budget_bytes=2 * B.O.MIB, scratch_budget_bytes=8 * B.O.MIB,
        device_tile_budget_bytes=B.O.MIB, compute_device=torch.device("cpu"))
    held.callback(pager.close)
    decoder.working_attention_pager = pager
    decoder.standard_regional.working_pager = pager
    # Keep the actual policy and regional reservation bindings unchanged.
    # Even a counting wrapper changes the helper provenance seen by the pure
    # source proof, so it cannot qualify an uninstrumented execution path.
    reports = []
    initial = tokenizer.encode("AA", add_bos=True)

    def operation(optimized):
        frame = B.I.GenerationInvocation(owners, restored={name: {} for name, _node in owners})
        tokens, samples, capsules, requests, caches = list(initial), [], [], [], []
        generator, boundary = torch.Generator().manual_seed(17), B.U.Utf8TextBoundary()
        phase = {}
        @contextmanager
        def span(name):
            started = time.perf_counter_ns()
            try: yield
            finally: phase[name] = phase.get(name, 0) + time.perf_counter_ns() - started
        cache = logits = state = request = capsule = None
        started_all = time.perf_counter_ns()
        def make_request():
            window = torch.tensor([tokens], dtype=torch.long)
            B.G.invocation_activity(decoder).prepare(window, generated_length=len(tokens))
            value = B.FORWARD.NativeForwardRequest(decoder, window, None, cache, use_cache=True)
            requests.append(value)
            return value
        def commit_sample():
            B.G.commit_generation_result(state)
            sampled = B.SAMPLING.sample_native_token(logits, generator, temperature=.9,
                top_k=1, noise=.01, text_boundaries=[boundary], remaining_tokens=4)
            token = int(sampled[0].item()); boundary.accept(token)
            tokens.append(token); samples.append(sampled[1:])
        stop = __import__("threading").Event()
        try:
            with frame.activate():
                with span("ordinaryInitialPrefillAndSample"):
                    request = make_request(); request.run(stop.is_set)
                    logits, cache, state = request.take(); caches.append(cache)
                    commit_sample(); request.close()
                if optimized:
                    with span("requestSourceAndPureForecastPreparation"):
                        request = make_request()
                        capsule = request.prepare_pure_delta(stop.is_set)
                        if capsule is None: raise RuntimeError("actual pure-delta source/admission did not qualify")
                        capsules.append(capsule)
                        proposal = tuple(int(tokens[-1]) for _ in range(2))
                        for token in proposal:
                            capsule = request.prepare_pure_delta(stop.is_set, parent=capsule, token=token)
                            if capsule is None: raise RuntimeError("actual pure-delta successor did not qualify")
                            capsules.append(capsule)
                for index in range(3):
                    with span("targetSourceForwardAndPureReplay"):
                        if not optimized or index: request = make_request()
                        if optimized:
                            with capsules[index].replay(request): request.run(stop.is_set)
                        else: request.run(stop.is_set)
                        logits, cache, state = request.take(); caches.append(cache)
                    with span("originalCommitAndNativeSample"): commit_sample()
                    request.close()
                result = (tuple(tokens), tuple(samples), generator.get_state().numpy().tobytes(),
                    boundary.remaining, boundary.minimum, boundary.maximum, boundary.ended)
            return result
        finally:
            with span("allDataCacheFrameAndNativePromiseCleanup"):
                for capsule in reversed(capsules): capsule.close()
                for cache in caches: cache.close()
                for request in requests: request.close()
                frame.close_ultra_activity()
                capsules.clear(); caches.clear(); requests.clear()
                cache = state = logits = request = capsule = None
                B.H.retry_generation_history_cleanup()
            reports.append({"variant": "pure-delta" if optimized else "ordinary",
                "phaseMs": {key: value / 1e6 for key, value in phase.items()},
                "resourcePath": "unmodified real policy and regional reservation methods",
                "completeMs": (time.perf_counter_ns() - started_all) / 1e6})
    operation.report = reports
    operation.target_prefixes = 4  # One initial real target plus three cached targets.
    return operation


if __name__ == "__main__": print(json.dumps(B.benchmark(operation_factory=factory, rounds=1), sort_keys=True))
