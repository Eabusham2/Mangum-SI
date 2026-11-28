import os
import threading
import time
from dataclasses import replace

import torch

from omni_core import portable_lookahead
from omni_core.acceleration import acceleration_scope
from omni_core.utf8_text_boundary import Utf8TextBoundary
from omni_core.working_attention_paging import materialize_runtime_tensor
from .test_mini_connected_memory import connected, parents, policy
from .test_mini_portable_lookahead import _bits, _draw, _frame


def _connected_cache(cache):
    cpu = torch.device("cpu")
    work = (materialize_runtime_tensor(value, cpu) for group in cache.workspace for row in group
            for value in (row.queries, row.mass, row.weighted_values))
    attention = (value.read(0, cache.length, cpu) for group in cache.attention for row in group
                 for value in (row.key, row.value))
    state = (part for region in cache.temporal for part in region)
    return cache.length, tuple(_bits(value) for value in (*cache.hidden_sum, *state, *work, *attention))


def _price_retained_pair(decoder, prefix, cue, proposal):
    def run(staged):
        frame = _frame(decoder)
        with frame.activate(), acceleration_scope(True):
            rng, boundary = torch.Generator().manual_seed(127646), Utf8TextBoundary()
            cache = draft = None
            try:
                logits, cache = decoder._generation_step(prefix, cue, None)
                first, _ = _draw(logits, rng, boundary, 6)
                window, picks = torch.cat((prefix, first), 1), []
                start = time.perf_counter_ns()
                if staged:
                    draft = portable_lookahead.NativeLookaheadRound(decoder, prefix, cue, cache, proposal,
                        lambda: False, reserve=decoder._working_pager().resource_policy.reserve_ram)
                for remaining in (5, 4):
                    if staged:
                        logits, successor, _ = draft.take(window, cache)
                        cache.close()
                        cache = successor
                    else:
                        logits, cache = decoder._generation_step(window, cue, cache)
                    token, pick = _draw(logits, rng, boundary, remaining)
                    picks.append(pick)
                    window = torch.cat((window, token), 1)
                if draft is not None:
                    reused = draft._mini_source_reuse
                    draft.close(); draft = None
                else:
                    reused = False
                cache.close(); cache = None
                end = time.perf_counter_ns()
                return (end - start) / 1e6, picks, reused
            finally:
                if draft is not None:
                    draft.close()
                if cache is not None:
                    cache.close()
                frame.close_ultra_activity()

    for order in ((False, True), (True, False)):
        samples = {use: run(use) for use in order}
        assert samples[False][1] == samples[True][1]
        print({"serial_ms": samples[False][0], "draft_ms": samples[True][0], "shared_packed_source": samples[True][2]})


@torch.no_grad()
def test_merged_mini_draft_preserves_each_region_cache_and_target_sampler(connected):
    decoder, _, hosts, _ = connected
    prefix = torch.tensor([[1, 68, 69, 68, 69]])
    cue = torch.linspace(-.5, .5, decoder.config.d_model)
    reference, process_rng = [], _bits(torch.get_rng_state())
    framers = tuple(owner._publication for host in hosts for owner in host.owners())
    rng, utf8 = torch.Generator().manual_seed(127646), Utf8TextBoundary()
    frame = _frame(decoder)
    with frame.activate(), acceleration_scope(False):
        window, current = prefix, None
        try:
            for remaining in (6, 5, 4):
                logits, current = decoder._generation_step(window, cue, current)
                token, pick = _draw(logits, rng, utf8, remaining)
                reference.append((_bits(logits), _bits(decoder.last_generation_neural_state), _connected_cache(current), pick))
                window = torch.cat((window, token), dim=1)
        finally:
            if current is not None:
                current.close()
            frame.close_ultra_activity()
    proposal = tuple(row[-1][0] for row in reference[:2])
    assert all(3 <= token <= 258 for token in proposal)
    frame = _frame(decoder)
    stop = threading.Event()
    reservations = []
    base_reserve = decoder._working_pager().resource_policy.reserve_ram

    def reserve(size, label):
        reservations.append((label, size))
        return base_reserve(size, label)

    with frame.activate(), acceleration_scope(True):
        draft = current = None
        try:
            rng, utf8 = torch.Generator().manual_seed(127646), Utf8TextBoundary()
            logits, current = decoder._generation_step(prefix, cue, None)
            token, pick = _draw(logits, rng, utf8, 6)
            assert pick == reference[0][-1]
            draft = portable_lookahead.NativeLookaheadRound(decoder, prefix, cue, current, proposal,
                stop.is_set, reserve=reserve)
            cache_claims = [(name, size) for name, size in reservations if "cache" in name]
            assert len(cache_claims) == 2 and all(name == "lookahead connected cache copy" and size > 0
                for name, size in cache_claims), cache_claims
            window = torch.cat((prefix, token), dim=1)
            wrong = window.clone()
            wrong[0, -1] = 70 if proposal[0] != 70 else 71
            assert draft.take(wrong, current) is None
            stop.set()
            assert draft.take(window, current) is None
            stop.clear()
            owner = hosts[0].owners()[0]
            previous_publication = owner._publication
            try:
                owner._publication = replace(previous_publication, revision=previous_publication.revision + 1)
                assert draft.take(window, current) is None
            finally:
                owner._publication = previous_publication
            assert _connected_cache(current) == reference[0][-2] and _bits(rng.get_state()) == pick[-1]
            for remaining, expected in zip((5, 4), reference[1:], strict=True):
                logits, new_cache, state = draft.take(window, current)
                current.close()
                current = new_cache
                token, pick = _draw(logits, rng, utf8, remaining)
                assert (_bits(logits), _bits(state), _connected_cache(current), pick) == expected
                window = torch.cat((window, token), dim=1)
        finally:
            if draft is not None:
                draft.close()
            if current is not None:
                current.close()
            frame.close_ultra_activity()
    assert tuple(owner._publication for host in hosts for owner in host.owners()) == framers
    assert _bits(torch.get_rng_state()) == process_rng
    assert all(region.decoder._working_pager().status()["livePages"] == 0 for region in decoder.regions)
    if os.environ.get("OMNI_MINI_MEASURE_CONNECTED_LOOKAHEAD") == "1":
        _price_retained_pair(decoder, prefix, cue, proposal)
