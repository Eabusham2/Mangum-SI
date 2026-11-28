"""The existing portable verifier can read Mini without qualifying its live offer."""

import threading
import time
from itertools import count
from types import SimpleNamespace

import pytest
import torch

from omni_core import portable_lookahead
from omni_core.acceleration import acceleration_scope
from omni_core.generation_history import retry_generation_history_cleanup
from omni_core.generation_invocation import GenerationInvocation, GenerationMetadataOwner
from omni_core.mini_native_decoder import mini_decoder_owners
from omni_core.native_token_sampling import sample_native_token
from omni_core.offload import NeuralStateResourcePause
from omni_core.utf8_text_boundary import Utf8TextBoundary
from omni_core.working_attention_paging import materialize_runtime_tensor

from .test_mini_native_decoder import decoder


def _bits(value):
    return value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _cache_values(cache):
    cpu = torch.device("cpu")
    workspace = (materialize_runtime_tensor(value, cpu) for row in cache.workspace
                 for value in (row.queries, row.mass, row.weighted_values))
    attention = (value.read(0, cache.length, cpu) for row in cache.attention for value in (row.key, row.value))
    header = (cache.hidden_sum, cache.memory_hidden, cache.neural_state)
    return cache.length, tuple(None if value is None else _bits(value)
                               for value in (*header, *workspace, *attention))


def _draw(logits, rng, boundary, remaining):
    token, score, entropy = sample_native_token(logits, rng, temperature=1., top_k=261, noise=0.,
        text_boundaries=[boundary], remaining_tokens=remaining)
    boundary.accept(int(token.item()))
    return token, (int(token.item()), score, entropy, _bits(rng.get_state()))


def _frame(decoder):
    return GenerationInvocation((name, node) for name, node in decoder.named_modules()
                                if isinstance(node, GenerationMetadataOwner))


@pytest.mark.parametrize(("enabled", "refused", "copies"), [(True, False, 1), (False, False, 2), (True, True, 2)])
@torch.no_grad()
def test_two_private_mini_rows_share_one_admitted_packed_read(decoder, monkeypatch, enabled, refused, copies):
    prefix = torch.tensor([[1, 68, 69, 68, 69]], dtype=torch.long)
    owner = decoder.language_head.owner
    policy = decoder._working_pager().resource_policy
    frame = _frame(decoder)
    read, held, seen, admissions = owner._snapshot_bytes, policy.reserve_ram, [], []

    def observe(buffers, name, publication):
        result = read(buffers, name, publication)
        seen.append(name)
        return result

    def reserve(amount, operation="native RAM allocation", **kwargs):
        if operation == "Mini private two-row packed source admission":
            admissions.append(amount)
            if refused:
                raise NeuralStateResourcePause("fixture refuses optional source budget", {"recoverable": True})
        return held(amount, operation, **kwargs)

    with frame.activate(), acceleration_scope(enabled):
        _, cache = decoder._generation_step(prefix, None, None)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(owner, "_snapshot_bytes", observe)
                patch.setattr(policy, "reserve_ram", reserve)
                candidate = portable_lookahead.NativeLookaheadRound(decoder, prefix, None, cache, (68, 69),
                    threading.Event().is_set, reserve=policy.reserve_ram)
                candidate.close()
                assert len(admissions) == int(enabled)
                assert len(seen) == copies
                assert owner._pager._owners[owner].pins == 0
                with owner.inference(pager=owner._pager):
                    pass
                assert len(seen) == copies + 1
        finally:
            cache.close()
            frame.close_ultra_activity()


@pytest.mark.parametrize("change", ["stop", "raw-bytes"])
@torch.no_grad()
def test_private_mini_source_drift_or_stop_retires_all_private_pins(decoder, monkeypatch, change):
    prefix = torch.tensor([[1, 68, 69, 68, 69]], dtype=torch.long)
    pager, owner = decoder.native_core_pager, decoder.language_head.owner
    frame = _frame(decoder)
    stop = threading.Event()
    read = owner._snapshot_bytes
    pack = owner._buffers["_mini_packed_weights"]
    raw, version = memoryview(pack.numpy()), pack._version
    before, prepared, changed = raw[0], False, False

    def observe(buffers, name, publication):
        nonlocal prepared
        result = read(buffers, name, publication)
        prepared = True
        return result

    def stopped():
        nonlocal changed
        if prepared and not changed:
            changed = True
            if change == "stop":
                stop.set()
            else:
                raw[0] = before ^ 1
        return stop.is_set()

    with frame.activate(), acceleration_scope(True):
        _, cache = decoder._generation_step(prefix, None, None)
        before_cache = _cache_values(cache)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(owner, "_snapshot_bytes", observe)
                fault = InterruptedError if change == "stop" else ValueError
                with pytest.raises(fault, match="stopped|stream integrity"):
                    portable_lookahead.NativeLookaheadRound(decoder, prefix, None, cache, (68, 69), stopped,
                        reserve=decoder._working_pager().resource_policy.reserve_ram)
            assert changed and pack._version == version
            assert _cache_values(cache) == before_cache
            assert all(record.pins == 0 for record in pager._owners.values())
        finally:
            raw[0] = before
            raw.release()
            cache.close()
            frame.close_ultra_activity()


@torch.no_grad()
def test_private_mini_lookahead_matches_serial_sampler_and_live_cache(decoder):
    prefix = torch.tensor([[1, 68, 69, 68, 69, 68, 69]], dtype=torch.long)
    cue = torch.linspace(-.5, .5, decoder.config.d_model)
    owners = mini_decoder_owners(decoder)
    revisions = tuple(owner.revision for owner in owners)
    process_rng = _bits(torch.get_rng_state())
    expected = []

    frame = _frame(decoder)
    with frame.activate(), acceleration_scope(False):
        current, window, boundary = None, prefix, Utf8TextBoundary()
        rng = torch.Generator().manual_seed(127646)
        try:
            for remaining in (5, 4, 3):
                logits, current = decoder._generation_step(window, cue, current)
                token, pick = _draw(logits, rng, boundary, remaining)
                expected.append((_bits(logits), _bits(decoder.last_generation_neural_state),
                                 _cache_values(current), pick))
                window = torch.cat((window, token), dim=1)
        finally:
            if current is not None:
                current.close()
            frame.close_ultra_activity()

    proposal = tuple(row[3][0] for row in expected[:2])
    assert all(3 <= token <= 258 for token in proposal)
    stop = threading.Event()
    frame = _frame(decoder)
    with frame.activate(), acceleration_scope(True):
        current = draft = None
        try:
            rng, boundary = torch.Generator().manual_seed(127646), Utf8TextBoundary()
            logits, current = decoder._generation_step(prefix, cue, None)
            token, pick = _draw(logits, rng, boundary, 5)
            assert pick == expected[0][3]
            draft = portable_lookahead.NativeLookaheadRound(decoder, prefix, cue, current, proposal,
                stop.is_set, reserve=decoder._working_pager().resource_policy.reserve_ram)
            window = torch.cat((prefix, token), dim=1)
            wrong = window.clone()
            wrong[0, -1] = 70 if proposal[0] != 70 else 71
            assert draft.take(wrong, current) is None
            stop.set()
            assert draft.take(window, current) is None
            stop.clear()
            assert _cache_values(current) == expected[0][2]
            assert _bits(rng.get_state()) == pick[-1]

            for remaining, serial in zip((4, 3), expected[1:], strict=True):
                logits, successor, state = draft.take(window, current)
                current.close()
                current = successor
                token, pick = _draw(logits, rng, boundary, remaining)
                assert (_bits(logits), _bits(state), _cache_values(current), pick) == serial
                window = torch.cat((window, token), dim=1)
        finally:
            if draft is not None:
                draft.close()
            if current is not None:
                current.close()
            frame.close_ultra_activity()
    assert tuple(owner.revision for owner in owners) == revisions
    assert _bits(torch.get_rng_state()) == process_rng


def test_mini_generation_does_not_stage_without_reply_authority_or_while_off(decoder, monkeypatch):
    prompt = torch.tensor([[1, 68, 69, 68, 69, 68, 69]], dtype=torch.long)
    assert portable_lookahead.byte_proposal(prompt, Utf8TextBoundary(), 5) == (68, 69)
    live_offer = portable_lookahead.maybe_native_lookahead
    offers = []

    def observe(*args, **kwargs):
        candidate = live_offer(*args, **kwargs)
        offers.append(candidate is not None)
        return candidate

    monkeypatch.setattr(portable_lookahead, "maybe_native_lookahead", observe)
    options = dict(max_new_tokens=3, temperature=1., top_k=261, seed=127646, allow_cached_execution=True)
    try:
        with acceleration_scope(False):
            stock, stock_scores = decoder.generate(prompt, **options)
        assert not offers
        with acceleration_scope(True):
            automatic, automatic_scores = decoder.generate(prompt, **options)
        assert offers and not any(offers)
        assert torch.equal(stock, automatic)
        assert stock_scores == automatic_scores
    finally:
        # The public generation output owns a history lease through its tensor.
        stock = automatic = None
        retry_generation_history_cleanup()


def test_measured_shared_mode_cannot_promote_an_unshared_rebuild(monkeypatch):
    from omni_core import basic_generation, exact_prefix_reuse, reply_execution_planner

    # Isolate the selector from hardware timing and permission here. The
    # actual exact forwards and source refusal are exercised above.
    decoder = SimpleNamespace(config=SimpleNamespace(max_seq_len=16),
        _working_pager=lambda: SimpleNamespace(resource_policy=SimpleNamespace(reserve_ram=None)))
    planner = reply_execution_planner.ReplyExecutionPlanner(SimpleNamespace(decoder=decoder), object())
    planner.controller = SimpleNamespace(_authority_revision=1, _lock=threading.Lock())
    planner.private_allowed = lambda: True
    phases, attempts = [], count()
    value = torch.zeros((1, 1))

    def prepare(_decoder, _window, _cue, _cache, proposal, *_args, **_kwargs):
        shared = len(proposal) == 2 and sum(row._mini_source_reuse for row in phases) < 2
        candidate = SimpleNamespace(_mini_source_reuse=shared, closed=False,
            rows=[SimpleNamespace(forward_ns=100, logits=value, state=value)])
        candidate.close = lambda: setattr(candidate, "closed", True)
        phases.append(candidate)
        return candidate

    monkeypatch.setattr(reply_execution_planner, "current_reply_planner", lambda _decoder: planner)
    monkeypatch.setattr(basic_generation, "basic_generation_domain",
        lambda _decoder: SimpleNamespace(_connected_rng_bank=None, _learning_step=None))
    monkeypatch.setattr(exact_prefix_reuse, "_code", lambda *_args, **_kwargs: "fixture-code")
    monkeypatch.setattr(portable_lookahead, "NativeLookaheadRound", prepare)
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(attempts))
    prefix = torch.tensor([[1, 68, 69, 68, 69]], dtype=torch.long)
    offer = portable_lookahead.maybe_native_lookahead(decoder, prefix, None, SimpleNamespace(length=5),
        torch.tensor([[68]]), Utf8TextBoundary(), 5, ultra=False)
    assert len(phases) == 7 and all(phase.closed for phase in phases)
    assert offer is None
