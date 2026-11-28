"""CPU Mini component evidence, not full AdaptiveBrain/device qualification."""
from pathlib import Path
from contextvars import ContextVar
import threading

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.basic_brain_factory import build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.mini_native_linear import MiniNativeLinear, mini_linear_construction
from omni_core.model import PackedAdaptiveBitLinear
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


@pytest.fixture
def resources(tmp_path: Path):
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-linear-acceleration",
        shared_storage_pool_bytes=32 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        disk_reserve_bytes=GIB, execution_device="cpu")
    weights = NativeCorePager(tmp_path / "weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    try:
        yield build_basic_brain_plan(OmniConfig.micro()), weights, working
    finally:
        working.close()
        weights.close()


def test_global_off_bypasses_candidate_and_on_measures_real_linear(resources, monkeypatch):
    from omni_core import mini_littlebit_batch as batch
    from omni_core import mini_linear_acceleration as speed

    plan, weights, _ = resources
    with mini_linear_construction(plan, weights, "memory_bridge"):
        layer = PackedAdaptiveBitLinear(64, 32, bias=True)
    original, calls = batch.batch_forward, []

    def counted(*args):
        calls.append(len(args[2]))
        return original(*args)

    monkeypatch.setattr(batch, "batch_forward", counted)
    x = torch.linspace(-1., 1., 67 * 64).reshape(67, 64)
    with torch.no_grad(), acceleration_scope(False):
        expected = layer(x)
    assert calls == []
    with torch.no_grad(), acceleration_scope(True):
        actual = layer(x)
    assert calls == []  # Components cannot promote themselves for a whole graph.
    token = speed._TRIAL.set((threading.get_ident(), frozenset((layer,))))
    try:
        with torch.no_grad(), acceleration_scope(True):
            actual = layer(x)
    finally:
        speed._TRIAL.reset(token)
    assert calls, "global Acceleration On never considered the real Mini batch candidate"
    assert max(calls) <= 32
    assert torch.equal(actual, expected)


def test_losing_or_inexact_candidate_stays_reference_and_source_change_requalifies(resources, monkeypatch):
    from omni_core import mini_linear_acceleration as speed
    from omni_core import mini_littlebit_batch as batch

    plan, weights, _ = resources
    with mini_linear_construction(plan, weights, "memory_bridge"):
        layer = PackedAdaptiveBitLinear(64, 32, bias=True)
    monkeypatch.setattr(speed, "_TRIAL", ContextVar("mini-unit-trial",
        default=(threading.get_ident(), frozenset((layer,)))))
    x = torch.linspace(-1., 1., 256).reshape(4, 64)
    with torch.no_grad(), acceleration_scope(False):
        expected = layer(x)
    # Real reference/candidate calculations; only the clock is controlled.
    ticks = iter((0, 10, 10, 110) * 3)
    monkeypatch.setattr(speed, "_clock", lambda: next(ticks))
    with torch.no_grad():
        assert torch.equal(layer(x), expected)
    trial = speed._QUALIFIED[layer][4]
    assert not trial.enabled
    assert trial.reference_ns < trial.candidate_ns
    monkeypatch.setattr(speed, "_clock", lambda: pytest.fail("a rejected source was timed again"))
    with torch.no_grad():
        assert torch.equal(layer(x), expected)

    original = batch.batch_forward

    def incorrect(*args):
        result = original(*args)
        return tuple(tuple(value + 1. for value in row) for row in result)

    monkeypatch.setattr(batch, "batch_forward", incorrect)
    monkeypatch.setattr(speed, "_clock", lambda: 0)
    with torch.no_grad():
        assert torch.equal(layer(x), expected)
    assert speed._QUALIFIED[layer][4] is not trial
    assert not speed._QUALIFIED[layer][4].enabled
    # A publication changes the real packed source, not just its timing cache.
    old = speed._QUALIFIED[layer][4]
    with layer.learning(expected_revision=0) as update:
        with torch.no_grad():
            update.training_state.bias.add_(.25)
        update.publish()
    with torch.no_grad(), acceleration_scope(False):
        learned = layer(x)
    with torch.no_grad():
        assert torch.equal(layer(x), learned)
    assert speed._QUALIFIED[layer][4] is not old
    assert layer.owner.revision == 1


def test_optional_batch_workspace_denial_keeps_reference_inference(resources, monkeypatch):
    from omni_core import mini_linear_acceleration as speed
    from omni_core.offload import NeuralStateResourcePause

    plan, weights, _ = resources
    with mini_linear_construction(plan, weights, "memory_bridge"):
        layer = PackedAdaptiveBitLinear(64, 32, bias=True)
    x = torch.ones((4, 64))
    with torch.no_grad(), acceleration_scope(False):
        expected = layer(x)
    monkeypatch.setattr(speed, "_TRIAL", ContextVar("mini-denied-tile",
        default=(threading.get_ident(), frozenset((layer,)))))
    policy = weights.shared_resource_policy
    original = policy.reserve_ram

    def deny_optional(*args, **kwargs):
        if kwargs.get("_optional_coalesced"):
            raise NeuralStateResourcePause("optional tile denied", {})
        return original(*args, **kwargs)

    monkeypatch.setattr(policy, "reserve_ram", deny_optional)
    with torch.no_grad():
        assert torch.equal(layer(x), expected)
    assert layer not in speed._QUALIFIED


@pytest.mark.parametrize("drift_during_admission", [False, True])
def test_mini_checks_the_source_at_one_tile_dispatch_not_twice(resources, monkeypatch, drift_during_admission):
    from weakref import ref

    from omni_core import mini_linear_acceleration as speed
    from omni_core.mini_native_decoder import construct_mini_decoder

    plan, weights, working = resources
    decoder = construct_mini_decoder(plan, weights, working)
    layer = next(module for module in decoder.modules() if type(module) is MiniNativeLinear)
    activity = torch.linspace(-.25, .25, 4 * layer.in_features).reshape(4, layer.in_features)
    with torch.no_grad(), acceleration_scope(False):
        reference = layer(activity).view(torch.uint8).clone()

    candidates, validations = [], []
    candidate, current_signature = speed._candidate, speed._decoder_signature

    def observe_candidate(source, rows):
        candidates.append(len(rows))
        return candidate(source, rows)

    def observe_validation(owner):
        validations.append(owner)
        return current_signature(owner)

    monkeypatch.setattr(speed, "_candidate", observe_candidate)
    monkeypatch.setattr(speed, "_decoder_signature", observe_validation)
    ticks = iter((0, 100, 100, 110, 110, 120, 120, 220, 220, 320, 320, 330))
    monkeypatch.setattr(speed, "_clock", lambda: next(ticks))
    policy = weights.shared_resource_policy
    reserve = policy.reserve_ram

    def admit(*args, **kwargs):
        if kwargs.get("_optional_coalesced") and drift_during_admission:
            # A different part of the real decoder changes after the hint.
            # The candidate may not use the old verified source signature.
            decoder.blocks[0].attention.rotary.base += 1.
        return reserve(*args, **kwargs)

    monkeypatch.setattr(policy, "reserve_ram", admit)
    with torch.no_grad(), acceleration_scope(True):
        stamp = current_signature(decoder)
        assert stamp is not None
        token = speed._TRIAL.set((threading.get_ident(), frozenset((layer,)), ref(decoder), stamp))
        try:
            assert torch.equal(layer(activity).view(torch.uint8), reference)
        finally:
            speed._TRIAL.reset(token)
    assert candidates == ([] if drift_during_admission else [4, 4, 4])
    assert validations == [decoder]


def test_whole_cpu_qualification_rejects_signed_zero_bit_changes():
    from omni_core import mini_linear_acceleration as speed

    assert speed._same_decode_values((torch.tensor([-0.0]), [-0.0]), (torch.tensor([-0.0]), [-0.0]))
    assert not speed._same_decode_values((torch.tensor([-0.0]), [0.0]), (torch.tensor([0.0]), [0.0]))
    assert not speed._same_decode_values((torch.tensor([0.0]), [-0.0]), (torch.tensor([0.0]), [0.0]))


def test_stock_rotary_growth_preserves_only_the_original_mini_source_signature(resources, monkeypatch):
    from omni_core import mini_linear_acceleration as speed
    from omni_core.mini_native_decoder import construct_mini_decoder

    decoder = construct_mini_decoder(*resources)
    rotary = decoder.blocks[0].attention.rotary
    # Matching field spelling on another module is still a real control.
    decoder.global_workspace.register_buffer("cos", torch.zeros(1), persistent=False)
    with torch.no_grad(), acceleration_scope(False):
        decoder(torch.tensor([[3, 7, 19]]))
        assert rotary.cached_seq_len == 16
        original = speed._decoder_signature(decoder)
        decoder(torch.arange(3, 21).unsqueeze(0))
        assert rotary.cached_seq_len == 32
        assert speed._decoder_signature(decoder) == original

        with monkeypatch.context() as drift:
            drift.setattr(rotary, "base", rotary.base + 1.)
            assert speed._decoder_signature(decoder) != original
        with monkeypatch.context() as drift:
            drift.setattr(rotary, "max_cached_tokens", rotary.max_cached_tokens - 1)
            assert speed._decoder_signature(decoder) != original
        with monkeypatch.context() as drift:
            delegated = rotary._ensure_cache
            drift.setattr(rotary, "_ensure_cache", lambda sequence, device: delegated(sequence, device))
            assert speed._decoder_signature(decoder) != original
        with monkeypatch.context() as drift:
            corrupt = rotary.cos.clone().zero_()
            drift.setattr(rotary, "cos", corrupt)
            assert speed._decoder_signature(decoder) != original
        decoder.global_workspace.cos.add_(1.)
        changed = speed._decoder_signature(decoder)
        assert changed != original
        rotary.inverse_frequency.mul_(.5)
        assert speed._decoder_signature(decoder) != changed


@pytest.mark.parametrize("warm", [False, True])
def test_each_private_probe_arm_releases_its_disposable_rotary_tables(resources, monkeypatch, warm):
    from omni_core import mini_linear_acceleration as speed
    from omni_core.mini_native_decoder import construct_mini_decoder

    decoder = construct_mini_decoder(*resources)
    rotary = decoder.blocks[0].attention.rotary
    if warm:
        with torch.no_grad(), acceleration_scope(False):
            decoder(torch.tensor([[3, 7, 19]]))
    original_cos, original_sin = rotary.cos, rotary.sin
    assert rotary.cached_seq_len == (16 if warm else 0)
    timing_boundaries = []
    actual_timer = speed.perf_counter

    def observe_timer():
        timing_boundaries.append((rotary.cos is original_cos, rotary.sin is original_sin))
        return actual_timer()

    monkeypatch.setattr(speed, "perf_counter", observe_timer)
    with acceleration_scope(True):
        report = speed._qualify_decoder(decoder, torch.arange(3, 21).unsqueeze(0), use_cache=True)
    assert report.exact
    assert rotary.cos is original_cos and rotary.sin is original_sin
    assert timing_boundaries == [(True, True)] * 8


def test_refused_rotary_and_missing_whole_source_never_authorize_or_report_a_candidate(resources, monkeypatch):
    from weakref import ref
    from omni_core import mini_linear_acceleration as speed
    from omni_core.mini_native_decoder import construct_mini_decoder

    decoder = construct_mini_decoder(*resources)
    layer = next(module for module in decoder.modules() if type(module) is MiniNativeLinear)
    rotary = decoder.blocks[0].attention.rotary
    delegated = rotary._ensure_cache
    # An invalidated source can outlive its old bookkeeping links/report.
    speed._LINKS[layer] = ref(decoder)
    speed._RUNTIME[decoder] = {"status": "verified-candidate"}
    monkeypatch.setattr(rotary, "_ensure_cache", lambda sequence, device: delegated(sequence, device))
    assert speed._decoder_signature(decoder) is None
    assert not speed._whole_allowed(layer)
    timed = speed._TRIAL.set((threading.get_ident(), frozenset((layer,)), ref(decoder), None))
    try:
        assert not speed._whole_allowed(layer)
    finally:
        speed._TRIAL.reset(timed)
    with acceleration_scope(True):
        assert speed.prepare_mini_cpu_acceleration(decoder) == {"status": "source-changed", "qualificationReused": True}


def test_complete_decoder_paired_same_output_decode_and_measured_gate(resources):
    from omni_core import mini_linear_acceleration as speed
    from omni_core.mini_native_decoder import construct_mini_decoder, mini_decoder_owners

    plan, weights, working = resources
    decoder = construct_mini_decoder(plan, weights, working)
    ids = torch.tensor([[3, 7, 19]])
    owners = mini_decoder_owners(decoder)
    before = tuple((owner.revision, owner._publication) for owner in owners)
    state = {name: tensor.clone() for name, tensor in decoder.state_dict().items()}

    def run(enabled):
        with torch.no_grad(), acceleration_scope(enabled):
            logits = decoder(ids)["logits"].clone()
            tokens, scores = decoder.generate(ids, max_new_tokens=2, seed=431, use_cache=False)
            return logits, tokens, scores, decoder.last_generation_neural_state.clone()

    expected = run(False)
    assert not any(layer in speed._QUALIFIED for layer in decoder.modules())
    report = speed._qualify_decoder(decoder, ids, seed=431)
    actual = run(True)
    for left, right in zip(expected, actual):
        assert torch.equal(left, right) if isinstance(left, torch.Tensor) else left == right
    assert tuple((owner.revision, owner._publication) for owner in owners) == before
    for name, tensor in decoder.state_dict().items():
        assert torch.equal(tensor, state[name]), name

    assert report.exact
    assert len(report.candidate_batches) == 2
    assert report.enabled == (all(report.candidate_batches) and not report.candidate_refused and all(
        0 < candidate < .95 * reference for reference, candidate in zip(report.reference_seconds, report.candidate_seconds)))
    linears = tuple(layer for layer in decoder.modules() if type(layer) is MiniNativeLinear)
    assert all(speed._whole_allowed(layer) == report.enabled for layer in linears)
    trials = [trial for layer in decoder.modules() for trial in speed._QUALIFIED.get(layer, {}).values()]
    assert trials
    assert all(not trial.enabled or trial.candidate_ns < .95 * trial.reference_ns for trial in trials)
    # A slowdown is recorded, never turned into a fabricated end-to-end win.
    print({"evidence": "complete CPU micro Mini decoder, forward + 2 uncached decode tokens",
        "reference_seconds": report.reference_seconds, "acceleration_seconds": report.candidate_seconds,
        "whole_decoder_promoted": report.enabled,
        "accepted_linear_geometries": sum(trial.enabled for trial in trials),
        "rejected_linear_geometries": sum(not trial.enabled for trial in trials),
        "exact_logits_tokens_scores_neural_and_learned_state": True})
    # Even a successful private whole-source qualification cannot survive a
    # source layout replacement or a real QAT publication.
    signature = speed._decoder_signature(decoder)
    speed._WHOLE[decoder] = signature
    from weakref import ref
    for layer in linears:
        speed._LINKS[layer] = ref(decoder)
    layer = linears[0]
    from dataclasses import replace
    original_layout = layer.owner._layout
    layer.owner._layout = replace(original_layout)
    assert not speed._whole_allowed(layer)
    layer.owner._layout = original_layout
    assert speed._whole_allowed(layer)
    with layer.learning(expected_revision=0) as update:
        with torch.no_grad():
            update.training_state.primary.l.add_(.125)
        update.publish()
    assert not speed._whole_allowed(layer)
