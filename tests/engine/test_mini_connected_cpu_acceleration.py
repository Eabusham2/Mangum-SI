from dataclasses import replace
from importlib.util import find_spec
from math import nextafter
from struct import pack

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_linear_acceleration import _same_decode_values
from tests.engine.test_mini_connected_memory import connected, parents, policy
from tests.engine.test_mini_cpu_native_runtime import compiled_mini
from tests.engine.test_mini_metal_fp64 import selected_metal


def _execution():
    assert find_spec("omni_core.mini_connected_cpu_acceleration") is not None, "the actual format-9 decoder has no whole CPU qualification"
    from omni_core import mini_connected_cpu_acceleration as speed
    return speed


def _run(decoder):
    ids = torch.tensor([[3, 7, 19]])
    with torch.no_grad():
        forward = decoder(ids)
        tokens, scores = decoder.generate(ids, max_new_tokens=2, seed=431, use_cache=True)
        return (tuple(forward[field] for field in ("logits", "hidden", "action_logits")), tokens, scores,
            decoder.last_generation_neural_state, decoder.last_region_activity, decoder.last_generation_cache_mode)


def test_real_owned_metal_comparison_includes_complete_joined_decode(connected, compiled_mini, selected_metal, monkeypatch):
    from omni_core import mini_connected_metal_acceleration as metal

    decoder, _, hosts, _ = connected
    runner, ledger, _ = selected_metal
    original = type(decoder)._generation_step_bounded

    def cpu_frontier(model, *args):
        # The paired comparison must price the production routing-forward
        # arena, not borrow an arena across a live generation or callback.
        assert not runner.pending
        return original(model, *args)

    monkeypatch.setattr(type(decoder), "_generation_step_bounded", cpu_frontier)
    source = tuple(owner._publication for host in hosts for owner in host.owners())
    rng = torch.get_rng_state()
    activity = decoder.last_region_activity
    # One real fixed prompt and two continuation bytes through both retained
    # regions. The metric compares real compiled CPU and GPU including leases.
    with acceleration_scope(True):
        report = metal.compare_joined_metal(decoder, compiled_mini, runner, torch.tensor([[3, 7, 19]]))
    assert report["exact"] and report["metalBatches"] > report["metalWindows"] == 3
    assert len(report["cpuSeconds"]) == len(report["metalSeconds"]) == 2
    assert report["faster"] == all(0 < new < .95 * old for old, new in zip(report["cpuSeconds"], report["metalSeconds"], strict=True))
    assert torch.equal(torch.get_rng_state(), rng) and decoder.last_region_activity is activity
    assert tuple(owner._publication for host in hosts for owner in host.owners()) == source
    assert not runner.pending
    with ledger._transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM ultra_device_leases").fetchone() == (0,)
    print(report)


def test_actual_joined_cpu_matches_complete_decode_without_mutating_live_or_learned_state(connected, compiled_mini, monkeypatch):
    speed = _execution()
    decoder, _, hosts, _ = connected
    monkeypatch.setattr(speed, "installed_mini_cpu_kernel", lambda: compiled_mini)
    activity = decoder.last_region_activity
    live_neural = getattr(decoder, "last_generation_neural_state", None)
    rng = torch.get_rng_state()
    owners = [owner for host in hosts for owner in host.owners()]
    before = tuple(owner._publication for owner in owners)
    pagers = [decoder._working_pager(), *(region.decoder._working_pager() for region in decoder.regions)]
    rotaries = [block.attention.rotary for region in decoder.regions for block in region.decoder.blocks]
    original_tables = [(rotary.cos, rotary.sin) for rotary in rotaries]
    assert rotaries and all(rotary.cached_seq_len == 0 for rotary in rotaries)
    assert all(pager.status()["livePages"] == 0 for pager in pagers)
    with acceleration_scope(True), speed.mini_connected_cpu_execution(decoder) as report:
        assert decoder.last_region_activity is activity and getattr(decoder, "last_generation_neural_state", None) is live_neural
        assert all(rotary.cos is cosine and rotary.sin is sine for rotary, (cosine, sine) in zip(rotaries, original_tables, strict=True))
        assert torch.equal(torch.get_rng_state(), rng)
        assert all(pager.status()["livePages"] == 0 for pager in pagers)
        actual = _run(decoder)
    with acceleration_scope(False):
        expected = _run(decoder)
    assert _same_decode_values(expected, actual)
    assert all(prior is owner._publication for prior, owner in zip(before, owners, strict=True))
    assert torch.equal(torch.get_rng_state(), rng)
    assert report["exact"] is True and report["nativeBatches"] > 0
    assert len(report["referenceSeconds"]) == len(report["candidateSeconds"]) == 2
    won = all(0 < candidate < .95 * reference for reference, candidate in zip(report["referenceSeconds"], report["candidateSeconds"]))
    assert (report["status"] == "verified-candidate") is won
    with acceleration_scope(True), speed.mini_connected_cpu_execution(decoder) as repeated:
        assert repeated == {**report, "qualificationReused": True}
    bridge = next(iter(decoder.workspace_exchange.bridges.values()))
    original_layout = bridge.owner.layout
    bridge.owner._layout = replace(original_layout)
    try:
        with acceleration_scope(True), speed.mini_connected_cpu_execution(decoder) as changed:
            assert changed == {"status": "source-changed", "qualificationReused": True}
    finally:
        bridge.owner._layout = original_layout
    print({"scope": "selected 32+48 connected Mini CPU, whole forward and two cached decode tokens", **report})


def test_off_and_cooperative_stop_do_not_start_joined_qualification(connected, monkeypatch):
    speed = _execution()
    decoder, *_ = connected
    monkeypatch.setattr(speed, "installed_mini_cpu_kernel", lambda: pytest.fail("compiled ABI was queried"))
    with acceleration_scope(False), speed.mini_connected_cpu_execution(decoder) as report:
        assert report["status"] == "off"
    with acceleration_scope(True), pytest.raises(InterruptedError, match="cancel"), speed.mini_connected_cpu_execution(decoder, cancelled=lambda: True):
        pytest.fail("cancelled qualification authorized live work")


def test_compiled_refusal_never_promotes_joined_stock_fallback(connected, compiled_mini, monkeypatch):
    speed = _execution()
    decoder, *_ = connected
    attempts = []

    def reject(*_):
        attempts.append(True)
        return 1

    monkeypatch.setattr(speed, "installed_mini_cpu_kernel", lambda: replace(compiled_mini, forward=reject))
    with acceleration_scope(False):
        expected = _run(decoder)
    with acceleration_scope(True), speed.mini_connected_cpu_execution(decoder) as report:
        assert report["status"] != "verified-candidate"
        assert attempts and report["nativeBatches"] == 0
        count = len(attempts)
        assert _same_decode_values(_run(decoder), expected)
        assert len(attempts) == count


def test_qualification_rejects_a_native_f64_change_hidden_by_float32_rounding(connected, compiled_mini, monkeypatch):
    speed = _execution()
    decoder, *_ = connected
    changed = []

    def rounded_out_change(*args):
        code = compiled_mini.forward(*args)
        target = args[9]
        if code == 0 and not changed:
            for i, value in enumerate(target):
                adjacent = nextafter(value, float("inf"))
                if value != adjacent and pack("<f", value) == pack("<f", adjacent):
                    target[i] = adjacent
                    changed.append(True)
                    break
        return code

    kernel = replace(compiled_mini, forward=rounded_out_change)
    monkeypatch.setattr(speed, "installed_mini_cpu_kernel", lambda: kernel)
    with acceleration_scope(True), speed.mini_connected_cpu_execution(decoder) as report:
        assert changed, report
        assert report["status"] == "not-exact"
        assert report["exact"] is False
