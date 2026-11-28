from importlib.util import find_spec

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from tests.engine.test_mini_connected_memory import connected, parents, policy


def _facade(mounted):
    from omni_core.mini_connected_decoder import _REGIONAL_HOSTS

    decoder, architecture, _, _ = mounted
    assert find_spec("omni_core.mini_connected_cortex") is not None, "mounted format-9 decoder has no aggregate cortex view"
    from omni_core.mini_connected_cortex import bind_mini_connected_cortex

    return bind_mini_connected_cortex(decoder, _REGIONAL_HOSTS[decoder][1], architecture)


def _read_seal(decoder, hosts):
    result = []
    for region, host in zip(decoder.regions, hosts, strict=True):
        pager = host.memory.pager
        weights = []
        for owner in host.owners():
            with owner._exclusive(pager), owner._pin(pager) as pin:
                seal = owner._publication
                owner._verify_digests(dict(pin.buffers), seal)
                weights.append((owner, seal.revision, seal.digests))
        controls = (region.liquid_state, region.router.population.membrane, region.router.population.spike_count,
                    region.router.synapses.pre_trace, region.router.synapses.post_trace)
        result.append((tuple(weights), tuple((value._version, value.numpy().tobytes()) for value in controls)))
    return tuple(result)


def test_mini_joined_projections_and_liquid_preserve_original_regional_values(connected):
    decoder, _, hosts, _ = connected
    cortex = _facade(connected)
    assert cortex.widths == (32, 48) and cortex.vsa_widths == (64, 64)
    before = _read_seal(decoder, hosts)
    cue = torch.linspace(-.9, .7, 256).reshape(2, 128)
    state = torch.linspace(.1, -.3, 160).reshape(2, 80)
    with torch.no_grad(), acceleration_scope(False):
        bridge = torch.cat([decoder.regions[0].memory_bridge(cue[:, :64]),
                            decoder.regions[1].memory_bridge(cue[:, 64:])], -1)
        adapted = torch.cat([decoder.regions[0].idea_adapter(bridge[:, :32]),
                             decoder.regions[1].idea_adapter(bridge[:, 32:])], -1)
        left, left_controls = decoder.regions[0].liquid(adapted[:, :32], state[:, :32], elapsed=.25)
        right, right_controls = decoder.regions[1].liquid(adapted[:, 32:], state[:, 32:], elapsed=.25)
        assert torch.equal(cortex.memory_bridge(cue), bridge)
        assert torch.equal(cortex.idea_adapter(bridge), adapted)
        liquid, controls = cortex.liquid(adapted, state=state, elapsed=.25)
        assert torch.equal(liquid, torch.cat([left, right], -1))
        assert set(controls) == {"retention", "threshold_offset", "noise_scale", "ponder_scale"}
        for name, value in controls.items():
            assert value.shape == (2, 2)
            assert torch.equal(value[:, 0], left_controls[name]) and torch.equal(value[:, 1], right_controls[name])
    assert _read_seal(decoder, hosts) == before


def test_mini_joined_condition_keeps_exact_per_region_temporal_frontier(connected):
    decoder, _, hosts, _ = connected
    cortex = _facade(connected)
    before = _read_seal(decoder, hosts)
    neural = torch.linspace(-.4, .9, 240).reshape(1, 3, 80)
    with torch.no_grad(), acceleration_scope(False):
        first, left = decoder.regions[0].condition(neural[..., :32], return_state=True)
        second, right = decoder.regions[1].condition(neural[..., 32:], return_state=True)
        expected = torch.cat((first, second), -1)
        observed, frontier = cortex.condition(neural, return_state=True)
        prefix, prefix_state = cortex.condition(neural[:, :2], return_state=True)
        last, last_state = cortex.condition(neural[:, 2:], recurrent_state=prefix_state, return_state=True)
    assert observed.shape == (1, 3, 80) and torch.equal(observed, expected)
    assert torch.equal(torch.cat((prefix, last), 1), observed)
    assert [[tuple(tensor.shape) for tensor in row] for row in frontier] == [[(1, 32), (1, 24), (1, 24)], [(1, 48), (1, 24), (1, 24)]]
    for actual, resumed, solo in zip(frontier, last_state, (left, right), strict=True):
        assert all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(actual, resumed, solo, strict=True))
    assert _read_seal(decoder, hosts) == before


def test_mini_joined_router_preview_matches_native_ticks_without_touching_live_controls(connected):
    decoder, _, hosts, _ = connected
    cortex = _facade(connected)
    thresholds = (-.09, .08)
    idea = torch.linspace(-1., 1., 80).reshape(1, 80)
    expected, native_metrics = [], []
    with torch.no_grad(), acceleration_scope(False):
        for region, part, offset in zip(decoder.regions, (idea[:, :32], idea[:, 32:]), thresholds, strict=True):
            population = region.router.population
            saved = population.membrane.clone(), population.spike_count.clone()
            try:
                output, metrics = region.router.route(part, steps=4, learn=False, threshold_offset=offset)
            finally:
                population.membrane.copy_(saved[0]); population.spike_count.copy_(saved[1])
            expected.append(output)
            native_metrics.append(metrics)
        before = _read_seal(decoder, hosts)
        value, metrics = cortex.router.route(idea, steps=4, learn=False, threshold_offset=thresholds)
        assert torch.equal(value, torch.cat(expected, -1))
        for index, regional in enumerate(metrics["regions"]):
            assert regional == {"regionId": f"mini-region-{index}", **native_metrics[index]}
        assert metrics["spikes"] > 0
        assert metrics["spikes"] == sum(row["spikes"] for row in native_metrics)
        assert metrics["spike_rate"] == sum(row["spike_rate"] for row in native_metrics) / 2
        with pytest.raises(ValueError, match="read-only"):
            cortex.router.route(idea, learn=True, threshold_offset=thresholds)
    assert _read_seal(decoder, hosts) == before


def test_mini_joined_activity_reads_actual_leaf_buffers_without_lending_the_store(connected):
    decoder, _, hosts, _ = connected
    cortex = _facade(connected)
    with torch.no_grad(), acceleration_scope(False):
        for region in decoder.regions:
            idea = torch.linspace(-.5, .5, region.config.d_model).unsqueeze(0)
            advanced, _ = region.liquid(idea, region.liquid_state, elapsed=.25)
            region.liquid_state.copy_(advanced)
            region.router.route(idea, steps=4, learn=False)
        before = _read_seal(decoder, hosts)
        rows = cortex.temporal_activity()
        assert [row["regionId"] for row in rows] == ["mini-region-0", "mini-region-1"]
        assert [tuple(row["liquidState"].shape) for row in rows] == [(1, 32), (1, 48)]
        assert [tuple(row["membrane"].shape) for row in rows] == [(24,), (24,)]
        for record, region in zip(rows, decoder.regions, strict=True):
            assert torch.equal(record["liquidState"], region.liquid_state)
            assert torch.equal(record["membrane"], region.router.population.membrane)
            assert torch.equal(record["spikeCount"], region.router.population.spike_count)
            assert torch.equal(record["preTrace"], region.router.synapses.pre_trace)
            assert torch.equal(record["postTrace"], region.router.synapses.post_trace)
            assert int(record["spikeCount"].sum()) > 0
            record["liquidState"].zero_()
            record["membrane"].zero_()
            record["spikeCount"].zero_()
    assert _read_seal(decoder, hosts) == before
