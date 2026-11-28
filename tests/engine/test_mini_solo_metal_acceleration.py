"""Future real-device checks; no synthetic speed or hardware receipt."""
import pytest
import torch

from omni_core.acceleration import acceleration_scope
from tests.engine.test_mini_cpu_native_runtime import compiled_mini
from tests.engine.test_mini_linear_acceleration import resources
from tests.engine.test_mini_metal_fp64 import selected_metal


@pytest.mark.parametrize("cached", (False, True), ids=("routing", "first-prefill"))
def test_solo_metal_qualification_retires_before_cached_steps(resources, compiled_mini, selected_metal, monkeypatch, cached):
    from omni_core import mini_solo_metal_acceleration as metal
    from omni_core.mini_metal_packed_runtime import _with_mini_metal_tiles
    from omni_core.mini_native_decoder import construct_mini_decoder

    plan, weights, working = resources
    decoder = construct_mini_decoder(plan, weights, working)
    runner, ledger, _ = selected_metal
    original = type(decoder)._generation_step_bounded

    def cpu_frontier(model, *args):
        assert not runner.pending
        return original(model, *args)

    monkeypatch.setattr(type(decoder), "_generation_step_bounded", cpu_frontier)
    rng = torch.get_rng_state()
    previous = getattr(decoder, "last_generation_neural_state", None)
    ids = torch.tensor([[3, 7, 19]], dtype=torch.long)
    cue = torch.linspace(-.125, .125, decoder.config.idea_dim, dtype=torch.float32).unsqueeze(0)
    with acceleration_scope(True):
        source = metal._source(decoder, weights.shared_resource_policy)
        result = metal._compare(decoder, source, compiled_mini,
            lambda shapes, body, stop: _with_mini_metal_tiles(runner, shapes, body, cancelled=stop), ids, cue, None, cached=cached)
        assert metal._source(decoder, weights.shared_resource_policy).signature == source.signature
    assert torch.equal(torch.get_rng_state(), rng)
    assert getattr(decoder, "last_generation_neural_state", None) is previous
    assert result.report["exact"] and result.report["metalBatches"] > 0
    assert bool(result.metal_keys) is all(0 < metal < .95 * cpu for cpu, metal in zip(
        result.report["cpuSeconds"], result.report["metalSeconds"], strict=True))
    with ledger._transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM ultra_device_leases").fetchone() == (0,)


@pytest.mark.parametrize("horizon", (2, 8), ids=("first-append", "past-probe-horizon"))
def test_append_gate_follows_each_actual_ordinary_cpu_cache(resources, monkeypatch, horizon):
    from omni_core import model as model_module
    from omni_core.mini_native_decoder import construct_mini_decoder
    from omni_core.mini_solo_cached_metal import require_append_cache, same_cache_append, solo_cached_forward
    from omni_core.tokenizer import ByteTokenizer

    plan, weights, working = resources
    decoder = construct_mini_decoder(plan, weights, working)
    ids = torch.tensor([[3, 7, 19, 20]], dtype=torch.long)
    observed = []
    sample = model_module.sample_native_token

    def sample_printable(logits, generator, **options):
        forced = torch.full_like(logits, -torch.inf)
        forced[..., ByteTokenizer.byte_offset + ord("a")] = 0.0
        return sample(forced, generator, **options)

    monkeypatch.setattr(model_module, "sample_native_token", sample_printable)

    def append(model, window, cue, cache, forward, *, step):
        assert model is decoder and cue is None
        assert torch.equal(window[:, :ids.shape[1]], ids)
        assert len(require_append_cache(model, cache, measure_demand=True)) == 32
        result = forward()
        assert same_cache_append(cache, result[1])
        observed.append((step, cache.length, result[1].length))
        return result

    with acceleration_scope(True), solo_cached_forward(None, append=append):
        tokens, scores = decoder.generate(ids, seed=431, max_new_tokens=horizon, use_cache=True, allow_cached_execution=True)
    assert tokens.shape == (1, ids.shape[1] + horizon) and len(scores) == horizon
    assert observed == [(step, 3 + step, 4 + step) for step in range(1, horizon)]
    assert working.status()["livePages"] == 0
