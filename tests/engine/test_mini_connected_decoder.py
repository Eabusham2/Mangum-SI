import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.connected_regions import ConnectedOmniDecoder
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.mini_native_linear import mini_linear_learning
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB
from omni_core.working_attention_paging import WorkingAttentionPager
from tests.engine.test_mini_connected_sources import parents, policy, _raw_sha


def test_one_connected_mini_decoder_uses_both_preserved_regions_and_learned_links(tmp_path, parents, policy):
    from omni_core.mini_connected_decoder import load_mini_connected_decoder
    from omni_core.mini_connected_link_checkpoint import load_mini_connected_links, save_mini_connected_links

    stage = tmp_path / "sealed-sources"
    selected = stage_mini_connected_sources(stage, "mini-native-graph", tuple(row[0] for row in parents), policy=policy)
    weights = NativeCorePager(tmp_path / "link-cache", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "activity", resident_budget_bytes=MIB, scratch_budget_bytes=MIB,
        device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    decoder = None
    try:
        bank = construct_mini_connected_links(stage, selected, weights)
        decoder = load_mini_connected_decoder(stage, selected, bank, working, tmp_path / "owned-region-cache")
        assert isinstance(decoder, ConnectedOmniDecoder) and decoder.widths == (32, 48)
        assert decoder.workspace_exchange is bank.workspace_exchange
        assert decoder.action_argument_head.transition.exchange is bank.argument_exchange
        assert decoder.working_attention_pager is working
        assert tuple(region.identity.parent_id for region in decoder.regions) == ("left-mini", "right-mini")
        inputs = torch.tensor([[3, 7, 19]])
        with torch.no_grad(), acceleration_scope(False):
            before = decoder(inputs)["logits"].clone()
            assert before.shape == (1, 3, 261)
            assert tuple(value.shape for value in decoder.last_region_activity) == ((1, 32), (1, 48))
            for region, (_, _, solo_logits, _, _) in zip(decoder.regions, parents):
                assert torch.equal(region.decoder(inputs)["logits"], solo_logits)

        # Train the new workspace links only. The same normal connected
        # decoder must actually depend on their changed learned values.
        exchange = bank.workspace_exchange
        layers = tuple(exchange.bridges.values())
        with mini_linear_learning(tuple((layer, 0) for layer in layers)) as updates:
            loss = exchange.alignment_loss((torch.eye(32)[:1], torch.eye(48)[:1]))
            loss.backward()
            with torch.no_grad():
                for update in updates:
                    scales = update.training_state.primary.l
                    scales.sub_(0.25 * scales.grad)
                    update.publish()
        with torch.no_grad(), acceleration_scope(False):
            after = decoder(inputs)["logits"]
            assert not torch.equal(after, before)
            rng = torch.get_rng_state()
            output, _ = decoder.generate(inputs, max_new_tokens=2, seed=73, use_cache=False)
            assert output.shape == (1, 5) and torch.equal(output[:, :3], inputs)
            assert bool(((output[:, 3:] >= 0) & (output[:, 3:] < 261)).all())
            cached, _ = decoder.generate(inputs, max_new_tokens=2, seed=73, use_cache=True)
            assert torch.equal(cached, output) and torch.equal(torch.get_rng_state(), rng)
            for index, (source, _, solo_logits, _, _) in enumerate(parents):
                assert torch.equal(decoder.regions[index].decoder(inputs)["logits"], solo_logits)
                assert _raw_sha(source["enginePath"] / "brain.json") == source["rootSha256"]

        saved = tmp_path / "linked.safetensors"
        receipt = save_mini_connected_links(bank, saved)
        decoder.close()
        decoder = None
        working.close()
        weights.close()
        weights = NativeCorePager(tmp_path / "reopened-link-cache", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
            resource_policy=policy, reserve_disk=policy.require_disk)
        working = WorkingAttentionPager(tmp_path / "reopened-activity", resident_budget_bytes=MIB, scratch_budget_bytes=MIB,
            device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
        bank = load_mini_connected_links(stage, selected, weights, saved, expected_sha256=receipt["sha256"])
        decoder = load_mini_connected_decoder(stage, selected, bank, working, tmp_path / "reopened-region-cache")
        with torch.no_grad(), acceleration_scope(False):
            assert torch.equal(decoder(inputs)["logits"], after)
            restored, _ = decoder.generate(inputs, max_new_tokens=2, seed=73, use_cache=True)
            assert torch.equal(restored, output)
    finally:
        if decoder is not None:
            decoder.close()
        working.close()
        weights.close()


def test_mini_connected_decoder_refuses_root_that_changes_after_stage_verification(tmp_path, parents, policy, monkeypatch):
    from omni_core import mini_connected_decoder as joined

    stage = tmp_path / "sealed-sources"
    selected = stage_mini_connected_sources(stage, "mini-moved-source", tuple(row[0] for row in parents), policy=policy)
    weights = NativeCorePager(tmp_path / "link-cache", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "activity", resident_budget_bytes=MIB, scratch_budget_bytes=MIB,
        device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    try:
        bank = construct_mini_connected_links(stage, selected, weights)
        verify = joined.verify_mini_connected_sources

        def move(*args, **kwargs):
            paths = verify(*args, **kwargs)
            path = paths[0] / "brain.json"
            path.write_bytes(path.read_bytes() + b"\n")
            return paths

        monkeypatch.setattr(joined, "verify_mini_connected_sources", move)
        with pytest.raises(ValueError, match="regional Root changed"):
            decoder = joined.load_mini_connected_decoder(stage, selected, bank, working, tmp_path / "late-change")
            decoder.close()
        assert _raw_sha(parents[0][0]["enginePath"] / "brain.json") == parents[0][0]["rootSha256"]
    finally:
        working.close()
        weights.close()
