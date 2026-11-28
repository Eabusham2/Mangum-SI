import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_native_linear import MiniNativeLinear, mini_linear_learning
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB
from tests.engine.test_mini_connected_sources import parents, policy, _raw_sha


def test_native_mini_links_learn_between_distinct_widths_without_changing_parents(tmp_path, parents, policy):
    from omni_core.mini_connected_links import construct_mini_connected_links
    from omni_core.mini_connected_sources import stage_mini_connected_sources

    stage = tmp_path / "connected-sources"
    selected = stage_mini_connected_sources(stage, "mini-links-fixture", tuple(row[0] for row in parents), policy=policy)
    pager = NativeCorePager(tmp_path / "links", cpu_hot_bytes=MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    try:
        bank = construct_mini_connected_links(stage, selected, pager)
        assert len(selected["links"]) == len(bank.link_views()) == 8
        assert len(pager._owners) == len(bank.connection_views()) == 9
        assert bank.widths == (32, 48)
        assert bank.descriptor_sha256 == selected["sha256"]
        assert all(type(layer) is MiniNativeLinear for layer in bank.link_views())
        left, right = torch.eye(32)[:1], torch.eye(48)[:1]
        joined = torch.cat((left, right), dim=-1)
        exchange = bank.workspace_exchange
        with torch.no_grad(), acceleration_scope(False):
            assert torch.equal(exchange(joined), joined)
            assert torch.equal(bank.cortical_exchange(joined), joined)
            assert torch.equal(bank.argument_exchange(joined), joined)
            assert tuple(layer(value).shape for layer, value in zip(bank.recall, (left, right))) == ((1, 64), (1, 64))
        roles = tuple(exchange.bridges.values())
        with mini_linear_learning(tuple((layer, layer.owner.revision) for layer in roles)) as updates:
            loss = exchange.alignment_loss((left, right))
            assert loss.item() > 0
            loss.backward()
            with torch.no_grad():
                for update in updates:
                    latent = update.training_state.primary.l
                    assert torch.count_nonzero(latent.grad) > 0
                    latent.sub_(0.25 * latent.grad)
                    update.publish()
        with torch.no_grad():
            with acceleration_scope(False):
                ordinary = exchange(joined)
            with acceleration_scope(True):
                assert torch.equal(exchange(joined), ordinary)
            assert not torch.equal(ordinary[:, :32], left) and not torch.equal(ordinary[:, 32:], right)
            assert torch.equal(bank.cortical_exchange(joined), joined)
        assert [layer.owner.revision for layer in roles] == [1, 1]
        for index, (source, *_) in enumerate(parents):
            original = source["enginePath"]
            assert _raw_sha(original / "brain.json") == source["rootSha256"]
            core = selected["regions"][index]["roles"]["core"]
            assert _raw_sha(original / "state" / core["path"]) == core["sha256"]
    finally:
        pager.close()
