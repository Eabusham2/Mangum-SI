import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.bounded_tensor_io import BoundedTensorFile
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources, verify_mini_connected_sources
from omni_core.mini_native_linear import mini_linear_learning
from omni_core.mini_paged_owner import _bytes_view
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB
from tests.engine.test_mini_connected_sources import _raw_sha, parents, policy


@pytest.fixture
def staged(tmp_path, parents, policy):
    stage = tmp_path / "connected-sources"
    return stage, stage_mini_connected_sources(stage, "link-checkpoint-test",
        tuple(row[0] for row in parents), policy=policy)


def _pager(path, policy, *, mapped=False):
    return NativeCorePager(path, cpu_hot_bytes=0 if mapped else MIB, accelerator_hot_bytes=0,
                           resource_policy=policy, reserve_disk=policy.require_disk)


def _sample():
    return torch.eye(32)[:1], torch.eye(48)[:1]


def _draw(bank):
    with torch.no_grad(), acceleration_scope(False):
        return bank.workspace_exchange(torch.cat(_sample(), dim=-1))


def _train(bank):
    layers = tuple(bank.workspace_exchange.bridges.values())
    with mini_linear_learning(tuple((layer, 0) for layer in layers)) as updates:
        loss = bank.workspace_exchange.alignment_loss(_sample())
        loss.backward()
        with torch.no_grad():
            for update in updates:
                scale = update.training_state.primary.l
                assert torch.count_nonzero(scale.grad) > 0
                scale.sub_(0.25 * scale.grad)
                update.publish()
    selector = bank.modality_selector
    with mini_linear_learning(((selector, 0),)) as (update,):
        scores = selector(torch.cat(_sample(), -1))
        (scores[0, 0] - scores[0, 1]).backward()
        with torch.no_grad():
            bias = update.training_state.bias
            bias.sub_(0.25 * bias.grad)
        update.publish()


def _streams(bank, pager):
    result = {}
    for layer in bank.connection_views():
        owner = layer.owner
        with owner._scope(pager) as pin:
            result[owner._name] = (owner.revision, tuple(
                (name, bytes(_bytes_view(value))) for name, value in pin.buffers))
    return result


def test_link_checkpoint_reopens_trained_factor_masters_and_revisions_in_an_independent_pager(tmp_path, staged, parents, policy,
                                                                                            monkeypatch):
    from omni_core import mini_connected_links
    from omni_core.mini_connected_link_checkpoint import load_mini_connected_links, save_mini_connected_links

    stage, descriptor = staged
    path = tmp_path / "trained-links.safetensors"
    first = _pager(tmp_path / "live-links", policy)
    try:
        bank = construct_mini_connected_links(stage, descriptor, first)
        initial = _draw(bank)
        _train(bank)
        trained = _draw(bank)
        assert not torch.equal(trained, initial)
        learned = _streams(bank, first)
        assert learned["decoder.workspace_exchange.bridges.r1_to_r0"][0] == 1
        assert learned["modalities.selector"][0] == 1
        receipt = save_mini_connected_links(bank, path)
        assert receipt["sha256"] == _raw_sha(path)
        assert receipt["bytes"] == path.stat().st_size and receipt["descriptorSha256"] == descriptor["sha256"]
    finally:
        first.close()

    # The real reopened bank must consume streams rather than running birth.
    def forbid_birth(*_args, **_kwargs):
        pytest.fail("learned link reopen tried to initialize a new projection")

    monkeypatch.setattr(mini_connected_links, "initialize_mini_projection", forbid_birth)
    second = _pager(tmp_path / "cold-reopened-links", policy, mapped=True)
    try:
        restored = load_mini_connected_links(stage, descriptor, second, path, expected_sha256=receipt["sha256"])
        assert len(second._owners) == len(restored.connection_views()) == 9
        assert len(restored.link_views()) == 8 and second.status()["cpuMappedLogicalBytes"] > 0
        assert torch.equal(_draw(restored), trained)
        assert _streams(restored, second) == learned
        assert all(layer.owner._pager is second for layer in restored.connection_views())
    finally:
        second.close()
    retained = verify_mini_connected_sources(stage, descriptor["sha256"], policy=policy)
    for engine, region, (source, *_) in zip(retained, descriptor["regions"], parents, strict=True):
        core = "state/" + region["roles"]["core"]["path"]
        assert _raw_sha(engine / core) == _raw_sha(source["enginePath"] / core) == region["roles"]["core"]["sha256"]


def test_link_checkpoint_refuses_a_changed_master_even_if_the_file_digest_is_recalculated(tmp_path, staged, policy):
    from omni_core.mini_connected_link_checkpoint import load_mini_connected_links, save_mini_connected_links

    stage, descriptor = staged
    path = tmp_path / "links.safetensors"
    first = _pager(tmp_path / "live-links", policy)
    try:
        bank = construct_mini_connected_links(stage, descriptor, first)
        _train(bank)
        receipt = save_mini_connected_links(bank, path)
    finally:
        first.close()

    master = BoundedTensorFile(path).specs["workspace_exchange.bridges.r1_to_r0.owner._mini_fp32_masters"]
    with path.open("r+b") as file:
        file.seek(master.offset)
        old = file.read(1)
        file.seek(master.offset)
        file.write(bytes([old[0] ^ 1]))
    second = _pager(tmp_path / "refused-links", policy, mapped=True)
    try:
        with pytest.raises(ValueError, match="Mini link checkpoint file checksum"):
            load_mini_connected_links(stage, descriptor, second, path, expected_sha256=receipt["sha256"])
        with pytest.raises(ValueError, match="Mini projection stream integrity changed"):
            load_mini_connected_links(stage, descriptor, second, path, expected_sha256=_raw_sha(path))
        assert not second._owners
        assert second.status()["sessionOwnedFiles"] == 0
    finally:
        second.close()


def test_link_checkpoint_does_not_replace_immutable_files_or_rebind_to_another_format9_graph(tmp_path, staged, parents, policy):
    from omni_core.mini_connected_link_checkpoint import load_mini_connected_links, save_mini_connected_links

    stage, descriptor = staged
    path = tmp_path / "links.safetensors"
    first = _pager(tmp_path / "live-links", policy)
    try:
        bank = construct_mini_connected_links(stage, descriptor, first)
        receipt = save_mini_connected_links(bank, path)
        with pytest.raises(FileExistsError):
            save_mini_connected_links(bank, path)
        region_file = stage / descriptor["regions"][0]["path"] / "new-link-bank.safetensors"
        with pytest.raises(ValueError, match="immutable.*region"):
            save_mini_connected_links(bank, region_file)
        assert _raw_sha(path) == receipt["sha256"] and not region_file.exists()
    finally:
        first.close()

    foreign = tmp_path / "other-stage"
    other = stage_mini_connected_sources(foreign, "other-link-graph", tuple(row[0] for row in parents), policy=policy)
    assert other["shape"] == descriptor["shape"] and other["sha256"] != descriptor["sha256"]
    second = _pager(tmp_path / "refused-links", policy)
    try:
        with pytest.raises(ValueError, match="Mini checkpoint has another module format or shape"):
            load_mini_connected_links(foreign, other, second, path, expected_sha256=receipt["sha256"])
        assert not second._owners
    finally:
        second.close()
