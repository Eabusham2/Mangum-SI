import pytest
import torch

from omni_core.basic_brain_factory import build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.modalities import ModalityHub
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


@pytest.fixture
def hub(tmp_path):
    from omni_core.mini_native_modalities import construct_mini_modalities

    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-media-fixture",
        shared_storage_pool_bytes=32 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        disk_reserve_bytes=GIB, execution_device="cpu")
    pager = NativeCorePager(tmp_path / "weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    try:
        yield construct_mini_modalities(build_basic_brain_plan(OmniConfig.micro()), pager), pager
    finally:
        pager.close()


def test_actual_mini_modalities_read_and_generate_every_media_family(hub):
    from omni_core.mini_native_modalities import mini_modality_owners

    media, weights = hub
    assert type(media) is ModalityHub
    assert "ultra_regional" not in media._modules
    assert not tuple(media.parameters())
    assert set(mini_modality_owners(media)) == set(weights._owners)

    inputs = {"image": torch.full((1, 3, 8, 8), .25), "audio": torch.full((1, 1, 64), .25),
              "video": torch.full((1, 3, 2, 8, 8), .25)}
    with torch.no_grad():
        for name, tensor in inputs.items():
            concept = getattr(media, name).encode(tensor)
            assert concept.shape == (1, 32)
            assert bool(concept.isfinite().all() and concept.ne(0).any())
            rendered = media.generate(name, concept, seed=424)
            assert rendered.shape == (tensor.squeeze(1).shape if name == "audio" else tensor.shape)
            assert bool(rendered.isfinite().all())


def test_actual_media_reconstruction_loss_reaches_conv_and_codebook_factors(hub):
    from omni_core.mini_native_modalities import mini_modality_learning, mini_modality_owners

    media, pager = hub
    owners = mini_modality_owners(media)
    names = {owner._name: index for index, owner in enumerate(owners)}
    image = torch.linspace(-.7, .7, 192).reshape(1, 3, 8, 8)
    global_rng = torch.random.get_rng_state().clone()
    with mini_modality_learning(media, seed=505, expected_revisions=tuple(0 for _ in owners)) as updates:
        result = media.image(image, torch.zeros((1, 32)))
        assert result["loss"].isfinite()
        result["loss"].backward()
        for name in ("modalities.image.encoder.0.owner", "modalities.image.quantizer.codebook.projection"):
            transaction = updates[names[name]]
            value = transaction.training_state.primary.l
            assert value.grad is not None and bool(value.grad.ne(0).any())
            with torch.no_grad():
                value.sub_(value.grad.sign() * .02)
            transaction.publish()
    assert owners[names["modalities.image.encoder.0.owner"]].revision == 1
    assert owners[names["modalities.image.quantizer.codebook.projection"]].revision == 1
    assert torch.equal(global_rng, torch.random.get_rng_state())
