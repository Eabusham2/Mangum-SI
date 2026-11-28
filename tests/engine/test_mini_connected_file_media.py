from hashlib import sha256

import pytest
import torch
from PIL import Image

from omni_core.acceleration import acceleration_scope
from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.offload import MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _image_owners(brain):
    return tuple(owner for region in brain.decoder.regions
                 for owner in (region.modalities.image.encoder[0].owner, region.modalities.vision.features[0].owner))


def _load_no_spill(worker, storage, policy, seal):
    # Actual managed Load witness for these original regional dimensions.
    plan = MiniConnectedLoadPlan(policy, seal, cpu_hot_bytes=2 * MIB, resident_bytes=278784,
        scratch_bytes=0, tile_bytes=26955776, page_tokens=2)
    with admit_mini_connected_load(worker, storage, plan):
        rpc(worker, storage, "load")
    return worker.brains[storage.name]


def test_resident_image_activations_snapshot_strided_values_and_refuse_an_unadmitted_extent(tmp_path):
    from omni_core.mini_connected_file_media import _image_saved_activations

    ledger = SharedResourceLedger(tmp_path / "isolated-image-escrow.sqlite3")
    policy = ResourcePolicy(tmp_path, shared_ledger=ledger, execution_device="cpu", include_accelerator_memory=False)
    working = WorkingAttentionPager(tmp_path / "working", resident_budget_bytes=128, scratch_budget_bytes=0,
                                    device_tile_budget_bytes=8192, page_tokens=2, resource_policy=policy)
    try:
        image = torch.arange(192, dtype=torch.float32).reshape(3, 8, 8).transpose(1, 2).requires_grad_()
        assert not image.is_contiguous()
        before = image.detach().clone()
        with working.activate(), _image_saved_activations(working):
            loss = image.square().sum()
            assert ledger.status()["ramEscrowBytes"] >= image.numel() * image.element_size()
            with torch.no_grad():
                image.add_(3)
            loss.backward()
        assert torch.equal(image.grad, 2 * before) and ledger.status()["ramEscrowBytes"] == 0

        too_big = torch.ones(4096, dtype=torch.float32, requires_grad=True)
        with pytest.raises(NeuralStateResourcePause, match="selected CPU compute reservation") as refused:
            with working.activate(), _image_saved_activations(working):
                too_big.square()
        assert refused.value.status["requiredResidentActivationBytes"] > 8192
        assert ledger.status()["ramEscrowBytes"] == 0 and working.status()["spillBytes"] == 0
    finally:
        working.close()


def test_native_connected_image_file_selects_one_root_and_cold_retry_does_not_relearn(selected_minis, tmp_path):
    from omni_core.mini_connected_file_media import ingest_mini_connected_image

    storage, policy, _, _, old = selected_minis
    root = storage / "engine/brain.json"
    source = tmp_path / "one-real-image.png"
    Image.frombytes("RGB", (8, 8), bytes((i * 13 + 112) % 256 for i in range(8 * 8 * 3))).save(source, format="PNG")
    source_sha = _digest(source)
    transaction = sha256(b"one authentic encode job").hexdigest()
    worker = Worker()
    try:
        initial = _load_no_spill(worker, storage, policy, old[root])
        start_checksum = initial.parameter_checksum()
        owners = _image_owners(initial)
        start_revisions = tuple(owner.revision for owner in owners)
        rng = torch.random.get_rng_state().clone()

        def ingest(brain, digest=source_sha, **options):
            return ingest_mini_connected_image(worker, brain, source, source_name="bounded real fixture image",
                content_sha256=digest, transaction_key=transaction, **options)

        wire = {"path": str(source), "kind": "image", "policy": "encode", "name": "bounded real fixture image",
                "contentHash": source_sha, "transactionKey": transaction, "idempotencyKey": transaction,
                "epoch": 0, "manifestId": "synthetic-dataset", "manifestHash": "a" * 64, "entryIndex": 0,
                "allowReplay": False, "committedSqliteSnapshot": False, "config": {"architectureChoice": "mini", "device": "cuda"}}
        with pytest.raises(RpcFault, match="source identity"):
            rpc(worker, storage, "ingest", **{**wire, "contentHash": "0" * 64})
        assert not initial._mini_connected_mount.retiring and _digest(root) == old[root]
        with acceleration_scope(False), pytest.raises(InterruptedError, match="image.*stopped"):
            ingest(initial, cancelled=lambda: any(owner.revision != revision for owner, revision in zip(owners, start_revisions)))
        assert initial._mini_connected_mount.retiring and _digest(root) == old[root]
        with pytest.raises(RpcFault, match="retir|mount"):
            rpc(worker, storage, "checkpoint", operationId="would-publish-uncommitted-image")
        rpc(worker, storage, "unload")
        active = _load_no_spill(worker, storage, policy, old[root])
        assert active.parameter_checksum() == start_checksum
        assert tuple(owner.revision for owner in _image_owners(active)) == start_revisions

        result = rpc(worker, storage, "ingest", **wire)
        paging = active.working_attention_pager.status()
        assert paging["residentBudgetBytes"] == 278784 and paging["deviceTileBudgetBytes"] == 26955776
        assert paging["scratchBudgetBytes"] == paging["spillBytes"] == paging["livePages"] == paging["bytesWritten"] == 0
        assert paging["residentBudgetBytes"] < paging["peakConnectedImageResidentActivationBytes"] <= paging["deviceTileBudgetBytes"]
        assert result["committed"] is True and result["idempotentCompletion"] is False
        assert result["transactionKey"] == transaction and result["coverage"]["processedRecords"] == 1
        assert result["coverage"]["complete"] is True
        assert result["source"]["content_hash"] == source_sha and result["source"]["modality_trained"] is True
        assert result["mediaCoverage"]["processedUnits"] == 1 and 0 < result["modalityLoss"] < 100
        assert tuple(owner.revision for owner in _image_owners(active)) == tuple(revision + 1 for revision in start_revisions)
        assert [row["regionId"] for row in result["regionalAssemblies"]] == ["mini-region-0", "mini-region-1"]
        assert all(row["wholeRecordAssemblyId"].startswith(row["regionId"] + "/") for row in result["regionalAssemblies"])
        selected, learned = _digest(root), active.parameter_checksum()
        assert selected != old[root] and learned != start_checksum and result["selectedRootSha256"] == selected
        assert torch.equal(torch.random.get_rng_state(), rng)
        rpc(worker, storage, "unload")
        cold = _load_no_spill(worker, storage, policy, selected)
        retry = rpc(worker, storage, "ingest", **wire)
        assert retry == {**result, "idempotentCompletion": True, "duplicate": True}
        assert cold.parameter_checksum() == learned and _digest(root) == selected
        assert all(_digest(path) == expected for path, expected in old.items() if path != root)
        assert _digest(source) == source_sha
    finally:
        worker.shutdown({}, None)
