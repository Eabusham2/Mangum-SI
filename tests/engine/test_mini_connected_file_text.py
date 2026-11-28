from hashlib import sha256

import pytest
import torch

from omni_core.offload import ResourcePolicy
from tests.engine.test_mini_connected_file_media import _load_no_spill
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_connected_text_encode_owns_one_selected_full_source_and_cold_retry(selected_minis, tmp_path):
    storage, policy, _, _, previous = selected_minis
    root = storage / "engine/brain.json"
    source = tmp_path / "local.md"
    source.write_bytes(b"# \xc3\x89lan\r\nfin !\n")
    content = _digest(source)
    transaction = sha256(b"once only for selected local UTF8 Encode").hexdigest()
    wire = {"path": str(source), "kind": "text", "policy": "encode", "name": source.name, "contentHash": content,
            "transactionKey": transaction, "idempotencyKey": transaction, "manifestId": "local-encoding-fixture",
            "manifestHash": "a" * 64, "entryIndex": 0, "epoch": 0, "allowReplay": False, "committedSqliteSnapshot": False}
    worker = Worker()
    try:
        brain = _load_no_spill(worker, storage, policy, previous[root])
        baseline = brain.parameter_checksum()
        rng = torch.random.get_rng_state().clone()
        owners = tuple(region.decoder.language_head.owner for region in brain.decoder.regions)
        revisions = tuple(owner.revision for owner in owners)
        with pytest.raises(RpcFault, match="source identity"):
            rpc(worker, storage, "ingest", **{**wire, "contentHash": "0" * 64})
        broken = tmp_path / "invalid-tail.txt"
        broken.write_bytes(source.read_bytes() + b"\xf0\x9f")
        with pytest.raises(RpcFault, match="strict UTF-8"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(broken), "contentHash": _digest(broken)})
        assert not brain._mini_connected_mount.retiring and brain.parameter_checksum() == baseline
        assert _digest(root) == previous[root]

        from omni_core.mini_connected_file_text import ingest_mini_connected_text

        with pytest.raises(InterruptedError, match="text.*stopped"):
            ingest_mini_connected_text(worker, brain, source, source_name=source.name, content_sha256=content,
                                       transaction_key=transaction, cancelled=lambda: True)
        assert not brain._mini_connected_mount.retiring
        with pytest.raises(InterruptedError, match="text.*stopped"):
            ingest_mini_connected_text(worker, brain, source, source_name=source.name, content_sha256=content,
                                       transaction_key=transaction, cancelled=lambda: owners[0].revision > revisions[0])
        assert brain._mini_connected_mount.retiring and _digest(root) == previous[root]

        rpc(worker, storage, "unload")
        brain = _load_no_spill(worker, storage, policy, previous[root])
        assert brain.parameter_checksum() == baseline
        # The real local OOM downgrade allows shorter operational windows
        # without changing original weights, declared context, or RAM quotas.
        brain.apply_allocator_oom_downgrade({"recoveryPlan": {"physicalBatchSize": 1, "sequenceTokens": 8}})
        done = rpc(worker, storage, "ingest", **wire)
        assert done["format"] == "omni-mini-connected-file-text" and done["formatVersion"] == 1
        assert done["committed"] and done["transactionKey"] == transaction and not done["idempotentCompletion"]
        assert done["textCoverage"] == {"sourceBytes": 15, "records": 1, "windows": 3}
        assert done["coverage"]["processedBytes"] == 15 and done["coverage"]["processedRecords"] == 1
        assert done["source"]["kind"] == "text" and done["source"]["parameter_update_steps"] == 3
        assert done["source"]["parameter_checksum_changed"] and not done["source"]["raw_text_retained"]
        trace_id = sha256(f"{storage.name}\0{transaction}\0plain-text-v1".encode()).hexdigest()
        local = sha256(("assembly:" + sha256(f"sensory:document:{content}:record".encode()).hexdigest()).encode()).hexdigest()[:24]
        assert done["source"]["id"] == trace_id and done["regionalAssemblies"] == [
            {"regionId": f"mini-region-{index}", "wholeRecordAssemblyId": f"mini-region-{index}/{local}"} for index in range(2)]
        assert tuple(region.decoder.language_head.owner.revision for region in brain.decoder.regions) == tuple(
            revision + 3 for revision in revisions)
        assert torch.equal(torch.random.get_rng_state(), rng)
        selected, learned = _digest(root), brain.parameter_checksum()
        assert selected != previous[root] and learned != baseline and done["selectedRootSha256"] == selected
        for region in brain.decoder.regions:
            usage = region.decoder.working_attention_pager.status()
            assert usage["scratchBudgetBytes"] == usage["spillBytes"] == usage["livePages"] == usage["bytesWritten"] == 0
            assert 0 < usage["peakConnectedTextResidentActivationBytes"] <= usage["deviceTileBudgetBytes"]

        rpc(worker, storage, "unload")
        cold = _load_no_spill(worker, storage, policy, selected)
        trace = cold.conversation.payload_by_id("trace", trace_id)
        assert trace["kind"] == "connected-mini-file-text-ingestion"
        assert trace["textIngestion"] == {"transactionKey": transaction, "contentSha256": content,
            "sourceNameSha256": sha256(source.name.encode()).hexdigest(), "sourceBytes": 15, "loss": done["modalityLoss"],
            "records": 1, "windows": 3, "regions": done["regionalAssemblies"]}
        assert rpc(worker, storage, "ingest", **wire) == {**done, "idempotentCompletion": True, "duplicate": True}
        assert cold.parameter_checksum() == learned and _digest(root) == selected
        assert all(_digest(path) == expected for path, expected in previous.items() if path != root)
        assert _digest(source) == content
    finally:
        worker.shutdown({}, None)


def test_verified_text_validates_utf8_across_physical_chunk_and_readback_matches(tmp_path):
    from omni_core.mini_connected_file_text import _verified_text

    path = tmp_path / "chunked.txt"
    # A UTF-8 character starts at the last byte of the 64 KiB hash window.
    raw = b"x" * 65535 + "é\r\n끝\n".encode()
    path.write_bytes(raw)
    policy = ResourcePolicy(tmp_path, execution_device="cpu", include_accelerator_memory=False)
    with _verified_text(path, sha256(raw).hexdigest(), policy, lambda: None) as (stream, size, source, consumed):
        assert size == 65543
        assert stream.read(65535) == "x" * 65535
        assert stream.read() == "é\r\n끝\n"
        source()
        consumed()
