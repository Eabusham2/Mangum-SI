from hashlib import sha256

import pytest
import torch

from tests.engine.test_mini_connected_file_media import _load_no_spill
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_connected_csv_uses_original_rows_and_publishes_only_one_root(selected_minis, tmp_path):
    storage, policy, _, _, old = selected_minis
    root = storage / "engine/brain.json"
    source = tmp_path / "local.csv"
    # UTF-8 BOM, quoted comma + physical CRLF, doubled quote, and
    # an unterminated *line* (not field) are each real original CSV bytes.
    raw = b'\xef\xbb\xbf"\xc3\xa9,\r\nb","a""c"\r\nx,y'
    source.write_bytes(raw)
    content = _digest(source)
    transaction = sha256(b"single local CSV Encode").hexdigest()
    wire = {"path": str(source), "kind": "csv", "policy": "encode", "name": source.name, "contentHash": content,
            "transactionKey": transaction, "idempotencyKey": transaction, "manifestId": "local-csv-fixture",
            "manifestHash": "a" * 64, "entryIndex": 0, "epoch": 0, "allowReplay": False, "committedSqliteSnapshot": False}
    worker = Worker()
    try:
        initial = _load_no_spill(worker, storage, policy, old[root])
        baseline = initial.parameter_checksum()
        revisions = tuple(region.decoder.language_head.owner.revision for region in initial.decoder.regions)
        rng = torch.random.get_rng_state().clone()
        with pytest.raises(RpcFault, match="source identity"):
            rpc(worker, storage, "ingest", **{**wire, "contentHash": "0" * 64})
        unsupported = tmp_path / "wrong.tsv"
        unsupported.write_bytes(raw)
        with pytest.raises(RpcFault, match="original local .csv"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(unsupported)})
        broken = tmp_path / "bad-tail.csv"
        broken.write_bytes(raw + b'\r\n"unclosed')
        with pytest.raises(RpcFault, match="CSV.*unterminated quoted field"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(broken), "contentHash": _digest(broken)})
        bom_only = tmp_path / "no-rows.csv"
        bom_only.write_bytes(raw[:3])
        with pytest.raises(RpcFault, match="CSV.*no usable"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(bom_only), "contentHash": _digest(bom_only)})
        wide = tmp_path / "row-would-spool.csv"
        wide.write_bytes(b'x' * 65536)
        with pytest.raises(RpcFault, match="CSV.*unadmitted row spool") as pressure:
            rpc(worker, storage, "ingest", **{**wire, "path": str(wide), "contentHash": _digest(wide)})
        assert pressure.value.code == -32020
        assert not initial._mini_connected_mount.retiring and initial.parameter_checksum() == baseline
        assert _digest(root) == old[root]

        from omni_core.mini_connected_file_text import ingest_mini_connected_csv

        def run(stopped):
            return ingest_mini_connected_csv(worker, initial, source, source_name=source.name,
                content_sha256=content, transaction_key=transaction, cancelled=stopped)

        with pytest.raises(InterruptedError, match="CSV.*stopped"):
            run(lambda: True)
        assert not initial._mini_connected_mount.retiring
        with pytest.raises(InterruptedError, match="(CSV|text).*stopped"):
            run(lambda: initial.decoder.regions[0].decoder.language_head.owner.revision > revisions[0])
        assert initial._mini_connected_mount.retiring and _digest(root) == old[root]
        rpc(worker, storage, "unload")
        active = _load_no_spill(worker, storage, policy, old[root])
        assert active.parameter_checksum() == baseline

        result = rpc(worker, storage, "ingest", **wire)
        assert result["format"] == "omni-mini-connected-file-csv" and result["formatVersion"] == 1
        assert result["committed"] and result["transactionKey"] == transaction and not result["idempotentCompletion"]
        # The stock parser emits the literal JSON arrays:
        # ["é,\r\nb","a\"c"] (19 UTF-8 bytes), ["x","y"] (9).
        geometry = {"sourceBytes": 23, "normalizedBytes": 28, "records": 2, "windows": 2}
        assert result["csvCoverage"] == geometry
        assert result["coverage"]["processedBytes"] == 23 and result["coverage"]["processedRecords"] == 2
        assert result["source"]["kind"] == "csv" and result["source"]["parameter_update_steps"] == 2
        assert result["source"]["count"] == 2 and result["source"]["parameter_checksum_changed"]
        assert result["source"]["modality_trained"] and result["source"]["raw_text_retained"] is False
        trace_id = sha256(f"{storage.name}\0{transaction}\0csv-rows-v1".encode()).hexdigest()
        source_fingerprint = sha256(f"sensory:document:{content}:csv-record".encode()).hexdigest()
        local = sha256(("assembly:" + source_fingerprint).encode()).hexdigest()[:24]
        assert result["source"]["id"] == trace_id and result["regionalAssemblies"] == [
            {"regionId": f"mini-region-{index}", "wholeRecordAssemblyId": f"mini-region-{index}/{local}"}
            for index in range(2)]
        assert tuple(region.decoder.language_head.owner.revision for region in active.decoder.regions) == tuple(
            revision + 2 for revision in revisions)
        assert torch.equal(torch.random.get_rng_state(), rng)
        for region in active.decoder.regions:
            usage = region.decoder.working_attention_pager.status()
            assert usage["scratchBudgetBytes"] == usage["spillBytes"] == usage["livePages"] == usage["bytesWritten"] == 0
        selected, learned = _digest(root), active.parameter_checksum()
        assert selected != old[root] and learned != baseline and result["selectedRootSha256"] == selected

        rpc(worker, storage, "unload")
        cold = _load_no_spill(worker, storage, policy, selected)
        trace = cold.conversation.payload_by_id("trace", trace_id)
        assert trace["kind"] == "connected-mini-file-csv-ingestion"
        assert trace["csvIngestion"] == {"transactionKey": transaction, "contentSha256": content,
            "sourceNameSha256": sha256(source.name.encode()).hexdigest(), "loss": result["modalityLoss"],
            "regions": result["regionalAssemblies"], **geometry}
        assert rpc(worker, storage, "ingest", **wire) == {**result, "idempotentCompletion": True, "duplicate": True}
        assert cold.parameter_checksum() == learned and _digest(root) == selected
        assert all(_digest(path) == digest for path, digest in old.items() if path != root)
        assert _digest(source) == content
    finally:
        worker.shutdown({}, None)
