"""Connected Mini text file learning with UTF-8, CSV rows, and typed JSONL records."""

from hashlib import sha256
import io
import json
from types import SimpleNamespace

import pytest
import torch

from omni_core.brain import AdaptiveBrain
from omni_core.datasets import DatasetCoverage, _iter_jsonl_stream
from omni_core.offload import ResourcePolicy
from omni_core.text_spool import DatasetResourcePause
from omni_core.tokenizer import ByteTokenizer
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


_PLAIN = {"id": "not training text", "text": "café"}
_DIALOGUE = {"messages": [
    {"role": "system", "content": "must never train"},
    {"role": "user", "content": "u"}, {"role": "assistant", "content": "é!"},
    {"role": "human", "content": "v"}, {"role": "brain", "content": "水?"},
]}
_CLEAN = "human: u\nbrain: é!\nhuman: v\nbrain: 水?"


def _rows(*rows):
    return ("\r\n".join(json.dumps(row, ensure_ascii=False) for row in rows)).encode()


def _inline(raw):
    coverage = DatasetCoverage()
    return list(_iter_jsonl_stream(io.BytesIO(raw), "test.jsonl", None, coverage,
                                  _strict_inline_connected=True)), coverage


def test_strict_inline_uses_original_typed_parser_and_stock_response_windows():
    original = b"\xef\xbb\xbf" + _rows(_PLAIN, _DIALOGUE)
    rows, coverage = _inline(original)
    assert [row.text for row in rows] == ["café", _CLEAN]
    assert coverage.processed_bytes == len(original) and coverage.processed_records == 2
    objective = SimpleNamespace(config=SimpleNamespace(max_seq_len=8), tokenizer=ByteTokenizer())
    pairs = AdaptiveBrain._typed_dialogue_pairs(rows[1].provenance)
    assert pairs == [("u", "é!"), ("v", "水?")]
    assert rows[1].provenance["excludedRoles"] == {"system": 1}
    labels = []
    for human, response in pairs:
        windows = list(AdaptiveBrain._local_exact_dialogue_windows(
            objective, human, response, training_sequence_tokens=8))
        assert len(windows) == 2
        labels.append([token for row, prefix, count in windows for token in row[prefix:] if count])
    assert labels == [[198, 172, 36, 2], [233, 179, 183, 66, 2]]


def test_strict_inline_human_only_dialogue_is_reading_without_supervised_pairs():
    rows, coverage = _inline(_rows({"messages": [{"role": "system", "content": "ignored"},
                                                {"role": "user", "content": "human fact"}]}))
    assert len(rows) == coverage.processed_records == 1
    assert rows[0].text == "human: human fact" and rows[0].provenance["format"] == "typed-dialogue"
    assert AdaptiveBrain._typed_dialogue_pairs(rows[0].provenance) == []


@pytest.mark.parametrize("tail", [
    b'{"text":', b'{"text":"x","text":"y"}', b'{"text":"\xff"}', b'{"id":"no training content"}',
    _rows({"messages": [{"role": "system", "content": "no lesson"}]}),
    _rows({"messages": [{"role": "assistant", "content": "unpaired response"}]}),
    _rows({"format": "omni-speech-pair-1", "audioPath": "must-not-open.wav", "text": "not this route"}),
])
def test_strict_inline_does_not_silently_skip_a_refused_row(tail):
    with pytest.raises(ValueError, match="JSONL"):
        _inline(_rows(_PLAIN) + b"\n" + tail)


@pytest.mark.parametrize("row", [
    {"text": "x" * 65536},
    {"messages": [{"role": "human", "content": "q" * 20000}, {"role": "assistant", "content": "a"}]},
])
def test_inline_jsonl_pauses_before_a_row_or_target_spool_exists(row, monkeypatch):
    import tempfile

    def crossed_boundary(**_):
        pytest.fail("connected JSONL tried to allocate an unadmitted parser spool")

    monkeypatch.setattr(tempfile, "mkstemp", crossed_boundary)
    with pytest.raises(DatasetResourcePause, match="JSONL.*unadmitted"):
        _inline(_rows(_PLAIN, row))


def test_actual_jsonl_encode_uses_masked_pairs_and_owns_one_commit(selected_minis, tmp_path):
    storage, policy, _, _, previous = selected_minis
    root = storage / "engine/brain.json"
    path = tmp_path / "mixed.ndjson"
    original = b"\xef\xbb\xbf" + _rows(_PLAIN, _DIALOGUE)
    path.write_bytes(original)
    content = sha256(original).hexdigest()
    txn = sha256(b"one local original JSON Lines lesson").hexdigest()
    wire = {"path": str(path), "kind": "json", "policy": "encode", "name": path.name, "contentHash": content,
            "transactionKey": txn, "idempotencyKey": txn, "manifestId": "native-json-lines-fixture",
            "manifestHash": "a" * 64, "entryIndex": 0, "epoch": 0, "allowReplay": False, "committedSqliteSnapshot": False}
    worker = Worker()
    try:
        initial = _load_no_spill(worker, storage, policy, previous[root])
        initial_sha = initial.parameter_checksum()
        broken = tmp_path / "bad-tail.jsonl"
        bad = original + b"\n{\"text\":"
        broken.write_bytes(bad)
        with pytest.raises(RpcFault, match="JSONL"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(broken), "contentHash": sha256(bad).hexdigest()})
        unsupported = tmp_path / "not-lines.json"
        unsupported.write_bytes(original)
        with pytest.raises(RpcFault, match="JSONL.*original local"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(unsupported)})
        assert not initial._mini_connected_mount.retiring and initial.parameter_checksum() == initial_sha
        assert sha256(root.read_bytes()).hexdigest() == previous[root]

        from omni_core.mini_connected_file_text import ingest_mini_connected_jsonl

        first_owner = initial.decoder.regions[0].decoder.language_head.owner
        baseline = first_owner.revision
        with pytest.raises(InterruptedError, match="(JSONL|text|dialogue).*stopped"):
            ingest_mini_connected_jsonl(worker, initial, path, source_name=path.name, content_sha256=content,
                                       transaction_key=txn, cancelled=lambda: first_owner.revision > baseline)
        assert initial._mini_connected_mount.retiring and sha256(root.read_bytes()).hexdigest() == previous[root]
        rpc(worker, storage, "unload")
        live = _load_no_spill(worker, storage, policy, previous[root])
        assert live.parameter_checksum() == initial_sha

        observed = []

        def observe(_decoder, args, kwargs):
            labels = kwargs["labels"][0]
            observed.append([int(value) for value in labels if int(value) != live.tokenizer.pad_id])

        observer = live.decoder.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            completed = rpc(worker, storage, "ingest", **wire)
        finally:
            observer.remove()
        assert observed == [[198, 172, 36, 2], [233, 179, 183, 66, 2]]
        geometry = {"sourceBytes": len(original), "normalizedBytes": 45, "records": 2, "windows": 2,
                    "dialogueRecords": 1, "dialoguePairs": 2, "targetWindows": 2, "targetTokens": 9}
        assert completed["format"] == "omni-mini-connected-file-jsonl" and completed["formatVersion"] == 1
        assert completed["jsonlCoverage"] == geometry and completed["source"]["kind"] == "json"
        assert completed["source"]["parameter_update_steps"] == 4 and not completed["source"]["raw_text_retained"]
        receipt = live.conversation.payload_by_id("trace", completed["source"]["id"])
        assert receipt["kind"] == "connected-mini-file-jsonl-ingestion"
        assert receipt["jsonlIngestion"] == {"transactionKey": txn, "contentSha256": content,
            "sourceNameSha256": sha256(path.name.encode()).hexdigest(), "regions": completed["regionalAssemblies"],
            "loss": completed["modalityLoss"], **geometry}
        assert live.parameter_checksum() != initial_sha and live.working_attention_pager.status()["spillBytes"] == 0
        selected = sha256(root.read_bytes()).hexdigest()
        assert selected == completed["selectedRootSha256"] and selected != previous[root]
        rpc(worker, storage, "unload")
        _load_no_spill(worker, storage, policy, selected)
        assert rpc(worker, storage, "ingest", **wire) == {**completed, "idempotentCompletion": True, "duplicate": True}
        assert sha256(root.read_bytes()).hexdigest() == selected
        assert {path: sha256(path.read_bytes()).hexdigest() for path in previous if path != root} == {
            path: digest for path, digest in previous.items() if path != root}
    finally:
        worker.shutdown({}, None)
