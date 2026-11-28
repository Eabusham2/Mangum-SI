from hashlib import sha256
import io
import json
from types import SimpleNamespace

import pytest
import torch

from omni_core.brain import AdaptiveBrain
from omni_core.datasets import DatasetCoverage, _iter_jsonl_stream
from omni_core.text_spool import DatasetResourcePause
from omni_core.tokenizer import ByteTokenizer
from tests.engine.test_mini_connected_file_media import _load_no_spill
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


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
