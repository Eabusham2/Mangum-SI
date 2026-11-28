from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace

import pytest

from omni_core import mini_connected_file_text as connected
from omni_core.brain import AdaptiveBrain
from omni_core.datasets import DatasetCoverage, _iter_columnar
from omni_core.text_spool import DatasetResourcePause, INLINE_TEXT_BYTES
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import selected_minis


_MESSAGES = [
    {"role": "system", "content": "must never train"},
    {"role": "user", "content": "u"}, {"role": "assistant", "content": "é!"},
    {"role": "human", "content": "v"}, {"role": "brain", "content": "水?"},
]
_TRANSCRIPT = "human: u\nbrain: é!\nhuman: v\nbrain: 水?"


@pytest.fixture
def arrow_api():
    return pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")


def _genuine_parquet(path, arrow_api, rows, *, groups=1):
    arrow, parquet = arrow_api
    parquet.write_table(arrow.Table.from_pylist(rows), path, row_group_size=groups, compression="snappy")
    return path


class _ParserAccounting:
    def __init__(self, deny=None):
        self.deny = deny
        self.active, self.seen = [], []

    @contextmanager
    def reserve_ram(self, amount, purpose):
        assert type(amount) is int and amount > 0
        if purpose == self.deny:
            raise DatasetResourcePause("fixture stopped before native decoder allocation")
        item = (amount, purpose)
        self.active.append(item)
        self.seen.append(item)
        try:
            yield
        finally:
            assert self.active.pop() == item


def _open(path, policy, *, content=None):
    return connected._verified_record_source(str(path), content or sha256(path.read_bytes()).hexdigest(),
        SimpleNamespace(resource_policy=policy), lambda: None, kind="parquet")


@pytest.mark.parametrize("dialogue", [False, True])
def test_held_actual_parquet_batches_preserve_stock_reading_and_assistant_roles(tmp_path, arrow_api, dialogue, monkeypatch):
    rows = ([{"messages": _MESSAGES}, {"messages": [{"role": "human", "content": "reading only"}]}]
            if dialogue else [{"id": "metadata", "text": " café "}, {"id": "more", "text": "水"}])
    path = _genuine_parquet(tmp_path / "original.parquet", arrow_api, rows)
    baseline = list(_iter_columnar(path, "parquet", DatasetCoverage()))
    try:
        expected = ["".join(piece for piece, _ in row.text_payload.windows()) if row.text_payload else row.text
                    for row in baseline]
    finally:
        for row in baseline:
            if row.text_payload:
                row.text_payload.close()

    import tempfile

    def no_spool(*_args, **_kwargs):
        pytest.fail("connected Parquet tried to spool a literal row or dialogue target")

    monkeypatch.setattr(tempfile, "mkstemp", no_spool)
    policy = _ParserAccounting()
    with _open(path, policy) as (stream, size, bind, consumed, census):
        coverage = DatasetCoverage()
        records = list(connected._parquet_records(stream, coverage, SimpleNamespace(resource_policy=policy)))
        bind()
        consumed()
        assert size == path.stat().st_size == coverage.processed_bytes
        assert coverage.processed_records == 2 and coverage.rejected_records == 0
        assert [row.text for row in records] == expected
        assert all(row.text_payload is None for row in records)
        assert census[:2] == (2, sum(len(row.encode()) for row in expected))
        if dialogue:
            assert records[0].text == _TRANSCRIPT
            assert AdaptiveBrain._typed_dialogue_pairs(records[0].provenance) == [("u", "é!"), ("v", "水?")]
            assert records[0].provenance["excludedRoles"] == {"system": 1}
            assert census[3:] == (2, 2, 9)
        else:
            assert census[3:] == (0, 0, 0)
    assert not policy.active
    assert sum(purpose == "Connected Mini Parquet native row-group decode" for _, purpose in policy.seen) == 4


def test_parquet_preflight_refuses_external_footer_wrong_hash_and_invalid_later_row(tmp_path, arrow_api):
    _, parquet = arrow_api
    source = _genuine_parquet(tmp_path / "has-invalid-tail.parquet", arrow_api,
                              [{"text": "real first row"}, {"text": None}])
    external = tmp_path / "references-other-source.parquet"
    metadata = parquet.read_metadata(source)
    metadata.set_file_path("not-admitted.parquet")
    metadata.write_metadata_file(external)
    policy = _ParserAccounting()
    for path, content, expected in [(source, None, "Parquet.*row"),
                                    (external, None, "Parquet.*external"),
                                    (source, "1" * 64, "Parquet.*bytes")]:
        with pytest.raises(ValueError, match=expected), _open(path, policy, content=content):
            pytest.fail("invalid original Parquet passed pre-mutation inspection")
        assert not policy.active


def test_parquet_row_and_decoder_admission_precede_native_allocation_or_spooling(tmp_path, arrow_api, monkeypatch):
    _, parquet = arrow_api
    path = _genuine_parquet(tmp_path / "one.parquet", arrow_api, [{"text": "one"}])
    large = _genuine_parquet(tmp_path / "large-row.parquet", arrow_api, [{"text": "a" * (INLINE_TEXT_BYTES + 1)}])
    with pytest.raises(DatasetResourcePause, match="Parquet.*unadmitted"), _open(large, _ParserAccounting()):
        pytest.fail("a larger inline row must not be truncated or spooled")

    def no_decode(*_args, **_kwargs):
        pytest.fail("native allocation happened before its selected reservation")

    with monkeypatch.context() as patch:
        patch.setattr(parquet, "ParquetFile", no_decode)
        with pytest.raises(DatasetResourcePause, match="fixture stopped"), _open(
                path, _ParserAccounting("Connected Mini Parquet footer decode")):
            pytest.fail("footer admission was bypassed")
    with monkeypatch.context() as patch:
        patch.setattr(parquet.ParquetFile, "iter_batches", no_decode)
        with pytest.raises(DatasetResourcePause, match="fixture stopped"), _open(
                path, _ParserAccounting("Connected Mini Parquet native row-group decode")):
            pytest.fail("row-group admission was bypassed")


def test_parquet_refuses_short_native_traversal_and_a_replaced_held_source(tmp_path, arrow_api, monkeypatch):
    _, parquet = arrow_api
    path = _genuine_parquet(tmp_path / "two.parquet", arrow_api, [{"text": "one"}, {"text": "two"}], groups=2)
    original = parquet.ParquetFile.iter_batches

    def short(self, **options):
        yield next(original(self, **options)).slice(0, 1)

    policy = _ParserAccounting()
    with monkeypatch.context() as patch:
        patch.setattr(parquet.ParquetFile, "iter_batches", short)
        with pytest.raises(ValueError, match="Parquet.*before its declared rows"), _open(path, policy):
            pytest.fail("a matching source hash is not proof of visiting all physical rows")
    assert not policy.active

    replacement = _genuine_parquet(tmp_path / "replacement.parquet", arrow_api, [{"text": "one"}, {"text": "two"}], groups=2)
    assert replacement.read_bytes() == path.read_bytes()
    with _open(path, policy) as (stream, _, _bind, _consumed, _):
        replacement.replace(path)
        with pytest.raises(ValueError, match="Parquet.*source identity changed"):
            list(connected._parquet_records(stream, DatasetCoverage(), SimpleNamespace(resource_policy=policy)))
    assert not policy.active


def test_actual_parquet_encode_uses_masked_native_pairs_and_owns_one_root(selected_minis, tmp_path, arrow_api):
    from tests.engine.test_mini_connected_file_media import _load_no_spill
    from tests.engine.test_mini_connected_worker import rpc
    from worker import RpcFault, Worker

    storage, policy, _, _, previous = selected_minis
    root = storage / "engine/brain.json"
    path = _genuine_parquet(tmp_path / "one-original-lesson.parquet", arrow_api,
                            [{"messages": _MESSAGES[:3]}, {"messages": _MESSAGES[3:]}])
    original = path.read_bytes()
    content = sha256(original).hexdigest()
    txn = sha256(b"one local original Parquet lesson").hexdigest()
    wire = {"path": str(path), "kind": "parquet", "policy": "encode", "name": path.name, "contentHash": content,
            "transactionKey": txn, "idempotencyKey": txn, "manifestId": "native-parquet-fixture",
            "manifestHash": "a" * 64, "entryIndex": 0, "epoch": 0, "allowReplay": False}
    worker = Worker()
    try:
        initial = _load_no_spill(worker, storage, policy, previous[root])
        baseline = initial.parameter_checksum()
        bad = _genuine_parquet(tmp_path / "bad-later-row.parquet", arrow_api,
            [{"messages": _MESSAGES[:3], "text": None}, {"messages": None, "text": "not a stock fallback"}])
        with pytest.raises(RpcFault, match="Parquet.*row"):
            rpc(worker, storage, "ingest", **{**wire, "path": str(bad), "contentHash": sha256(bad.read_bytes()).hexdigest()})
        assert not initial._mini_connected_mount.retiring and initial.parameter_checksum() == baseline
        assert sha256(root.read_bytes()).hexdigest() == previous[root]

        owner = initial.decoder.regions[0].decoder.language_head.owner
        revision = owner.revision
        with pytest.raises(InterruptedError, match="(Parquet|text|dialogue).*stopped"):
            connected.ingest_mini_connected_parquet(worker, initial, path, source_name=path.name,
                content_sha256=content, transaction_key=txn, cancelled=lambda: owner.revision > revision)
        assert initial._mini_connected_mount.retiring and sha256(root.read_bytes()).hexdigest() == previous[root]
        rpc(worker, storage, "unload")
        live = _load_no_spill(worker, storage, policy, previous[root])
        assert live.parameter_checksum() == baseline

        labels = []

        def observe(_decoder, _args, kwargs):
            labels.append([int(value) for value in kwargs["labels"][0] if int(value) != live.tokenizer.pad_id])

        with live.decoder.register_forward_pre_hook(observe, with_kwargs=True):
            completed = rpc(worker, storage, "ingest", **wire)
        assert labels == [[198, 172, 36, 2], [233, 179, 183, 66, 2]]
        geometry = {"sourceBytes": len(original), "normalizedBytes": 39, "records": 2, "windows": 2,
                    "dialogueRecords": 2, "dialoguePairs": 2, "targetWindows": 2, "targetTokens": 9}
        assert completed["format"] == "omni-mini-connected-file-parquet" and completed["formatVersion"] == 1
        assert completed["parquetCoverage"] == geometry and completed["source"]["kind"] == "parquet"
        assert completed["source"]["parameter_update_steps"] == 4 and not completed["source"]["raw_text_retained"]
        trace_id = sha256((live.brain_id + "\0" + txn + "\0parquet-rows-v1").encode()).hexdigest()
        assert completed["source"]["id"] == trace_id
        receipt = live.conversation.payload_by_id("trace", trace_id)
        assert receipt["kind"] == "connected-mini-file-parquet-ingestion"
        assert receipt["parquetIngestion"] == {"transactionKey": txn, "contentSha256": content,
            "sourceNameSha256": sha256(path.name.encode()).hexdigest(), "regions": completed["regionalAssemblies"],
            "loss": completed["modalityLoss"], **geometry}
        assert live.parameter_checksum() != baseline and live.working_attention_pager.status()["spillBytes"] == 0
        selected = sha256(root.read_bytes()).hexdigest()
        assert selected == completed["selectedRootSha256"] and selected != previous[root]
        rpc(worker, storage, "unload")
        _load_no_spill(worker, storage, policy, selected)
        assert rpc(worker, storage, "ingest", **wire) == {**completed, "idempotentCompletion": True, "duplicate": True}
        assert sha256(root.read_bytes()).hexdigest() == selected
        assert {candidate: sha256(candidate.read_bytes()).hexdigest() for candidate in previous if candidate != root} == {
            candidate: digest for candidate, digest in previous.items() if candidate != root}
    finally:
        worker.shutdown({}, None)
