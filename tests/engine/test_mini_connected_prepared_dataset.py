from contextlib import closing, nullcontext
from hashlib import sha256
from threading import Event
from types import SimpleNamespace

import pytest

from omni_core import mini_connected_file_text as native
from omni_core import unlearning_fence
from omni_core.conversation_ledger import NeuralConversationLedger
from worker import RpcFault, Worker


def digest(value):
    return sha256(value.encode() if isinstance(value, str) else value).hexdigest()


@pytest.fixture
def prepared_input(tmp_path, monkeypatch):
    storage = tmp_path.resolve()
    data = b'{"text":"a fact"}\n{"text":"second fact"}\n'
    source = digest("original lesson")
    package, module = digest("reviewed package"), digest("reviewed module")
    mime, abi = "application/example-lesson", "omni-wasm-record-stream-1"
    binding = digest("\0".join(("omni-plugin-parser-binding-v3", "example.lessons", package, "lesson", "jsonl", mime,
                               "wasm-stream", "parse", module, abi, "jsonl")))
    transaction = digest("\0".join(("omni-dataset-entry-v1", "local-lesson", "0", "0", source, "encode")))
    path = storage / "datasets/plugin-parser" / (transaction + ".jsonl")
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    provenance = {"format": "omni-plugin-parser-execution", "version": 1, "complete": True,
                  "pluginId": "example.lessons", "packageSha256": package, "formatId": "lesson", "moduleId": "parse",
                  "moduleSha256": module, "abi": abi, "sourceSha256": source, "sourceBytes": 15, "inputMediaType": mime,
                  "outputSha256": digest(data), "outputBytes": len(data), "outputRecords": 2}
    prepared = {"parserBindingSha256": binding, "parserExecution": provenance}
    mount = SimpleNamespace(root_sha256=digest("selected root"), require_checkpoint_authority=lambda *_: None)
    policy = SimpleNamespace(reserve_ram=lambda *_: nullcontext())
    brain = SimpleNamespace(brain_id="joined", working_attention_pager=SimpleNamespace(resource_policy=policy),
                            resource_policy=policy, decoder=SimpleNamespace(regions=()), _mini_connected_mount=mount)
    owner = SimpleNamespace(brains={brain.brain_id: brain}, cancelled_jobs=set(), _brain_id=Worker._brain_id,
                            _get=lambda _value, **_: brain, _request_cancel_check=lambda _: lambda: False,
                            _cooperative_cancel=Event())
    mount.request = SimpleNamespace(worker=owner)
    fenced = []
    monkeypatch.setattr(native, "_mounted_graph", lambda _: (mount, ()))
    monkeypatch.setattr(unlearning_fence, "reject_source", lambda _, *, hashes: fenced.extend(hashes))
    wire = {"brainId": brain.brain_id, "storagePath": str(storage), "path": str(path), "name": "lesson.custom",
            "kind": "json", "policy": "encode", "contentHash": source, "transactionKey": transaction,
            "idempotencyKey": transaction, "manifestId": "local-lesson", "manifestHash": digest("manifest"),
            "entryIndex": 0, "epoch": 0, "allowReplay": False, "committedSqliteSnapshot": False, "preparedPlugin": prepared}
    return owner, wire, path, data, fenced


def test_retries_exact_prepared_jsonl_using_original_and_output_digests(prepared_input, tmp_path):
    owner, wire, path, data, fenced = prepared_input
    selected = wire["preparedPlugin"]
    content = wire["contentHash"]
    trace = digest("\0".join(("joined", wire["transactionKey"], "json-lines-v1")))
    receipt = {"transactionKey": wire["transactionKey"], "contentSha256": content,
               "sourceNameSha256": digest("lesson.custom"), "preparedPlugin": selected, "loss": 1.0,
               "regions": [], "sourceBytes": len(data), "records": 2, "windows": 3, "normalizedBytes": 17,
               "dialogueRecords": 0, "dialoguePairs": 0, "targetWindows": 0, "targetTokens": 0}
    with closing(NeuralConversationLedger(tmp_path / "conversation.sqlite3", "joined")) as ledger:
        owner.brains["joined"].conversation = ledger
        ledger.append("trace", [{"id": trace, "kind": "connected-mini-file-jsonl-ingestion",
                                "created_at": "2030-01-02T03:04:05.000Z", "attention_epoch": 1, "jsonlIngestion": receipt}])
        result = Worker.ingest(owner, wire, None)
        assert result["preparedPlugin"] == selected
        assert result["source"]["content_hash"] == content
        assert result["coverage"]["processedRecords"] == 2 and result["coverage"]["processedBytes"] == len(data)
        assert result["idempotentCompletion"] is True
        assert set(fenced) == {content, digest(data)}
        # Both outputs can parse the same number of rows, but only the chosen
        # bytes were authorized by the original saved native receipt.
        replacement = data.replace(b"a fact", b"b fact")
        path.write_bytes(replacement)
        selected["parserExecution"]["outputSha256"] = digest(replacement)
        with pytest.raises(RpcFault, match="JSONL.*conflicts|jsonl.*conflicts"):
            Worker.ingest(owner, wire, None)


def test_refuses_prepared_record_count_before_checkpoint_or_learning(prepared_input, monkeypatch):
    owner, wire, _, _, _ = prepared_input
    wire["preparedPlugin"]["parserExecution"]["outputRecords"] = 3
    monkeypatch.setattr(native, "_completed_file", lambda *_, **__: pytest.fail("invalid census reached checkpoint"))
    with pytest.raises(RpcFault, match="prepared JSON Lines.*row count"):
        Worker.ingest(owner, wire, None)


def test_refuses_prepared_path_outside_its_owned_transaction(prepared_input):
    owner, wire, path, data, _ = prepared_input
    unrelated = path.with_name("unrelated.jsonl")
    unrelated.write_bytes(data)
    with pytest.raises(RpcFault, match="prepared JSON Lines.*owned"):
        Worker.ingest(owner, {**wire, "path": str(unrelated)}, None)


def test_uses_stock_binary_document_parser_with_an_exact_reviewed_alias(prepared_input, tmp_path):
    owner, template, _, data, fenced = prepared_input
    wire = dict(template)
    wire.pop("preparedPlugin")
    path = tmp_path.resolve() / "lesson.custom"
    path.write_bytes(data)
    content = digest(data)
    mime = "application/example-lesson"
    binding = {"pluginId": "example.lessons", "contentSha256": digest("package"), "formatId": "lesson",
               "parserFormat": "jsonl", "inputMediaType": mime, "catalogRevision": 1, "instanceRevision": 3}
    binding_hash = digest("\0".join(("omni-plugin-parser-binding-v2", "example.lessons", binding["contentSha256"], "lesson", "jsonl", mime)))
    alias = {"parserBindingSha256": binding_hash, "binding": binding}
    key = digest("\0".join(("omni-dataset-entry-v1", "local-lesson", "0", "0", content, "encode")))
    wire.update(path=str(path), contentHash=content, transactionKey=key, idempotencyKey=key, parserAlias=alias)
    trace = digest("\0".join(("joined", key, "json-lines-v1")))
    receipt = {"transactionKey": key, "contentSha256": content, "sourceNameSha256": digest("lesson.custom"),
               "parserAlias": alias, "loss": 1.0, "regions": [], "sourceBytes": len(data), "records": 2,
               "windows": 3, "normalizedBytes": 17, "dialogueRecords": 0, "dialoguePairs": 0, "targetWindows": 0, "targetTokens": 0}
    with closing(NeuralConversationLedger(tmp_path / "alias.sqlite3", "joined")) as ledger:
        owner.brains["joined"].conversation = ledger
        ledger.append("trace", [{"id": trace, "kind": "connected-mini-file-jsonl-ingestion",
                                "created_at": "2030-01-02T03:04:05.000Z", "attention_epoch": 1, "jsonlIngestion": receipt}])
        result = Worker.ingest(owner, wire, None)
        assert result["parserAlias"] == alias and "preparedPlugin" not in result
        assert result["source"]["content_hash"] == content and fenced == [content]
        with pytest.raises(RpcFault, match="alias.*binding"):
            Worker.ingest(owner, {**wire, "parserAlias": {**alias, "parserBindingSha256": digest("different")}}, None)


def test_reviewed_audio_mime_uses_the_existing_held_codec_with_no_filename_spoof(tmp_path):
    from omni_core.mini_connected_stock_media import stock_media_profile, _verified_stock_source

    path = tmp_path.resolve() / "song.custom"
    contents = b"fLaC verified source"
    path.write_bytes(contents)
    pkg = digest("audio alias package")
    binding = {"pluginId": "example.lessons", "formatId": "song", "contentSha256": pkg, "parserFormat": "audio",
               "instanceRevision": 5, "catalogRevision": 8, "inputMediaType": "audio/flac"}
    alias = {"binding": binding, "parserBindingSha256": digest("\0".join((
        "omni-plugin-parser-binding-v2", "example.lessons", pkg, "song", "audio", "audio/flac")))}
    brain = SimpleNamespace(resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext()))
    assert stock_media_profile("audio", path, path.name, parser_alias=alias) == "stock-audio-v1"
    with _verified_stock_source(brain, path, "audio", digest(contents), lambda: None, parser_alias=alias) as held:
        args, options = held.ffmpeg_input()
        assert args[args.index("-format_whitelist") + 1] == "flac"
        assert str(path) not in args and options["stdin"].read() == contents
    with pytest.raises(ValueError, match="original.*extension"):
        stock_media_profile("audio", path, path.name)


def test_stock_audio_alias_does_not_reopen_a_path_ending_in_wav(tmp_path, monkeypatch):
    import soundfile
    import wave
    from omni_core.brain import AdaptiveBrain
    from omni_core.mini_connected_stock_media import _verified_stock_source

    path = tmp_path.resolve() / "song.wav"
    data = b"fLaC verified source"
    path.write_bytes(data)
    pkg = digest("audio package")
    alias = {"binding": {"pluginId": "example.lessons", "formatId": "song", "contentSha256": pkg, "parserFormat": "audio",
                          "instanceRevision": 5, "catalogRevision": 8, "inputMediaType": "audio/flac"},
             "parserBindingSha256": digest("\0".join(("omni-plugin-parser-binding-v2", "example.lessons", pkg, "song", "audio", "audio/flac")))}
    brain = SimpleNamespace(config=SimpleNamespace(audio_samples=32),
                            resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext()))
    class ReachedHeldDecoder(BaseException):
        pass
    with _verified_stock_source(brain, path, "audio", digest(data), lambda: None, parser_alias=alias) as held:
        monkeypatch.setattr(wave, "open", lambda *_: pytest.fail("stock audio reopened the WAV pathname"))
        def decode(file, mode):
            assert file is held.file and mode == "r"
            raise ReachedHeldDecoder()
        monkeypatch.setattr(soundfile, "SoundFile", decode)
        with pytest.raises(ReachedHeldDecoder):
            next(AdaptiveBrain._iter_audio_windows(brain, str(path), _stock_input=held))
