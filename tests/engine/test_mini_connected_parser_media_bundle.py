from contextlib import closing, nullcontext
from hashlib import sha256
import json
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from omni_core import unlearning_fence
from omni_core import mini_connected_parser_media as native
from omni_core.conversation_ledger import NeuralConversationLedger
from worker import RpcFault, Worker


def digest(value):
    return sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


@pytest.fixture
def media_bundle(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    original = digest("original reviewed source")
    transaction = digest("\0".join(("omni-dataset-entry-v1", "reviewed-media", "0", "0", original, "encode")))
    stage = root / "datasets/plugin-runtime-media" / transaction
    stage.mkdir(parents=True)
    archive = stage / "media-assets.zip"
    assets = []
    with ZipFile(archive, "w") as bundle:
        for ordinal, (kind, mime, ext, contents) in enumerate([
            ("image", "image/png", "png", b"reviewed image fixture"),
            ("audio", "audio/flac", "flac", b"reviewed audio fixture"),
        ]):
            name = f"{ordinal:08d}.{ext}"
            member = "media/" + name
            (stage / name).write_bytes(contents)
            bundle.writestr(member, contents)
            assets.append({"ordinal": ordinal, "assetId": kind, "kind": kind, "mimeType": mime, "memberName": member,
                           "bytes": len(contents), "sha256": digest(contents)})
    types = ["image/png", "audio/flac"]
    counts = {"image": 1, "audio": 1, "video": 0}
    package, module = digest("plugin package"), digest("native media module")
    abi = "omni-runtime-record-stream-1"
    binding = digest("\0".join(("omni-plugin-parser-binding-v4", "example.media", package, "assets", "archive", "runtime-stream",
                               "decode", module, abi, "media-assets", *types)))
    blob = archive.read_bytes()
    evidence = {"parserBindingSha256": binding, "outputMediaTypes": types, "parserExecution": {
        "format": "omni-plugin-parser-execution", "version": 1, "complete": True,
        "pluginId": "example.media", "packageSha256": package, "formatId": "assets", "moduleId": "decode", "moduleSha256": module,
        "abi": abi, "sourceSha256": original, "sourceBytes": 24, "outputKind": "media-assets", "outputRecords": len(assets),
        "outputBytes": len(blob), "outputSha256": digest(blob), "outputAssets": len(assets),
        "assetManifestSha256": digest(canonical(assets)), "outputModalityCounts": counts,
    }}
    proof = []
    def publish(_worker, _brain, id, *, cancelled):
        assert not cancelled()
        proof.append(id)
    policy = SimpleNamespace(reserve_ram=lambda *_: nullcontext())
    mount = SimpleNamespace(root_sha256=digest("selected root"), retiring=False, require_checkpoint_authority=lambda *_: None,
                            commit_checkpoint=publish)
    brain = SimpleNamespace(brain_id="joined", _mini_connected_mount=mount, resource_policy=policy, _attention_epoch=lambda: 1)
    worker = SimpleNamespace(brains={"joined": brain}, cancelled_jobs=set(), _brain_id=Worker._brain_id,
                             _get=lambda *_args, **_flags: brain, _request_cancel_check=lambda _: lambda: False, _cooperative_cancel=Event())
    mount.request = SimpleNamespace(worker=worker)
    monkeypatch.setattr(unlearning_fence, "reject_source", lambda *_, **__: None)
    wire = {"brainId": "joined", "storagePath": str(root), "path": str(archive), "name": "source.bundle", "kind": "archive",
            "policy": "encode", "contentHash": original, "transactionKey": transaction, "idempotencyKey": transaction,
            "manifestId": "reviewed-media", "manifestHash": digest("manifest"), "entryIndex": 0, "epoch": 0, "allowReplay": False,
            "committedSqliteSnapshot": False, "preparedMedia": evidence, "mediaAssets": assets}
    with closing(NeuralConversationLedger(root / "conversation.sqlite3", "joined")) as ledger:
        brain.conversation = ledger
        yield worker, brain, wire, stage, proof


def test_parser_media_publication_seals_the_original_bundle_only_after_all_asset_updates(media_bundle, monkeypatch):
    worker, _, wire, _, commits = media_bundle
    calls = verify_asset_steps(monkeypatch, wire, commits)
    result = Worker.ingest(worker, wire, None)
    assert commits == [result["source"]["id"]]
    assert result["source"]["content_hash"] == wire["contentHash"] and result["source"]["parameter_update_steps"] == 4
    assert result["coverage"]["processedRecords"] == 2 and result["coverage"]["processedBytes"] == 24
    assert Worker.ingest(worker, wire, None)["idempotentCompletion"] is True
    assert len(commits) == 1 and calls == ["image", "audio"]


def test_parser_media_refuses_a_replaced_staged_asset_before_any_checkpoint(media_bundle):
    worker, brain, wire, stage, commits = media_bundle
    (stage / "00000001.flac").write_bytes(b"tampered asset contents")
    with pytest.raises(RpcFault, match="media.*(member|asset).*exact"):
        Worker.ingest(worker, wire, None)
    assert not commits and not brain._mini_connected_mount.retiring


def test_parser_media_cancelled_after_first_asset_retires_without_publishing(media_bundle, monkeypatch):
    worker, brain, wire, _, commits = media_bundle
    calls = verify_asset_steps(monkeypatch, wire, commits, stop_kind="audio")
    with pytest.raises(RpcFault, match="fixture cancelled"):
        Worker.ingest(worker, wire, None)
    assert calls == ["image", "audio"]
    assert not commits and brain._mini_connected_mount.retiring


def verify_asset_steps(monkeypatch, wire, commits, stop_kind=None):
    """Only the expensive neural optimizer changes are substituted in the archive fixtures."""
    calls = []
    def child(kind):
        def encode(w, b, path, *, source_name, content_sha256, transaction_key, cancelled, _batch_publish):
            assert not cancelled() and commits == []
            calls.append(kind)
            if kind == stop_kind:
                raise InterruptedError("fixture cancelled")
            out = next(asset for asset in wire["mediaAssets"] if asset["kind"] == kind)
            assert digest(path.read_bytes()) == content_sha256 == out["sha256"]
            profile = "still-image-v1" if kind == "image" else "stock-audio-v1"
            trace_id = digest("\0".join(("joined", transaction_key, profile)))
            _batch_publish(w, b, trace_id, cancelled=lambda: False)
            return {"transactionKey": transaction_key, "committed": True, "source": {"id": trace_id, "kind": kind,
                    "content_hash": content_sha256, "modality_trained": True, "parameter_checksum_changed": True,
                    "parameter_update_steps": 1 if kind == "image" else 3}}
        return encode, "still-image-v1" if kind == "image" else "stock-audio-v1"
    monkeypatch.setattr(native, "_encoder", lambda asset, path: child(asset["kind"]))
    return calls
