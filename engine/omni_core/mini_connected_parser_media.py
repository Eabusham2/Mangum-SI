"""One original parser-owned media archive, one selected Connected Mini Root."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import struct
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

from .mini_connected_layout import is_mini_connected_digest
from .ultra_whole_brain_catalog import _identity

_ABI = "omni-runtime-record-stream-1"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_MIME = re.compile(r"[a-z0-9!#$&^_.+\-]+/[a-z0-9!#$&^_.+\-]+")
_KIND = "connected-mini-parser-media-ingestion"
_SUFFIX = "plugin-media-archive-v1"
_KINDS = ("image", "audio", "video")
_TYPES = {"image/png": ("image", "png"), "image/jpeg": ("image", "jpg"), "image/gif": ("image", "gif"),
          "image/webp": ("image", "webp"), "audio/wav": ("audio", "wav"), "audio/x-wav": ("audio", "wav"),
          "audio/flac": ("audio", "flac"), "audio/mpeg": ("audio", "mp3"), "video/mp4": ("video", "mp4"),
          "video/quicktime": ("video", "mov"), "video/webm": ("video", "webm")}
_BLOCK = 65536


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value < (1 << 53)


def _digest(*parts):
    return sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _json_digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _evidence(value, original, assets):
    message = "Connected Mini parser media needs exact reviewed bundle and ordered asset evidence"
    if type(value) is not dict or value.keys() != {"parserBindingSha256", "parserExecution", "outputMediaTypes"}:
        raise ValueError(message)
    run, types = value["parserExecution"], value["outputMediaTypes"]
    fields = {"abi", "assetManifestSha256", "complete", "format", "formatId", "moduleId", "moduleSha256", "outputAssets",
              "outputBytes", "outputKind", "outputModalityCounts", "outputRecords", "outputSha256", "packageSha256", "pluginId",
              "sourceBytes", "sourceSha256", "version"}
    if type(run) is not dict or run.keys() not in (fields, fields | {"inputMediaType"}):
        raise ValueError(message)
    mime, counts = run.get("inputMediaType"), run["outputModalityCounts"]
    if (run["format"] != "omni-plugin-parser-execution" or type(run["version"]) is not int or run["version"] != 1
            or run["complete"] is not True or run["abi"] != _ABI or run["outputKind"] != "media-assets"
            or "inputMediaType" in run and (type(mime) is not str or len(mime) > 255 or not _MIME.fullmatch(mime))
            or any(type(run[key]) is not str or not _ID.fullmatch(run[key]) for key in ("pluginId", "formatId", "moduleId"))
            or any(not is_mini_connected_digest(run[key]) for key in ("packageSha256", "moduleSha256", "sourceSha256",
                                                                     "assetManifestSha256", "outputSha256"))
            or run["sourceSha256"] != original or not _integer(run["sourceBytes"]) or not _integer(run["outputBytes"], 1)
            or not _integer(run["outputAssets"], 1) or type(run["outputRecords"]) is not int or run["outputRecords"] != run["outputAssets"]
            or type(types) is not list or not 1 <= len(types) <= len(_TYPES)
            or any(type(key) is not str or key not in _TYPES for key in types) or len(set(types)) != len(types)
            or type(counts) is not dict or counts.keys() != set(_KINDS) or not all(_integer(count) for count in counts.values())
            or type(assets) is not list or len(assets) != run["outputAssets"]):
        raise ValueError(message)
    expected = _digest("omni-plugin-parser-binding-v4", run["pluginId"], run["packageSha256"], run["formatId"], "archive",
                       *((mime,) if mime else ()), "runtime-stream", run["moduleId"], run["moduleSha256"], _ABI, "media-assets", *types)
    if value["parserBindingSha256"] != expected:
        raise ValueError(message)
    observed, ids = dict.fromkeys(_KINDS, 0), set()
    for ordinal, asset in enumerate(assets):
        if (type(asset) is not dict or asset.keys() != {"assetId", "bytes", "kind", "memberName", "mimeType", "ordinal", "sha256"}
                or type(asset["assetId"]) is not str or not _ID.fullmatch(asset["assetId"]) or asset["assetId"] in ids
                or type(asset["ordinal"]) is not int or asset["ordinal"] != ordinal or not _integer(asset["bytes"], 1)
                or not is_mini_connected_digest(asset["sha256"]) or asset["mimeType"] not in types):
            raise ValueError(message)
        kind, extension = _TYPES[asset["mimeType"]]
        if asset["memberName"] != f"media/{ordinal:08d}.{extension}" or asset["kind"] != kind:
            raise ValueError(message)
        ids.add(asset["assetId"])
        observed[kind] += 1
    if observed != counts or _json_digest(assets) != run["assetManifestSha256"]:
        raise ValueError(message)
    return run


def _stamp(path, label):
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve(strict=True) != path:
            raise ValueError(label)
        return _identity(info)
    except OSError as error:
        raise ValueError(label) from error


@contextmanager
def _owned_file(path, label):
    original = _stamp(path, label)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    except OSError as error:
        raise ValueError(label) from error
    with os.fdopen(fd, "rb") as file:
        def current():
            if _stamp(path, label) != original or _identity(os.fstat(file.fileno())) != original:
                raise ValueError(label)
        current()
        yield file, original, current
        current()


def _verify_bytes(file, length, digest, check, label):
    observed, count = sha256(), 0
    while True:
        check()
        block = file.read(_BLOCK)
        if not block:
            break
        count += len(block)
        if count > length:
            raise ValueError(label)
        observed.update(block)
    if count != length or observed.hexdigest() != digest:
        raise ValueError(label)


def _zip_directory(file, bytes_, assets):
    # The reviewed writer uses no ZIP comment. Price and bound the directory
    # before ZipFile materializes any member or metadata (including ZIP64).
    if bytes_ < 22:
        raise ValueError("Connected Mini parser media ZIP has no exact directory")
    file.seek(bytes_ - 22)
    sig, disk, origin, current, total, size, offset, comment = struct.unpack("<4s4H2IH", file.read(22))
    end = bytes_ - 22
    if sig != b"PK\x05\x06" or disk or origin or comment or current != total:
        raise ValueError("Connected Mini parser media ZIP has no exact single-disk directory")
    if total == 0xFFFF or size == 0xFFFFFFFF or offset == 0xFFFFFFFF:
        if end < 76:
            raise ValueError("Connected Mini parser media ZIP64 metadata is truncated")
        file.seek(end - 20)
        sig, disk, zip64, disks = struct.unpack("<4sIQI", file.read(20))
        if sig != b"PK\x06\x07" or disk or disks != 1 or zip64 != end - 76:
            raise ValueError("Connected Mini parser media ZIP64 directory is not exact")
        file.seek(zip64)
        sig, body, _, _, disk, origin, current, total, size, offset = struct.unpack("<4sQ2H2I4Q", file.read(56))
        if sig != b"PK\x06\x06" or body != 44 or disk or origin or current != total:
            raise ValueError("Connected Mini parser media ZIP64 directory is invalid")
        end = zip64
    if total != len(assets) or not 46 * total <= size <= 256 * total or offset + size != end:
        raise ValueError("Connected Mini parser media ZIP exceeds its exact admitted member directory")
    file.seek(0)


def _encoder(asset, path):
    kind = asset["kind"]
    if kind == "image":
        from .mini_connected_file_media import ingest_mini_connected_image
        return ingest_mini_connected_image, "still-image-v1"
    if kind == "audio":
        from .mini_connected_file_audio import ingest_mini_connected_audio, mini_connected_audio_profile
        return ingest_mini_connected_audio, mini_connected_audio_profile(path, path.name)
    from .mini_connected_file_video import ingest_mini_connected_video, mini_connected_video_profile
    return ingest_mini_connected_video, mini_connected_video_profile(path, path.name)


def _trace_id(brain_id, transaction):
    return _digest(brain_id, transaction, _SUFFIX)


def _stored(brain, key, name, original, evidence):
    trace = _trace_id(brain.brain_id, key)
    row = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key = ?",
                                                ("trace:" + trace,)).fetchone()
    if row is None:
        return None
    if type(row[0]) is not int or not 0 < row[0] <= 8192:
        raise ValueError("Connected Mini selected parser media receipt exceeds its admitted metadata")
    current = brain.conversation.payload_by_id("trace", trace, learning=True)
    receipt = current.get("mediaIngestion") if type(current) is dict and current.get("kind") == _KIND and current.get("id") == trace else None
    run = evidence["parserExecution"]
    if (type(receipt) is not dict or receipt.keys() != {"transactionKey", "contentSha256", "sourceNameSha256", "preparedMedia",
            "records", "parameterSteps", "assetReceiptsSha256"} or receipt["transactionKey"] != key or receipt["contentSha256"] != original
            or receipt["sourceNameSha256"] != _digest(name) or receipt["preparedMedia"] != evidence
            or type(receipt["records"]) is not int or receipt["records"] != run["outputAssets"]
            or not _integer(receipt["parameterSteps"], receipt["records"]) or not is_mini_connected_digest(receipt["assetReceiptsSha256"])):
        raise ValueError("Connected Mini selected parser media receipt differs from its exact original transaction")
    return receipt


def _response(brain, mount, trace, receipt, *, retry):
    run = receipt["preparedMedia"]["parserExecution"]
    records = receipt["records"]
    return {"format": "omni-mini-connected-parser-media", "formatVersion": 1, "committed": True, "brainId": brain.brain_id,
            "transactionKey": receipt["transactionKey"], "idempotentCompletion": retry, "selectedRootSha256": mount.root_sha256,
            "mediaIngestion": receipt, "coverage": {"processedRecords": records, "processedBytes": run["sourceBytes"],
                 "modalityCounts": run["outputModalityCounts"], "complete": True},
            "source": {"id": trace, "content_hash": receipt["contentSha256"], "kind": "archive", "policy": "encode",
                       "parameter_update_steps": receipt["parameterSteps"], "parameter_checksum_changed": True, "raw_text_retained": False}}


def ingest_mini_connected_parser_media(worker, brain, params, cancelled):
    from .brain import _iso_now
    from .unlearning_fence import reject_source

    required = {"brainId", "storagePath", "path", "name", "kind", "policy", "contentHash", "transactionKey", "idempotencyKey",
                "manifestId", "manifestHash", "entryIndex", "epoch", "allowReplay", "committedSqliteSnapshot", "preparedMedia", "mediaAssets"}
    storage, key, original, name = (params.get(key) for key in ("storagePath", "transactionKey", "contentHash", "name"))
    epoch, index, manifest, run_id = (params.get(key) for key in ("epoch", "entryIndex", "manifestId", "runId"))
    if (not required <= params.keys() or params.keys() - required - {"jobId", "runId", "previousEpochTransactionKey"}
            or params["brainId"] != brain.brain_id or params["kind"] != "archive" or params["policy"] != "encode"
            or params["allowReplay"] is not False or params["committedSqliteSnapshot"] is not False or params["idempotencyKey"] != key
            or not all(is_mini_connected_digest(value) for value in (key, original, params["manifestHash"]))
            or not _integer(epoch) or not _integer(index) or not isinstance(manifest, str) or not _ID.fullmatch(manifest)
            or ("runId" in params and (type(run_id) is not str or not _ID.fullmatch(run_id)))
            or (epoch > 0) != ("previousEpochTransactionKey" in params)
            or type(storage) is not str or "\0" in storage or not Path(storage).is_absolute()
            or type(name) is not str or not 0 < len(name.encode("utf-8")) <= 1024 or name.strip() != name or "\0" in name):
        raise ValueError("Connected Mini parser media requires the exact original manifest and dataset pass")
    prefix = ("omni-dataset-entry-v2", run_id) if run_id else ("omni-dataset-entry-v1",)
    def pass_key(number):
        return _digest(*prefix, manifest, str(index), str(number), original, "encode")
    if key != pass_key(epoch) or epoch and params["previousEpochTransactionKey"] != pass_key(epoch - 1):
        raise ValueError("Connected Mini parser media cannot substitute a different dataset pass")
    stage = Path(storage) / "datasets" / "plugin-runtime-media" / key
    archive = stage / "media-assets.zip"
    if params["path"] != str(archive):
        raise ValueError("Connected Mini parser media requires its original transaction-owned ZIP")
    evidence, assets = params["preparedMedia"], params["mediaAssets"]
    mount, trace = brain._mini_connected_mount, _trace_id(brain.brain_id, key)
    mount.require_checkpoint_authority(worker, brain, trace)

    def check():
        if cancelled() or worker._cooperative_cancel.is_set():
            raise InterruptedError("Connected Mini parser media cancelled before archive Root publication")

    if type(assets) is not list:
        raise ValueError("Connected Mini parser media needs exact reviewed ordered assets")
    with brain.resource_policy.reserve_ram(8 * _BLOCK + 8192 * len(assets), "Connected Mini parser media exact receipt and ZIP windows"):
        run = _evidence(evidence, original, assets)
        reject_source(brain, logical_ids=(trace,), hashes=(original, run["outputSha256"]))
        if epoch and not _stored(brain, pass_key(epoch - 1), name, original, evidence):
            raise ValueError("Connected Mini parser media repeat needs the exact selected previous archive pass")
        zip_error = "Connected Mini parser media ZIP does not match its exact reviewed output"
        with _owned_file(archive, zip_error) as (file, _, require_bundle):
            _verify_bytes(file, run["outputBytes"], run["outputSha256"], check, zip_error)
            require_bundle()
            _zip_directory(file, run["outputBytes"], assets)
            selected = []
            try:
                with ZipFile(file) as bundled:
                    infos = bundled.infolist()
                    if bundled.comment or len(infos) != len(assets):
                        raise ValueError(zip_error)
                    for info, asset in zip(infos, assets, strict=True):
                        reject_source(brain, hashes=(asset["sha256"],))
                        error = "Connected Mini parser media member or staged asset is not an exact reviewed copy"
                        if (info.filename != asset["memberName"] or info.file_size != asset["bytes"] or info.flag_bits & 1
                                or info.compress_type not in (ZIP_STORED, ZIP_DEFLATED)):
                            raise ValueError(error)
                        with bundled.open(info) as member:
                            _verify_bytes(member, asset["bytes"], asset["sha256"], check, error)
                        path = stage / Path(asset["memberName"]).name
                        with _owned_file(path, error) as (owned, stamp, current):
                            _verify_bytes(owned, asset["bytes"], asset["sha256"], check, error)
                            current()
                        selected.append((asset, path, stamp, error))
            except (BadZipFile, OSError, struct.error) as error:
                raise ValueError(zip_error) from error
            prior = _stored(brain, key, name, original, evidence)
            if prior is not None:
                return _response(brain, mount, trace, prior, retry=True)

            def require_all():
                check()
                require_bundle()
                for _, path, stamp, error in selected:
                    if _stamp(path, error) != stamp:
                        raise ValueError(error)

            summaries, steps = [], 0
            started = False
            try:
                for asset, path, stamp, error in selected:
                    check()
                    require_bundle()
                    if _stamp(path, error) != stamp:
                        raise ValueError(error)
                    encode, suffix = _encoder(asset, path)
                    child = _digest("omni-mini-parser-media-member-v1", key, str(asset["ordinal"]), asset["sha256"])
                    child_trace = _digest(brain.brain_id, child, suffix)
                    ready = False
                    def defer(candidate, owner, operation, *, cancelled):
                        nonlocal ready
                        if ready or candidate is not worker or owner is not brain or operation != child_trace or cancelled():
                            raise ValueError("Connected Mini parser media child lost its original private checkpoint boundary")
                        ready = True

                    started = True
                    result = encode(worker, brain, path, source_name=path.name, content_sha256=asset["sha256"], transaction_key=child,
                                    cancelled=cancelled, _batch_publish=defer)
                    source = result.get("source", {})
                    count = source.get("parameter_update_steps")
                    if (not ready or result.get("committed") is not True or result.get("transactionKey") != child
                            or source.get("id") != child_trace or source.get("content_hash") != asset["sha256"] or source.get("kind") != asset["kind"]
                            or source.get("modality_trained") is not True or source.get("parameter_checksum_changed") is not True
                            or not _integer(count, 1) or not _integer(steps + count, 1)):
                        raise ValueError("Connected Mini parser media child did not confirm its exact native update")
                    steps += count
                    summaries.append({"ordinal": asset["ordinal"], "traceId": child_trace, "parameterSteps": count})
                require_all()
                receipt = {"transactionKey": key, "contentSha256": original, "sourceNameSha256": _digest(name),
                           "preparedMedia": evidence, "records": len(summaries), "parameterSteps": steps,
                           "assetReceiptsSha256": _json_digest(summaries)}
                brain.conversation.append("trace", [{"id": trace, "kind": _KIND, "created_at": _iso_now(),
                    "attention_epoch": brain._attention_epoch(), "mediaIngestion": receipt}])
                def checkpoint_cancelled():
                    require_all()
                    return False
                mount.commit_checkpoint(worker, brain, trace, cancelled=checkpoint_cancelled)
            except BaseException:
                if started:
                    mount.retiring = True
                raise
            return _response(brain, mount, trace, receipt, retry=False)
