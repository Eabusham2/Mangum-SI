"""Verified PCM WAV and stock audio Encode on the original connected Mini owners."""
from contextlib import contextmanager
from hashlib import sha256
import math
import os
from pathlib import Path
import stat
import struct

import torch
from torch.nn import functional as F

from .mini_connected_file_lifecycle import RECORD_IMPORTANCE, record_lifecycle_admission, settle_file_media_lifecycle
from .mini_connected_file_media import _codec_digests, _file_media_saved_activations, _file_media_trial
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_learning import _mounted_graph
from .mini_dialogue_learning import _stage_gradients
from .ultra_whole_brain_catalog import _identity, _owned_fd


_FORMAT = "omni-mini-connected-file-audio"
_KIND = "connected-mini-file-audio-ingestion"
_PCM = (b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data")
_HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")
_WINDOW = 65536


@contextmanager
def _verified_pcm(path, expected, policy, check, *, native_alias=False):
    local = Path(path)
    info = local.lstat()
    if (not local.is_absolute() or not native_alias and local.suffix.lower() != ".wav" or local.resolve(strict=True) != local
            or not stat.S_ISREG(info.st_mode)):
        raise ValueError("Connected Mini audio requires an original unlinked local PCM WAV")
    stamp = _identity(info)
    with _owned_fd(local.parent, local.name, info.st_size) as fd, os.fdopen(os.dup(fd), "rb", buffering=0) as file:
        def require_source():
            if _identity(os.fstat(fd)) != stamp or _identity(local.lstat()) != stamp or local.resolve(strict=True) != local:
                raise ValueError("Connected Mini WAV source identity changed before Root publication")

        require_source()
        with policy.reserve_ram(2 * _WINDOW + 4096, "Connected Mini exact PCM WAV source hash"):
            header = file.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise ValueError("Connected Mini audio requires a canonical PCM16 mono 16000 Hz WAV")
            marker, riff, *fields, payload = _HEADER.unpack(header)
            if (marker != b"RIFF" or tuple(fields) != _PCM or riff + 8 != info.st_size
                    or info.st_size != _HEADER.size + payload or not payload or payload % 2):
                raise ValueError("Connected Mini audio requires one canonical PCM16 mono 16000 Hz WAV with exact data extent")
            digest = sha256(header)
            for block in iter(lambda: file.read(_WINDOW), b""):
                check()
                digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError("Connected Mini WAV bytes do not match the declared source identity")
        require_source()
        file.seek(_HEADER.size)
        yield file, info.st_size, payload // 2, require_source
        require_source()


def _learn_window(brain, mount, hosts, target, idea, seed, boundary):
    from .modalities import IMAGINATION_MODALITIES

    hub, working = brain.modalities, brain.working_attention_pager
    rate, clip = float(brain.config.learning_rate), float(brain.config.grad_clip)
    if not all(math.isfinite(value) and value > 0 for value in (rate, clip)):
        raise ValueError("Connected Mini audio needs a finite native learning rate and clip")
    with torch.inference_mode(False), torch.enable_grad(), _file_media_trial(brain, hosts, mount.checkpoint.links, seed, "audio") as (updates, owners):
        before = _codec_digests(owners)
        with working.activate(), _file_media_saved_activations(working, "audio"):
            # Stock file-audio objective: native residual-VQ/waveform loss,
            # paired idea alignment, and the same imagination class logits.
            output = hub.audio(target, idea)
            embedding = output["embedding"]
            route = torch.full((1,), IMAGINATION_MODALITIES.index("audio"), dtype=torch.long, device="cpu")
            loss = output["loss"] + .2 * (1 - F.cosine_similarity(embedding, F.normalize(idea, dim=-1)).mean()) \
                + .08 * F.cross_entropy(hub.imagination_logits(embedding.detach()), route)
            measured = float(loss.detach())
            if not math.isfinite(measured) or measured <= 0:
                raise RuntimeError("Connected Mini audio produced an invalid native loss")
            loss.backward()
        boundary()
        _stage_gradients(updates, rate, clip)
        boundary()
    boundary()
    if any(left == right for left, right in zip(before, _codec_digests(owners), strict=True)):
        raise RuntimeError("Connected Mini audio did not change each original codec's learned factors")
    return measured, embedding.detach()


def _assembly_id(content, suffix):
    digest = sha256(f"sensory:audio:{content}:{suffix}".encode("ascii")).hexdigest()
    return sha256(("assembly:" + digest).encode("ascii")).hexdigest()[:24]


@torch.no_grad()
def _record_windows(brain, mount, hosts, file, count, geometry, content, label, trace_id, boundary):
    window, windows = geometry["windowSize"], geometry["windows"]
    idea = brain._media_idea(label).contiguous()
    regions = tuple(brain.decoder.regions)
    sums = [torch.zeros(region.config.vsa_dim, dtype=torch.float32, device="cpu") for region in regions]
    children = [[] for _ in regions]
    processed, loss_sum = 0, 0.
    for index in range(1, windows + 1):
        boundary()
        wanted = min(window, count - processed)
        with brain.resource_policy.reserve_ram(_WINDOW + 64 * window, "Connected Mini decoded PCM WAV window"):
            raw = file.read(wanted * 2)
            if len(raw) != wanted * 2:
                raise ValueError("Connected Mini PCM WAV stopped before its exact sample window")
            target, actual = brain._bounded_audio_target(brain._pcm_mono_values(raw, 2, 1))
            if actual != wanted:
                raise ValueError("Connected Mini PCM WAV changed its decoded sample count")
            seed = sha256(f"{trace_id}:{content}:{index}".encode("ascii")).digest()
            loss, embedding = _learn_window(brain, mount, hosts, target, idea, seed, boundary)
            for region, host, part, total, local in zip(regions, hosts, embedding.split(brain.decoder.widths, -1), sums, children, strict=True):
                boundary()
                vector = region.memory_bridge.transpose_projection(part)[0]
                if not bool(torch.isfinite(vector).all()) or float(vector.norm()) <= 1e-8:
                    raise ValueError("Connected Mini WAV produced no original regional sensory signal")
                cue = F.normalize(vector, dim=0)
                row = host.memory.learn_vector(cue, fingerprint=f"{content}:window:{index}", kind="audio",
                    source="media", source_label=label, importance=.72)
                local.append(str(row["assembly_id"]))
                total.add_(cue)
        processed += actual
        loss_sum += loss
    if processed != count or file.read(1) or not math.isfinite(loss_sum):
        raise ValueError("Connected Mini PCM WAV did not cover its exact source extent")

    result, admitted = [], []
    for region, host, total, local in zip(regions, hosts, sums, children, strict=True):
        boundary()
        row = host.memory.learn_vector(total / windows, fingerprint=f"{content}:record", kind="audio",
            source="media", source_label=label, child_ids=local, importance=RECORD_IMPORTANCE)
        identity = region.identity.region_id
        effect = record_lifecycle_admission(region, row)
        admitted.append(effect)
        result.append({"regionId": identity, "windowAssemblyIds": [identity + "/" + child for child in local],
                       "wholeRecordAssemblyId": effect["assembly_id"]})
    return loss_sum / windows, result, tuple(admitted)


def _completed_audio(brain, trace_id, content, name_sha, transaction, geometry, receipt_budget, parser_alias=None):
    row = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        ("trace:" + trace_id,)).fetchone()
    if row is None:
        return None
    if type(row[0]) is not int or not 0 < row[0] <= receipt_budget:
        raise ValueError("Connected Mini WAV completion exceeds its exact selected receipt extent")
    with brain.resource_policy.reserve_ram(_WINDOW + 8 * row[0], "Connected Mini selected WAV completion read"):
        trace = brain.conversation.payload_by_id("trace", trace_id)
        receipt = trace.get("audioIngestion") if trace is not None else None
        if (trace is None or trace.get("kind") != _KIND or type(receipt) is not dict
                or set(receipt) != {"transactionKey", "contentSha256", "sourceNameSha256", "loss", "regions", *geometry,
                                    *(("parserAlias",) if parser_alias is not None else ())}
                or receipt.get("parserAlias") != parser_alias
                or (receipt["transactionKey"], receipt["contentSha256"], receipt["sourceNameSha256"]) != (transaction, content, name_sha)
                or any(type(receipt[key]) is not int or receipt[key] != value for key, value in geometry.items())
                or type(receipt["loss"]) is not float or not math.isfinite(receipt["loss"]) or receipt["loss"] <= 0
                or type(receipt["regions"]) is not list or len(receipt["regions"]) != len(brain.decoder.regions)):
            raise ValueError("Connected Mini WAV transaction conflicts with its original completed source coverage")
        for region, record in zip(brain.decoder.regions, receipt["regions"], strict=True):
            ident = region.identity.region_id
            local = [_assembly_id(content, f"window:{i}") for i in range(1, geometry["windows"] + 1)]
            ids = [ident + "/" + child for child in local]
            whole = ident + "/" + _assembly_id(content, "record")
            if record != {"regionId": ident, "windowAssemblyIds": ids, "wholeRecordAssemblyId": whole}:
                raise ValueError("Connected Mini WAV completion lost its original source-bound regional assemblies")
            for identifier in (*ids, whole):
                with brain.memory._owned_chat_assembly(identifier) as (owner, assembly):
                    if (owner != ident or assembly.get("kind") != "audio" or assembly.get("source") != "media"
                            or assembly.get("child_assembly_ids") != (local if identifier == whole else [])):
                        raise ValueError("Connected Mini WAV completion cannot borrow another sensory record")
    return receipt


def _response(brain, mount, trace_id, content, source_bytes, receipt, *, retry):
    regions, windows = receipt["regions"], receipt["windows"]
    coverage = {"discoveredFiles": 1, "completedFiles": 1, "processedFiles": 1, "rejectedFiles": 0,
                "discoveredRecords": 1, "processedRecords": 1, "rejectedRecords": 0, "processedBytes": source_bytes,
                "errorCount": 0, "errors": [], "complete": True}
    media = {"unit": "samples", **{key: receipt[key] for key in ("windowSize", "windows", "processedSamples", "tailSamples", "sampleRate")},
             "discoveredUnits": receipt["processedSamples"], "processedUnits": receipt["processedSamples"], "tailUnits": receipt["tailSamples"],
             "sensoryAssemblies": (windows + 1) * len(regions), "complete": True}
    profile = receipt.get("profile")
    if profile is not None:
        media.update(profile=profile, sourceBytes=source_bytes, decoderEof=receipt["decoderEof"])
    modality = {"records": 1, "trainedRecords": 1, "failedRecords": 0, **media}
    return {"format": _FORMAT, "formatVersion": 1, "brainId": brain.brain_id, "committed": True,
            **({"profile": profile} if profile is not None else {}),
            **({"parserAlias": receipt["parserAlias"]} if "parserAlias" in receipt else {}),
            "transactionKey": receipt["transactionKey"], "idempotentCompletion": retry, "duplicate": retry,
            "selectedRootSha256": mount.root_sha256, "modalityLoss": receipt["loss"],
            "source": {"id": trace_id, "kind": "audio", "policy": "encode", "content_hash": content, "modality_trained": True,
                       "parameter_update_steps": windows, "parameter_checksum_changed": True, "coverage": coverage,
                       "media_coverage": {**modality, "byModality": {"audio": modality}}},
            "coverage": coverage, "mediaCoverage": media, "regionalAssemblies": regions}


def mini_connected_audio_profile(path, source_name=None, *, parser_alias=None):
    from .mini_connected_stock_media import stock_media_profile
    return stock_media_profile("audio", path, source_name, parser_alias=parser_alias)


def ingest_mini_connected_audio(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None,
                                _batch_publish=None, parser_alias=None):
    """Traverse one complete verified audio file and select one native Root."""
    from .brain import _iso_now
    from .unlearning_fence import reject_source

    mount, hosts = _mounted_graph(brain)
    if (worker is not mount.request.worker or not is_mini_connected_digest(content_sha256) or not is_mini_connected_digest(transaction_key)
            or type(source_name) is not str or not 0 < len(source_name.encode("utf-8")) <= 1024
            or source_name != source_name.strip() or "\0" in source_name or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini audio needs its exact owner, local source identity and transaction key")
    profile = mini_connected_audio_profile(path, source_name, parser_alias=parser_alias)
    trace_id = sha256((brain.brain_id + "\0" + transaction_key + "\0" + profile).encode()).hexdigest()
    mount.require_checkpoint_authority(worker, brain, trace_id)
    reject_source(brain, hashes=(content_sha256,), logical_ids=("trace:" + trace_id,))
    name_sha = sha256(source_name.encode()).hexdigest()
    working, window = brain.working_attention_pager, brain.config.audio_samples
    if type(window) is not int or window < 4 or window % 4:
        raise ValueError("Connected Mini audio lost its exact native PCM window geometry")
    if any(region.modalities is not host.forest.modalities or not region.config.audio_enabled
           for region, host in zip(brain.decoder.regions, hosts, strict=True)):
        raise ValueError("Connected Mini audio requires each original enabled audio codec")

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    def check():
        if stopped():
            raise InterruptedError("Connected Mini audio learning stopped before Root publication")
        brain._check_neural_learning_boundary("connected-mini-pcm-wav-source" if profile == "pcm-wav-v1" else "connected-mini-stock-audio-source")

    if profile == "stock-audio-v1":
        from .mini_connected_stock_media import ingest_stock_media
        return ingest_stock_media(worker, brain, mount, hosts, path, kind="audio", window=window, content=content_sha256,
            label=source_name, trace_id=trace_id, transaction=transaction_key, name_sha=name_sha, check=check, stopped=stopped,
            learn_window=_learn_window, assembly_id=_assembly_id, response=_response, _batch_publish=_batch_publish, parser_alias=parser_alias)

    with _verified_pcm(path, content_sha256, brain.resource_policy, check, native_alias=parser_alias is not None) as (file, size, samples, require_source):
        def boundary():
            check()
            require_source()

        def checkpoint_cancelled():
            if stopped():
                return True
            require_source()
            reject_source(brain, hashes=(content_sha256,), logical_ids=("trace:" + trace_id,))
            return False

        windows = (samples + window - 1) // window
        geometry = {"windowSize": window, "windows": windows, "processedSamples": samples, "tailSamples": samples % window, "sampleRate": 16000}
        receipt_budget = _WINDOW + 512 * windows * len(hosts) + 16 * brain.memory.dimensions
        if receipt_budget > working.device_tile_budget_bytes:
            working._pause("Connected Mini WAV receipt exceeds its selected CPU operation reservation",
                requiredFileMediaReceiptBytes=receipt_budget, selectedOperationTileBytes=working.device_tile_budget_bytes)
        with brain.resource_policy.reserve_ram(receipt_budget, "Connected Mini complete WAV receipt and regional cues"):
            prior = _completed_audio(brain, trace_id, content_sha256, name_sha, transaction_key, geometry, receipt_budget, parser_alias)
            if prior is not None:
                boundary()
                return _response(brain, mount, trace_id, content_sha256, size, prior, retry=True)
            boundary()
            try:
                loss, regions, admitted = _record_windows(brain, mount, hosts, file, samples, geometry, content_sha256, source_name, trace_id, boundary)
                settle_file_media_lifecycle(brain, admitted, loss, kind="audio", cancelled=checkpoint_cancelled)
                receipt = {"transactionKey": transaction_key, "contentSha256": content_sha256, "sourceNameSha256": name_sha,
                           "loss": loss, "regions": regions, **geometry}
                if parser_alias is not None:
                    receipt["parserAlias"] = parser_alias
                brain.conversation.append("trace", [{"id": trace_id, "kind": _KIND, "created_at": _iso_now(),
                    "attention_epoch": brain._attention_epoch(), "audioIngestion": receipt}])
                boundary()
                (_batch_publish or mount.commit_checkpoint)(worker, brain, trace_id, cancelled=checkpoint_cancelled)
            except BaseException:
                mount.retiring = True
                raise
            return _response(brain, mount, trace_id, content_sha256, size, receipt, retry=False)
