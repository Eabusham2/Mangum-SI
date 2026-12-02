"""Exact animated GIF and stock video Encode on the original format-9 graph."""
from contextlib import closing, contextmanager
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
from .ultra_whole_brain_catalog import _identity


_FORMAT = "omni-mini-connected-file-video"
_KIND = "connected-mini-file-video-ingestion"
_WINDOW = 65536


def _scan_gif_extent(file, size, check):
    """Census image descriptors, not pixels; Pillow owns all actual decoding."""
    file.seek(0)

    def take(count):
        data = file.read(count)
        if len(data) != count:
            raise ValueError("Connected Mini GIF ended before its exact container extent")
        return data

    def subblocks():
        count = 0
        while True:
            length = take(1)[0]
            if not length:
                return count
            take(length)
            count += 1
            if count % 256 == 0:
                check()

    if take(6) not in (b"GIF87a", b"GIF89a"):
        raise ValueError("Connected Mini video requires an original animated GIF")
    width, height, flags, _background, _aspect = struct.unpack("<HHBBB", take(7))
    if width == 0 or height == 0:
        raise ValueError("Connected Mini GIF has no actual canvas")
    global_table = bool(flags & 128)
    if global_table:
        take(3 * (2 << (flags & 7)))
    frames = 0
    while True:
        check()
        tag = take(1)
        if tag == b";":
            if file.tell() != size:
                raise ValueError("Connected Mini GIF has trailing data outside its exact container extent")
            if frames < 2:
                raise ValueError("Connected Mini video requires at least two real GIF frames")
            return width, height, frames
        if tag == b"!":
            extension = take(1)
            if extension == b"\xf9":
                if take(1) != b"\x04" or take(5)[-1] != 0:
                    raise ValueError("Connected Mini GIF has invalid frame control extent")
            elif extension in (b"\xfe", b"\xff"):
                subblocks()
            else:
                raise ValueError("Connected Mini GIF contains an unsupported rendering extension")
            continue
        if tag != b",":
            raise ValueError("Connected Mini GIF has an unknown frame block")
        left, top, box_width, box_height, packed = struct.unpack("<HHHHB", take(9))
        if (box_width == 0 or box_height == 0 or left + box_width > width or top + box_height > height
                or not (packed & 128 or global_table)):
            raise ValueError("Connected Mini GIF frame lies outside its original canvas or palette")
        if packed & 128:
            take(3 * (2 << (packed & 7)))
        if not 2 <= take(1)[0] <= 8 or not subblocks():
            raise ValueError("Connected Mini GIF frame has no complete coded data")
        frames += 1


@contextmanager
def _verified_gif(path, expected, policy, check, *, native_alias=False):
    local = Path(path)
    if not local.is_absolute() or not native_alias and local.suffix.lower() != ".gif" or local.resolve(strict=True) != local:
        raise ValueError("Connected Mini video requires its original unlinked local GIF")
    info = local.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Connected Mini video requires an original regular GIF file")
    identity = _identity(info)
    with os.fdopen(os.open(local, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as file:
        def require_source():
            if (_identity(os.fstat(file.fileno())) != identity or _identity(local.lstat()) != identity
                    or local.resolve(strict=True) != local):
                raise ValueError("Connected Mini GIF source identity changed before Root publication")

        require_source()
        with policy.reserve_ram(2 * _WINDOW + 8192, "Connected Mini exact GIF source and block census"):
            digest = sha256()
            for block in iter(lambda: file.read(_WINDOW), b""):
                check()
                digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError("Connected Mini GIF bytes do not match the declared source identity")
            width, height, frames = _scan_gif_extent(file, info.st_size, check)
        require_source()
        file.seek(0)
        yield file, info.st_size, width, height, frames, require_source


def _learn_window(brain, mount, hosts, target, idea, seed, boundary):
    from .modalities import IMAGINATION_MODALITIES

    hub, working = brain.modalities, brain.working_attention_pager
    rate, clip = float(brain.config.learning_rate), float(brain.config.grad_clip)
    if not all(math.isfinite(value) and value > 0 for value in (rate, clip)):
        raise ValueError("Connected Mini video needs a finite native learning rate and clip")
    with torch.inference_mode(False), torch.enable_grad(), _file_media_trial(brain, hosts, mount.checkpoint.links, seed, "video") as (updates, owners):
        before = _codec_digests(owners)
        with working.activate(), _file_media_saved_activations(working, "video"):
            # Same motion codec loss and selector supervision as file video.
            output = hub.video(target, idea)
            embedding = output["embedding"]
            route = torch.full((1,), IMAGINATION_MODALITIES.index("video"), dtype=torch.long, device="cpu")
            loss = output["loss"] + .2 * (1 - F.cosine_similarity(embedding, F.normalize(idea, dim=-1)).mean()) \
                + .08 * F.cross_entropy(hub.imagination_logits(embedding.detach()), route)
            measured = float(loss.detach())
            if not math.isfinite(measured) or measured <= 0:
                raise RuntimeError("Connected Mini video produced an invalid native loss")
            loss.backward()
        boundary()
        _stage_gradients(updates, rate, clip)
        boundary()
    boundary()
    if any(left == right for left, right in zip(before, _codec_digests(owners), strict=True)):
        raise RuntimeError("Connected Mini video did not change each original codec's learned factors")
    return measured, embedding.detach()


def _assembly_id(content, suffix):
    digest = sha256(f"sensory:video:{content}:{suffix}".encode("ascii")).hexdigest()
    return sha256(("assembly:" + digest).encode("ascii")).hexdigest()[:24]


@torch.no_grad()
def _record_windows(brain, mount, hosts, file, canvas, geometry, content, label, trace_id, boundary):
    from PIL import Image
    from .video_frame_preparation import pillow_video_windows

    idea = brain._media_idea(label).contiguous()
    regions = tuple(brain.decoder.regions)
    sums = [torch.zeros(region.config.vsa_dim, dtype=torch.float32, device="cpu") for region in regions]
    children = [[] for _ in regions]
    processed, windows, loss_sum = 0, 0, 0.
    with Image.open(file, formats=["GIF"]) as opened:
        if opened.format != "GIF" or opened.size != canvas:
            raise ValueError("Connected Mini GIF codec lost its checked canvas")
        with closing(pillow_video_windows(opened, side=brain.config.image_size, frames_per_window=geometry["windowSize"],
                policy=brain.resource_policy)) as stream:
            for frames in stream:
                boundary()
                windows += 1
                wanted = min(geometry["windowSize"], geometry["processedFrames"] - processed)
                target, actual = brain._video_window_tensor(frames)
                if wanted <= 0 or actual != wanted:
                    raise ValueError("Connected Mini GIF codec did not decode its exact real frame window")
                seed = sha256(f"{trace_id}:{content}:{windows}".encode("ascii")).digest()
                loss, embedding = _learn_window(brain, mount, hosts, target, idea, seed, boundary)
                for region, host, part, total, local in zip(regions, hosts, embedding.split(brain.decoder.widths, -1), sums, children, strict=True):
                    boundary()
                    vector = region.memory_bridge.transpose_projection(part)[0]
                    if not bool(torch.isfinite(vector).all()) or float(vector.norm()) <= 1e-8:
                        raise ValueError("Connected Mini GIF produced no original regional sensory signal")
                    cue = F.normalize(vector, dim=0)
                    row = host.memory.learn_vector(cue, fingerprint=f"{content}:window:{windows}", kind="video",
                        source="media", source_label=label, importance=.72)
                    local.append(str(row["assembly_id"]))
                    total.add_(cue)
                processed += actual  # Exclude the stock codec's final-frame padding.
                loss_sum += loss
                del target, frames
    if processed != geometry["processedFrames"] or windows != geometry["windows"] or not math.isfinite(loss_sum):
        raise ValueError("Connected Mini GIF did not cover its exact real frame count")

    result, admitted = [], []
    for region, host, total, local in zip(regions, hosts, sums, children, strict=True):
        boundary()
        row = host.memory.learn_vector(total / windows, fingerprint=f"{content}:record", kind="video",
            source="media", source_label=label, child_ids=local, importance=RECORD_IMPORTANCE)
        identity = region.identity.region_id
        effect = record_lifecycle_admission(region, row)
        admitted.append(effect)
        result.append({"regionId": identity, "windowAssemblyIds": [identity + "/" + child for child in local],
                       "wholeRecordAssemblyId": effect["assembly_id"]})
    return loss_sum / windows, result, tuple(admitted)


def _completed_video(brain, trace_id, content, name_sha, transaction, geometry, budget, parser_alias=None):
    row = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        ("trace:" + trace_id,)).fetchone()
    if row is None:
        return None
    if type(row[0]) is not int or not 0 < row[0] <= budget:
        raise ValueError("Connected Mini GIF completion exceeds its checked receipt extent")
    with brain.resource_policy.reserve_ram(_WINDOW + 8 * row[0], "Connected Mini selected GIF completion read"):
        trace = brain.conversation.payload_by_id("trace", trace_id)
        receipt = trace.get("videoIngestion") if trace is not None else None
        if (trace is None or trace.get("kind") != _KIND or type(receipt) is not dict
                or set(receipt) != {"transactionKey", "contentSha256", "sourceNameSha256", "loss", "regions", *geometry,
                                    *(("parserAlias",) if parser_alias is not None else ())}
                or receipt.get("parserAlias") != parser_alias
                or (receipt["transactionKey"], receipt["contentSha256"], receipt["sourceNameSha256"]) != (transaction, content, name_sha)
                or any(type(receipt[key]) is not int or receipt[key] != value for key, value in geometry.items())
                or type(receipt["loss"]) is not float or not math.isfinite(receipt["loss"]) or receipt["loss"] <= 0
                or type(receipt["regions"]) is not list or len(receipt["regions"]) != len(brain.decoder.regions)):
            raise ValueError("Connected Mini GIF transaction conflicts with its original completed frame coverage")
        for region, record in zip(brain.decoder.regions, receipt["regions"], strict=True):
            ident = region.identity.region_id
            local = [_assembly_id(content, f"window:{i}") for i in range(1, geometry["windows"] + 1)]
            ids = [ident + "/" + child for child in local]
            whole = ident + "/" + _assembly_id(content, "record")
            if record != {"regionId": ident, "windowAssemblyIds": ids, "wholeRecordAssemblyId": whole}:
                raise ValueError("Connected Mini GIF completion lost its original frame-bound regional assemblies")
            for identifier in (*ids, whole):
                with brain.memory._owned_chat_assembly(identifier) as (owner, assembly):
                    if (owner != ident or assembly.get("kind") != "video" or assembly.get("source") != "media"
                            or assembly.get("child_assembly_ids") != (local if identifier == whole else [])):
                        raise ValueError("Connected Mini GIF completion cannot borrow another sensory record")
    return receipt


def _response(brain, mount, trace_id, content, source_bytes, receipt, *, retry):
    regions, windows = receipt["regions"], receipt["windows"]
    coverage = {"discoveredFiles": 1, "completedFiles": 1, "processedFiles": 1, "rejectedFiles": 0,
                "discoveredRecords": 1, "processedRecords": 1, "rejectedRecords": 0, "processedBytes": source_bytes,
                "errorCount": 0, "errors": [], "complete": True}
    media = {"unit": "frames", **{key: receipt[key] for key in ("windowSize", "windows", "processedFrames", "tailFrames")},
             "discoveredUnits": receipt["processedFrames"], "processedUnits": receipt["processedFrames"], "tailUnits": receipt["tailFrames"],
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
            "source": {"id": trace_id, "kind": "video", "policy": "encode", "content_hash": content, "modality_trained": True,
                       "parameter_update_steps": windows, "parameter_checksum_changed": True, "coverage": coverage,
                       "media_coverage": {**modality, "byModality": {"video": modality}}},
            "coverage": coverage, "mediaCoverage": media, "regionalAssemblies": regions}


def mini_connected_video_profile(path, source_name=None, *, parser_alias=None):
    from .mini_connected_stock_media import stock_media_profile
    return stock_media_profile("video", path, source_name, parser_alias=parser_alias)


def ingest_mini_connected_video(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None,
                                _batch_publish=None, parser_alias=None):
    from .brain import _iso_now
    from .unlearning_fence import reject_source

    mount, hosts = _mounted_graph(brain)
    if (worker is not mount.request.worker or not is_mini_connected_digest(content_sha256) or not is_mini_connected_digest(transaction_key)
            or type(source_name) is not str or not 0 < len(source_name.encode("utf-8")) <= 1024 or source_name != source_name.strip()
            or "\0" in source_name or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini video needs its exact owner, local source identity and transaction key")
    profile = mini_connected_video_profile(path, source_name, parser_alias=parser_alias)
    trace_id = sha256((brain.brain_id + "\0" + transaction_key + "\0" + profile).encode()).hexdigest()
    mount.require_checkpoint_authority(worker, brain, trace_id)
    reject_source(brain, hashes=(content_sha256,), logical_ids=("trace:" + trace_id,))
    name_sha = sha256(source_name.encode()).hexdigest()
    working, side, window = brain.working_attention_pager, brain.config.image_size, brain.config.video_frames
    if type(side) is not int or side < 4 or side % 4 or type(window) is not int or window < 2:
        raise ValueError("Connected Mini video lost its exact native frame geometry")
    if any(region.modalities is not host.forest.modalities or not region.config.video_enabled
           for region, host in zip(brain.decoder.regions, hosts, strict=True)):
        raise ValueError("Connected Mini video requires each original enabled video codec")

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    def check():
        if stopped():
            raise InterruptedError("Connected Mini video learning stopped before Root publication")
        brain._check_neural_learning_boundary("connected-mini-animated-gif-source" if profile == "animated-gif-v1" else "connected-mini-stock-video-source")

    if profile == "stock-video-v1":
        from .mini_connected_stock_media import ingest_stock_media
        return ingest_stock_media(worker, brain, mount, hosts, path, kind="video", window=window, content=content_sha256,
            label=source_name, trace_id=trace_id, transaction=transaction_key, name_sha=name_sha, check=check, stopped=stopped,
            learn_window=_learn_window, assembly_id=_assembly_id, response=_response, _batch_publish=_batch_publish, parser_alias=parser_alias)

    with _verified_gif(path, content_sha256, brain.resource_policy, check, native_alias=parser_alias is not None) as (file, size, width, height, frames, require_source):
        def boundary():
            check()
            require_source()

        def checkpoint_cancelled():
            if stopped():
                return True
            require_source()
            reject_source(brain, hashes=(content_sha256,), logical_ids=("trace:" + trace_id,))
            return False

        windows = (frames + window - 1) // window
        geometry = {"windowSize": window, "windows": windows, "processedFrames": frames,
                    "tailFrames": frames % window, "sourceBytes": size}
        receipt_budget = _WINDOW + 512 * windows * len(hosts) + 16 * brain.memory.dimensions
        # Bound the source compositing canvas, Pillow's horizontal resample
        # plane/coefficient tables, and one stacked native frame window.
        codec_budget = (_WINDOW + 32 * width * height + 8 * side * height
                        + 64 * (width + height + side) + 64 * side * side * window)
        if receipt_budget + codec_budget > working.device_tile_budget_bytes:
            working._pause("Connected Mini GIF frame/receipt extent exceeds its selected CPU operation reservation",
                requiredFileMediaReceiptBytes=receipt_budget, requiredFileMediaDecodeBytes=codec_budget,
                selectedOperationTileBytes=working.device_tile_budget_bytes)
        with brain.resource_policy.reserve_ram(receipt_budget, "Connected Mini complete GIF receipt and regional cues"):
            prior = _completed_video(brain, trace_id, content_sha256, name_sha, transaction_key, geometry, receipt_budget, parser_alias)
            if prior is not None:
                boundary()
                return _response(brain, mount, trace_id, content_sha256, size, prior, retry=True)
            with brain.resource_policy.reserve_ram(codec_budget, "Connected Mini exact GIF canvas and frame window"):
                boundary()
                try:
                    loss, regions, admitted = _record_windows(brain, mount, hosts, file, (width, height), geometry,
                                                            content_sha256, source_name, trace_id, boundary)
                    settle_file_media_lifecycle(brain, admitted, loss, kind="video", cancelled=checkpoint_cancelled)
                    receipt = {"transactionKey": transaction_key, "contentSha256": content_sha256, "sourceNameSha256": name_sha,
                               "loss": loss, "regions": regions, **geometry}
                    if parser_alias is not None:
                        receipt["parserAlias"] = parser_alias
                    brain.conversation.append("trace", [{"id": trace_id, "kind": _KIND, "created_at": _iso_now(),
                        "attention_epoch": brain._attention_epoch(), "videoIngestion": receipt}])
                    boundary()
                    (_batch_publish or mount.commit_checkpoint)(worker, brain, trace_id, cancelled=checkpoint_cancelled)
                except BaseException:
                    mount.retiring = True
                    raise
            return _response(brain, mount, trace_id, content_sha256, size, receipt, retry=False)
