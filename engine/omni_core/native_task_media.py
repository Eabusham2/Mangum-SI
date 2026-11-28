"""Explicit whole-attachment perception by the current original brain.

Only a completed registered inspect action selects this read. Uploading or
listing a file is not perception or learning. Source bytes remain in their
owned attachment store; this module creates neither a transcript nor lessons.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import queue
import re
import sqlite3
import subprocess
import threading
from contextlib import contextmanager, nullcontext

import torch
from torch.nn import functional as F

from .chat_tool_observation import _RetainedObservation
from .ingestion_contract import NoAudioTrackError
from .mcp_sampling_media import IMAGE_MIMES, AUDIO_MIMES, _image_windows, _audio_windows, _ffmpeg_audio_windows
from .native_sensory_feedback import perceive_native
from .parameter_diagnostics import native_parameter_read_only
from .web_image_observation import OwnedWebImageSource, canonical, digest, _id, _sha


_VIDEO = {"video/mp4": "mov", "video/quicktime": "mov", "video/x-m4v": "mov",
    "video/3gpp": "mov", "video/3gpp2": "mov", "video/webm": "matroska", "video/x-matroska": "matroska",
    "video/x-msvideo": "avi", "video/avi": "avi", "video/mpeg": "mpeg", "video/mp2t": "mpegts",
    "video/x-flv": "flv", "video/x-ms-wmv": "asf", "video/ogg": "ogg"}


class _OwnedTaskMediaSource(OwnedWebImageSource):
    def ensure_path(self):
        return self.verify_path()


def validate_task_media(value, *, brain_id=None, turn_id=None):
    fields = {"format", "version", "brainId", "turnId", "actionEventId", "attachment", "selectionSha256", "observation"}
    if (not isinstance(value, dict) or not fields <= set(value) or set(value) - fields - {"inheritedTask"}
            or value.get("format") != "omni-task-media-selection" or type(value.get("version")) is not int or value["version"] != 1):
        raise ValueError("attached media requires its exact current inspect selection")
    attachment = value["attachment"]
    required = {"brainId", "turnId", "attachmentId", "displayName", "kind", "mimeType", "contentSha256", "manifestSha256", "bytes", "relativePath"}
    if (not isinstance(attachment, dict) or set(attachment) != required or
            not all(_id(attachment.get(key)) for key in ("brainId", "turnId", "attachmentId")) or
            attachment["brainId"] != value["brainId"] or attachment["kind"] not in {"image", "audio", "video"} or
            not isinstance(attachment["mimeType"], str) or not isinstance(attachment["displayName"], str) or
            not attachment["displayName"] or "\0" in attachment["displayName"] or len(attachment["displayName"]) > 512 or
            not all(_sha(attachment.get(key)) for key in ("contentSha256", "manifestSha256")) or
            type(attachment["bytes"]) is not int or not 0 < attachment["bytes"] <= (1 << 53) - 1 or
            attachment["relativePath"] != "attachments/blobs/" + attachment["contentSha256"] + ".data"):
        raise ValueError("attached media lost its exact original file descriptor")
    allowed = IMAGE_MIMES if attachment["kind"] == "image" else AUDIO_MIMES if attachment["kind"] == "audio" else _VIDEO
    if attachment["mimeType"] not in allowed:
        raise ValueError("attached media MIME is unsupported by this native decoder")
    if (not all(_id(value.get(key)) for key in ("brainId", "turnId")) or
            not isinstance(value["actionEventId"], str) or not value["actionEventId"] or "\0" in value["actionEventId"] or
            brain_id is not None and value["brainId"] != brain_id or turn_id is not None and value["turnId"] != turn_id or
            value["observation"] != {"state": "pending-native-perception", "rawSourceTextInjected": False, "parametersChanged": False} or
            not _sha(value["selectionSha256"]) or digest({key: child for key, child in value.items() if key != "selectionSha256"}) != value["selectionSha256"]):
        raise ValueError("attached media has another current action or source checksum")
    inherited = value.get("inheritedTask")
    if "inheritedTask" in value:
        original = inherited.get("originalBinding") if isinstance(inherited, dict) else None
        if (not isinstance(inherited, dict) or set(inherited) != {"executionId", "reviewSha256", "originalBinding", "custody"} or
                not _id(inherited["executionId"]) or not _sha(inherited["reviewSha256"]) or inherited["custody"] != "retired" or
                not isinstance(original, dict) or set(original) != {"brainId", "turnId", "attachmentId", "manifestSha256", "sourceSha256"} or
                not all(_id(original.get(key)) for key in ("brainId", "turnId", "attachmentId")) or
                not all(_sha(original.get(key)) for key in ("manifestSha256", "sourceSha256")) or
                attachment["turnId"] != original["turnId"]):
            raise ValueError("attached media lost its approved original retired custody")
    return value


def selected_task_media_output(observation):
    if observation.get("toolId") != "task.attachments" or observation.get("action") != "inspect":
        return None
    # Registration + reviewed dispatch remain owned by the actual inbox. A
    # detached JSON object is not permission to read an attachment pathname.
    if type(observation) is not _RetainedObservation:
        raise TypeError("attached media inspect requires its actual retained observation owner")
    text = observation["payloadJson"]
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != observation["payloadSha256"]:
        raise ValueError("attached media observation payload checksum changed")
    payload = json.loads(text)
    if payload.get("executionState") == "failed" or payload.get("outputPresent") is not True:
        return None
    if set(payload) != {"outputPresent", "output"}:
        raise ValueError("attached media has no exact completed observation wrapper")
    selected = validate_task_media(payload["output"], brain_id=observation["brainId"], turn_id=observation["turnId"])
    if selected["actionEventId"] != observation["actionEventId"]:
        raise ValueError("attached media selection does not bind the actual native action event")
    return selected


def _check(brain, cancelled):
    if cancelled(): raise InterruptedError("attached media inspection cancelled before complete perception")
    pressure = getattr(brain.resource_policy, "check_active_pressure", None)
    if callable(pressure): pressure("selected native attachment perception")


def verify_task_media_registry(brain, selected):
    root = Path(brain.storage_path)
    registry = root / "attachments" / "registry.sqlite3"
    for path in (root, registry.parent, registry):
        if path.is_symlink() or (not path.is_file() if path == registry else not path.is_dir()):
            raise ValueError("attached media registry requires its real current custody")
    db = sqlite3.connect(registry.absolute().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA trusted_schema=OFF"); db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-64"); db.execute("PRAGMA mmap_size=0"); db.execute("BEGIN")
        meta = dict(db.execute("SELECT key,value FROM meta WHERE key IN ('brainId','format')"))
        if meta != {"brainId": brain.brain_id, "format": "omni-chat-task-attachments-1"}:
            raise ValueError("attached media registry has another current owner or format")
        attachment = selected["attachment"]
        size = db.execute("SELECT length(CAST(source_json AS BLOB)) + length(CAST(display_name AS BLOB)) FROM attachments WHERE id=?",
            (attachment["attachmentId"],)).fetchone()
        if size is None: raise ValueError("attached media is no longer registered")
        with brain.resource_policy.reserve_ram(int(size[0]) * 16 + 131072, "attached media exact registry/source proof"):
            row = db.execute("SELECT * FROM attachments WHERE id=?", (attachment["attachmentId"],)).fetchone()
            inherited = selected.get("inheritedTask")
            custody_valid = (row["state"] == "retired" and row["turn_id"] is None if inherited is not None else
                row["state"] == "bound" and row["turn_id"] == attachment["turnId"])
            if (row["brain_id"] != brain.brain_id or row["content_sha256"] != attachment["contentSha256"] or
                    row["manifest_sha256"] != attachment["manifestSha256"] or row["bytes"] != attachment["bytes"] or
                    row["kind"] != attachment["kind"] or row["mime_type"] != attachment["mimeType"] or
                    row["display_name"] != attachment["displayName"] or
                    hashlib.sha256(row["source_json"].encode("utf-8")).hexdigest() != row["source_sha256"] or
                    not custody_valid):
                raise ValueError("attached media row no longer matches its exact selected custody")
            manifest = {"format": "omni-chat-task-attachment", "version": 1, "id": row["id"], "brainId": row["brain_id"],
                "displayName": row["display_name"], "kind": row["kind"], "mimeType": row["mime_type"],
                "contentSha256": row["content_sha256"], "bytes": row["bytes"], "state": row["state"],
                "turnId": row["turn_id"], "createdAt": row["created_at"], "updatedAt": row["updated_at"]}
            if digest(manifest) != row["manifest_sha256"]:
                raise ValueError("attached media public manifest checksum changed")
        db.rollback()
    finally: db.close()


def _video_format(source):
    expected = _VIDEO[source.block.mime_type]
    source.handle.seek(0); header = source.handle.read(32); source.handle.seek(0)
    matches = (expected == "mov" and header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free"} or
        expected == "matroska" and header.startswith(b"\x1aE\xdf\xa3") or expected == "avi" and header[:4] == b"RIFF" and header[8:12] == b"AVI " or
        expected == "mpeg" and header[:3] == b"\0\0\x01" or expected == "mpegts" and (header[:1] == b"G" or header[4:5] == b"G") or
        expected == "flv" and header.startswith(b"FLV") or expected == "ogg" and header.startswith(b"OggS") or
        expected == "asf" and header.startswith(b"0&\xb2u\x8ef\xcf\x11\xa6\xd9\0\xaa\0b\xcel"))
    if not matches: raise ValueError("attached video MIME does not match its actual container")
    return expected


def _video_codec_chunks(brain, source, expected, arguments, chunk_bytes, cancelled, *, inspect_audio=False):
    budget = 16 * 1024 ** 2 + chunk_bytes * 64
    inspect = getattr(brain.resource_policy, "status", None)
    if callable(inspect):
        measured = inspect(fresh_memory_sample=True)
        available, selected, resident = (measured.get(key) for key in
            ("availableSafeRamBytes", "systemRamBudgetBytes", "admissionResidentMemoryBytes"))
        if all(type(value) is int for value in (available, selected, resident)):
            remaining = min(available, max(0, selected - resident - int((measured.get("sharedQuota") or {}).get("ramEscrowBytes", 0))))
            budget = max(budget, remaining * 3 // 4)
    with brain.resource_policy.reserve_ram(budget, "attached video verified codec and bounded read windows"), \
            brain._video_runtime_executable("inspect-video-audio" if inspect_audio else "decode-video") as executable:
        allowed = "matroska,webm" if expected == "matroska" else expected
        command = [executable, "-nostdin", "-hide_banner", "-v", "error", "-xerror", "-max_alloc", str(budget),
            "-protocol_whitelist", "file,pipe", "-format_whitelist", allowed, "-f", expected]
        if expected == "mov": command.extend(["-enable_drefs", "0", "-use_absolute_path", "0"])
        command.extend(["-i", str(source.ensure_path()), *arguments])
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
        stopped, blocks, stderr, read_errors = threading.Event(), queue.Queue(maxsize=1), bytearray(), []
        def offer(piece):
            while not stopped.is_set():
                try: blocks.put(piece, timeout=.05); return
                except queue.Full: pass
        def reader():
            try:
                while not stopped.is_set():
                    piece = process.stdout.read(chunk_bytes); offer(piece)
                    if not piece: break
            except BaseException as error:
                if not stopped.is_set(): offer(error)
        def errors():
            try:
                while not stopped.is_set():
                    piece = process.stderr.read(8192)
                    if not piece: break
                    stderr.extend(piece)
                    if len(stderr) > 65536: del stderr[:-65536]
            except BaseException as error:
                if not stopped.is_set(): read_errors.append(error)
        threads = [threading.Thread(target=reader, name="omni-task-video-reader", daemon=True),
            threading.Thread(target=errors, name="omni-task-video-diagnostics", daemon=True)]
        try:
            for thread in threads: thread.start()
            while True:
                _check(brain, cancelled); source.verify_path()
                try: piece = blocks.get(timeout=.05)
                except queue.Empty: continue
                if isinstance(piece, BaseException): raise RuntimeError("attached video codec read failed") from piece
                if not piece: break
                yield piece
            while process.poll() is None:
                _check(brain, cancelled); stopped.wait(.02)
            for thread in threads: thread.join(2)
            if read_errors: raise RuntimeError("attached video codec diagnostics read failed") from read_errors[0]
            if process.returncode != 0:
                missing_audio = (re.search(rb"Stream map ['\"]?0:a:0['\"]? matches no streams", stderr) or
                    re.search(rb"Stream map '' matches no streams", stderr) and
                    re.search(rb"Failed to set value '0:a:0' for option 'map'", stderr))
                if inspect_audio and missing_audio:
                    raise NoAudioTrackError("attached video has no audio track")
                raise ValueError("attached video codec did not completely traverse its selected stream")
            source.verify_path()
        finally:
            stopped.set()
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=2)
                except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=2)
            for thread in threads:
                if thread.ident is not None: thread.join(2)
            if any(thread.is_alive() for thread in threads): raise RuntimeError("attached video codec did not retire its readers")
            process.stdout.close(); process.stderr.close()


def _video_windows(brain, source, receipt, cancelled):
    expected = _video_format(source)
    side, count = int(brain.config.image_size), int(brain.config.video_frames)
    frame_bytes, frames = side * side * 3, []
    with brain.resource_policy.reserve_ram(frame_bytes * count * 32 + 131072, "attached video actual temporal frame window"):
        chunks = _video_codec_chunks(brain, source, expected, ["-an", "-sn", "-dn", "-vf", "scale=%d:%d" % (side, side),
            "-vsync", "0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], frame_bytes, cancelled)
        try:
            for piece in chunks:
                if len(piece) != frame_bytes: raise ValueError("attached video ended with an incomplete RGB frame")
                frame = torch.frombuffer(bytearray(piece), dtype=torch.uint8).reshape(side, side, 3).permute(2, 0, 1).float()
                frames.append(frame.div_(127.5).sub_(1))
                receipt["sourceFrames"] += 1
                if len(frames) == count:
                    receipt["decodedWindows"] += 1
                    yield torch.stack(frames, dim=1).unsqueeze(0).to(brain.device), float(len(frames))
                    frames.clear()
            if frames:
                receipt["decodedWindows"] += 1
                yield torch.stack(frames, dim=1).unsqueeze(0).to(brain.device), float(len(frames))
            if receipt["sourceFrames"] < 1: raise ValueError("attached video contains no decodable actual frames")
        finally: chunks.close()


@contextmanager
def encode_task_media(brain, selected, *, turn_id=None, cancelled=lambda: False):
    selected = validate_task_media(selected, brain_id=brain.brain_id, turn_id=turn_id)
    attachment, modality = selected["attachment"], selected["attachment"]["kind"]
    enabled = (brain.config.image_enabled or brain.config.vision_enabled) if modality == "image" else getattr(brain.config, modality + "_enabled")
    if not enabled:
        raise ValueError("this brain's selected native sensory region is disabled")
    embedded_audio_enabled = modality == "video" and brain.config.audio_enabled
    bound_windows, regional_modules = {}, ()
    if getattr(brain, "_mini_connected_mount", None) is not None:
        from .mini_connected_sensory_windows import mini_sensory_window_binding
        bound_windows[modality], regional_modules = mini_sensory_window_binding(brain, modality, f"task-media:{modality}:window:")
        if embedded_audio_enabled:
            bound_windows["audio"], _ = mini_sensory_window_binding(brain, "audio", "task-media:audio:window:", optional=True)
            embedded_audio_enabled = bound_windows["audio"] is not None
    hubs = (brain.modalities, *regional_modules)
    dimensions, modes = int(brain.config.vsa_dim), {module: module.training for hub in hubs for module in hub.modules()}
    _check(brain, cancelled); verify_task_media_registry(brain, selected)
    # This existing FD owner is format-neutral: it hashes/binds exact bytes and
    # lends the decoder a non-closing view. No web provenance is asserted.
    source = _OwnedTaskMediaSource(brain, {"attachment": attachment, "download": {"sha256": attachment["contentSha256"],
        "mimeType": attachment["mimeType"], "bytes": attachment["bytes"]}}, cancelled)
    receipt = {"format": "omni-task-media-perception", "version": 1, "selectionSha256": selected["selectionSha256"],
        "attachmentId": attachment["attachmentId"], "modality": modality, "sourceSha256": source.sha256, "sourceBytes": attachment["bytes"],
        "sourceFrames": 0, "decodedWindows": 0, "wholeInputTraversed": False, "nativeSensory": False,
        "rawSourceTextInjected": False, "parametersChanged": False}
    pager = getattr(brain, "working_attention_pager", None)
    try:
        with brain.resource_policy.reserve_ram(dimensions * 64 + 131072 + (attachment["bytes"] * 3 if modality == "image" else 0),
                "selected attachment metadata and shared sensory activity"):
            total, correction, contributions = torch.zeros(dimensions), torch.zeros(dimensions), 0
            def encode(windows, kind, details):
                nonlocal total, correction, contributions
                try:
                    for index, (tensor, elapsed) in enumerate(windows):
                        _check(brain, cancelled); source.verify_path()
                        with brain.resource_policy.reserve_ram(tensor.numel() * tensor.element_size() * 16 + brain.config.idea_dim * 128 + dimensions * 64 + 131072,
                                "same-brain selected attachment forward activity"):
                            embedding = perceive_native(brain, kind, tensor, live_sequence=kind == "video")
                            if embedding.shape != (1, brain.config.idea_dim) or not bool(torch.isfinite(embedding).all()):
                                raise ValueError("attached media returned invalid same-brain sensory activity")
                            binder = bound_windows.get(kind)
                            if binder is not None:
                                bound = binder(embedding, index)
                            else:
                                vector = brain._sensory_substrate_vector(embedding, kind, source.sha256).detach().cpu().float().reshape(-1)
                                if vector.numel() != dimensions or not bool(torch.isfinite(vector).all()):
                                    raise ValueError("attached media sensory projection has invalid dimensions")
                                position = brain.memory.space.symbol("task-media:%s:window:%d" % (kind, index))
                                bound = brain.memory.space.permute(brain.memory.space.bind(vector, position), index + 1)
                            increment = bound * max(1e-6, float(elapsed)) - correction
                            updated = total + increment; correction = (updated - total) - increment; total = updated
                            contributions += 1
                finally: windows.close()
                details["wholeInputTraversed"] = True
            for hub in hubs: hub.eval()
            with torch.no_grad(), native_parameter_read_only(), pager.activate(cancelled) if pager is not None else nullcontext():
                windows = (_image_windows(brain, source, receipt, cancelled) if modality == "image" else
                    _audio_windows(brain, source, receipt, cancelled) if modality == "audio" else _video_windows(brain, source, receipt, cancelled))
                encode(windows, modality, receipt)
                if modality == "video":
                    receipt["realFrameSequence"] = True; receipt["temporalPadding"] = "none"
                    if embedded_audio_enabled:
                        expected = _video_format(source)
                        try:
                            for _piece in _video_codec_chunks(brain, source, expected, ["-map", "0:a:0", "-t", "0", "-f", "null", "-"],
                                    4096, cancelled, inspect_audio=True): pass
                        except NoAudioTrackError:
                            receipt["embeddedAudio"] = {"state": "absent", "perceived": False}
                        else:
                            audio = {"decodedWindows": 0, "modelSamples": 0, "modelSampleRate": 16000, "wholeInputTraversed": False}
                            encode(_ffmpeg_audio_windows(brain, source, audio, cancelled, expected), "audio", audio)
                            audio.update(state="perceived", perceived=True)
                            receipt["embeddedAudio"] = audio
                    else:
                        receipt["embeddedAudio"] = {"state": "disabled", "perceived": False}
                _check(brain, cancelled); source.verify_path(); verify_task_media_registry(brain, selected)
                if not contributions or not receipt["decodedWindows"] or not bool(torch.isfinite(total).all()) or float(total.norm()) <= 1e-8:
                    raise ValueError("attached media produced no fully traversed native perception")
                receipt.update(wholeInputTraversed=True, nativeSensory=True)
                cue = F.normalize(total.reshape(1, -1), dim=-1)[0]
            for module, mode in modes.items(): module.training = mode
            yield cue, receipt
    finally:
        for module, mode in modes.items(): module.training = mode
        source.close()
