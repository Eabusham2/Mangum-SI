"""One descriptor-owned stock decoder and original Connected Mini media transaction."""
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
from hashlib import sha256
import math
import os
from pathlib import Path
import stat
import subprocess

import torch
from torch.nn import functional as F

from .ultra_whole_brain_catalog import _identity, _owned_fd


_BLOCK = 65536
_BASE_DECODER_RAM = 16 * 1024 * 1024
_ACTIVE = ContextVar("omni_connected_mini_stock_media_source", default=None)
_AUDIO = {".mp3": "mp3", ".flac": "flac", ".m4a": "mov", ".aac": "aac", ".ogg": "ogg", ".oga": "ogg",
          ".opus": "ogg", ".aiff": "aiff", ".aif": "aiff", ".wma": "asf", ".caf": "caf", ".alac": "mov,caf",
          ".amr": "amr", ".au": "au", ".snd": "au", ".mka": "matroska,webm"}
_VIDEO = {".mp4": "mov", ".m4v": "mov", ".mov": "mov", ".webm": "matroska,webm", ".mkv": "matroska,webm",
          ".avi": "avi", ".mpeg": "mpeg", ".mpg": "mpeg", ".wmv": "asf", ".flv": "flv", ".3gp": "mov",
          ".3g2": "mov", ".ogv": "ogg", ".mts": "mpegts", ".m2ts": "mpegts", ".vob": "mpeg"}
_SF_FORMATS = {"mp3": {"MPEG", "MP3"}, "flac": {"FLAC"}, "ogg": {"OGG"}, "aiff": {"AIFF"},
               "caf": {"CAF"}, "au": {"AU"}, "mov,caf": {"CAF"}}
_ALIAS_EXT = {
    "audio": {"audio/wav": ".wav", "audio/x-wav": ".wav", "audio/vnd.wave": ".wav",
              "audio/flac": ".flac", "audio/x-flac": ".flac", "audio/mpeg": ".mp3", "audio/mp4": ".m4a",
              "audio/aac": ".aac", "audio/ogg": ".ogg", "audio/opus": ".opus", "audio/aiff": ".aiff", "audio/x-aiff": ".aiff"},
    "video": {"image/gif": ".gif", "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
              "video/x-matroska": ".mkv", "video/x-msvideo": ".avi", "video/mpeg": ".mpeg", "video/ogg": ".ogv"},
}


def _media_extension(kind, path, source_name, parser_alias):
    local = Path(path)
    if parser_alias is None:
        return local.suffix.lower()
    from .mini_connected_file_text import checked_mini_connected_parser_alias
    alias = checked_mini_connected_parser_alias(parser_alias, kind)
    if source_name is not None and source_name != local.name:
        raise ValueError("Connected Mini media alias requires its exact original source name")
    return _ALIAS_EXT[kind].get(alias["binding"].get("inputMediaType"), local.suffix.lower())


def stock_media_profile(kind, path, source_name=None, *, parser_alias=None):
    if kind == "audio":
        legacy, old_profile, formats = ".wav", "pcm-wav-v1", _AUDIO
    elif kind == "video":
        legacy, old_profile, formats = ".gif", "animated-gif-v1", _VIDEO
    else:
        raise ValueError("Connected Mini stock media needs its actual audio or video kind")
    suffix = _media_extension(kind, path, source_name, parser_alias)
    if suffix == legacy:
        return old_profile
    if parser_alias is None and source_name is not None and Path(source_name).suffix.lower() != suffix:
        raise ValueError("Connected Mini staged media must have its original source extension")
    if suffix not in formats:
        raise ValueError(f"Connected Mini {kind} requires a supported original local media extension")
    return f"stock-{kind}-v1"


class _HeldStockSource:
    def __init__(self, brain, path, kind, fd, file, stamp, check, extension):
        self.brain, self.path, self.kind, self.fd, self.file, self.stamp, self.check = brain, path, kind, fd, file, stamp, check
        self.size = stamp[2]
        self.formats = (_AUDIO if kind == "audio" else _VIDEO)[extension]
        self.decoder_eof = False

    def require(self):
        if (_ACTIVE.get() is not self or self.file.closed or _identity(os.fstat(self.fd)) != self.stamp
                or _identity(self.path.lstat()) != self.stamp or self.path.resolve(strict=True) != self.path):
            raise ValueError("Connected Mini original media source changed before Root publication")

    def boundary(self):
        self.check()
        self.require()

    def soundfile_input(self):
        self.boundary()
        self.file.seek(0)
        return self.file

    def require_soundfile_format(self, opened):
        formats = _SF_FORMATS.get(self.formats, ())
        if opened.format not in formats:
            raise ValueError("Connected Mini audio container does not match its original supported extension")

    def ffmpeg_input(self):
        self.boundary()
        self.file.seek(0)
        formats = self.formats
        if formats == "mov,caf":
            formats = "caf" if self.file.read(4) == b"caff" else "mov"
            self.file.seek(0)
        # stdin is the original seekable file descriptor, not a streaming
        # pipe or a pathname the codec can reopen. Disable other protocols.
        args = ["-nostdin", "-xerror", "-protocol_whitelist", "fd,pipe", "-format_whitelist", formats,
                "-max_alloc", str(_BASE_DECODER_RAM), "-threads", "1"]
        if formats == "mov":
            args += ["-enable_drefs", "0", "-use_absolute_path", "0"]
        return args + ["-i", "fd:"], {"stdin": self.file}

    def read(self, stream, count):
        # The regular input can seek but its raw output is still a pipe. On
        # POSIX poll readiness to keep original Stop responsive in a read.
        self.boundary()
        if os.name != "nt":
            from select import select
            while not select([stream], [], [], .1)[0]:
                self.boundary()
            return os.read(stream.fileno(), count)
        # Current Windows FFmpeg subprocess stderr is not consumed here.
        # Wait on its output only, without requesting any file reopen.
        import ctypes
        import msvcrt
        from time import sleep

        peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
        peek.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p)
        peek.restype = ctypes.c_int
        handle, available = msvcrt.get_osfhandle(stream.fileno()), ctypes.c_uint32()
        while True:
            if not peek(handle, None, 0, None, ctypes.byref(available), None):
                error = ctypes.get_last_error()
                if error in (109, 232):  # broken/closed child output pipe
                    return b""
                raise ctypes.WinError(error)
            if available.value:
                return os.read(stream.fileno(), min(count, available.value))
            self.boundary()
            sleep(.05)

    def wait(self, process):
        while True:
            self.boundary()
            try:
                return process.wait(timeout=.1)
            except subprocess.TimeoutExpired:
                pass

    def close_eof(self):
        self.boundary()
        self.decoder_eof = True


@contextmanager
def _verified_stock_source(brain, path, kind, expected, check, *, parser_alias=None):
    local = Path(path)
    info = local.lstat()
    if (_ACTIVE.get() is not None or stock_media_profile(kind, local, parser_alias=parser_alias) != f"stock-{kind}-v1"
            or not local.is_absolute() or local.resolve(strict=True) != local or not stat.S_ISREG(info.st_mode)
            or not 0 < info.st_size < (1 << 53)):
        raise ValueError("Connected Mini stock media requires the original unlinked local source")
    with _owned_fd(local.parent, local.name, info.st_size) as fd, os.fdopen(os.dup(fd), "rb", buffering=0) as file:
        source = _HeldStockSource(brain, local, kind, fd, file, _identity(info), check,
                                  _media_extension(kind, local, None, parser_alias))
        token = _ACTIVE.set(source)
        try:
            source.boundary()
            with brain.resource_policy.reserve_ram(2 * _BLOCK + 4096, "Connected Mini original stock media source hash"):
                digest, size = sha256(), 0
                for block in iter(lambda: file.read(_BLOCK), b""):
                    source.boundary()
                    size += len(block)
                    digest.update(block)
                if size != source.size or digest.hexdigest() != expected:
                    raise ValueError("Connected Mini stock media bytes differ from the original source identity")
            source.boundary()
            yield source
            source.require()
        finally:
            _ACTIVE.reset(token)


def require_stock_media_input(brain, path, kind, source):
    if type(source) is not _HeldStockSource or source.brain is not brain or source.path != Path(path) or source.kind != kind:
        raise ValueError("Stock decoder cannot borrow another Connected Mini media source")
    source.boundary()
    return source


def _geometry(kind, source_bytes, window, processed, windows):
    if (type(processed) is not int or not 0 < processed < (1 << 53) or type(windows) is not int
            or windows != (processed + window - 1) // window):
        raise ValueError(f"Connected Mini stock {kind} lacks exact complete native window coverage")
    unit = "Samples" if kind == "audio" else "Frames"
    return {"profile": f"stock-{kind}-v1", "sourceBytes": source_bytes, "decoderEof": True, "windowSize": window,
        "windows": windows, "processed" + unit: processed, "tail" + unit: processed % window,
        **({"sampleRate": 16000} if kind == "audio" else {})}


def _prior_receipt(brain, kind, source_bytes, window, hosts, content, name_sha, transaction, trace_id, assembly_id, parser_alias=None):
    row = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        ("trace:" + trace_id,)).fetchone()
    if row is None:
        return None
    budget = brain.working_attention_pager.device_tile_budget_bytes
    if type(row[0]) is not int or not 0 < row[0] <= budget:
        raise ValueError("Connected Mini stock media retry exceeds its selected native receipt extent")
    with brain.resource_policy.reserve_ram(_BLOCK + 8 * row[0], "Connected Mini original stock-media completion"):
        trace = brain.conversation.payload_by_id("trace", trace_id)
        receipt = trace.get(kind + "Ingestion") if type(trace) is dict else None
        if type(receipt) is not dict or trace.get("kind") != f"connected-mini-file-{kind}-ingestion":
            raise ValueError("Connected Mini stock media retry lost its original native completion")
        unit = "Samples" if kind == "audio" else "Frames"
        geometry = _geometry(kind, source_bytes, window, receipt.get("processed" + unit), receipt.get("windows"))
        windows = geometry["windows"]
        extra = {"parserAlias"} if parser_alias is not None else set()
        if (set(receipt) != {"transactionKey", "contentSha256", "sourceNameSha256", "loss", "regions", *geometry, *extra}
                or receipt.get("parserAlias") != parser_alias
                or (receipt["transactionKey"], receipt["contentSha256"], receipt["sourceNameSha256"]) != (transaction, content, name_sha)
                or any(type(receipt[key]) is not type(value) or receipt[key] != value for key, value in geometry.items())
                or type(receipt["loss"]) is not float or not math.isfinite(receipt["loss"]) or receipt["loss"] <= 0
                or type(receipt["regions"]) is not list or len(receipt["regions"]) != len(hosts)
                or _BLOCK + 512 * windows * len(hosts) + 16 * brain.memory.dimensions > budget):
            raise ValueError("Connected Mini stock media retry conflicts with its original complete receipt")
        local = [assembly_id(content, f"window:{index}") for index in range(1, windows + 1)]
        for region, record in zip(brain.decoder.regions, receipt["regions"], strict=True):
            ident = region.identity.region_id
            ids, whole = [ident + "/" + child for child in local], ident + "/" + assembly_id(content, "record")
            if record != {"regionId": ident, "windowAssemblyIds": ids, "wholeRecordAssemblyId": whole}:
                raise ValueError("Connected Mini stock media retry lost its original source-bound regional assemblies")
            for identifier in (*ids, whole):
                with brain.memory._owned_chat_assembly(identifier) as (owner, assembly):
                    if (owner != ident or assembly.get("kind") != kind or assembly.get("source") != "media"
                            or assembly.get("child_assembly_ids") != (local if identifier == whole else [])):
                        raise ValueError("Connected Mini stock media retry cannot substitute another sensory record")
    return receipt


@torch.no_grad()
def ingest_stock_media(worker, brain, mount, hosts, path, *, kind, window, content, label, trace_id, transaction,
                       name_sha, check, stopped, learn_window, assembly_id, response, _batch_publish=None, parser_alias=None):
    """Stream once; only the closed decoder and original Root commit can produce completion."""
    from .brain import _iso_now
    from .mini_connected_file_lifecycle import RECORD_IMPORTANCE, record_lifecycle_admission, settle_file_media_lifecycle
    from .unlearning_fence import reject_source

    with _verified_stock_source(brain, path, kind, content, check, parser_alias=parser_alias) as source:
        previous = _prior_receipt(brain, kind, source.size, window, hosts, content, name_sha, transaction, trace_id, assembly_id, parser_alias)
        if previous is not None:
            source.boundary()
            return response(brain, mount, trace_id, content, source.size, previous, retry=True)
        working = brain.working_attention_pager
        regions = tuple(brain.decoder.regions)
        receipt_base = _BLOCK + 16 * brain.memory.dimensions
        receipt_step = 512 * len(hosts)
        # Decoder scratch is separately held by the same actual RAM payer.
        decode_ram = _BASE_DECODER_RAM + _BLOCK + (64 * window if kind == "audio" else 64 * brain.config.image_size ** 2 * window)
        mutated = False
        try:
            with ExitStack() as paid:
                def admit_receipt(windows):
                    required = receipt_base + windows * receipt_step
                    if required > working.device_tile_budget_bytes:
                        working._pause(f"Connected Mini stock {kind} receipt exceeds its selected CPU operation reservation",
                            requiredFileMediaReceiptBytes=required, selectedOperationTileBytes=working.device_tile_budget_bytes)

                admit_receipt(1)
                paid.enter_context(brain.resource_policy.reserve_ram(receipt_base, "Connected Mini stock media receipt and regional cues"))
                idea = brain._media_idea(label).contiguous()
                sums = [torch.zeros(region.config.vsa_dim, dtype=torch.float32, device="cpu") for region in regions]
                children = [[] for _ in regions]
                processed, windows, tail, loss_sum = 0, 0, False, 0.
                iterator = brain._iter_audio_windows if kind == "audio" else brain._iter_video_windows
                with brain.resource_policy.reserve_ram(decode_ram, "Connected Mini actual stock decoder and bounded output"), \
                        closing(iterator(path, _stock_input=source)) as decoded:
                    for target, actual in decoded:
                        source.boundary()
                        if tail or type(actual) is not int or not 0 < actual <= window or processed + actual >= (1 << 53):
                            raise ValueError("Connected Mini stock decoder emitted an invalid or trailing native window")
                        windows += 1
                        admit_receipt(windows)
                        paid.enter_context(brain.resource_policy.reserve_ram(receipt_step, "Connected Mini stock media window receipt"))
                        seed = sha256(f"{trace_id}:{content}:{windows}".encode("ascii")).digest()
                        mutated = True
                        loss, embedding = learn_window(brain, mount, hosts, target, idea, seed, source.boundary)
                        for region, host, part, total, local in zip(regions, hosts, embedding.split(brain.decoder.widths, -1), sums, children, strict=True):
                            source.boundary()
                            vector = region.memory_bridge.transpose_projection(part)[0]
                            if not bool(torch.isfinite(vector).all()) or float(vector.norm()) <= 1e-8:
                                raise ValueError("Connected Mini stock media produced no original regional sensory signal")
                            cue = F.normalize(vector, dim=0)
                            row = host.memory.learn_vector(cue, fingerprint=f"{content}:window:{windows}", kind=kind,
                                source="media", source_label=label, importance=.72)
                            local.append(str(row["assembly_id"]))
                            total.add_(cue)
                        processed += actual
                        tail = actual != window
                        loss_sum += loss
                        del target
                if not source.decoder_eof or not math.isfinite(loss_sum):
                    raise ValueError("Connected Mini stock media decoder did not close after complete coverage")
                geometry = _geometry(kind, source.size, window, processed, windows)
                records, admitted = [], []
                for region, host, total, local in zip(regions, hosts, sums, children, strict=True):
                    source.boundary()
                    row = host.memory.learn_vector(total / windows, fingerprint=f"{content}:record", kind=kind,
                        source="media", source_label=label, child_ids=local, importance=RECORD_IMPORTANCE)
                    ident = region.identity.region_id
                    effect = record_lifecycle_admission(region, row)
                    admitted.append(effect)
                    records.append({"regionId": ident, "windowAssemblyIds": [ident + "/" + item for item in local],
                                    "wholeRecordAssemblyId": effect["assembly_id"]})

                def checkpoint_cancelled():
                    if stopped():
                        return True
                    source.require()
                    reject_source(brain, hashes=(content,), logical_ids=("trace:" + trace_id,))
                    return False

                loss = loss_sum / windows
                settle_file_media_lifecycle(brain, tuple(admitted), loss, kind=kind, cancelled=checkpoint_cancelled)
                receipt = {"transactionKey": transaction, "contentSha256": content, "sourceNameSha256": name_sha,
                           "loss": loss, "regions": records, **geometry}
                if parser_alias is not None:
                    receipt["parserAlias"] = parser_alias
                brain.conversation.append("trace", [{"id": trace_id, "kind": f"connected-mini-file-{kind}-ingestion",
                    "created_at": _iso_now(), "attention_epoch": brain._attention_epoch(), kind + "Ingestion": receipt}])

                source.boundary()
                (_batch_publish or mount.commit_checkpoint)(worker, brain, trace_id, cancelled=checkpoint_cancelled)
                return response(brain, mount, trace_id, content, source.size, receipt, retry=False)
        except BaseException:
            if mutated:
                mount.retiring = True
            raise
