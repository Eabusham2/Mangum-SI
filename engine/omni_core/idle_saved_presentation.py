"""Read only the published I64 prefix of an exact selected idle capsule.

This is display projection, not cursor restoration: no generic execution
decoder, tensor/cache/model construction, RNG adoption, forward or save.
"""
import codecs
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import threading
import weakref

from .idle_steering import _strict_object, _identity


_KEY = object()
_ISSUED = weakref.WeakSet()
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_RETIRED = "_idle_saved_presentation_retirements"
_READ_BYTES = 32768
# A UTF8 decoder can carry three bytes from the previous transfer. Leave that
# room so its next complete delta still satisfies the 4096-byte relay bound.
_PREFIX_TOKENS = 4093


def _member(value, name):
    if (type(value) is not dict or set(value) != {"kind", "entries"} or value["kind"] != "map"
            or type(value["entries"]) is not list): raise ValueError("idle display requires a closed encoded map")
    found, seen = None, set()
    for pair in value["entries"]:
        if type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str or pair[0] in seen:
            raise ValueError("idle display has an ambiguous encoded source field")
        seen.add(pair[0])
        if pair[0] == name: found = pair[1]
    if name not in seen: raise ValueError("idle display lost its exact " + name + " source")
    return found


def _plain(value, depth=0):
    if depth > 128: raise ValueError("idle display metadata nesting is not bounded")
    if value is None or type(value) in (str, int, bool): return value
    if type(value) is float:
        if not math.isfinite(value): raise ValueError("idle display metadata is nonfinite")
        return value
    if type(value) is not dict: raise ValueError("idle display cannot decode executable state")
    if value.get("kind") == "map":
        if set(value) != {"kind", "entries"} or type(value["entries"]) is not list:
            raise ValueError("invalid closed idle display map")
        result = {}
        for pair in value["entries"]:
            if (type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str or pair[0] in result):
                raise ValueError("ambiguous idle display map")
            result[pair[0]] = _plain(pair[1], depth + 1)
        return result
    if value.get("kind") in ("list", "tuple") and set(value) == {"kind", "items"} and type(value["items"]) is list:
        return [_plain(item, depth + 1) for item in value["items"]]
    raise ValueError("idle display refuses tensor/cursor/cache/RNG decoding")


class IdleSavedPresentationCustodyError(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.read_only, self.recoverable = owner, True, True
        self.source_preserved, self.operation_error = True, type(cause).__name__ + ": " + str(cause)[:512]
        super().__init__("idle display retains its exact file/RAM cleanup custody")


class _SavedPrefixSource:
    def __init__(self, key, brain):
        if key is not _KEY: raise ValueError("idle display needs its actual selected source owner")
        self.brain, self.thread, self.active = brain, threading.get_ident(), True
        self.brain_id, self.policy = brain.brain_id, brain.resource_policy
        self.engine = Path(brain.engine_path).resolve(strict=True)
        self.handles, self.leases, self.metadata = [], [], None
        _ISSUED.add(self)
        try: self.engine_fd = self._directory(self.engine)
        except BaseException as original:
            try: self.close()
            except BaseException as cleanup:
                pending = brain.__dict__.setdefault(_RETIRED, [])
                if all(self is not item for item in pending): pending.append(self)
                raise cleanup from original
            raise

    def _directory(self, path, parent=None):
        expected = os.stat(path, dir_fd=parent, follow_symlinks=False)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent)
        # Own the descriptor before the first fstat can fail. Its named
        # pre-open identity also lets retry cleanup reject a reused foreign FD.
        self.handles.append((descriptor, parent, path, expected, True))
        info = os.fstat(descriptor)
        self.handles[-1] = descriptor, parent, path, info, True
        signature = lambda value: (value.st_dev, value.st_ino, value.st_mode)
        if not stat.S_ISDIR(info.st_mode) or signature(info) != signature(expected):
            raise ValueError("idle display source directory is not owned")
        return descriptor

    def _file(self, name, parent, *, size=None, digest=None):
        expected = os.stat(name, dir_fd=parent, follow_symlinks=False)
        descriptor = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent)
        self.handles.append((descriptor, parent, name, expected, False))
        info = os.fstat(descriptor)
        self.handles[-1] = descriptor, parent, name, info, False
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or _identity(info) != _identity(expected)
                or size is not None and info.st_size != size):
            raise ValueError("idle display file differs from its isolated selected source")
        if digest is not None:
            actual = hashlib.sha256()
            while True:
                raw = os.read(descriptor, _READ_BYTES)
                if not raw: break
                actual.update(raw)
            if actual.hexdigest() != digest: raise ValueError("idle display selected file checksum failed")
            self.validate()
        return descriptor, info.st_size

    def reserve(self, size, purpose):
        lease = self.policy.reserve_ram(size, purpose)
        self.leases.append(lease)
        self.validate()

    def validate(self):
        if (self not in _ISSUED or not self.active or self.thread != threading.get_ident()
                or self.brain.brain_id != self.brain_id or self.brain.resource_policy is not self.policy
                or Path(self.brain.engine_path).resolve(strict=True) != self.engine):
            raise ValueError("idle display source capability changed its actual owner")
        for descriptor, parent, path, before, directory in self.handles:
            current, named = os.fstat(descriptor), os.stat(path, dir_fd=parent, follow_symlinks=False)
            if directory:
                signature = lambda value: (value.st_dev, value.st_ino, value.st_mode)
            else: signature = _identity
            if signature(before) != signature(current) or signature(before) != signature(named):
                raise ValueError("idle display exact selected file/ancestor changed")

    def parent(self):
        descriptor, size = self._file("brain.json", self.engine_fd)
        self.reserve(size * 16 + 262144, "idle saved presentation selected parent metadata")
        pieces, remaining = [], size
        while remaining:
            part = os.read(descriptor, min(_READ_BYTES, remaining))
            if not part: raise ValueError("idle display parent ended during its exact read")
            pieces.append(part); remaining -= len(part)
        if os.read(descriptor, 1): raise ValueError("idle display parent grew during its exact read")
        self.validate()
        self.metadata = json.loads(b"".join(pieces), object_pairs_hook=_strict_object,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite idle display parent")))
        if type(self.metadata) is not dict or self.metadata.get("brain_id") != self.brain.brain_id:
            raise ValueError("idle display selected parent belongs to another brain")
        return self.metadata

    def selected(self, record):
        from .execution_checkpoint import canonical
        directory = self.engine_fd
        for segment in ("idle-speech", record["jobId"], record["checkpointId"]):
            directory = self._directory(segment, directory)
        raw = canonical(record)
        self.reserve(262144, "idle saved presentation bounded I64 transfer")
        self._file("m-" + hashlib.sha256(raw).hexdigest() + ".json", directory, size=len(raw), digest=hashlib.sha256(raw).hexdigest())
        return directory

    def generated(self, record, cursor, directory):
        fields = cursor["fields"]
        if (_member(fields, "input_length") != 2 or _member(fields, "token_budget") is not None):
            raise ValueError("idle display cursor has a different structural source or response budget")
        emission, boundary = _member(fields, "emission_start"), _member(fields, "last_text_boundary")
        reference = _member(fields, "generated")
        if type(reference) is not dict or set(reference) != {"kind", "file"} or reference["kind"] != "tensor":
            raise ValueError("idle display requires the exact saved generated tensor reference")
        name = reference["file"]
        spec = record["files"].get(name)
        if (type(spec) is not dict or spec["dtype"] != "torch.int64" or len(spec["shape"]) != 2 or spec["shape"][0] != 1
                or type(emission) is not int or type(boundary) is not int or not 2 <= emission <= boundary <= spec["shape"][1]):
            raise ValueError("idle display has another actual I64 token frontier")
        descriptor, size = self._file(name, directory, size=spec["bytes"], digest=spec["sha256"])
        raw = os.pread(descriptor, 8, 0)
        if len(raw) != 8: raise ValueError("idle display token file has no safetensor header")
        length = struct.unpack("<Q", raw)[0]
        if length < 2 or length > size - 8: raise ValueError("idle display token header exceeds its actual selected file")
        self.reserve(length * 16 + 65536, "idle saved presentation exact I64 header")
        pieces, position = [], 0
        while position < length:
            part = os.pread(descriptor, min(_READ_BYTES, length - position), 8 + position)
            if not part: raise ValueError("idle display token header ended during its exact read")
            pieces.append(part); position += len(part)
        header = json.loads(b"".join(pieces), object_pairs_hook=_strict_object)
        value = header.get("activity") if type(header) is dict else None
        if (type(header) is not dict or set(header) - {"activity", "__metadata__"} or type(value) is not dict
                or set(value) != {"dtype", "shape", "data_offsets"} or value["dtype"] != "I64"
                or value["shape"] != spec["shape"] or value["data_offsets"] != [0, spec["shape"][1] * 8]
                or size != 8 + length + spec["shape"][1] * 8):
            raise ValueError("idle display selected token file changed its exact dtype/shape/range")
        self.validate()
        return descriptor, 8 + length, emission

    def close(self):
        if not self.active: return
        if self not in _ISSUED: raise ValueError("idle display cleanup has another source owner")
        try:
            while self.handles:
                descriptor, _parent, _path, before, _directory = self.handles[-1]
                try: current = os.fstat(descriptor)
                except OSError as error:
                    if error.errno != 9: raise
                else:
                    if (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino):
                        raise ValueError("idle display refuses retiring a reused foreign descriptor")
                    os.close(descriptor)
                self.handles.pop()
            self.metadata = None
            while self.leases:
                self.leases[-1].release(); self.leases.pop()
        except BaseException as cause: raise IdleSavedPresentationCustodyError(self, cause) from cause
        self.active = False


def retry_saved_presentation_cleanup(brain):
    pending = brain.__dict__.get(_RETIRED, [])
    while pending:
        source = pending[0]
        if type(source) is not _SavedPrefixSource or source.brain is not brain:
            raise ValueError("idle display retirement queue has another exact owner")
        source.close(); pending.pop(0)
    brain.__dict__.pop(_RETIRED, None)


def present_saved_idle_speech(brain, params, emit):
    if (type(params) is not dict or set(params) != {"brainId", "storagePath", "requestId"}
            or params["brainId"] != brain.brain_id or type(params["requestId"]) is not str or not _ID.fullmatch(params["requestId"])
            or type(params["storagePath"]) is not str or Path(params["storagePath"]).resolve() != Path(brain.engine_path).parent.resolve()):
        raise ValueError("saved idle display needs its exact loaded brain/source and main-issued read")
    retry_saved_presentation_cleanup(brain)
    source = _SavedPrefixSource(_KEY, brain)
    result = {"format": "omni-idle-speech-saved-presentation-ack", "version": 1,
        "brainId": brain.brain_id, "requestId": params["requestId"], "found": False}
    try:
        metadata = source.parent()
        from .idle_speech import validate_idle_speech_record, validate_idle_speech_continuation
        if metadata.get("idle_speech") is not None and metadata.get("ultra_idle_speech") is not None:
            raise ValueError("idle display source has ambiguous architecture ownership")
        record = metadata.get("ultra_idle_speech") if metadata.get("ultra_idle_speech") is not None else metadata.get("idle_speech")
        if record is None: return result
        validate_idle_speech_record(record, brain_id=brain.brain_id)
        native = brain.config.hardware_tier == "ultra-workstation"
        if (record["kind"] == "ultra") != native: raise ValueError("idle display source has another architecture")
        binding = record["binding"]
        if (binding["neural" if native else "mutableState"] != metadata.get("mutable_state")
                or binding["memory" if native else "substrate"] != (metadata.get("substrate") or {}).get("persistence")):
            raise ValueError("idle display source differs from its selected parent components")
        continuation = _plain(_member(record["payload"], "continuation"))
        validate_idle_speech_continuation(continuation, brain_id=brain.brain_id)
        if continuation["jobId"] != record["jobId"] or continuation["source"] != record["source"]:
            raise ValueError("idle display continuation has another original job/trace")
        cursor = _member(record["payload"], "cursor")
        # This is only a selected I64 public-prefix projection. Each retained
        # regional tag is explicit; neither activity is decoded or adopted as
        # the current runtime's activity protocol.
        kinds = {"ultra-generation-v1"} if native else {
            "generation", "standard-regional-generation-v1", "standard-regional-generation-v2", "standard-regional-generation-v3"}
        if (type(cursor) is not dict or cursor.get("kind") not in kinds
                or set(cursor) != ({"kind", "fields"} if cursor.get("kind") == "generation" else {"kind", "fields", "activity"})):
            raise ValueError("idle display cursor has another closed source kind")
        presentation = continuation.get("presentation", {"sequence": 0, "utf8Bytes": 0, "outputTokens": 0, "sha256": hashlib.sha256(b"").hexdigest()})
        directory = source.selected(record)
        descriptor, offset, emission = source.generated(record, cursor, directory)
        end = 2 + presentation["outputTokens"]
        if end > emission: raise ValueError("idle display cannot expose private/unpublished frontier bytes")
        common = {"requestId": params["requestId"], "jobId": record["jobId"], "traceId": record["source"]["traceId"]}
        def notify(kind, data): emit(kind, brain_id=brain.brain_id, stream_id=record["jobId"], data={**common, **data})
        source.validate()
        notify("idle-speech-start", {"promptFree": True, "presentation": dict(presentation)})
        if presentation["utf8Bytes"]:
            decoder, digest, position = codecs.getincrementaldecoder("utf8")("strict"), hashlib.sha256(), 0
            for start in range(2, end, _PREFIX_TOKENS):
                source.validate()
                count = min(end - start, _PREFIX_TOKENS)
                raw = os.pread(descriptor, count * 8, offset + start * 8)
                if len(raw) != count * 8: raise ValueError("idle display token range ended before its published frontier")
                values = struct.unpack("<%dq" % count, raw)
                data = bytes(value - 3 for value in values if 3 <= value < 259)
                digest.update(data); delta = decoder.decode(data)
                if delta:
                    notify("idle-speech-prefix", {"sequence": presentation["sequence"], "utf8Offset": position, "delta": delta,
                        "publishedUtf8Bytes": presentation["utf8Bytes"], "prefixSha256": presentation["sha256"], "complete": False})
                    position += len(delta.encode("utf8"))
            if (decoder.decode(b"", final=True) or position != presentation["utf8Bytes"] or digest.hexdigest() != presentation["sha256"]):
                raise ValueError("idle display published-prefix UTF8 checksum differs")
            source.validate()
            notify("idle-speech-prefix", {"sequence": presentation["sequence"], "utf8Offset": position, "delta": "",
                "publishedUtf8Bytes": position, "prefixSha256": presentation["sha256"], "complete": True})
        source.validate()
        result["found"] = True
        return result
    finally:
        try: source.close()
        except BaseException:
            pending = brain.__dict__.setdefault(_RETIRED, [])
            if all(source is not item for item in pending): pending.append(source)
            raise
