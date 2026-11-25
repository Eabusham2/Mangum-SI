"""Two privately issued non-Worker owners of the bounded byte reader.

Direct entry owns the window before generation. Store restore owns it before
decode and verifies decoded bytes against authenticated immutable files, not
against a baseline first observed after allocation callbacks. Neither owner is
a new neural authority or a serialized permission.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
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

import torch


_KEY = object()
_ISSUED = weakref.WeakSet()
_DIRECT = "_chat_finalization_direct_source"
_RESTORE = "_chat_finalization_restore_source"
_ABSENT = object()
_FILE = re.compile(r"t-[0-9]+\.safetensors\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")


def _digest(value):
    from .ultra_execution_sources import fingerprint
    return fingerprint(value)


def _binding(value):
    return (id(value), value.untyped_storage()._cdata, tuple(value.shape), tuple(value.stride()),
        value.storage_offset(), str(value.dtype), str(value.device), int(value._version))


def _stat(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _nodes(value, depth=0):
    if depth > 96: raise ValueError("finalization source exceeds its closed wire depth")
    if type(value) is dict:
        return 1 + sum(_nodes(part, depth + 1) for part in value.values())
    if type(value) in (list, tuple): return 1 + sum(_nodes(part, depth + 1) for part in value)
    if value is None or type(value) in (str, int, bool, float): return 1
    raise ValueError("restore source must be its actual closed encoded manifest")


class _Scope:
    def _init(self, key, brain, root, slot):
        from .brain import AdaptiveBrain
        from .offload import ResourcePolicy
        if (key is not _KEY or type(brain) is not AdaptiveBrain or type(root) is not AdaptiveBrain
                or not isinstance(root.resource_policy, ResourcePolicy) or brain.resource_policy is not root.resource_policy):
            raise ValueError("finalization source requires its actual Brain and allocation owner")
        self.brain, self.root, self.policy = brain, root, root.resource_policy
        self.device = torch.device(brain.device)
        self.manager, self.thread, self.slot = self.policy.device_resources, threading.get_ident(), slot
        self.source_reader = self.cursor = None
        self._phase, self._state, self._call_active = "prepare", "preparing", False
        _ISSUED.add(self)
        for owner in (brain, root):
            if owner.__dict__.get(slot) is not None:
                raise RuntimeError("another actual finalization source already owns this entry")
        for owner in (brain, root): owner.__dict__[slot] = self

    def require(self):
        if (self not in _ISSUED or self._state == "closed" or threading.get_ident() != self.thread
                or self.brain.resource_policy is not self.policy or self.root.resource_policy is not self.policy
                or self.policy.device_resources is not self.manager or torch.device(self.brain.device) != self.device
                or any(owner.__dict__.get(self.slot) is not self for owner in (self.brain, self.root))):
            raise ValueError("finalization source changed its original thread/Brain/device/allocation identity")
        return self

    def bind_source_reader(self, reader):
        from .chat_finalization_tensor_reader import FinalizationSourceReader
        self.require()
        if type(reader) is not FinalizationSourceReader or reader.scope is not self:
            raise ValueError("finalization source cannot borrow an unissued byte reader")
        if self.source_reader not in (None, reader): raise ValueError("source already owns another reader")
        self.source_reader = reader

    def require_source_reader(self, reader):
        self.require()
        if reader is not self.source_reader: raise ValueError("finalization source changed its actual prepaid reader")
        reader.require_owner(self)

    def close(self):
        if self._state == "closed": return
        self.require()
        self._require_retirement()
        if self._phase is not None or self._call_active:
            raise RuntimeError("cannot retire an active original finalization source")
        self._phase = "close"
        try:
            if self.source_reader is not None: self.source_reader.close()
            self._close_metadata()
        except BaseException as error:
            self._state = "retiring"; error.retirement_owner = self
            raise
        finally: self._phase = None
        for owner in (self.brain, self.root):
            if owner.__dict__.get(self.slot) is self: owner.__dict__.pop(self.slot)
        self._state = "closed"
        self.brain = self.root = self.cursor = self.source_reader = None

    def _require_retirement(self):
        cursor = self.cursor
        if (cursor is not None and not cursor._closed and cursor.__dict__.get("_source_owner") is self
                and cursor._phase != "cleanup"):
            raise RuntimeError("the original cursor must own finalization source retirement")

    def _close_metadata(self): pass
    retry_cleanup = close


class DirectFinalizationSourceScope(_Scope):
    def __init__(self, key, brain):
        from .chat_finalization import _inherited_owner
        session = _inherited_owner(brain)
        self._init(key, brain, brain if session is None else session.root, _DIRECT)
        self.session = session

    def prepare(self):
        from .chat_finalization_tensor_reader import FinalizationSourceReader
        self.require()
        try: FinalizationSourceReader.for_direct(self)
        except BaseException as operation:
            self._phase = None
            try: self.close()
            except BaseException as cleanup:
                cleanup.operation_error = operation
                raise cleanup from operation
            raise
        self._phase, self._state = None, "ready"
        return self

    def leave(self):
        self.require()
        cursor = self.brain.__dict__.get("_native_chat_finalization_cursor")
        if cursor is not None and cursor.__dict__.get("_source_owner") is self:
            self.cursor = cursor
            return  # Pending original tensor/context/window remain owned.
        self.close()


class RestoreFinalizationSourceScope(_Scope):
    def __init__(self, key, permit):
        permit.require()
        from .chat_finalization import _inherited_owner
        session = _inherited_owner(permit.brain)
        self._init(key, permit.brain, permit.brain if session is None else session.root, _RESTORE)
        self.permit, self.store, self.manifest = permit, permit.store, permit.manifest
        self.encoded, self.files = self.manifest["payload"], self.manifest["files"]
        self._manifest_hash = _digest(self.manifest)
        self._metadata = None
        self._created, self._pages, self._file_records = {}, {}, {}
        self.reader = self.payload = self.context = self.receipt = None
        self._live = False
        permit.scope = self

    def require(self):
        super().require()
        self.permit.require_source(self)
        if (self.manifest["payload"] is not self.encoded or self.manifest["files"] is not self.files
                or _digest(self.manifest) != self._manifest_hash):
            raise ValueError("authenticated finalization source manifest changed through a callback")
        return self

    def prepare(self):
        from .chat_finalization_tensor_reader import FinalizationSourceReader
        self.require()
        try:
            # Actual encoded-source capacity, not a fixed leaf/token limit.
            amount = 131072 + _nodes(self.encoded) * 4096 + len(self.files) * 4096
            self._metadata = self.policy.reserve_ram(amount, "authenticated finalization decoded-source records")
            self.require()
            FinalizationSourceReader.for_restore(self)
        except BaseException as operation:
            self._phase = None
            try: self.close()
            except BaseException as cleanup:
                cleanup.operation_error = operation
                raise cleanup from operation
            raise
        self._phase, self._state = None, "decoding"
        return self

    def attach_reader(self, reader):
        from .execution_state_codec import ExecutionStateReader
        from .ultra_execution_tensor_reader import UltraExecutionStateReader
        self.require()
        if (self.reader is not None or type(reader) not in (ExecutionStateReader, UltraExecutionStateReader)
                or reader.directory != self.store.root / self.manifest["checkpointId"]
                or reader.files is not self.files or reader.policy is not self.policy):
            raise ValueError("restore records need their actual selected execution reader")
        self.reader = reader

    def _file(self, name):
        self.require()
        if type(name) is not str or not _FILE.fullmatch(name): raise ValueError("unknown finalization tensor source file")
        descriptor = self.files.get(name)
        path = self.reader.directory / name
        if name in self._file_records:
            record = self._file_records[name]
            if _stat(path.stat(follow_symlinks=False)) != record[0]: raise ValueError("immutable finalization source file changed")
            return record
        if (type(descriptor) is not dict or set(descriptor) != {"sha256", "bytes", "shape", "dtype", "device"}
                or type(descriptor["sha256"]) is not str or not _SHA.fullmatch(descriptor["sha256"])):
            raise ValueError("finalization tensor lost its authenticated file descriptor")
        handle = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            before = os.fstat(handle)
            if not stat.S_ISREG(before.st_mode) or before.st_size != descriptor["bytes"]:
                raise ValueError("finalization tensor file has changed ownership/type/size")
            prefix = os.read(handle, 8)
            if len(prefix) != 8: raise ValueError("truncated finalization tensor header")
            size = struct.unpack("<Q", prefix)[0]
            if not 2 <= size <= 65536: raise ValueError("finalization tensor header exceeds bounded source wire")
            raw = os.read(handle, size)
            def closed(pairs):
                result = {}
                for key, value in pairs:
                    if key in result: raise ValueError("duplicated finalization source header")
                    result[key] = value
                return result
            header = json.loads(raw, object_pairs_hook=closed)
            if set(header) not in ({"activity"}, {"activity", "__metadata__"}): raise ValueError("non-activity source tensor")
            spec = header["activity"]
            from .bounded_tensor_io import _DTYPES
            if (type(spec) is not dict or set(spec) != {"dtype", "shape", "data_offsets"}
                    or spec["dtype"] not in _DTYPES or spec["shape"] != descriptor["shape"]
                    or str(_DTYPES[spec["dtype"]]) != descriptor["dtype"]):
                raise ValueError("authenticated finalization source geometry changed")
            width = {torch.bool: 1, torch.uint8: 1, torch.int8: 1, torch.int16: 2, torch.int32: 4,
                torch.int64: 8, torch.float16: 2, torch.bfloat16: 2, torch.float32: 4, torch.float64: 8}[_DTYPES[spec["dtype"]]]
            count = math.prod(spec["shape"]) * width
            if spec["data_offsets"] != [0, count] or 8 + size + count != before.st_size:
                raise ValueError("finalization source tensor byte coverage changed")
            full, data = hashlib.sha256(), hashlib.sha256()
            full.update(prefix); full.update(raw)
            while True:
                chunk = os.read(handle, 65536)
                if not chunk: break
                full.update(chunk); data.update(chunk)
            if (full.hexdigest() != descriptor["sha256"] or _stat(before) != _stat(os.fstat(handle))
                    or _stat(before) != _stat(path.stat(follow_symlinks=False))):
                raise ValueError("immutable finalization source changed during its bounded read")
            record = (_stat(before), tuple(spec["shape"]), descriptor["dtype"], count, data.hexdigest())
            self._file_records[name] = record
            return record
        finally: os.close(handle)

    def record_tensor(self, reader, name, value):
        self.require()
        if reader is not self.reader or self._state != "decoding" or type(value) is not torch.Tensor:
            raise ValueError("decoded tensor has no exact active restore record owner")
        record = self._file(name)
        if tuple(value.shape) != record[1] or str(value.dtype) != record[2]: raise ValueError("decoded tensor changed authenticated geometry")
        self._created[id(value)] = (weakref.ref(value), name, _binding(value))

    def verify_file_reader(self, reader, name):
        self.require()
        if reader is not self.reader or self._state != "decoding":
            raise ValueError("immutable tensor proof requires its actual decoding Store reader")
        return self._file(name)

    def record_page(self, reader, name, pager, identifier):
        self.require()
        if reader is not self.reader or self._state != "decoding" or pager is not reader.pager:
            raise ValueError("decoded activity page has another restore source owner")
        self._file(name)
        self._pages[(id(pager), identifier)] = (weakref.ref(pager), name)

    def bind_payload(self, reader, payload):
        from .chat_finalization import NativeChatFinalizationCursor
        self.require()
        if (reader is not self.reader or self.payload is not None or type(payload) is not dict
                or type(payload.get("cursor")) is not NativeChatFinalizationCursor
                or payload["cursor"]._state != "unbound" or type(payload.get("context")) is not dict):
            raise ValueError("restore source cannot bind a substitute decoded payload")
        self.payload, self.context, self.cursor = payload, payload["context"], payload["cursor"]
        self._state = "decoded"
        self.source_reader.bind_sources(self.cursor)

    def _verify(self, encoded, actual, reader, *, path=(), receipt=None, depth=0):
        if depth > 96: raise ValueError("decoded finalization exceeds its closed source depth")
        if encoded is None or type(encoded) in (str, int, bool, float):
            if receipt is not None and path == ("context", "generation_started_at"):
                if actual != receipt.runtime_started_at: raise ValueError("unauthorized finalization elapsed-time rebase")
            elif type(encoded) is not type(actual) or encoded != actual: raise ValueError("decoded finalization scalar differs from immutable source")
            return
        if type(encoded) is not dict: raise ValueError("unknown encoded finalization source")
        kind = encoded.get("kind")
        if kind == "tensor":
            name = encoded["file"]
            record = self._created.get(id(actual))
            if (type(actual) is not torch.Tensor or record is None or record[0]() is not actual
                    or record[1] != name or record[2] != _binding(actual)):
                raise ValueError("decoded finalization tensor lost its original source-file binding")
            source = self._file(name)
            if reader.digest(actual) != source[4]: raise ValueError("decoded finalization tensor differs from authenticated immutable raw bytes")
            return
        if kind == "native-chat-finalization-v1":
            from .chat_finalization import NativeChatFinalizationCursor
            if type(actual) is not NativeChatFinalizationCursor: raise ValueError("decoded finalization changed cursor protocol")
            return self._verify(encoded["fields"], actual.record(), reader, path=(*path, "record"), receipt=receipt, depth=depth + 1)
        if kind == "map":
            entries = encoded["entries"]
            expected = {row[0] for row in entries}
            extra = {"before_parameters"} if receipt is not None and path == ("context",) else set()
            if type(actual) is not dict or len(expected) != len(entries) or set(actual) != expected | extra:
                raise ValueError("decoded finalization mapping differs from its closed immutable source")
            if extra and actual["before_parameters"] is not receipt.journal: raise ValueError("restored journal changed its actual Store owner")
            for name, child in entries:
                self._verify(child, actual[name], reader, path=(*path, name), receipt=receipt, depth=depth + 1)
            return
        if kind in ("list", "tuple", "set"):
            expected_type = {"list": list, "tuple": tuple, "set": set}[kind]
            if type(actual) is not expected_type or len(actual) != len(encoded["items"]): raise ValueError("decoded source sequence changed")
            if kind == "set":
                if any(type(value) not in (str, int, bool) for value in actual): raise ValueError("unknown finalization set leaf")
                if actual != set(encoded["items"]): raise ValueError("decoded source set changed")
                return
            for index, (child, value) in enumerate(zip(encoded["items"], actual)):
                self._verify(child, value, reader, path=(*path, str(index)), receipt=receipt, depth=depth + 1)
            return
        if kind in ("paged-sequence", "saved-activity"):
            from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
            if type(actual) is not (PagedTensorSequence if kind == "paged-sequence" else SavedActivityTensor):
                raise ValueError("decoded source changed its exact activity-page protocol")
            if list(actual.shape) != encoded["shape"] or len(actual.pages) != len(encoded["pages"]): raise ValueError("decoded source page coverage changed")
            if kind == "paged-sequence" and (actual.axis != encoded["axis"] or actual.ends != encoded["ends"]
                    or actual._page_tokens != encoded.get("pageTokens")):
                raise ValueError("decoded source page chronology changed")
            for item, identifier in zip(encoded["pages"], actual.pages):
                claim = self._pages.get((id(actual.pager), identifier))
                if claim is None or claim[0]() is not actual.pager or claim[1] != item["file"]: raise ValueError("decoded page has another source file")
                original = self._file(item["file"])
                with actual.pager._state_lock:
                    page = actual.pager._pages[identifier]
                    raw = (reader.digest(page.tensor) if page.tensor is not None else
                        actual.pager.content_signatures((identifier,), chunk_bytes=65536)[0][4])
                    if page.shape != original[1] or str(page.dtype) != original[2] or page.size != original[3] or raw != original[4]:
                        raise ValueError("decoded page differs from its authenticated original bytes")
            return
        if kind == "recall-view":
            from .execution_state_codec import SuspendedRecallView, file_digest
            if type(actual) is not SuspendedRecallView or len(actual) != encoded["count"]: raise ValueError("decoded recall source changed")
            name = encoded["file"]; target = self.reader.directory / name
            source_path = actual.state.connection.execute("PRAGMA database_list").fetchone()[2]
            if (Path(source_path) != target or file_digest(target) != self.files[name]["sha256"]
                    or Path(str(target) + "-wal").exists() and Path(str(target) + "-wal").stat().st_size):
                raise ValueError("decoded recall bytes changed from their immutable source")
            return
        raise ValueError("unmapped typed finalization source protocol: " + str(kind))

    def verify_decoded_sources(self, reader, cursor):
        self.require_source_reader(reader)
        if cursor is not self.cursor or self._state not in ("decoded", "live"):
            raise ValueError("authenticated verification has another actual decoded cursor")
        self._verify(self.encoded, self.payload, reader, receipt=self.receipt)

    @contextmanager
    def decoded_guard(self):
        self.require()
        with self.source_reader.admission_guard(self.cursor):
            with self.source_reader.read_scope(self.cursor): self.verify_decoded_sources(self.source_reader, self.cursor)
            operation = None
            try: yield
            except BaseException as error:
                operation = error; raise
            finally:
                try:
                    with self.source_reader.read_scope(self.cursor): self.verify_decoded_sources(self.source_reader, self.cursor)
                except BaseException as error:
                    if operation is not None: error.operation_error = operation
                    raise

    def stage_binding(self, receipt):
        from .execution_checkpoint import _VerifiedFinalizationRestore
        self.require()
        if (type(receipt) is not _VerifiedFinalizationRestore or not receipt.active or receipt.bound
                or receipt.store is not self.store or receipt.brain is not self.brain
                or receipt.payload is not self.payload or receipt.source_scope is not self):
            raise ValueError("source binding needs its actual private Store receipt")
        self.receipt = receipt

    def require_live_transition(self, cursor, receipt):
        self.require()
        if self._live or self.receipt is not receipt or cursor is not self.cursor:
            raise ValueError("authenticated source transition is already consumed or foreign")
        receipt.require_bound(cursor, self.brain, self.context)
        with self.source_reader.read_scope(cursor):
            self._verify(self.encoded, self.payload, self.source_reader, receipt=receipt)

    def adopt_live(self, cursor, receipt):
        self.require_live_transition(cursor, receipt)
        if not self.source_reader._restored_live:
            raise ValueError("live source publication requires its completed authenticated reader transfer")
        self._live, self._state = True, "live"

    def _close_metadata(self):
        if self._metadata is not None: self._metadata.release(); self._metadata = None
        self._created.clear(); self._pages.clear(); self._file_records.clear()

    def close(self):
        if self._state == "closed": return
        self._require_retirement()
        if (self.reader is not None and getattr(self.reader, "_phase", None) != "close"
                and not getattr(self.reader, "_finalization_closing", False)):
            self.require()
            if self._phase is not None: raise RuntimeError("cannot recursively retire decoded source records")
            self._phase = "close-reader"
            try: self.reader.close()
            except BaseException as error:
                self._state = "retiring"; self.permit.retained = True; error.retirement_owner = self
                raise
            finally: self._phase = None
        super().close()
        self.permit.retire()
        self.permit = self.reader = self.payload = self.context = self.receipt = None
        self.store = self.manifest = self.encoded = self.files = None

    retry_cleanup = close


def require_finalization_reader_owner(scope):
    if type(scope) not in (DirectFinalizationSourceScope, RestoreFinalizationSourceScope) or scope not in _ISSUED:
        raise ValueError("byte reader has no exact privately issued direct/restore owner")
    return scope.require()


def require_finalization_reader_borrow(original, borrower, reader):
    """One authenticated restored window, lent without changing its owner."""
    from .chat_output_custody import ChatOutputRequest, require_chat_output_request
    if type(original) is not RestoreFinalizationSourceScope:
        raise ValueError("only an authenticated stored source can lend its original byte window")
    require_finalization_reader_owner(original)
    require_chat_output_request(borrower)
    cursor = original.cursor
    if (type(borrower) is not ChatOutputRequest or reader is not original.source_reader
            or borrower.__dict__.get("_restored_source_cursor") is not cursor
            or borrower.source_reader not in (None, reader) or borrower.brain is not original.brain
            or borrower.root is not original.root or borrower.policy is not original.policy
            or borrower.policy.device_resources is not original.manager or borrower.thread != original.thread
            or cursor.verified_source_reader() is not reader):
        raise ValueError("restored reader borrow changed actual request/source/allocation custody")
    origin = cursor.restore_origin_record()
    if (origin["brainId"] != borrower.root.brain_id or origin["originalRequestId"] != borrower.request_id
            or origin["originalMethod"] != borrower.method or origin["turnId"] != borrower.turn_id
            or origin["inputSha256"] != borrower.input_sha256 or origin["executionId"] != borrower.execution_id):
        raise ValueError("restored reader borrow changed the authenticated original invocation")
    return original


def finalization_reader_sources(scope, cursor):
    require_finalization_reader_owner(scope)
    from .chat_finalization import NativeChatFinalizationCursor, _ISSUED as issued, _tree
    from .ultra_execution_sources import tensor_leaves
    if type(cursor) is not NativeChatFinalizationCursor or cursor not in issued or cursor._closed:
        raise ValueError("source inventory requires its actual issued finalizer")
    if type(scope) is RestoreFinalizationSourceScope:
        if scope.cursor is not cursor or scope.context is not scope.payload["context"]:
            raise ValueError("decoded source inventory changed its actual payload identity")
        context = scope.context
    else:
        if (cursor.brain is not scope.brain or cursor.root is not scope.root or cursor._source_owner is not scope
                or any(owner.__dict__.get("_native_chat_finalization_cursor") is not cursor for owner in (scope.brain, scope.root))):
            raise ValueError("direct source inventory changed its original cursor ownership")
        context = cursor.context
    yield from tensor_leaves(_tree(context, cursor.metadata))


def current_direct_source(brain):
    value = brain.__dict__.get(_DIRECT)
    if value is not None:
        require_finalization_reader_owner(value)
        if type(value) is not DirectFinalizationSourceScope or value.brain is not brain:
            raise ValueError("direct entry has another original source owner")
    return value


def prepare_restore_source(permit):
    return RestoreFinalizationSourceScope(_KEY, permit).prepare()


def finalization_source_lifetime(method):
    """Actual Brain entry only; never decorate/reissue a caller-supplied body."""
    @wraps(method)
    def wrapped(brain, *args, **kwargs):
        from .brain import AdaptiveBrain
        if type(brain) is not AdaptiveBrain: raise ValueError("direct source entry needs its actual Brain method")
        current = getattr(AdaptiveBrain, method.__name__)
        while current is not wrapped and hasattr(current, "__wrapped__"): current = current.__wrapped__
        if current is not wrapped: raise ValueError("direct source issuer is detached from its actual Brain entry")
        if brain.__dict__.get("_chat_output_request") is not None:
            return method(brain, *args, **kwargs)  # Existing actual Worker owner/window.
        if method.__name__ == "resume_chat":
            from .chat_finalization import NativeChatFinalizationCursor
            payload = args[0] if args else kwargs.get("payload")
            cursor = payload.get("cursor") if type(payload) is dict else None
            if type(cursor) is NativeChatFinalizationCursor and cursor._source_reader is not None:
                cursor.require_verified_restoration(brain, inherited_session=cursor.inherited_session)
                return method(brain, *args, **kwargs)  # Same authenticated stored window.
        scope = current_direct_source(brain)
        if scope is not None:
            raise RuntimeError("the original direct call already owns a source window; finish its retained cursor")
        scope = DirectFinalizationSourceScope(_KEY, brain).prepare()
        scope._call_active = True
        try: return method(brain, *args, **kwargs)
        finally:
            scope._call_active = False
            if scope._state != "closed": scope.leave()
    return wrapped
