"""Typed Store2 bytes for the one accepted Ultra working continuation.

Only transient tensors/readout pages and the exact source ledger are encoded.
There is no model constructor, pickle, global RNG, historical text lookup or
whole-history tensor stack. The actual working-owner boundary must remain
held while these bounded sources stream and through the parent's final CAS.
"""
from __future__ import annotations

import builtins
from contextlib import contextmanager
from functools import partial
import gc
import operator
import sys

import torch

from .ultra_host_activity_state import tensor_record, tensor_bytes, decode_tensor, _DTYPES, _json
from . import ultra_host_activity_state as _host_codec, jsonl_span_runtime as _tree_runtime
from .ultra_native_cortical_runtime import UltraGenerationActivityState
from .working_attention_paging import PagedTensorSequence
from . import working_page_records as _shared_pages


FORMAT = "omni-ultra-accepted-working-state"
VERSION = 1
_MAX = (1 << 53) - 1
_TREE_MIN_STRINGS = 8192  # Typed-codec crossover, not a user data limit.
_TREE_LEGACY = (sys.platform == "darwin" and sys.implementation.name == "cpython" and sys.version_info[:3] == (3, 11, 9))
_TREE_PROFILE, _TREE_TRACE = _tree_runtime.PROFILE, _tree_runtime.TRACE
_tree_profile, _tree_trace = _tree_runtime.profile, _tree_runtime.trace
_TREE_TYPE, _TREE_LEN, _TREE_MAP, _TREE_ALL = type, len, map, all
_TREE_IS_STRING = partial(operator.is_, str)
_TREE_SYS, _TREE_BUILTINS = vars(sys), vars(builtins)
_TREE_BUILTIN_PINS = tuple((name, _TREE_BUILTINS[name]) for name in (
    "all", "map", "type", "len", "str", "bool", "dict", "iter", "tuple", "list", "sum"))


def _bulk_plain_strings(values):
    # A CPU-only typed transform. No remembered proof, cache, buffer or
    # reference to an older prefix; look only at the current exact entries.
    if _TREE_SYS.get("monitoring") is not None or not _tree_runtime.configured():
        return False
    for name, expected in _TREE_BUILTIN_PINS:
        if _TREE_BUILTINS.get(name) is not expected or name in _TREE_NAMESPACE or name in _TREE_HOST_NAMESPACE:
            return False
    for namespace, name, expected in _TREE_TYPE_PINS:
        if namespace.get(name) is not expected:
            return False
    for namespace, name, fn, _code, address, _defaults, argument in _TREE_CALLABLES:
        if (namespace.get(name) is not fn or not _tree_runtime.matches(fn, address)
                or not _tree_runtime.matches_defaults(fn, argument)):
            return False
    if _json is not _TREE_CALLABLES[-1][2] or _tree_profile() is not None or _tree_trace() is not None:
        return False
    return _TREE_ALL(_TREE_MAP(_TREE_IS_STRING, _TREE_MAP(_TREE_TYPE, values)))


class UltraWorkingStateError(ValueError): pass


def _page_record(sequence, index, chunk_bytes, device_read=None):
    return _shared_pages._page_record(sequence, index, chunk_bytes, device_read, UltraWorkingStateError)


def _dtype(value):
    return _shared_pages.dtype_name(value, error=UltraWorkingStateError)


def _sequence_page_records(sequence, chunk_bytes, device_read=None):
    return _shared_pages.sequence_page_records(sequence, chunk_bytes, device_read, error=UltraWorkingStateError)


def _sequence(value):
    return _shared_pages.validate_sequence_record(value, error=UltraWorkingStateError)


def _metadata_size(value):
    kind = type(value)
    if kind is UltraGenerationActivityState:
        if value.state is None: raise UltraWorkingStateError("accepted working capsule was closed")
        return 1024 + _metadata_size(value.state)
    if kind is PagedTensorSequence: return 2048 + len(value.pages) * 1024
    if kind is torch.Tensor: return 1024
    if kind is dict: return 1024 + sum(256 + len(key) * 4 + _metadata_size(item) for key, item in value.items())
    if kind in (tuple, list):
        if (_TREE_LEGACY and sys.getprofile is _TREE_PROFILE and sys.gettrace is _TREE_TRACE
                and _tree_profile() is None and _tree_trace() is None and not gc.callbacks
                and _TREE_LEN(value) >= _TREE_MIN_STRINGS and _bulk_plain_strings(value)):
            return 512 + 384 * len(value) + 4 * sum(map(len, value))
        return 512 + sum(128 + _metadata_size(item) for item in value)
    if kind is str: return 256 + len(value) * 4
    _json(value)
    return 128


def _encode(value, chunk_bytes, depth=0, device_read=None):
    if depth > 96: raise UltraWorkingStateError("accepted working tree exceeds its closed nesting contract")
    kind = type(value)
    if kind is torch.Tensor:
        if value.device.type != "cpu":
            if device_read is None: raise UltraWorkingStateError("GPU accepted tensor needs its exact held addressed source family")
            return {"kind": "tensor", "value": device_read.tensor_record(value)}
        return {"kind": "tensor", "value": tensor_record(value, chunk_bytes)}
    if kind is UltraGenerationActivityState:
        if value.state is None: raise UltraWorkingStateError("accepted working capsule was closed")
        return {"kind": "activity", "fields": _encode(value.state, chunk_bytes, depth + 1, device_read)}
    if kind is PagedTensorSequence:
        if (value._closed or len(value.pages) != len(value.ends)
                or any(type(end) is not int or end <= (0 if index == 0 else value.ends[index - 1])
                    for index, end in enumerate(value.ends))
                or (value.ends[-1] if value.ends else 0) != value.length):
            raise UltraWorkingStateError("accepted working readout sequence has incomplete source pages")
        ends, pages = _sequence_page_records(value, chunk_bytes, device_read)
        return {"kind": "sequence", "shape": tuple(value.shape), "dtype": _dtype(value.dtype),
            "axis": value.axis, "ends": ends, "pageTokens": value._page_tokens, "pages": pages}
    if kind is dict:
        if any(type(key) is not str for key in value): raise UltraWorkingStateError("accepted working mapping keys must be textual")
        return {"kind": "map", "entries": tuple((key, _encode(item, chunk_bytes, depth + 1, device_read)) for key, item in value.items())}
    if kind in (tuple, list):
        if (_TREE_LEGACY and sys.getprofile is _TREE_PROFILE and sys.gettrace is _TREE_TRACE
                and _tree_profile() is None and _tree_trace() is None and not gc.callbacks
                and type(depth) is int and 0 <= depth < 96
                and _TREE_LEN(value) >= _TREE_MIN_STRINGS and _bulk_plain_strings(value)):
            # tuple(iter(x)) is an independent tuple even for tuple input.
            return {"kind": "tuple" if kind is tuple else "list", "items": tuple(iter(value))}
        return {"kind": "tuple" if kind is tuple else "list", "items": tuple(_encode(item, chunk_bytes, depth + 1, device_read) for item in value)}
    _json(value)
    return value


@contextmanager
def capture_working_state(boundary, *, resources, chunk_bytes=65536):
    record = boundary.portable()
    lease = resources.acquire(65536 + _metadata_size(record) * 2, "Ultra accepted working Store2 typed metadata")
    try:
        state = {"format": FORMAT, "version": VERSION, "tree": _encode(record, chunk_bytes, device_read=getattr(boundary, "device_read", None))}
        with boundary.read_scope(): boundary.validate()
        yield state
        with boundary.read_scope(): boundary.validate()
    finally:
        try: lease.release()
        except BaseException as error:
            error.retirement_owner = lease
            raise


def _inspect(value, depth=0):
    if depth > 96: raise UltraWorkingStateError("stored accepted working tree nesting is invalid")
    if type(value) is not dict:
        _json(value)
        if type(value) in (list, tuple): raise UltraWorkingStateError("stored working collections need their explicit typed envelope")
        return 0, 0
    kind = value.get("kind")
    if kind == "tensor" and set(value) == {"kind", "value"}: return tensor_bytes(value["value"]), 0
    if kind == "sequence": return 0, _sequence(value)
    if kind == "activity" and set(value) == {"kind", "fields"}: return _inspect(value["fields"], depth + 1)
    if kind == "map" and set(value) == {"kind", "entries"}:
        entries = value["entries"]
        if (type(entries) is not tuple or any(type(item) is not tuple or len(item) != 2 or type(item[0]) is not str for item in entries)
                or len({key for key, _item in entries}) != len(entries)):
            raise UltraWorkingStateError("stored accepted working mapping has duplicate or invalid keys")
        children = (item for _key, item in entries)
    elif kind in ("tuple", "list") and set(value) == {"kind", "items"} and type(value["items"]) is tuple:
        if (_TREE_LEGACY and sys.getprofile is _TREE_PROFILE and sys.gettrace is _TREE_TRACE
                and _tree_profile() is None and _tree_trace() is None and not gc.callbacks
                and type(depth) is int and 0 <= depth < 96
                and _TREE_LEN(value["items"]) >= _TREE_MIN_STRINGS and _bulk_plain_strings(value["items"])):
            return 0, 0
        children = iter(value["items"])
    else: raise UltraWorkingStateError("stored accepted working tree has an unsupported typed node")
    resident, page = 0, 0
    for item in children:
        size, maximum = _inspect(item, depth + 1); resident += size; page = max(page, maximum)
    if resident > _MAX or page > _MAX: raise UltraWorkingStateError("stored working bytes exceed exact admission bounds")
    return resident, page


class StagedWorkingState:
    """Admitted decode values live until verified native owners adopt copies."""
    def __init__(self, state, *, resources, pager):
        if (type(state) is not dict or set(state) != {"format", "version", "tree"} or state["format"] != FORMAT
                or type(state["version"]) is not int or state["version"] != VERSION):
            raise UltraWorkingStateError("stored accepted working state has another exact format")
        resident, page = _inspect(state["tree"])
        self.record, self._owners, self._lease, self._borrows = None, [], None, 0
        self._lease = resources.acquire(resident + page * 4 + 262144,
            "Ultra final accepted working decode values and bounded page transfer")
        try: self.record = self._decode(state["tree"], pager)
        except BaseException:
            self.close(); raise

    def _decode(self, value, pager):
        if type(value) is not dict: return value
        kind = value["kind"]
        if kind == "tensor": return decode_tensor(value["value"])
        if kind == "activity":
            result = UltraGenerationActivityState(self._decode(value["fields"], pager))
            self._owners.append(result)
            return result
        if kind == "sequence":
            if pager is None: raise UltraWorkingStateError("accepted working pages need their actual admitted working pager")
            result = PagedTensorSequence(pager, value["shape"], _DTYPES[value["dtype"]], value["axis"])
            self._owners.append(result)
            result._page_tokens = value["pageTokens"]
            for page, end in zip(value["pages"], value["ends"]):
                result.pages.append(pager.save_page(decode_tensor(page), retained_context=True))
                result.ends.append(end)
                result._shape[result.axis] = end
            return result
        if kind == "map": return {key: self._decode(item, pager) for key, item in value["entries"]}
        if (_TREE_LEGACY and sys.getprofile is _TREE_PROFILE and sys.gettrace is _TREE_TRACE
                and _tree_profile() is None and _tree_trace() is None and not gc.callbacks
                and type(self) is _TREE_STAGE_CLASS and StagedWorkingState is _TREE_STAGE_CLASS
                and type(kind) is str and kind in ("tuple", "list") and type(value["items"]) is tuple
                and _TREE_LEN(value["items"]) >= _TREE_MIN_STRINGS and _bulk_plain_strings(value["items"])
                and all(_TREE_STAGE_CLASS.__dict__.get(field) is original for field, original in _TREE_STAGE_MEMBERS)
                and "_decode" not in self.__dict__):
            return tuple(iter(value["items"])) if kind == "tuple" else list(value["items"])
        items = [self._decode(item, pager) for item in value["items"]]
        return tuple(items) if kind == "tuple" else items

    def close(self):
        if self._borrows:
            raise RuntimeError("cannot close borrowed accepted working decode values")
        try:
            while self._owners:
                self._owners[-1].close(); self._owners.pop()
            self.record = None
            if self._lease is not None:
                self._lease.release(); self._lease = None
        except BaseException as error:
            error.retirement_owner = self
            raise

    @contextmanager
    def borrow_record(self):
        """Retain existing decode admission during trusted target staging."""
        if self.record is None or self._lease is None:
            raise RuntimeError("accepted working decode values were closed")
        self._borrows += 1
        try: yield self.record
        finally: self._borrows -= 1


_TREE_NAMESPACE, _TREE_HOST_NAMESPACE = globals(), vars(_host_codec)
_TREE_TYPE_PINS = tuple((namespace, name, namespace[name]) for namespace, name in (
    (_TREE_NAMESPACE, "UltraGenerationActivityState"), (_TREE_NAMESPACE, "PagedTensorSequence"),
    (_TREE_NAMESPACE, "torch"), (vars(torch), "Tensor")))
_TREE_STAGE_CLASS = StagedWorkingState
_TREE_STAGE_MEMBERS = tuple((name, StagedWorkingState.__dict__.get(name))
    for name in ("__dict__", "__getattribute__", "__getattr__"))
_TREE_CALLABLES = tuple((namespace, name, fn, code, id(code), defaults, None if defaults is None else id(defaults))
    for namespace, name in ((_TREE_NAMESPACE, "_metadata_size"), (_TREE_NAMESPACE, "_encode"), (_TREE_NAMESPACE, "_inspect"),
                            (StagedWorkingState.__dict__, "_decode"), (_TREE_HOST_NAMESPACE, "_json"))
    for fn in (namespace[name],) for code, defaults in ((fn.__code__, fn.__defaults__),))

__all__ = ["capture_working_state", "StagedWorkingState", "UltraWorkingStateError"]
