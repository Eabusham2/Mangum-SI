"""Exact, streamed host activity for the explicitly owned Ultra brain.

This joins the real host's liquid/working/afterimage state and private factory
generators to its neural checkpoint. It never reads or restores process RNG,
stacks an unbounded history, or treats temporary activity as learned weights.
The application owner must retain the neural execution boundary around this
source boundary and the final authoritative ``brain.json`` publication.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import fields
import hashlib
import json
import math
import sys
import threading
from types import MethodType

import torch

from .memory_lifecycle import OrganicMemoryLifecycle
from .optimizers import PackedOnlyOptimizer
from .ultra_state_store import ByteSource, VerifiedBlob, _ORIGINAL_VERIFIED_ITER
from . import cpu_prefix_finite as _prefix_finite


FORMAT = "omni-ultra-host-activity"
VERSION = 1
_MAX = (1 << 53) - 1
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32, "float64": torch.float64,
    "int64": torch.int64, "uint8": torch.uint8, "int16": torch.int16,
    "int32": torch.int32, "int8": torch.int8, "bool": torch.bool}
_COUNTS = ("cycle", "settled_experiences", "settled_rest_cycles",
    "expired_afterimages", "reinforcement_events")
_CACHES = ("_starter_action_language_cache", "_starter_action_internal_cache", "_starter_action_target_cache")
_LIFECYCLE_FIELDS = {value.name for value in fields(OrganicMemoryLifecycle) if value.init}
_FENCE = "_ultra_complete_host_activity_boundary"
_PREFIX_FINITE_PROOF = _prefix_finite.prove_finite, id(_prefix_finite.prove_finite.__code__)


class UltraHostActivityError(ValueError):
    pass


def _json(value, depth=0):
    """Validate a closed JSON value without invoking arbitrary copy hooks."""
    if depth > 96:
        raise UltraHostActivityError("Ultra host metadata nesting needs an explicit bounded protocol")
    kind = type(value)
    if value is None or kind in (bool, str):
        return
    if kind is int:
        if not -_MAX <= value <= _MAX:
            raise UltraHostActivityError("Ultra host metadata integer exceeds exact JSON range")
        return
    if kind is float:
        if not math.isfinite(value):
            raise UltraHostActivityError("Ultra host metadata contains a nonfinite number")
        return
    if kind in (tuple, list):
        for item in value: _json(item, depth + 1)
        return
    if kind is dict:
        if any(type(key) is not str for key in value):
            raise UltraHostActivityError("Ultra host metadata keys must be textual")
        for item in value.values(): _json(item, depth + 1)
        return
    raise UltraHostActivityError("Ultra host metadata cannot execute custom serialization")


def metadata_bound(value):
    kind = type(value)
    if kind is str: return 128 + len(value) * 4
    if kind is dict: return 256 + sum(128 + metadata_bound(key) + metadata_bound(item) for key, item in value.items())
    if kind in (tuple, list): return 128 + sum(64 + metadata_bound(item) for item in value)
    return 64


def canonical(value):
    _json(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")


def _tensor(value):
    if (type(value) is not torch.Tensor or value.dtype not in _DTYPES.values()
            or value.device.type != "cpu" or value.layout != torch.strided
            or value.requires_grad or value.grad_fn is not None
            or not value.is_contiguous() or value.storage_offset() != 0):
        raise UltraHostActivityError("Ultra host activity requires exact contiguous owned CPU tensors")
    if value.ndim > 8 or any(type(d) is not int or not 0 <= d <= _MAX for d in value.shape):
        raise UltraHostActivityError("Ultra host tensor geometry is invalid")
    return value.numel() * value.element_size()


def _tensor_chunks(value, chunk_bytes):
    _tensor(value)
    # uint8 views preserve every float bit, including signed zeros. Only one
    # bounded byte slice is copied; no full tensor.numpy().tobytes() mirror.
    raw = value.detach().reshape(-1).view(torch.uint8)
    for start in range(0, raw.numel(), chunk_bytes):
        yield raw[start:start + chunk_bytes].numpy().tobytes()


def tensor_record(value, chunk_bytes, *, device_read=None):
    if type(value) is torch.Tensor and value.device.type != "cpu":
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        if type(device_read) is not UltraDeviceTensorFamily:
            raise UltraHostActivityError("GPU host bytes need their exact addressed frozen source family")
        record = device_read.tensor_record(value)
        if record["dtype"] not in _DTYPES or len(record["shape"]) > 8:
            raise UltraHostActivityError("GPU host activity needs its closed canonical tensor type/geometry")
        return record
    size = _tensor(value)
    if sys.byteorder != "little":
        raise UltraHostActivityError("Ultra host activity needs its explicit little-endian tensor adapter")
    name = next(name for name, dtype in _DTYPES.items() if dtype == value.dtype)
    return {"dtype": name, "shape": tuple(value.shape), "endianness": "little",
        "data": ByteSource(size, lambda: _tensor_chunks(value, chunk_bytes))}


def _tensor_digest(value, chunk_bytes, *, device_read=None):
    if type(value) is torch.Tensor and value.device.type != "cpu":
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        if type(device_read) is not UltraDeviceTensorFamily:
            raise UltraHostActivityError("GPU host signature needs its exact frozen source family")
        return id(value), int(value._version), device_read.digest(value)
    digest = hashlib.sha256()
    digest.update(canonical([str(value.dtype), tuple(value.shape)]))
    for data in _tensor_chunks(value, chunk_bytes): digest.update(data)
    return id(value), int(value._version), digest.digest()


def _generator(value):
    if type(value) is not torch.Generator or value is torch.default_generator or value.device.type != "cpu":
        raise UltraHostActivityError("Ultra checkpoint RNG must belong to its private native domain")
    state = value.get_state()
    if state.dtype != torch.uint8 or state.ndim != 1 or not 1 <= state.numel() <= 65536:
        raise UltraHostActivityError("Ultra private RNG state needs another closed protocol")
    return state


def _lifecycle(brain):
    owner = brain.memory_lifecycle
    if type(owner) is not OrganicMemoryLifecycle:
        raise UltraHostActivityError("Ultra checkpoint needs its actual organic lifecycle owner")
    # The four non-init _legacy_clean_* hints memoize a completed scan, not
    # pending knowledge work. They are regenerable, may legitimately trail an
    # append, and are intentionally excluded from the persisted init fields.
    if type(owner.afterimage_vectors) is not list or type(owner.afterimage_items) is not list:
        raise UltraHostActivityError("Ultra afterimages require exact ordered vector/item owners")
    if len(owner.afterimage_vectors) != len(owner.afterimage_items):
        raise UltraHostActivityError("Ultra afterimage vectors and provenance are not aligned")
    record = {name: getattr(owner, name) for name in _LIFECYCLE_FIELDS if name != "afterimage_vectors"}
    _json(record)
    for name in _COUNTS:
        if type(record[name]) is not int or not 0 <= record[name] <= _MAX:
            raise UltraHostActivityError("Ultra lifecycle event counts are invalid")
    return owner, record


def _controls(brain):
    if (type(brain._optimizer) is not PackedOnlyOptimizer
            or type(brain._optimizer.state) is not dict or brain._optimizer.state
            or type(brain._optimizer.param_groups) is not list or brain._optimizer.param_groups
            or brain._optimizer_offloaded is not False or brain._optimizer_scratch_pointer is not None
            or type(brain.slow_anchors) is not dict or brain.slow_anchors
            or type(brain.slow_importance) is not dict or brain.slow_importance):
        raise UltraHostActivityError("Ultra complete state cannot omit floating optimizer/anchor authority")
    if type(brain.working_memory) is not list or type(brain.workspace_items) is not list:
        raise UltraHostActivityError("Ultra working memory must retain exact ordered host owners")
    if len(brain.working_memory) != len(brain.workspace_items):
        raise UltraHostActivityError("Ultra working patterns and workspace provenance are not aligned")
    _json(brain.workspace_items)


def iter_host_tensor_leaves(brain, host):
    """All actual addressed host activity, without callbacks or byte copies.

    Private generator state stays canonical CPU and is captured independently.
    The composing owner can freeze these leaves together with neural/accepted
    sources before *any* admission callback, not just before this one family.
    """
    _controls(brain)
    lifecycle, _record = _lifecycle(brain)
    def checked(path,value):
        if type(value)is not torch.Tensor:raise UltraHostActivityError("host activity contains a foreign non-Tensor source")
        return path,value
    yield checked(('host','liquid'),brain.liquid_state)
    for index,value in enumerate(brain.working_memory):yield checked(('host','working',str(index)),value)
    for index,value in enumerate(lifecycle.afterimage_vectors):yield checked(('host','afterimage',str(index)),value)
    for name in _CACHES:
        value=getattr(brain,name)
        if value is not None:yield checked(('host','starter',name),value)


def host_tensor_leaves(brain,host):
    return tuple(iter_host_tensor_leaves(brain,host))


class HostActivityBoundary:
    def __init__(self, brain, host, chunk_bytes, *, device_read=None):
        self.brain, self.host, self.chunk_bytes = brain, host, chunk_bytes
        self.device_read = device_read
        self.thread, self.active = threading.get_ident(), True
        _controls(brain)
        lifecycle, record = _lifecycle(brain)
        self.lifecycle, self.lifecycle_record = lifecycle, record
        self.tensors = {"liquid": brain.liquid_state,
            "working": tuple(brain.working_memory), "afterimages": tuple(lifecycle.afterimage_vectors),
            "starter": {name: getattr(brain, name) for name in _CACHES}}
        if any(value is not None and type(value) is not torch.Tensor for value in self.tensors["starter"].values()):
            raise UltraHostActivityError("Ultra starter feature activity contains an unsupported owner")
        self.domain = host.result.registry_domain
        self.growth_rng = _generator(self.domain.generator)
        self.constructor_rng = host.backend.private_rng_state()
        self.constructor_counter = host.backend.committed_counter
        with self.read_scope():
            self.before = self._signature()

    def read_scope(self):
        return nullcontext() if self.device_read is None else self.device_read.validation_window()

    def validation_window(self):
        return nullcontext() if self.device_read is None else self.device_read.hold_validation_window()

    def _signature(self):
        brain = self.brain
        _controls(brain)
        lifecycle, record = _lifecycle(brain)
        if lifecycle is not self.lifecycle:
            raise UltraHostActivityError("Ultra lifecycle owner was replaced during checkpoint")
        tensors = (brain.liquid_state, *brain.working_memory, *lifecycle.afterimage_vectors,
            *(getattr(brain, name) for name in _CACHES if getattr(brain, name) is not None))
        if self.device_read is not None:
            self.device_read.assert_closure(tuple((path, value) for path, value in host_tensor_leaves(brain, self.host)
                if value.device.type != "cpu"))
        return (tuple(_tensor_digest(value, self.chunk_bytes, device_read=self.device_read) for value in tensors),
            hashlib.sha256(canonical([record, brain.workspace_items])).digest(),
            id(self.domain.generator), _tensor_digest(_generator(self.domain.generator), self.chunk_bytes)[2],
            self.host.backend.committed_counter,
            _tensor_digest(self.host.backend.private_rng_state(), self.chunk_bytes)[2])

    def validate(self):
        if (not self.active or self.thread != threading.get_ident()
                or self.brain.__dict__.get(_FENCE) is not self
                or self.host.result.registry_domain is not self.domain):
            raise UltraHostActivityError("Ultra host source validation requires its live exact boundary")
        if self._signature() != self.before:
            raise UltraHostActivityError("Ultra host activity/private RNG changed before complete publication")

    def capture(self):
        with self.read_scope(): self.validate()
        return {"format": FORMAT, "version": VERSION,
            "liquid": tensor_record(self.tensors["liquid"], self.chunk_bytes, device_read=self.device_read),
            "working": tuple(tensor_record(value, self.chunk_bytes, device_read=self.device_read) for value in self.tensors["working"]),
            "lifecycle": self.lifecycle_record,
            "afterimages": tuple(tensor_record(value, self.chunk_bytes, device_read=self.device_read) for value in self.tensors["afterimages"]),
            "workspaceItems": self.brain.workspace_items,
            "starter": {name: None if value is None else tensor_record(value, self.chunk_bytes, device_read=self.device_read)
                for name, value in self.tensors["starter"].items()},
            "growthRng": tensor_record(self.growth_rng, self.chunk_bytes),
            "constructorRng": tensor_record(self.constructor_rng, self.chunk_bytes),
            "constructorCounter": self.constructor_counter,
            "optimizer": {"format": "packed-only-empty", "version": 1}}


@contextmanager
def host_activity_boundary(brain, host, *, resources, chunk_bytes=65536):
    if type(chunk_bytes) is not int or not 4096 <= chunk_bytes <= 16 * 1024 * 1024:
        raise UltraHostActivityError("Ultra activity transfer chunk is invalid")
    if _FENCE in brain.__dict__:
        raise RuntimeError("Ultra host activity checkpoint cannot reenter")
    # Publish the fence before the first resource callback. It is checked by
    # the composing owner and remains owned through retirement callbacks.
    marker = object()
    brain.__dict__[_FENCE] = marker
    lease, boundary, device_read, held = None, None, None, ExitStack()
    try:
        gpu = tuple((path, value) for path, value in host_tensor_leaves(brain, host) if value.device.type != "cpu")
        if gpu:
            from .ultra_device_tensor_state import UltraDeviceTensorFamily, freeze_device_tensors
            held.enter_context(freeze_device_tensors(resources, tuple(value for _path, value in gpu)))
            device_read = held.enter_context(UltraDeviceTensorFamily(resources, gpu, chunk_bytes=min(65536, chunk_bytes)))
        lifecycle, metadata = _lifecycle(brain)
        size = 262144 + chunk_bytes * 8 + metadata_bound([metadata, brain.workspace_items])
        lease = resources.acquire(size, "Ultra complete host activity bounded metadata, private RNG and transfer")
        boundary = HostActivityBoundary(brain, host, chunk_bytes, device_read=device_read)
        brain.__dict__[_FENCE] = boundary
        yield boundary
    finally:
        if boundary is not None: boundary.active = False
        try:
            with ExitStack() as cleanup:
                def release_metadata():
                    if lease is not None:
                        try: lease.release()
                        except BaseException as error:
                            error.retirement_owner = lease
                            raise
                cleanup.callback(release_metadata)
                cleanup.callback(held.close)
        finally:
            if boundary is not None and device_read is not None:
                # Retaining an expired proof must not retain whole GPU source
                # owners after the family has retired. Failed family cleanup
                # keeps its own explicit, separately acknowledged custody.
                boundary.brain = boundary.host = boundary.lifecycle = boundary.tensors = None
                boundary.growth_rng = boundary.constructor_rng = boundary.device_read = None
            brain.__dict__.pop(_FENCE, None)


def tensor_bytes(record):
    if (type(record) is not dict or set(record) != {"dtype", "shape", "endianness", "data"}
            or record["dtype"] not in _DTYPES or record["endianness"] != "little"
            or type(record["shape"]) is not tuple or len(record["shape"]) > 8
            or any(type(value) is not int or not 0 <= value <= _MAX for value in record["shape"])):
        raise UltraHostActivityError("Ultra stored host tensor schema is invalid")
    size = math.prod(record["shape"]) * torch.empty((), dtype=_DTYPES[record["dtype"]]).element_size()
    data = record["data"]
    if (type(data) is not VerifiedBlob or data.size != size) and (type(data) is not bytes or len(data) != size):
        raise UltraHostActivityError("Ultra stored host tensor byte inventory differs")
    return size


def decode_tensor(record, *, _bind_destination=None, _prefix_finite_check=False, _prefix_transfer_ram_policy=None):
    """Caller has already admitted the final destination and transfer scratch."""
    size = tensor_bytes(record)
    if sys.byteorder != "little": raise UltraHostActivityError("Ultra restore requires a little-endian adapter")
    value = torch.empty(record["shape"], dtype=_DTYPES[record["dtype"]], device="cpu")
    if _bind_destination is not None: _bind_destination(value)
    target, offset = value.reshape(-1).view(torch.uint8), 0
    data = record["data"]
    pressure_errors = ()
    if type(data) is VerifiedBlob:
        reader = data.iter_chunks
        original, address = _ORIGINAL_VERIFIED_ITER
        if (_prefix_transfer_ram_policy is not None and type(reader) is MethodType
                and reader.__self__ is data and reader.__func__ is original
                and _prefix_finite.observer.matches(original, address)):
            from .offload import NeuralStateResourcePause
            pressure_errors = (NeuralStateResourcePause,)
            chunks = reader(_optional_prefix_ram_policy=_prefix_transfer_ram_policy)
        else:
            chunks = reader()
    else:
        chunks = (data,)
    try:
        for chunk in chunks:
            stop = offset + len(chunk)
            if stop > size: raise UltraHostActivityError("Ultra host tensor stream grew")
            if chunk: target[offset:stop].copy_(torch.frombuffer(bytearray(chunk), dtype=torch.uint8))
            offset = stop
    except pressure_errors:
        if offset == 0:
            # A quota miss before reading payload is not an outgoing Stop.
            # Do not keep the private destination alive in its traceback.
            # An escaped view still has its original native weak custody.
            value = target = None
        raise
    if offset != size: raise UltraHostActivityError("Ultra host tensor stream was truncated")
    if value.is_floating_point():
        prove, address = _PREFIX_FINITE_PROOF
        if not (_prefix_finite_check is True and size >= (4 << 20) and type(data) is VerifiedBlob
                and _prefix_finite.prove_finite is prove and _prefix_finite.observer.matches(prove, address)
                and prove(value, size)) and not bool(torch.isfinite(value).all()):
            raise UltraHostActivityError("Ultra host activity is nonfinite")
    return value


_ORIGINAL_DECODE_TENSOR = decode_tensor, id(decode_tensor.__code__)


def validate_activity_record(record):
    expected = {"format", "version", "liquid", "working", "lifecycle", "afterimages",
        "workspaceItems", "starter", "growthRng", "constructorRng", "constructorCounter", "optimizer"}
    if (type(record) is not dict or set(record) != expected or record["format"] != FORMAT
            or type(record["version"]) is not int or record["version"] != VERSION
            or type(record["working"]) is not tuple or type(record["afterimages"]) is not tuple
            or type(record["workspaceItems"]) is not list or len(record["working"]) != len(record["workspaceItems"])
            or type(record["lifecycle"]) is not dict or set(record["lifecycle"]) != _LIFECYCLE_FIELDS - {"afterimage_vectors"}
            or len(record["afterimages"]) != len(record["lifecycle"]["afterimage_items"])
            or type(record["starter"]) is not dict or set(record["starter"]) != set(_CACHES)
            or record["optimizer"] != {"format": "packed-only-empty", "version": 1}
            or type(record["constructorCounter"]) is not int or not 0 <= record["constructorCounter"] <= _MAX):
        raise UltraHostActivityError("Ultra complete host activity schema/ordered provenance differs")
    _json(record["lifecycle"]); _json(record["workspaceItems"])
    tensors = (record["liquid"], *record["working"], *record["afterimages"], record["growthRng"], record["constructorRng"],
        *(value for value in record["starter"].values() if value is not None))
    size = sum(tensor_bytes(value) for value in tensors)
    for name in ("growthRng", "constructorRng"):
        value = record[name]
        if value["dtype"] != "uint8" or len(value["shape"]) != 1 or not 1 <= value["shape"][0] <= 65536:
            raise UltraHostActivityError("Ultra stored private RNG geometry is invalid")
    return size


def stage_activity(record, *, resources):
    size = validate_activity_record(record)
    lease = resources.acquire(size + 262144, "Ultra restored final host activity and bounded decode transfer")
    try:
        values = {"liquid_state": decode_tensor(record["liquid"]),
            "working_memory": [decode_tensor(value) for value in record["working"]],
            "workspace_items": record["workspaceItems"]}
        lifecycle = OrganicMemoryLifecycle(**record["lifecycle"],
            afterimage_vectors=[decode_tensor(value) for value in record["afterimages"]])
        values["memory_lifecycle"] = lifecycle
        for name, value in record["starter"].items(): values[name] = None if value is None else decode_tensor(value)
        growth, constructor = torch.Generator(device="cpu"), torch.Generator(device="cpu")
        growth.set_state(decode_tensor(record["growthRng"]))
        constructor.set_state(decode_tensor(record["constructorRng"]))
        return values, growth, constructor.get_state(), record["constructorCounter"], lease
    except BaseException:
        lease.release()
        raise
