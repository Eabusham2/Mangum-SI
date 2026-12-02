"""One accepted cortical working stream across real chat invocations.

This is transient activity and source identity, not another model or an answer
index. Recent-token references follow the existing explicit recent-context
list and its real span removals. No historical text lookup or token matching
is used to guess whether an input was previously observed.
"""
from __future__ import annotations

import builtins
from contextlib import ExitStack, contextmanager, nullcontext
import functools
import gc
import hashlib
import json
import sys
import threading
from types import BuiltinFunctionType, ModuleType
import uuid
import weakref

import torch

from . import jsonl_span_runtime as _pairs_runtime
from .ultra_temporal import UltraTemporalCleanupError
from .ultra_native_cortical_runtime import (UltraGenerationActivity, UltraGenerationActivityState,
    ACTIVITY_FIELD, _regions, _identifier, _integer, _tensor_digest, execution_read)


FORMAT = "omni-ultra-accepted-working-continuation"
VERSION = 1
SOURCE_FORMAT = "omni-ultra-working-source"


def source_token_id(namespace, kind, ordinal, token):
    _identifier(namespace); _identifier(kind); _integer(ordinal, "working source offset")
    if type(token) is not int or not 0 <= token <= (1 << 31) - 1:
        raise ValueError("working source token must retain its exact numeric identity")
    return hashlib.sha256(json.dumps((namespace, kind, ordinal, token), separators=(",", ":")).encode()).hexdigest()


_PAIRS_LEGACY = sys.platform == "darwin" and sys.implementation.name == "cpython" and sys.version_info[:3] == (3, 11, 9)
_PAIRS_PROFILE, _PAIRS_TRACE = _pairs_runtime.PROFILE, _pairs_runtime.TRACE
_pairs_profile, _pairs_trace = _pairs_runtime.profile, _pairs_runtime.trace
_PAIRS_MODULES = json, json.encoder, hashlib
_PAIRS_ENCODER = json.JSONEncoder
_PAIRS_ENCODER_ATTRS = tuple((name, vars(_PAIRS_ENCODER).get(name)) for name in (
    "__new__", "__getattribute__", "__getattr__", "__setattr__", "__del__", "default", "key_separator", "item_separator"))
_PAIRS_BUILTINS = tuple((name, vars(builtins)[name]) for name in (
    "type", "int", "str", "len", "list", "tuple", "any", "isinstance", "float", "ValueError"))
_PAIRS_MODULE_BINDINGS = tuple((namespace, name, namespace[name]) for namespace, names in (
    (globals(), ("hashlib", "json", "_identifier", "_integer")),
    (vars(json), ("JSONEncoder", "encoder")),
    (vars(json.encoder), ("c_make_encoder", "encode_basestring_ascii", "INFINITY")),
    (vars(hashlib), ("sha256",)), (_integer.__globals__, ("_MAX",))) for name in names)
_PAIRS_CODE_PINS = tuple((namespace, name, fn, code, id(code), defaults, None if defaults is None else id(defaults),
    keywords, None if keywords is None else id(keywords), () if keywords is None else tuple(keywords.items()))
    for namespace, name, fn in (
        (globals(), "source_token_id", source_token_id),
        (_identifier.__globals__, "_identifier", _identifier),
        (_integer.__globals__, "_integer", _integer),
        (vars(json), "dumps", json.dumps),
        (vars(_PAIRS_ENCODER), "__init__", _PAIRS_ENCODER.__init__),
        (vars(_PAIRS_ENCODER), "encode", _PAIRS_ENCODER.encode),
        (vars(_PAIRS_ENCODER), "iterencode", _PAIRS_ENCODER.iterencode))
    for code, defaults, keywords in ((fn.__code__, fn.__defaults__, fn.__kwdefaults__),))
_PAIRS_C_STOCK = (type(hashlib.sha256) is BuiltinFunctionType and hashlib.sha256.__module__ == "_hashlib"
    and hashlib.sha256.__name__ == "openssl_sha256" and type(json.encoder.c_make_encoder) is type
    and json.encoder.c_make_encoder.__module__ == "_json"
    and type(json.encoder.encode_basestring_ascii) is BuiltinFunctionType
    and json.encoder.encode_basestring_ascii.__module__ == "_json")


def _discarded_validation_is_stock():
    """Prove that only a constant, unobserved validate-only digest is omitted."""
    if (not _PAIRS_C_STOCK or gc.callbacks or getattr(sys, "monitoring", None) is not None
            or not _pairs_runtime.configured()
            or any(type(module) is not ModuleType for module in _PAIRS_MODULES)
            or _PAIRS_ENCODER.__bases__ != (object,)
            or any(vars(_PAIRS_ENCODER).get(name) is not expected for name, expected in _PAIRS_ENCODER_ATTRS)
            or any(vars(builtins).get(name) is not expected for name, expected in _PAIRS_BUILTINS)
            or any(namespace.get(name) is not expected for namespace, name, expected in _PAIRS_MODULE_BINDINGS)):
        return False
    for namespace, name, function, _code, address, _defaults, args, keywords, kwargs, kw_items in _PAIRS_CODE_PINS:
        if (namespace.get(name) is not function or not _pairs_runtime.matches(function, address)
                or not _pairs_runtime.matches_defaults(function,args) or not _pairs_runtime.matches_kwdefaults(function,kwargs)
                or keywords is not None and (len(keywords) != len(kw_items)
                    or any(key not in keywords or keywords[key] is not expected for key, expected in kw_items))
                or any(key in namespace for key, _expected in _PAIRS_BUILTINS)):
            return False
    return (sys.getprofile is _PAIRS_PROFILE and sys.gettrace is _PAIRS_TRACE
        and _pairs_profile() is None and _pairs_trace() is None)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _admitted_metadata(kind):
    """Reserve scratch before constructing full source-reference containers."""
    def decorate(method):
        @functools.wraps(method)
        def admitted(brain, *args, **kwargs):
            owner = working_owner(brain)
            size = 65536 + owner._metadata_bytes() * 3
            if kind == "prompt": size += int(args[0].numel()) * 512
            elif kind == "completion": size += int(args[1].numel()) * 512
            elif kind == "append": size += (len(args[0]) + len(args[1])) * 4 * 512
            with owner._transition("source-metadata-staging-admission"):
                lease = owner.resources.acquire(size, "Ultra " + kind + " source metadata staging")
                before = owner.revision
            try:
                return method(brain, *args, **kwargs)
            finally:
                with owner._lock:
                    owner._retire(lease)
                    if owner._phase is None:
                        owner._phase = "source-metadata-staging-retirement"
                        try: owner._cleanup(committed=owner.revision != before)
                        finally: owner._phase = None
        return admitted
    return decorate


def _pairs(value):
    if type(value) not in (tuple, list): raise TypeError("working token references require a closed ordered sequence")
    # Both callers have already admitted the original metadata owner. The
    # admission can install an observer. Query it before even the optional
    # size test, as the existing per-item length checks have their own events.
    if (_PAIRS_LEGACY and sys.getprofile is _PAIRS_PROFILE and sys.gettrace is _PAIRS_TRACE
            and _pairs_profile() is None and _pairs_trace() is None and len(value) >= 128
            and _discarded_validation_is_stock()):
        return _pairs_without_discarded_digests(value)
    result = []
    for item in value:
        if type(item) not in (tuple, list) or len(item) != 2:
            raise ValueError("working token reference is invalid")
        token, identity = item
        source_token_id("validate", "token", 0, token)
        if type(identity) is not str or len(identity) != 64 or any(x not in "0123456789abcdef" for x in identity):
            raise ValueError("working token reference lost its stable source identity")
        result.append((token, identity))
    return tuple(result)


def _pairs_without_discarded_digests(value):
    result = []
    for item in value:
        if type(item) not in (tuple, list) or len(item) != 2:
            raise ValueError("working token reference is invalid")
        token, identity = item
        if type(token) is not int or not 0 <= token <= (1 << 31) - 1:
            source_token_id("validate", "token", 0, token)
        # A plain string can strip to empty only if every original character
        # belongs to the same lower-case ASCII digit set. No normalization.
        if type(identity) is not str or len(identity) != 64 or identity.strip("0123456789abcdef"):
            raise ValueError("working token reference lost its stable source identity")
        result.append((token, identity))
    return tuple(result)


def _activity_tensor_leaves(activity):
    """All actual cursor/source/readout Tensor leaves, callback-free metadata."""
    if activity is None: return
    from .ultra_torch_coordination import schedule_tensor_leaves
    for key, session in activity.sessions.items():
        cursor, history = session.cursor, session.history
        for role, families in cursor.states.items():
            for name, value in families.items(): yield (key, "state", role, name), value
        for field in ("spikes", "counts"):
            for role, value in getattr(cursor, field).items(): yield (key, field, role), value
        if cursor._receipt is not None: yield (key, "receipt"), cursor._receipt[2]
        for path, value in schedule_tensor_leaves(cursor): yield (key, "schedule", *path), value
        for index, value in enumerate(history.values): yield (key, "readout", str(index)), value.tensor
        sequence = history.sequence
        if sequence is not None:
            with sequence.pager._state_lock:
                for identifier in sequence.pages:
                    page = sequence.pager._pages[identifier]
                    if page.tensor is not None: yield (key, "page", identifier), page.tensor


def accepted_working_tensor_leaves(owner):
    if type(owner) is not UltraWorkingContinuation or owner._closed:
        raise ValueError("accepted source leaves require their exact live owner")
    for path, value in _activity_tensor_leaves(owner.activity):
        yield ("accepted", owner.owner_id, *path), value


def _capsule_leaves(value, path=("capsule",), depth=0):
    from .working_attention_paging import PagedTensorSequence
    if depth > 96: raise ValueError("accepted capsule source nesting exceeds its typed protocol")
    if type(value) is torch.Tensor: yield path, value
    elif type(value) is UltraGenerationActivityState:
        if value.state is None: raise RuntimeError("accepted portable capsule was closed")
        yield from _capsule_leaves(value.state, (*path, "activity"), depth + 1)
    elif type(value) is PagedTensorSequence:
        with value.pager._state_lock:
            for identifier in value.pages:
                page = value.pager._pages[identifier]
                if page.tensor is not None: yield (*path, "page", identifier), page.tensor
    elif type(value) is dict:
        for key, item in value.items():
            if type(key) is not str: raise ValueError("accepted portable field names must be textual")
            yield from _capsule_leaves(item, (*path, key), depth + 1)
    elif type(value) in (tuple, list):
        for index, item in enumerate(value): yield from _capsule_leaves(item, (*path, str(index)), depth + 1)


def _capsule_signature(value, device_read):
    from .working_attention_paging import PagedTensorSequence
    if type(value) is torch.Tensor:
        digest = device_read.digest(value) if value.device.type != "cpu" else _tensor_digest(value)
        return ("tensor", id(value), tuple(value.shape), tuple(value.stride()), str(value.dtype), digest)
    if type(value) is UltraGenerationActivityState:
        if value.state is None: raise RuntimeError("accepted portable capsule was closed")
        return ("activity", _capsule_signature(value.state, device_read))
    if type(value) is PagedTensorSequence:
        return ("pages", id(value), tuple(value.shape), tuple(value.pages), tuple(value.ends), value.axis,
            value.pager.content_signatures(value.pages, device_read=device_read))
    if type(value) is dict: return tuple((key, _capsule_signature(item, device_read)) for key, item in value.items())
    if type(value) in (tuple, list): return (type(value).__name__, tuple(_capsule_signature(item, device_read) for item in value))
    return value


def _activity_signature(activity, *, device_read=None):
    if activity is None: return None
    if type(activity) is not UltraGenerationActivity or activity._closed or activity._phase is not None or activity._trial_readers:
        raise RuntimeError("accepted cortical activity is not at its real quiescent source boundary")
    result = [id(activity), activity._revision, activity.invocation_id, activity.branch_id,
        activity.source_prefix, activity.source_namespace, _sha(activity.pending)]
    def digest(value):
        return device_read.digest(value) if device_read is not None and value.device.type != "cpu" else _tensor_digest(value)
    for key, session in activity.sessions.items():
        cursor, history = session.cursor, session.history
        if cursor._phase is not None or history.closed:
            raise RuntimeError("accepted cortical cursor/readouts are transitioning")
        tensors = tuple((role, name, digest(value)) for role, families in cursor.states.items()
            for name, value in families.items())
        counters = tuple((field, role, digest(value)) for field in ("spikes", "counts")
            for role, value in getattr(cursor, field).items())
        resident = tuple(digest(value.tensor) for value in history.values)
        sequence = history.sequence
        pages = None if sequence is None else (id(sequence), sequence.length,
            sequence.pager.content_signatures(sequence.pages, device_read=device_read))
        from .ultra_torch_coordination import schedule_source_digest
        result.append((key, cursor._signature(), tuple(cursor.steps), tensors, counters,
            schedule_source_digest(cursor, device_read=device_read), session.frontier, session.exact_ids, session.observation_ids,
            session.internal_cycle, session.cycle_origin, tuple(history.keys.items()), resident, pages,
            None if cursor._receipt is None else digest(cursor._receipt[2])))
    return tuple(result)


class _WorkingBoundary:
    def __init__(self, owner, record, signature, *, device_read=None, capsule_signature=None):
        self.owner, self.record, self.signature = owner, record, signature
        self.device_read, self.capsule_signature = device_read, capsule_signature
    def read_scope(self):
        return nullcontext() if self.device_read is None else self.device_read.validation_window()
    def validation_window(self):
        return nullcontext() if self.device_read is None else self.device_read.hold_validation_window()
    def portable(self):
        with self.read_scope(): self.validate()
        return self.record
    def validate(self):
        owner = self.owner
        if self.device_read is not None:
            current = tuple((path, value) for path, value in (*accepted_working_tensor_leaves(owner),
                *_capsule_leaves(self.record["accepted"])) if value.device.type != "cpu")
            self.device_read.assert_closure(current)
            if _capsule_signature(self.record["accepted"], self.device_read) != self.capsule_signature:
                raise RuntimeError("accepted portable activity changed before global checkpoint publication")
        if owner._phase != "save-boundary" or owner._signature(device_read=self.device_read) != self.signature:
            raise RuntimeError("accepted working source changed before global checkpoint publication")


class UltraWorkingContinuation:
    """Canonical per-brain activity owner; private candidate reads only fork it."""
    def __init__(self, root, *, owner_id, resources=None):
        regions = _regions(root)
        from .ultra_connected_ownership import composite_domain
        composite = composite_domain(root)
        authority = regions[0].resources if composite is None else composite.resources
        if resources is not None and resources is not authority:
            raise ValueError("accepted working activity must use its actual cortical RCC authority")
        self.root, self.owner_id, self.resources = weakref.ref(root), _identifier(owner_id), authority
        self._lock, self._phase, self._closed = threading.RLock(), None, False
        self.activity, self.recent_spans, self.revision, self.epoch = None, (), 0, 0
        self._retired, self._lease, self._requests, self._completed = [], None, [], None
        self._wave_readers = 0
        with self._transition("construct"):
            self._lease = self.resources.acquire(8192 + len(owner_id.encode()), "Ultra accepted working stream owner")

    @contextmanager
    def _transition(self, name):
        with self._lock:
            if (self._closed or self._phase is not None
                    or self._wave_readers and name != "fork-invocation"):
                raise RuntimeError("cannot recursively change a closed/frozen accepted working stream")
            self._phase = name
            try: yield
            finally: self._phase = None

    def _metadata_bytes(self, spans=None):
        return 8192 + len(self.owner_id.encode()) + sum(512 + len(key.encode()) + len(values) * 256
            for key, values in (self.recent_spans if spans is None else spans))

    def _signature(self, *, device_read=None):
        return (self.revision, self.epoch, self.recent_spans, _activity_signature(self.activity, device_read=device_read))

    def _retire(self, value):
        if value is not None: self._retired.append(value)

    def _cleanup(self, *, committed):
        while self._retired:
            value = self._retired[0]
            try: value.close() if isinstance(value, (UltraGenerationActivity, UltraGenerationActivityState)) else value.release()
            except BaseException as cause:
                error = UltraTemporalCleanupError(len(self._retired), committed=committed)
                error.retirement_owner, error.operation = self, "accepted-working-continuation-retirement"
                raise error from cause
            self._retired.pop(0)

    def retry_cleanup(self):
        with self._lock:
            if self._phase is not None: raise RuntimeError("cannot recursively clean a working stream transition")
            self._phase = "retry-cleanup"
            try: self._cleanup(committed=True)
            finally: self._phase = None

    def owned_activity_ids(self):
        with self._lock:
            return frozenset(() if self.activity is None or self.activity._closed else (id(self.activity),))

    def replace_recent(self, spans, *, _brain_publication=None, _teach_admission=None):
        # The caller supplies explicit already observed span identities; quota
        # admission precedes cloning the closed pairs, not an uncharged mirror.
        if type(spans) not in (tuple, list): raise TypeError("working spans must be a closed sequence")
        estimate = 8192 + sum(512 + len(key.encode()) + len(values) * 256 for key, values in spans)
        with self._transition("recent-source-publication"):
            if _teach_admission is None:
                lease = self.resources.acquire(estimate, "Ultra retained recent-token source references")
            else:
                from .teach_fact import PreparedTeachContext
                if type(_teach_admission) is not PreparedTeachContext: raise TypeError("Teach publication requires its actual prepaid native context")
                lease = _teach_admission.claim(self, estimate)
            try:
                if any(type(key) is not str or len(key.encode()) > 4096 for key, _values in spans):
                    raise ValueError("recent source span identity is invalid")
                candidate = tuple((key, _pairs(values)) for key, values in spans)
                if _brain_publication is not None:
                    from .brain import AdaptiveBrain
                    brain, tokens, activity, counters, completed = _brain_publication
                    if type(brain) is not AdaptiveBrain or brain.__dict__.get("_ultra_working_continuation") is not self:
                        raise ValueError("recent source publication needs its exact native brain shell")
                    activity._validate_alignment(tokens)
                    if tuple(token for _key, values in candidate for token, _source in values) != tuple(tokens):
                        raise ValueError("recent source candidate differs from its actual numeric token publication")
            except BaseException:
                self._retire(lease); self._cleanup(committed=False)
                raise
            old = self._lease
            self.recent_spans, self._lease = candidate, lease
            if _brain_publication is not None:
                brain.recent_token_context, brain.recent_token_activity = tokens, activity
                brain.counters.update(counters)
                self._completed = completed
            self.revision += 1
            self._retire(old); self._cleanup(committed=True)

    def recent_pairs(self, tokens, activity):
        with self._lock:
            activity._validate_alignment(tokens)
            if not tokens: return ()
            if len(activity.spans) != len(self.recent_spans):
                raise ValueError("recent working span count lost its exact source alignment")
            result, offset = [], 0
            for span, (owned_key, values) in zip(activity.spans, self.recent_spans):
                key, count = str(span["afterimageId"]), int(span["tokenCount"])
                if key != owned_key or len(values) != count or tuple(token for token, _source in values) != tuple(tokens[offset:offset + count]):
                    raise ValueError("recent working tokens lack their exact retained source references; no history guess is allowed")
                result.extend(values); offset += count
            return tuple(result)

    def source(self, prompt, prefix, *, namespace):
        return UltraWorkingSource(self, prompt, prefix, namespace=namespace)

    @contextmanager
    def save_boundary(self, _before_fence=None):
        root = self.root()
        if root is None: raise RuntimeError("accepted working stream lost its actual native root")
        if any(value.device.type != "cpu" for _path, value in accepted_working_tensor_leaves(self)):
            with self._gpu_save_boundary(root, _before_fence) as boundary: yield boundary
            return
        with self._transition("save-boundary"):
            self._cleanup(committed=True)
            if _before_fence is not None: _before_fence()
            readouts = 0 if self.activity is None else sum(512 * len(session.history.keys) +
                (0 if session.history.sequence is None else 512 * len(session.history.sequence.pages))
                for session in self.activity.sessions.values())
            lease = self.resources.acquire(self._metadata_bytes() * 2 + readouts + 262144,
                "Ultra frozen accepted working source metadata")
            record, capsule = None, None
            try:
                # Portable capture needs a genuine read lease, but the host's
                # following all-neural snapshot needs its exclusive gate.
                # Retain the source-owner fence, never a read-to-write upgrade
                # or a domain execution lease over disk publication.
                with execution_read(root, kind="snapshot"):
                    capsule = None if self.activity is None else self.activity.portable()
                    signature = self._signature()
                record = {"format": FORMAT, "version": VERSION, "ownerId": self.owner_id,
                    "revision": self.revision, "epoch": self.epoch, "recentSpans": self.recent_spans,
                    "accepted": capsule}
                boundary = _WorkingBoundary(self, record, signature)
                yield boundary
                boundary.validate()
            finally:
                failure = None
                if capsule is not None:
                    try: capsule.close()
                    except BaseException as error:
                        self._retire(capsule)
                        failure = error
                self._retire(lease)
                try: self._cleanup(committed=True)
                except BaseException as error: failure = failure or error
                if failure is not None: raise failure

    @contextmanager
    def _gpu_save_boundary(self, root, before_fence):
        from .ultra_app_activity import native_module_activity_scope
        from .ultra_device_activity import current_device_activity
        from .ultra_device_tensor_state import UltraDeviceTensorFamily, freeze_device_tensors
        from .ultra_working_state import _metadata_size
        with native_module_activity_scope(root), self._transition("save-boundary"), ExitStack() as held:
            live = tuple((path, value) for path, value in accepted_working_tensor_leaves(self) if value.device.type != "cpu")
            held.enter_context(freeze_device_tensors(self.resources, tuple(value for _path, value in live)))
            self._cleanup(committed=True)
            if before_fence is not None: before_fence()
            lease = self.resources.acquire(self._metadata_bytes() * 2 + 262144,
                "Ultra frozen accepted GPU working source metadata")
            capsule, metadata = None, None
            try:
                with execution_read(root, kind="snapshot"):
                    capsule = None if self.activity is None else self.activity.portable()
                captured = tuple((path, value) for path, value in _capsule_leaves(capsule) if value.device.type != "cpu")
                family = held.enter_context(UltraDeviceTensorFamily(self.resources, (*live, *captured)))
                metadata = self.resources.acquire(65536 + _metadata_size(capsule) * 2,
                    "Ultra accepted GPU capsule source metadata")
                with family.validation_window():
                    signature = self._signature(device_read=family)
                    capsule_signature = _capsule_signature(capsule, family)
                record = {"format": FORMAT, "version": VERSION, "ownerId": self.owner_id,
                    "revision": self.revision, "epoch": self.epoch, "recentSpans": self.recent_spans, "accepted": capsule}
                boundary = _WorkingBoundary(self, record, signature, device_read=family, capsule_signature=capsule_signature)
                yield boundary
                with boundary.read_scope(): boundary.validate()
            finally:
                failure = None
                if capsule is not None:
                    try: capsule.close()
                    except BaseException as error: self._retire(capsule); failure = error
                self._retire(metadata); self._retire(lease)
                try: self._cleanup(committed=True)
                except BaseException as error: failure = failure or error
                if failure is not None: raise failure

    @classmethod
    def restore(cls, root, record, *, owner_id, resources=None):
        fields = {"format", "version", "ownerId", "revision", "epoch", "recentSpans", "accepted"}
        if (type(record) is not dict or set(record) != fields or record["format"] != FORMAT or
                type(record["version"]) is not int or record["version"] != VERSION or record["ownerId"] != owner_id):
            raise ValueError("accepted working continuation has another closed owner/schema")
        revision, epoch = _integer(record["revision"], "working revision"), _integer(record["epoch"], "working epoch")
        if record["accepted"] is not None and type(record["accepted"]) is not UltraGenerationActivityState:
            raise ValueError("accepted working checkpoint requires its exact typed activity capsule")
        result = cls(root, owner_id=owner_id, resources=resources)
        try:
            result.replace_recent(record["recentSpans"])
            with result._transition("restore"):
                if record["accepted"] is not None:
                    result.activity = record["accepted"].bind_verified(root)
                result.revision, result.epoch = revision, epoch
            return result
        except BaseException:
            result.close()
            raise

    def close(self):
        with self._lock:
            if self._phase is not None:
                raise RuntimeError("cannot recursively close a working stream transition")
            if not self._closed:
                with self._transition("close"):
                    for source in self._requests: source.close()
                    self._requests.clear()
                    self._retire(self.activity); self._retire(self._lease)
                    self.activity, self._lease, self.recent_spans, self._closed, self._completed = None, None, (), True, None
            self._cleanup(committed=True)

    def __del__(self):
        if not getattr(self, "_closed", True) or getattr(self, "_retired", ()):
            try: self.close()
            except BaseException:
                root = self.root()
                if root is not None and not getattr(self, "_orphan_retained", False):
                    self._orphan_retained = True
                    controls = _regions(root)[0].control_owner
                    with controls._lock: controls._queue(_WorkingRetirement(self), self)


class _WorkingRetirement:
    def __init__(self, owner): self.owner = owner
    def release(self):
        if self.owner is not None:
            self.owner.close()
            self.owner = None


class UltraWorkingSource:
    """A CAS-bound original prompt; private branches never publish this owner."""
    def __init__(self, owner, prompt, prefix, *, namespace):
        if type(owner) is not UltraWorkingContinuation or owner.root() is None:
            raise TypeError("working source needs its exact accepted stream owner")
        if (type(prompt) is not torch.Tensor or prompt.dtype != torch.long or prompt.ndim != 2 or prompt.shape[0] != 1):
            raise ValueError("accepted working source requires its real single-chat token row")
        self.owner, self.namespace = owner, _identifier(namespace)
        with owner._transition("prompt-source-admission"):
            owner._cleanup(committed=True)
            self._lease = owner.resources.acquire(8192 + prompt.shape[1] * 512, "Ultra exact current prompt source ledger")
            try:
                self.prefix = _pairs(prefix)
                if tuple(token for token, _identity in self.prefix) != tuple(prompt[0].detach().cpu().tolist()):
                    raise ValueError("working source references differ from the exact current prompt tokens")
                self.revision, self.epoch = owner.revision, owner.epoch
                self.prompt_sha256 = _tensor_digest(prompt)
                self._closed = False
            except BaseException:
                owner._retire(self._lease); self._lease = None
                owner._cleanup(committed=False)
                raise

    def record(self):
        if self._closed: raise RuntimeError("working prompt source is closed")
        return {"format": SOURCE_FORMAT, "version": VERSION, "ownerId": self.owner.owner_id,
            "revision": self.revision, "epoch": self.epoch, "namespace": self.namespace,
            "prefix": self.prefix, "promptSha256": self.prompt_sha256}

    def validate(self, root):
        with self.owner._lock:
            if (self._closed or self.owner._closed or self.owner._phase is not None or
                    self.owner.root() is not root or (self.owner.revision, self.owner.epoch) != (self.revision, self.epoch)):
                raise RuntimeError("working invocation is stale, frozen or retired by a fresh attention boundary")

    @classmethod
    def from_record(cls, owner, prompt, record):
        if (type(record) is not dict or set(record) != {"format", "version", "ownerId", "revision", "epoch", "namespace", "prefix", "promptSha256"}
                or record["format"] != SOURCE_FORMAT or type(record["version"]) is not int or record["version"] != VERSION or record["ownerId"] != owner.owner_id):
            raise ValueError("working prompt continuation has another source schema/owner")
        if owner.revision != record["revision"] or owner.epoch != record["epoch"]:
            raise RuntimeError("working source revision changed before its invocation resumed")
        result = cls(owner, prompt, record["prefix"], namespace=record["namespace"])
        if result.prompt_sha256 != record["promptSha256"]:
            result.close()
            raise ValueError("working prompt differs from its originally admitted token hash")
        return result

    def fork_activity(self, root, *, branch_id=None):
        owner = self.owner
        with owner._transition("fork-invocation"):
            if self._closed or owner.root() is not root or (owner.revision, owner.epoch) != (self.revision, self.epoch):
                raise RuntimeError("working prompt is closed, foreign or no longer based on the accepted stream")
            value = (UltraGenerationActivity(root, invocation_id="working:" + owner.owner_id)
                if owner.activity is None else owner.activity.fork())
            try:
                with value._transition("new-chat-source-binding"):
                    lease = value.resources.acquire(value._metadata_bytes() + len(self.prefix) * 256 + 8192,
                        "Ultra stable cross-chat source identity binding")
                    value.source_prefix = tuple(identity for _token, identity in self.prefix)
                    value.source_namespace, value.branch_id = self.namespace, branch_id
                    value.pending, value._origin = None, None
                    for session in value.sessions.values(): session.frontier = 0
                    value._retired.append((value._lease, None)); value._lease = lease
                    value._cleanup(committed=False)
                return value
            except BaseException:
                value.close()
                raise

    def publish(self, root, frame):
        owner = self.owner
        with owner._transition("visible-generation-publication"):
            if self._closed or owner.root() is not root or (owner.revision, owner.epoch) != (self.revision, self.epoch):
                raise RuntimeError("cannot publish a stale/foreign accepted working continuation")
            state = frame.state_for(root)
            value = state.get(ACTIVITY_FIELD)
            if value is None: return False  # Exact suspended cursor owns it.
            if (type(value) is not UltraGenerationActivity or value.source_namespace != self.namespace or
                    value.source_prefix != tuple(identity for _token, identity in self.prefix) or value.branch_id is not None):
                raise ValueError("only the real visible generation can publish accepted working activity")
            if not value.sessions: return False
            if value._closed or value._phase is not None or value._trial_readers or any(
                    session.cursor._phase is not None or session.history.closed for session in value.sessions.values()):
                raise RuntimeError("visible working state must finish its actual cursor/readout transitions before publication")
            previous = owner.activity
            owner.activity = state.pop(ACTIVITY_FIELD)
            owner.revision += 1
            owner._retire(previous); owner._cleanup(committed=True)
            return True

    def close(self):
        with self.owner._lock:
            if not getattr(self, "_closed", True):
                if self.owner._wave_readers:
                    raise RuntimeError("working prompt remains owned by a real private wave/result reader")
                self._closed = True
                lease, self._lease = self._lease, None
                self.owner._retire(lease)
                if self.owner._phase is None:
                    self.owner._phase = "prompt-source-retirement"
                    try: self.owner._cleanup(committed=True)
                    finally: self.owner._phase = None

    def __del__(self):
        try: self.close()
        except BaseException: pass


def working_owner(brain, *, create=True):
    value = brain.__dict__.get("_ultra_working_continuation")
    if value is None and create:
        if not hasattr(brain.decoder, "_ultra_native_cortical_registry"):
            raise ValueError("accepted working continuity is exclusive to the actual Ultra native decoder")
        value = UltraWorkingContinuation(brain.decoder, owner_id="working:" + brain.brain_id)
        brain._ultra_working_continuation = value
        host = getattr(brain, "_ultra_native_host", None)
        if host is not None:
            # Actual host lifetime, not a fake legacy pager owner record.
            values = host.__dict__.setdefault("_working_continuations", [])
            values.append(value)
    if value is not None and (type(value) is not UltraWorkingContinuation or value.root() is not brain.decoder):
        raise ValueError("brain has a foreign accepted working continuation")
    return value


@_admitted_metadata("prompt")
def prepare_working_source(brain, prompt, recent_prompt, human, *, turn_id="", temporary_inputs=(), temporary_audit=None):
    """Bind the actual prompt builder's explicit suffix and original turn IDs."""
    owner, tokenizer = working_owner(brain), brain.tokenizer
    namespace = turn_id or "chat:" + uuid.uuid4().hex
    recent = owner.recent_pairs(brain.recent_token_context, brain._recent_token_activity())
    count = len(recent_prompt)
    history = recent[-count:] if count else ()
    if tuple(token for token, _source in history) != tuple(recent_prompt):
        raise ValueError("actual prompt history differs from its retained recent-token suffix")
    prefix = [(tokenizer.bos_id, source_token_id(namespace, "bos", 0, tokenizer.bos_id)), *history]
    prior = () if not temporary_inputs else (temporary_audit or {}).get("inputs", ())
    if len(prior) != len(temporary_inputs):
        raise ValueError("temporary warm handoff needs its original explicit input identities")
    for text, proof in (*tuple(zip(temporary_inputs, prior)), (human, {"turnId": namespace})):
        original = _identifier(proof["turnId"])
        prefix.append((tokenizer.human_id, source_token_id(original, "human-role", 0, tokenizer.human_id)))
        prefix.extend((value, source_token_id(original, "input", offset, value)) for offset, value in enumerate(tokenizer.encode(text)))
    prefix.append((tokenizer.brain_id, source_token_id(namespace, "brain-role", 0, tokenizer.brain_id)))
    source = owner.source(prompt, prefix, namespace=namespace)
    # Only metadata references, not execution leases, survive a yield. Keep
    # their admitted source owner alive through the actual reply finalization.
    with owner._lock:
        previous, owner._requests = owner._requests, [source]
    for value in previous: value.close()
    return source.record()


def resolve_working_source(brain, record, prompt):
    if record is None: return None
    owner = working_owner(brain)
    with owner._lock:
        for source in owner._requests:
            if not source._closed and source.record() == record:
                if source.prompt_sha256 != _tensor_digest(prompt):
                    raise ValueError("working source prompt changed after admission")
                return source
    source = UltraWorkingSource.from_record(owner, prompt, record)
    with owner._lock: owner._requests.append(source)
    return source


@contextmanager
def working_routing_probe(root, source, prompt):
    """Actual pre-speech routing reads the same accepted brain, privately."""
    from .generation_invocation import GenerationInvocation, GenerationMetadataOwner
    from .ultra_native_cortical_runtime import invocation_activity, generation_trial
    if type(source) is not UltraWorkingSource:
        raise TypeError("native routing needs its exact current working-source owner")
    source.validate(root)
    frame = GenerationInvocation((name, module) for name, module in root.named_modules()
        if isinstance(module, GenerationMetadataOwner))
    frame.ultra_working_source = source
    trial = None
    try:
        with frame.activate():
            activity = invocation_activity(root)
            activity.prepare(prompt, generated_length=int(prompt.shape[1]), window_start=0)
            with generation_trial(root, prompt) as trial:
                yield
    finally:
        try:
            if trial is not None: trial.close()
        finally:
            frame.close_ultra_activity()


@_admitted_metadata("completion")
def complete_working_turn(brain, source_record, generated, prompt, *, human, response):
    if source_record is None: return
    owner, tokenizer = working_owner(brain), brain.tokenizer
    namespace = source_record["namespace"]
    if (owner.activity is None or owner.activity.source_namespace != namespace or generated.ndim != 2 or
            generated.shape[0] != 1 or not torch.equal(generated[:, :prompt.shape[1]], prompt)):
        raise ValueError("completed visible speech lost its accepted original prompt/working stream")
    sampled = generated[0, prompt.shape[1]:].detach().cpu().tolist()
    byte_entries = [(value, source_token_id(namespace, "output", offset, value))
        for offset, value in enumerate(sampled) if tokenizer.byte_offset <= value < tokenizer.human_id]
    raw = bytes(value - tokenizer.byte_offset for value, _source in byte_entries)
    decoded = raw.decode("utf-8", errors="strict")
    if response == decoded:
        start = 0
    elif response == decoded.strip():
        start = len(decoded[:len(decoded) - len(decoded.lstrip())].encode("utf-8"))
    elif response == "" and not any(char.isprintable() and not char.isspace() for char in decoded):
        start = 0
    else:
        raise ValueError("visible reply is not the existing exact UTF-8/strip presentation of sampled tokens")
    response_values = tokenizer.encode(response)
    response_refs = tuple(byte_entries[start:start + len(response_values)])
    if tuple(value for value, _source in response_refs) != tuple(response_values):
        raise ValueError("visible reply source offsets differ from its exact UTF-8 byte tokens")
    eos = next(((value, source_token_id(namespace, "output", offset, value)) for offset, value in enumerate(sampled)
        if value == tokenizer.eos_id), (tokenizer.eos_id, source_token_id(namespace, "completion-role", 0, tokenizer.eos_id)))
    with owner._transition("completed-turn-source-binding"):
        owner._completed = (human, response, namespace, response_refs, eos)


def _turn_pairs(brain, human, response):
    owner, tokenizer = working_owner(brain), brain.tokenizer
    completed = owner._completed
    if completed is not None:
        if completed[:2] != (human, response):
            raise ValueError("completed-turn source binding belongs to another observed exchange")
        _human, _response, namespace, brain_values, eos = completed
    else:
        # Real independently emitted idle speech is a separate observation;
        # it is not guessed to be a previous generated turn or a replay.
        namespace = "observed-turn:" + uuid.uuid4().hex
        brain_values = tuple((value, source_token_id(namespace, "visible-output", offset, value))
            for offset, value in enumerate(tokenizer.encode(response)))
        eos = tokenizer.eos_id, source_token_id(namespace, "completion-role", 0, tokenizer.eos_id)
    human_values = tuple((value, source_token_id(namespace, "input", offset, value))
        for offset, value in enumerate(tokenizer.encode(human)))
    human_role = tokenizer.human_id, source_token_id(namespace, "human-role", 0, tokenizer.human_id)
    brain_role = tokenizer.brain_id, source_token_id(namespace, "brain-role", 0, tokenizer.brain_id)
    capacity = max(3, int(brain.config.max_seq_len))
    if not brain_values:
        result = (human_role, *human_values[-(capacity - 2):], eos)
    else:
        budget = capacity - 3
        if len(human_values) + len(brain_values) > budget:
            bb = min(len(brain_values), budget // 2)
            hb = min(len(human_values), budget - bb)
            unused = budget - hb - bb
            add = min(unused, len(brain_values) - bb); bb += add; unused -= add
            hb += min(unused, len(human_values) - hb)
            human_values = human_values[-hb:] if hb else ()
            brain_values = brain_values[-bb:] if bb else ()
        result = (human_role, *human_values, brain_role, *brain_values, eos)
    actual, _removed = brain._bounded_completed_turn_tokens(human, response)
    if tuple(token for token, _source in result) != tuple(actual):
        raise ValueError("real bounded completed turn differs from its explicit source offset transform")
    return tuple(result)


@_admitted_metadata("cool")
def cool_recent_dialogue(brain):
    owner, activity = working_owner(brain), brain._recent_token_activity()
    owner.recent_pairs(brain.recent_token_context, activity)
    from .recent_token_activity import RecentTokenActivity
    activity = RecentTokenActivity.from_state(activity.metadata(brain.recent_token_context), brain.recent_token_context)
    before = len(brain.recent_token_context)
    bindings = {id(span): values for span, (_key, values) in zip(activity.spans, owner.recent_spans)}
    tokens = activity.cool(brain.recent_token_context, brain.memory_lifecycle.afterimage_items,
        brain.memory_lifecycle.cycle, protected_episode_ids={str(record.get("afterimageId", ""))
            for record in brain.pending_chat_slow_learning if record.get("afterimageId")})
    candidate = tuple((str(span["afterimageId"]), bindings[id(span)]) for span in activity.spans)
    removed = before - len(tokens)
    counters = {"context_token_evictions": brain.counters["context_token_evictions"] + removed,
        "context_token_cooling_evictions": int(brain.counters.get("context_token_cooling_evictions", 0)) + removed}
    owner.replace_recent(candidate, _brain_publication=(brain, tokens, activity, counters, owner._completed))
    brain._sync_recent_dialogue_counts()
    return {**activity.summary(), "cooledTokens": removed}


def _capacity_pairs(values, capacity, tokenizer):
    # Exactly the existing one-current-span physical capacity transform, with
    # source pairs carried alongside their original numeric role/byte tokens.
    tokens = tuple(token for token, _source in values)
    try: boundary = tokens.index(tokenizer.brain_id)
    except ValueError:
        if tokens and tokens[0] == tokenizer.human_id and tokens[-1] == tokenizer.eos_id:
            return (values[0], *values[1:-1][-(capacity - 2):], values[-1])
        return values[-capacity:]
    human = values[1:boundary] if tokens[0] == tokenizer.human_id else values[:boundary]
    brain = values[boundary + 1:-1] if tokens[-1] == tokenizer.eos_id else values[boundary + 1:]
    budget = capacity - 3
    bb = min(len(brain), budget // 2); hb = min(len(human), budget - bb)
    bb += min(len(brain) - bb, budget - hb - bb)
    return (values[0], *(human[-hb:] if hb else ()), values[boundary], *(brain[-bb:] if bb else ()), values[-1])


@_admitted_metadata("append")
def append_recent_dialogue(brain, human, response, *, afterimage_id=""):
    owner, activity = working_owner(brain), brain._recent_token_activity()
    owner.recent_pairs(brain.recent_token_context, activity)
    from .recent_token_activity import RecentTokenActivity
    activity = RecentTokenActivity.from_state(activity.metadata(brain.recent_token_context), brain.recent_token_context)
    turn, removed = brain._bounded_completed_turn_tokens(human, response)
    references = _turn_pairs(brain, human, response)
    spans = (*owner.recent_spans, (str(afterimage_id), references))
    tokens = activity.append(brain.recent_token_context, turn, afterimage_id)
    bindings = {id(span): values for span, (_key, values) in zip(activity.spans, spans)}
    before_cooling = len(tokens)
    tokens = activity.cool(tokens, brain.memory_lifecycle.afterimage_items, brain.memory_lifecycle.cycle,
        protected_episode_ids={str(record.get("afterimageId", "")) for record in brain.pending_chat_slow_learning
            if record.get("afterimageId")})
    cooled, before = before_cooling - len(tokens), len(tokens)
    tokens = activity.fit_capacity(tokens, brain.config.max_seq_len,
        human_id=brain.tokenizer.human_id, brain_id=brain.tokenizer.brain_id, eos_id=brain.tokenizer.eos_id)
    candidate = []
    for span in activity.spans:
        values = bindings[id(span)]
        if len(values) != span["tokenCount"]:
            values = _capacity_pairs(values, max(3, int(brain.config.max_seq_len)), brain.tokenizer)
        candidate.append((str(span["afterimageId"]), values))
    if tuple(token for _key, values in candidate for token, _source in values) != tuple(tokens):
        raise ValueError("recent capacity transform lost its explicit source offsets")
    counters = {"context_token_evictions": brain.counters["context_token_evictions"] + removed + cooled + before - len(tokens),
        "context_token_cooling_evictions": int(brain.counters.get("context_token_cooling_evictions", 0)) + cooled}
    owner.replace_recent(tuple(candidate), _brain_publication=(brain, tokens, activity, counters, None))
    brain._sync_recent_dialogue_counts()
    with owner._lock: requests, owner._requests = owner._requests, []
    for source in requests: source.close()


def clear_recent_dialogue(brain):
    owner = working_owner(brain, create=False)
    if owner is None: return
    with owner._transition("fresh-attention"):
        from .recent_token_activity import RecentTokenActivity
        lease = owner.resources.acquire(8192 + len(owner.owner_id.encode()), "Ultra empty accepted working source metadata")
        old, old_lease = owner.activity, owner._lease
        owner._lease = lease
        owner.activity, owner.recent_spans, owner._completed = None, (), None
        brain.recent_token_context, brain.recent_token_activity = [], RecentTokenActivity()
        brain._sync_recent_dialogue_counts()
        owner.revision += 1; owner.epoch += 1
        for source in owner._requests: source.close()
        owner._requests.clear()
        owner._retire(old); owner._retire(old_lease); owner._cleanup(committed=True)


__all__ = ["UltraWorkingContinuation", "UltraWorkingSource", "working_owner", "source_token_id",
    "prepare_working_source", "resolve_working_source", "complete_working_turn",
    "append_recent_dialogue", "cool_recent_dialogue", "clear_recent_dialogue", "working_routing_probe",
    "accepted_working_tensor_leaves"]


from .exact_prefix_reuse import register_native_pure_helpers as _register_wave_working_helpers
_register_wave_working_helpers(globals())
