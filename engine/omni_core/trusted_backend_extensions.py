"""Device-approved Python extensions in the real neural worker.

This is deliberately *not* a sandbox. The host approves exact package bytes
on this device before constructing the envelope. Native authors can import,
patch and mutate the worker, brain, model, learning paths and filesystem. The
helpers below restore references they change; they cannot undo arbitrary
learning, tensor writes, spawned work or disk side effects.

Importing this stdlib-only module never imports or constructs a neural model,
and an absent/empty envelope calls the existing request directly.
"""
from __future__ import annotations

from collections.abc import MutableMapping
from contextvars import ContextVar
import hashlib
import inspect
import json
import math
import re
import sys
import threading
import types

if __package__:
    from .acceleration import acceleration_enabled as _native_acceleration_enabled
else:
    _native_acceleration_enabled = None  # Standalone envelope fixtures have only the request snapshot.


ENVELOPE_KEY = "trustedBackendExtensions"
FORMAT = "omni-trusted-backend-extensions"
TRUSTED_BACKEND_NEURAL_METHODS = frozenset({
    "create", "load", "reload", "unload", "suspend_instance", "resume_chat",
    "resume_inherited_chat", "restore_snapshot", "update_config", "merge_overlay",
    "full_merge_assemble", "full_merge_activate_ingestion", "sparse_substrate_apply",
    "fresh_attention", "feedback", "idle_cycle", "chat", "mcp_sample",
    "admit_app_observation", "consolidate_chat_learning", "learn_tool_route_outcome",
    "learn_capability_pack", "rebind_learning_source", "learn_action_result",
    "train", "ingest", "teach_fact", "generate_modality", "generate_neural_speech",
    "start_observation", "observe_packet", "stop_observation", "cancel_observation",
    "resolve_observation_control", "evolution.propose", "evolution_propose",
    "evolution.evaluate", "evolution_evaluate", "evolution.promote",
    "evolution_promote", "evolution.rollback", "evolution_rollback",
    "checkpoint", "snapshot",
})
_ACTIVE = ContextVar("omni_trusted_backend_request", default=None)
_NATIVE_CODE_WAS_EXPOSED = False
_SCOPE_LOCK = threading.RLock()
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_MISSING = object()


class TrustedBackendExtensionError(RuntimeError):
    """Invalid authority, lifecycle failure or incomplete scoped cleanup."""


def current_backend_fingerprint():
    """Identity for native caches, qualification and exact continuation seals."""
    active = _ACTIVE.get()
    return None if active is None or active.closed else active.fingerprint


def ordinary_native_observers_qualified():
    """Optional native paths cannot assume a stock process after a plug-in ran."""
    return not _NATIVE_CODE_WAS_EXPOSED and _ACTIVE.get() is None


def _reject(message):
    raise TrustedBackendExtensionError("Trusted backend extension: " + message)


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _reject("canonicalJson contains a duplicate key")
        result[key] = value
    return result


def _json_value(value, depth=0):
    if depth > 64:
        _reject("settings exceed the JSON nesting limit")
    if value is None or type(value) is bool:
        return
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            _reject("JSON text must be valid UTF-8")
        return
    if type(value) in {int, float}:
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            _reject("JSON numbers must be finite")
        return
    if type(value) is list:
        for item in value:
            _json_value(item, depth + 1)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                _reject("JSON object keys must be strings")
            _json_value(key, depth + 1)
            _json_value(item, depth + 1)
        return
    _reject("settings must contain only JSON values")


def _same_json(left, right):
    # Python considers True == 1. The envelope must not equate those settings.
    if type(left) in {int, float} and type(right) in {int, float}:
        return left == right
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(_same_json(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    return left == right


def _identifier(value, name):
    if (type(value) is not str or not value or len(value) > 256
            or any(ord(character) < 32 or ord(character) == 127 for character in value)):
        _reject(name + " is invalid")
    return value


def validate_backend_envelope(envelope, brain_id):
    """Check exact owner/source bytes and host canonical bytes before any exec.

    canonicalJson is the recursively key-sorted compact JSON supplied by the
    host. Hashing its exact bytes avoids JS/Python differences for 1.0 and
    exponent formatting. It must decode to the exact outer envelope payload;
    accepting different canonical spellings cannot authorize different code.
    """
    if type(envelope) is not dict or set(envelope) != {
        "format", "version", "brainId", "descriptors", "sha256", "canonicalJson",
    }:
        _reject("envelope fields are invalid")
    if envelope["format"] != FORMAT or type(envelope["version"]) is not int or envelope["version"] != 1:
        _reject("unsupported envelope format")
    if _identifier(envelope["brainId"], "brain owner") != brain_id:
        _reject("envelope belongs to another brain")
    descriptors = envelope["descriptors"]
    if type(descriptors) is not list or len(descriptors) > 1024:
        _reject("descriptors must be a list of at most 1024 modules")
    canonical = envelope["canonicalJson"]
    digest = envelope["sha256"]
    if type(canonical) is not str or len(canonical) > 12 * 1024 * 1024:
        _reject("canonicalJson is missing or too large")
    try:
        encoded = canonical.encode("utf-8")
    except UnicodeEncodeError:
        _reject("canonicalJson must be valid UTF-8")
    if len(encoded) > 12 * 1024 * 1024:
        _reject("canonicalJson exceeds 12 MiB")
    if type(digest) is not str or not _SHA256.fullmatch(digest) or hashlib.sha256(encoded).hexdigest() != digest:
        _reject("envelope checksum changed")
    try:
        decoded = json.loads(canonical, object_pairs_hook=_json_object,
            parse_constant=lambda _value: _reject("canonicalJson numbers must be finite"))
    except (ValueError, RecursionError) as error:
        raise TrustedBackendExtensionError("Trusted backend extension: canonicalJson is invalid") from error
    payload = {key: value for key, value in envelope.items() if key not in {"sha256", "canonicalJson"}}
    _json_value(payload)
    if not _same_json(payload, decoded):
        _reject("canonicalJson does not match the transmitted envelope")
    seen = set()
    required = {"pluginId", "contentSha256", "moduleId", "sourceSha256", "language", "source", "settings"}
    revisions = {"catalogRevision", "instanceRevision", "configurationRevision"}
    for descriptor in descriptors:
        if type(descriptor) is not dict or not required <= set(descriptor) or set(descriptor) - required - revisions:
            _reject("module descriptor fields are invalid")
        plugin_id = _identifier(descriptor["pluginId"], "pluginId")
        module_id = _identifier(descriptor["moduleId"], "moduleId")
        if (plugin_id, module_id) in seen:
            _reject("module descriptor is duplicated")
        seen.add((plugin_id, module_id))
        if descriptor["language"] != "python":
            _reject("native modules must use Python")
        for field in ("contentSha256", "sourceSha256"):
            if type(descriptor[field]) is not str or not _SHA256.fullmatch(descriptor[field]):
                _reject(field + " is invalid")
        source = descriptor["source"]
        if type(source) is not str or not source.strip() or len(source.encode("utf-8")) > 2 * 1024 * 1024:
            _reject("Python source is empty or exceeds 2 MiB")
        if hashlib.sha256(source.encode("utf-8")).hexdigest() != descriptor["sourceSha256"]:
            _reject("Python source checksum changed")
        if type(descriptor["settings"]) is not dict:
            _reject("module settings must be an object")
        for field in revisions & set(descriptor):
            if type(descriptor[field]) is not int or not 0 <= descriptor[field] <= (1 << 53) - 1:
                _reject(field + " must be a nonnegative safe integer")
    return payload, digest


class BackendExtensionContext:
    """Actual request authority exposed to one explicitly trusted module."""

    def __init__(self, scope, descriptor):
        self._scope = scope
        self.method = scope.method
        self.params = scope.params
        self.request_id = scope.request_id
        self.settings = descriptor["settings"]
        self.worker = scope.worker
        self.worker_globals = vars(sys.modules[type(self.worker).__module__])
        self.plugin_id = descriptor["pluginId"]
        self.module_id = descriptor["moduleId"]
        self.content_sha256 = descriptor["contentSha256"]
        self.source_sha256 = descriptor["sourceSha256"]
        self.fingerprint = scope.fingerprint

    @property
    def brain(self):
        """Current owner, or None; this property never creates or loads one."""
        self._scope.require_open()
        brain = getattr(self.worker, "brains", {}).get(self._scope.brain_id)
        if brain is not None and not self._scope.activating:
            self._scope.bind_brain(brain)
        return brain

    def patch(self, target, name, value):
        """Set an attribute/dict entry until request exit, including failures."""
        return self._scope.patch(target, name, value)

    def wrap(self, target, name, factory):
        """factory(original) returns a scoped callable replacement."""
        self._scope.require_open()
        original = target[name] if isinstance(target, MutableMapping) else getattr(target, name)
        if not callable(original) or not callable(factory):
            _reject("wrap requires an existing callable and a factory")
        replacement = factory(original)
        if not callable(replacement):
            _reject("wrap factory must return a callable")
        self.patch(target, name, replacement)
        return replacement

    def run_lossless_adapter(self, ordinary, accelerated=None, *, acknowledge_exact_output=False):
        """Select one approved adapter callback using this exact request policy."""
        self._scope.require_open()
        if _ACTIVE.get() is not self._scope:
            _reject("lossless adapter belongs to a different active request")
        if acknowledge_exact_output is not True:
            _reject("lossless adapter must explicitly acknowledge exact output and effects")
        if not callable(ordinary) or accelerated is not None and not callable(accelerated):
            _reject("lossless adapter needs an ordinary callable and an optional qualified callable")
        enabled = self._scope.acceleration_policy and (_native_acceleration_enabled is None or _native_acceleration_enabled())
        selected = accelerated if enabled and accelerated is not None else ordinary
        # Qualification is the adapter's responsibility. Never retry a
        # callback after it may have started work or produced side effects.
        return selected()


class _BackendRequestScope:
    def __init__(self, worker, method, params, request_id, payload, fingerprint, acceleration_policy):
        self.worker, self.method, self.params, self.request_id = worker, method, params, request_id
        self.brain_id, self.fingerprint = payload["brainId"], fingerprint
        self.acceleration_policy = acceleration_policy
        self.descriptors = payload["descriptors"]
        self.modules, self.cleanup = [], []
        self.bound_decoders = {}
        self.signature_classes = set()
        self.binding_brains = set()
        self.activating = False
        self.closed = False

    def require_open(self):
        if self.closed:
            _reject("request scope is already closed")

    def patch(self, target, name, value):
        self.require_open()
        if type(name) is not str or not name:
            _reject("patch name must be a nonempty string")
        if isinstance(target, MutableMapping):
            previous = target.get(name, _MISSING)
            def restore():
                if previous is _MISSING:
                    target.pop(name, None)
                else:
                    target[name] = previous
        else:
            namespace = getattr(target, "__dict__", None)
            static = inspect.getattr_static(target, name, _MISSING)
            data_descriptor = static is not _MISSING and (
                hasattr(type(static), "__set__") or hasattr(type(static), "__delete__"))
            if namespace is not None and name in namespace:
                previous = namespace.get(name, _MISSING)
            elif static is _MISSING or data_descriptor:
                # nn.Module parameters/buffers use registration dictionaries
                # behind __getattr__, and properties/slots use descriptors.
                # Restore their original resolved reference through the same
                # setter rather than deleting the registration/property.
                previous = getattr(target, name, _MISSING)
            else:
                # An inherited ordinary method/value is only shadowed by the
                # temporary instance entry; deleting it restores inheritance.
                previous = _MISSING
            def restore():
                if previous is _MISSING:
                    delattr(target, name)
                else:
                    setattr(target, name, previous)
        self.cleanup.append(restore)
        if isinstance(target, MutableMapping):
            target[name] = value
        else:
            setattr(target, name, value)
        return None if previous is _MISSING else previous

    def _lifecycle(self, context, namespace, name, *args):
        callback = namespace.get(name)
        if callback is None:
            return
        if not callable(callback):
            _reject(context.plugin_id + "/" + context.module_id + ": " + name + " must be callable")
        cleanup = callback(context, *args)
        if cleanup is not None:
            if not callable(cleanup):
                _reject(context.plugin_id + "/" + context.module_id + ": " + name + " must return None or a cleanup callable")
            self.cleanup.append(cleanup)

    def activate(self):
        global _NATIVE_CODE_WAS_EXPOSED
        # Third-party native code can retain independent submitter threads
        # after scoped hooks close. Only optional MPS timing attribution is
        # excluded; permissions/execution and canonical kernel loading stay
        # unchanged, and a fresh worker starts with a pristine inventory.
        if self.descriptors: _NATIVE_CODE_WAS_EXPOSED = True
        compiled = [compile(descriptor["source"], "<trusted-backend:%s/%s>" %
            (descriptor["pluginId"], descriptor["moduleId"]), "exec") for descriptor in self.descriptors]
        if self.descriptors: self.worker._mps_unaccountable_native_submitters = True
        self.activating = True
        try:
            for index, (descriptor, code) in enumerate(zip(self.descriptors, compiled)):
                context = BackendExtensionContext(self, descriptor)
                name = "omni_trusted_backend_" + self.fingerprint + "_" + str(index)
                module = types.ModuleType(name)
                module.__file__ = code.co_filename
                self.patch(sys.modules, name, module)
                namespace = vars(module)
                exec(code, namespace, namespace)
                if not any(callable(namespace.get(name)) for name in ("activate", "on_brain", "around_request")):
                    _reject(context.plugin_id + "/" + context.module_id + ": define activate, on_brain or around_request")
                entry = (context, namespace, {})
                self.modules.append(entry)
                self._lifecycle(context, namespace, "activate")
        finally:
            self.activating = False
        brain = getattr(self.worker, "brains", {}).get(self.brain_id)
        if brain is not None:
            self.bind_brain(brain)

    def _bind_decoder(self, decoder):
        if decoder is None or self.bound_decoders.get(id(decoder)) is decoder:
            return
        self.bound_decoders[id(decoder)] = decoder
        decoder_type = type(decoder)
        original = getattr(decoder_type, "_generation_signature", None)
        if callable(original) and decoder_type not in self.signature_classes:
            self.signature_classes.add(decoder_type)
            fingerprint = self.fingerprint
            # Patch the class callable, not a closure bound to this decoder:
            # private inference snapshots/deepcopy must sign their own state.
            def signature(owner, *args, **kwargs):
                value = original(owner, *args, **kwargs)
                return None if value is None else (value, ("trusted-backend", fingerprint))
            self.patch(decoder_type, "_generation_signature", signature)
        for region in getattr(decoder, "regions", ()):
            self._bind_decoder(getattr(region, "decoder", None))

    def bind_brain(self, brain):
        self.require_open()
        if str(getattr(brain, "brain_id", "")) != self.brain_id:
            # Full merges may inspect another registered parent. Its identity
            # is not authority to apply the root brain's add-on settings.
            return brain
        if id(brain) in self.binding_brains:
            return brain
        self.binding_brains.add(id(brain))
        try:
            self._bind_decoder(getattr(brain, "model", None))
            for context, namespace, bound in self.modules:
                if bound.get(id(brain)) is brain:
                    continue
                # Publish before callback so ctx.brain is safe within on_brain.
                bound[id(brain)] = brain
                self._lifecycle(context, namespace, "on_brain", brain)
        finally:
            self.binding_brains.remove(id(brain))
        return brain

    def invoke(self, operation):
        def advance(index):
            if index >= len(self.modules):
                return operation()
            context, namespace, _bound = self.modules[index]
            callback = namespace.get("around_request")
            if callback is None:
                return advance(index + 1)
            if not callable(callback):
                _reject(context.plugin_id + "/" + context.module_id + ": around_request must be callable")
            called = False
            def call_next():
                nonlocal called
                self.require_open()
                if called:
                    _reject("call_next may only be called once per module/request")
                called = True
                return advance(index + 1)
            return callback(context, call_next)
        return advance(0)

    def close(self):
        errors = []
        while self.cleanup:
            callback = self.cleanup.pop()
            try:
                callback()
            except BaseException as error:
                errors.append(error)
        self.closed = True
        if errors:
            self.worker._trusted_backend_extension_cleanup_failed = True
            raise TrustedBackendExtensionError("Trusted backend extension: scoped cleanup failed (%d error%s); "
                "do not reuse this worker before restarting it" % (len(errors), "" if len(errors) == 1 else "s")) from errors[0]


def bind_trusted_backend_brain(worker, brain):
    """Called whenever the worker publishes/returns an actual neural owner."""
    auth = sys.modules.get(__package__ + ".persistent_cache_auth")
    if auth is not None: auth.bind_cache_auth_brain(worker, brain)
    active = _ACTIVE.get()
    if active is not None and active.worker is worker:
        return active.bind_brain(brain)
    return brain


def run_trusted_backend_request(worker, method, params, request_id, operation, *, acceleration_policy=False):
    """Run the existing whole neural dispatch under approved request hooks."""
    if getattr(worker, "_trusted_backend_extension_cleanup_failed", False) and method not in {"health", "cancel", "shutdown"}:
        _reject("previous scoped cleanup failed; restart this worker before another operation")
    envelope = params.get(ENVELOPE_KEY)
    if envelope is None:
        return operation()
    brain_id = str(params.get("brainId") or params.get("brain_id") or "")
    payload, fingerprint = validate_backend_envelope(envelope, brain_id)
    if not payload["descriptors"]:
        return operation()
    if getattr(worker, "worker_role", None) != "neural" or method not in TRUSTED_BACKEND_NEURAL_METHODS:
        _reject("native code is forbidden on inspection, metadata or control requests")
    if type(acceleration_policy) is not bool:
        _reject("adapter acceleration policy must be the host's boolean snapshot")
    previous = _ACTIVE.get()
    if previous is not None and previous.worker is worker and previous.brain_id != brain_id:
        _reject("nested requests may not apply native code to another brain")
    with _SCOPE_LOCK:
        scope = _BackendRequestScope(worker, method, params, request_id, payload, fingerprint,
            acceleration_policy and (previous is None or previous.acceleration_policy))
        token = _ACTIVE.set(scope)
        try:
            scope.activate()
            return scope.invoke(operation)
        finally:
            try:
                scope.close()
            finally:
                _ACTIVE.reset(token)


# Exact prefix and speculative preparation may read the native backend's
# fingerprint, but must not enroll a replacement after a plugin has run.
# The registry itself is stdlib-only; standalone worker tests need no package.
if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
