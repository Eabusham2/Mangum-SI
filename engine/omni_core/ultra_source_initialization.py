"""Private deterministic source construction, not public tier availability.

Only the real unpublished-host factory issues this lexical capability. It
binds the exact validated config and resource owner before any host admission;
the decoder claim additionally requires that host's actual active backend.
No saved record, callback, readiness flag or alternate factory result is a
construction permission. Revocation never prevents existing lease cleanup.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import threading
from types import MethodType
from weakref import WeakSet,WeakKeyDictionary,ref

from .offload import ResourcePolicy, _PolicyResourceLease, NeuralStateResourcePause
from .shared_resource_ledger import SharedResourceLedger, SharedAllocationLease, SharedQuotaPause


_KEY = object()
_ISSUED = WeakSet()
_BIRTH_RETURNS=WeakKeyDictionary()
_SOURCE = ContextVar("omni_private_ultra_source_initialization", default=None)
_RAM_RESERVE = ResourcePolicy.reserve_ram
_SPILL_RESERVE = ResourcePolicy.reserve_spill
_LEDGER_RESERVE = SharedResourceLedger.reserve


class UltraSourceInitializationError(ValueError): pass


class UltraSourceReservationUncertain(RuntimeError):
    def __init__(self, proof):
        self.retirement_owner = proof
        self.operation_error = proof._reservation_error
        self.reservation_retirement_owner = proof._reservation_retirement_owner
        super().__init__("native source reservation failed before return; original unresolved custody remains retained")


def _authentic_target(owner, name, expected):
    target = getattr(owner, name)
    if type(target) is not MethodType or target.__self__ is not owner or target.__func__ is not expected:
        raise UltraSourceInitializationError("native source reserve callable identity changed: " + name)


def _known_pre_admission_refusal(error):
    cause = error.__cause__
    if getattr(error, "retirement_owner", None) is not None or getattr(cause, "retirement_owner", None) is not None:
        return False
    return (type(error) is NeuralStateResourcePause and
        (type(cause) is SharedQuotaPause or error.status.get("memoryPressure") is True))


def _canonical(value):
    # Config fields are data, not arbitrary objects with custom serialization.
    def closed(item):
        if type(item) in (str, bool, int, float, type(None)): return
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise UltraSourceInitializationError("source config keys must be text")
            for child in item.values(): closed(child)
        elif type(item) in (list, tuple):
            for child in item: closed(child)
        else: raise UltraSourceInitializationError("source config has a non-data field")
    closed(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _config_record(config):
    from .config import OmniConfig
    if type(config) is not OmniConfig:
        raise UltraSourceInitializationError("native source needs the exact complete OmniConfig")
    names = tuple(field.name for field in fields(OmniConfig))
    if set(vars(config)) != set(names):
        raise UltraSourceInitializationError("source config cannot carry caller methods or permission fields")
    return _canonical({name: vars(config)[name] for name in names})


def _normalized_source_record(config):
    from .config import OmniConfig
    from .ultra_native_architecture import validate_ultra_native_architecture
    if type(config) is not OmniConfig or config.hardware_tier != "ultra-workstation":
        raise UltraSourceInitializationError("private native source is explicit Ultra only")
    # The SAME common validation as public validate(), without asserting that
    # the separately blocked public product has passed lifecycle verification.
    OmniConfig._validate_contents(config)
    descriptor = validate_ultra_native_architecture(config.native_architecture)
    if descriptor["formatVersion"] != 3:
        raise UltraSourceInitializationError("connected sources require their distinct preserved-parent constructor")
    return _config_record(config)


def _policy_record(policy):
    if type(policy) is not ResourcePolicy or policy.hardware_tier != "ultra-workstation":
        raise UltraSourceInitializationError("native source needs its actual Ultra ResourcePolicy")
    _authentic_target(policy, "reserve_ram", _RAM_RESERVE)
    _authentic_target(policy, "reserve_spill", _SPILL_RESERVE)
    manager = policy.device_resources
    values = {name: getattr(policy, name) for name in ("configured_ram_reserve", "configured_disk_reserve",
        "configured_system_ram_share_percent", "storage_bytes_per_second", "hardware_tier",
        "include_accelerator_memory", "shared_resource_owner_id", "shared_storage_pool_bytes", "execution_device")}
    values["probePath"] = str(policy.probe_path.resolve())
    values["deviceSettings"] = None if manager is None else manager.settings
    return (id(policy), id(manager), _canonical(values))


class _UltraSourceInitialization:
    def __init__(self, key, config, policy, owner_id, cache_parent):
        if key is not _KEY: raise UltraSourceInitializationError("source proof is privately issued")
        if type(owner_id) is not str or not owner_id or "\0" in owner_id:
            raise UltraSourceInitializationError("source owner identity is invalid")
        self.config, self.policy, self.owner_id = config, policy, owner_id
        self.cache_parent = Path(cache_parent).resolve()
        self.thread, self.record = threading.get_ident(), _normalized_source_record(config)
        self.policy_record = _policy_record(policy)
        self.namespace = "brain-ultra:" + hashlib.sha256(owner_id.encode()).hexdigest()
        self.host = self.backend = self.decoder = self.root = None
        self._aborted_host = None
        self._active = self._revoked = self._claimed = self._finished = False
        self._policy_callback = self._backend_callback = False
        self._ledger, self._ledger_bound = None, False
        self._reservation_error = self._reservation_retirement_owner = self._unverified_return = None
        self._lease = self._pending = self._token = None
        _ISSUED.add(self)

    def _owned(self):
        if (type(self) is not _UltraSourceInitialization or self not in _ISSUED
                or self.thread != threading.get_ident() or not self._active or _SOURCE.get() is not self):
            raise UltraSourceInitializationError("source proof is closed, foreign or outside its lexical owner")

    def validate_values(self):
        self._owned()
        if self._revoked or self._finished:
            raise UltraSourceInitializationError("source construction permission has expired")
        self._validate_value_identity()

    def _validate_value_identity(self):
        try:
            changed = (_config_record(self.config) != self.record or _policy_record(self.policy) != self.policy_record
                or self._ledger_bound and self.policy.__dict__.get("_shared_ledger_instance") is not self._ledger)
            if self._ledger_bound: _authentic_target(self._ledger, "reserve", _LEDGER_RESERVE)
        except BaseException:
            self.revoke()
            raise
        if changed:
            self.revoke()
            raise UltraSourceInitializationError("native source config/resource identity changed during construction")

    def revoke(self):
        self._revoked = True

    def __enter__(self):
        if self._active or self._revoked or self._finished or self._token is not None or _SOURCE.get() is not None:
            raise UltraSourceInitializationError("private source scopes cannot overlap or be reused")
        self._active, self._token = True, _SOURCE.set(self)
        try:
            self.validate_values()
            # Resolve only the actual policy's normal lazy ledger accessor;
            # no new pool/allowance is invented. Pin it before first reserve.
            ledger = self.policy.shared_ledger
            self.validate_values()
            if type(ledger) is not SharedResourceLedger or self.policy.__dict__.get("_shared_ledger_instance") is not ledger:
                raise UltraSourceInitializationError("source proof lost its actual shared resource ledger")
            self._ledger, self._ledger_bound = ledger, True
            # The proof is live BEFORE the first admission callback. A returned
            # lease is retained in a precreated slot before any postcheck.
            self._lease = self.reserve("ram", len(self.record) * 8 + 65536,
                "Ultra exact source configuration proof and callback fence")
            return self
        except BaseException as operation:
            try: self.__exit__(type(operation), operation, operation.__traceback__)
            except BaseException as cleanup:
                cleanup.operation_error = operation
                raise cleanup from operation
            raise

    def __exit__(self, kind, operation, traceback):
        completed = kind is None and self._finished and not self._revoked
        self.revoke()
        try:
            self.retry_cleanup()
            # Successful last release callbacks are still outside permission
            # to alter the source. Failure cleanup itself never needs this
            # check and remains retryable after arbitrary config drift.
            if completed:
                self._validate_value_identity()
                _BIRTH_RETURNS[self.host]=(ref(self.root),id(self.config),ref(self.policy),
                    self.owner_id,self.namespace,self.thread,ref(self.host.backend._result))
        except BaseException as cleanup:
            cleanup.retirement_owner = self
            if operation is not None: cleanup.operation_error = operation
            raise
        finally:
            self._active = False
            if self._token is not None:
                _SOURCE.reset(self._token); self._token = None

    def retry_cleanup(self):
        if self.thread != threading.get_ident() or not self._revoked:
            raise UltraSourceInitializationError("source cleanup needs its same revoked owner")
        token = None
        if _SOURCE.get() is None: token = _SOURCE.set(self)
        elif _SOURCE.get() is not self:
            raise UltraSourceInitializationError("source cleanup cannot enter another constructor")
        try:
            # No config check or new admission belongs in cleanup. Raw config
            # drift must not make the original actual leases unretirable.
            if self._aborted_host is not None:
                self._aborted_host.close(); self._aborted_host = None
            if self._pending is not None:
                self._pending.release(); self._pending = None
            if self._lease is not None:
                self._lease.release(); self._lease = None
            if self._reservation_error is not None:
                # An unexpected reserve may have committed its actual ledger
                # row before failing to return a Python lease. Existing API
                # supplies no completion witness for that gap. Keep the real
                # exception/owner; never turn missing _pending into settled.
                raise UltraSourceReservationUncertain(self)
        finally:
            if token is not None: _SOURCE.reset(token)

    def abort(self, host):
        self.revoke()
        if host is not None:
            if self.host is not None and self.host is not host:
                raise UltraSourceInitializationError("source abort cannot retire another constructor")
            self._aborted_host = host

    def close(self):
        self.revoke()
        self.retry_cleanup()

    def reserve(self, kind, size, purpose):
        self.validate_values()
        if kind not in {"ram", "spill"}:
            raise UltraSourceInitializationError("source admission has an unknown resource kind")
        if type(size) is not int or not 0 <= size <= (1 << 53) - 1:
            raise UltraSourceInitializationError("source admission byte count is invalid")
        if self._policy_callback or self._pending is not None:
            raise UltraSourceInitializationError("native source resource admission cannot reenter")
        self._policy_callback = True
        try:
            try:
                # Invoke only the captured authentic implementation, never a
                # newly replaced instance method. Postchecks still reject the
                # substitution before any subsequent construction/admission.
                lease = (_RAM_RESERVE(self.policy, size, purpose) if kind == "ram" else
                    _SPILL_RESERVE(self.policy, size, purpose))
                self._unverified_return = lease
                inner = getattr(lease, "_lease", None)
                if (type(lease) is not _PolicyResourceLease or type(inner) is not SharedAllocationLease
                        or inner.ledger is not self._ledger or inner.kind != kind or inner.allocated
                        or type(inner.token) is not str or len(inner.token) != 32
                        or any(character not in "0123456789abcdef" for character in inner.token)
                        or lease.operation != purpose):
                    raise UltraSourceInitializationError("source reserve returned a foreign or unissued reservation")
                self._pending = lease
                self._unverified_return = None
            except BaseException as operation:
                if not _known_pre_admission_refusal(operation):
                    self._reservation_error = operation
                    owner = getattr(operation, "retirement_owner", None)
                    self._reservation_retirement_owner = (owner if owner is not None else
                        getattr(operation.__cause__, "retirement_owner", None))
                try: self.validate_values()
                except BaseException as changed:
                    changed.operation_error = operation
                    raise changed from operation
                raise
            self.validate_values()
            self._pending = None
            return lease
        except BaseException:
            self.revoke()
            raise
        finally: self._policy_callback = False

    def bind_host(self, host):
        from .ultra_native_brain_host import UltraNativeBrainHost
        from .ultra_native_construction import UltraNativeConstruction
        self.validate_values()
        if (self.host is not None or type(host) is not UltraNativeBrainHost
                or host._closed or host._closing or host._phase is not None or host.result is not None
                or host.resources.policy is not self.policy or host.native_identity_owner != self.owner_id
                or host.pool.owner_scope != self.namespace
                or Path(host.pool.root).resolve() != self.cache_parent / "ultra-native"
                or type(host.backend) is not UltraNativeConstruction or host.backend.page_pool is not host.pool
                or host.backend.owner_id != self.namespace):
            raise UltraSourceInitializationError("source proof has another actual unpublished host/backend")
        self.host, self.backend = host, host.backend

    def require_source(self, config):
        from .native_projection_construction import _FACTORY
        self.validate_values()
        host, backend = self.host, self.backend
        if (config is not self.config or host is None or _FACTORY.get() is not backend
                or host._phase != "build" or host.result is not None or host.backend is not backend
                or host.resources.policy is not self.policy or host.pool is not backend.page_pool
                or not backend._active or backend._thread != self.thread or backend._callback
                or backend._constructing or backend._publishing or backend._closed or backend._closing
                or backend._result is not None or self._policy_callback or self._backend_callback):
            raise UltraSourceInitializationError("native source has no exact active constructor/config proof")

    def construct_decoder(self, config):
        from torch import nn
        from .model import OmniDecoder
        self.require_source(config)
        if self._claimed: raise UltraSourceInitializationError("one source proof owns only one decoder claim")
        self._claimed = True
        try:
            decoder = object.__new__(OmniDecoder)
            nn.Module.__init__(decoder)
            OmniDecoder._initialize_decoder_source(decoder, config)
            self.require_source(config)
            self.decoder = decoder
            return decoder
        except BaseException:
            self.revoke()
            raise

    def finish(self, host, root):
        self.validate_values()
        if (host is not self.host or host.result is None or host.result.module is not root
                or root.decoder is not self.decoder or not self._claimed or self._backend_callback or self._policy_callback):
            raise UltraSourceInitializationError("source publication lost its exact claimed decoder/root")
        self.root, self._finished = root, True


def source_initialization(config, policy, owner_id, cache_parent):
    """Internal real-factory issuance; no public create/load or save grant."""
    return _UltraSourceInitialization(_KEY, config, policy, owner_id, cache_parent)


def require_native_source_birth_return(host,root,config,policy):
    record=_BIRTH_RETURNS.get(host)
    if(record is None or record[0]()is not root or record[1]!=id(config)or root.decoder.config is not config or record[2]()is not policy
            or record[3]!=host.native_identity_owner or record[4]!=host.pool.owner_scope
            or record[5]!=threading.get_ident()or record[6]()is not host.backend._result
            or host.result is not host.backend._result or host.result.module is not root or host._closed):
        raise UltraSourceInitializationError("fresh target placement has no actual original source-constructor birth RETURN")
    return record


def construct_native_decoder_source(config):
    proof = _SOURCE.get()
    if type(proof) is not _UltraSourceInitialization or proof not in _ISSUED:
        raise UltraSourceInitializationError("native decoder source needs its exact private factory proof")
    return proof.construct_decoder(config)


def source_resource_reservation(resources, kind, size, purpose):
    proof = _SOURCE.get()
    if proof is None:
        return (resources.policy.reserve_ram(size, purpose) if kind == "ram" else
            resources.policy.reserve_spill(size, purpose))
    from .ultra_host_resources import UltraHostResources
    if (type(proof) is not _UltraSourceInitialization or proof not in _ISSUED
            or type(resources) is not UltraHostResources or resources.policy is not proof.policy):
        raise UltraSourceInitializationError("construction admission has a foreign resource owner")
    return proof.reserve(kind, size, purpose)


@contextmanager
def source_backend_callback(backend):
    proof = _SOURCE.get()
    if proof is None or type(proof) is _UltraSourceInitialization and proof in _ISSUED and proof._revoked:
        yield
        return
    if type(proof) is not _UltraSourceInitialization or proof not in _ISSUED:
        raise UltraSourceInitializationError("native callback has an unissued source proof")
    proof.validate_values()
    if (proof._backend_callback or backend.owner_id != proof.namespace
            or proof.backend is not None and proof.backend is not backend):
        raise UltraSourceInitializationError("source callback belongs to another active backend")
    proof._backend_callback = True
    try:
        try: yield
        except BaseException as operation:
            try: proof.validate_values()
            except BaseException as changed:
                changed.operation_error = operation
                raise changed from operation
            raise
        proof.validate_values()
    except BaseException:
        proof.revoke()
        raise
    finally: proof._backend_callback = False


# Definition-time helper provenance; no construction or admission runs here.
from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())
