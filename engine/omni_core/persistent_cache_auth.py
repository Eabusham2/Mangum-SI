"""Device-private authentication for derived cache pointers across restarts.

Only the actual Main-launched neural owner supplies the opaque bootstrap. A
verified live checkpoint anchor is independently required for every proof;
cache/import JSON cannot issue either capability. Existing session-only paged
proofs keep their own authority and are not changed by this optional layer.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import re
import threading
import weakref

from cache_auth_bootstrap import bootstrap_owner, bootstrap_can_sign, sign_bound_claims, verify_bound_claims, revoke_bound_claims
from cache_auth_bootstrap import sign_cleanup_claims, signer_file_stamp, verify_cleanup_claims


_LOCK = threading.RLock()
_WORKERS = weakref.WeakKeyDictionary()
_BRAINS = weakref.WeakKeyDictionary()
_RETIRED = []
_REAPING = ContextVar("private_cache_metadata_retirement", default=False)
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_DIGESTS = frozenset({"sourceSha256", "runtimeSha256", "coordinatesSha256", "prefixSha256", "cueSha256",
    "statePointerSha256", "cacheMetadataSha256"})


class _Binding:
    __slots__ = ("worker", "brain", "policy", "bootstrap", "retired")
    def __init__(self, worker, brain, bootstrap):
        self.worker, self.brain, self.policy = weakref.ref(worker), weakref.ref(brain), weakref.ref(brain.resource_policy)
        self.bootstrap, self.retired = bootstrap, []
    def __reduce_ex__(self, _protocol): raise TypeError("private cache signer cannot be serialized")


class _MetadataRetirement:
    def __init__(self, lease): self.retired = [lease]


def retain_failed_optional_metadata(lease):
    """Retain an already-failed unused metadata lease, not neural state."""
    with _LOCK: _RETIRED.append(_MetadataRetirement(lease))


def _reap_retired():
    """At most eight real release retries; no model/owner must remain alive."""
    if _REAPING.get(): return 0
    token = _REAPING.set(True)
    released = 0
    try:
        with _LOCK:
            values = _RETIRED[:8]
            del _RETIRED[:len(values)]
        for value in values:
            try:
                with _LOCK: leases = tuple(value.retired[:1])
                for lease in leases:
                    try: lease.release()
                    except InterruptedError: raise
                    except Exception:
                        with _LOCK:
                            value.retired[:] = [held for held in value.retired if held is not lease] + [lease]
                        continue
                    with _LOCK: value.retired[:] = [held for held in value.retired if held is not lease]
                    released += 1
            finally:
                with _LOCK:
                    if value.retired and not any(held is value for held in _RETIRED): _RETIRED.append(value)
        return released
    finally:
        # If a BaseException interrupted one release, preserve every remaining
        # original holder. No missing ACK may turn into free RAM credit.
        with _LOCK:
            for value in locals().get("values", ()):
                if value.retired and not any(held is value for held in _RETIRED): _RETIRED.append(value)
        _REAPING.reset(token)


def register_cache_auth_worker(worker, bootstrap):
    """Called once by real Worker startup, never by a neural request field."""
    owner = bootstrap_owner(bootstrap)
    if owner is None or getattr(worker, "worker_role", None) != "neural" or type(getattr(worker, "brains", None)) is not dict:
        return False
    with _LOCK:
        previous = _WORKERS.get(worker)
        if previous is not None and previous is not bootstrap: return False
        _WORKERS[worker] = bootstrap
    return True


def bind_cache_auth_brain(worker, brain):
    _reap_retired()
    with _LOCK: bootstrap = _WORKERS.get(worker)
    owner = bootstrap_owner(bootstrap)
    if (owner is None or getattr(brain, "brain_id", None) != owner
            or getattr(worker, "worker_role", None) != "neural" or worker.brains.get(owner) is not brain
            or getattr(brain, "resource_policy", None) is None):
        return False
    with _LOCK:
        previous = _BRAINS.get(brain)
        if previous is not None:
            if previous.worker() is not worker or previous.bootstrap is not bootstrap: return False
            if previous.policy() is brain.resource_policy: return True
        _BRAINS[brain] = _Binding(worker, brain, bootstrap)
    return True


def _binding(brain):
    try:
        with _LOCK: value = _BRAINS.get(brain)
    except TypeError: return None
    if value is None: return None
    worker, policy = value.worker(), value.policy()
    if (value.brain() is not brain or worker is None or policy is None or getattr(brain, "resource_policy", None) is not policy
            or getattr(worker, "worker_role", None) != "neural" or worker.brains.get(brain.brain_id) is not brain
            or bootstrap_owner(value.bootstrap) != brain.brain_id):
        return None
    return value


@contextmanager
def _metadata(value, purpose):
    # A refused optional authentication window falls back before adopting any
    # pointer. Failed releases retain their real lease for a later retry.
    _reap_retired()
    with _LOCK:
        if value.retired: raise RuntimeError("optional private cache metadata still retains failed quota custody")
    policy = value.policy()
    if policy is None: raise ValueError("private cache policy owner retired")
    lease = policy.reserve_ram(16384, purpose)
    operation_stop = None
    try:
        yield
    except InterruptedError as stop:
        operation_stop = stop
        raise
    finally:
        try: lease.release()
        except Exception as cleanup:
            value.retired.append(lease)
            with _LOCK:
                if not any(entry is value for entry in _RETIRED): _RETIRED.append(value)
            if operation_stop is None:
                raise
            try:
                if getattr(operation_stop, "cleanup_error", None) is None:
                    operation_stop.cleanup_error = cleanup
            except BaseException:
                pass


def persistent_cache_source_sha256(brain, anchor):
    """A digest of a currently issued anchor, never a JSON-matching issuer."""
    from .checkpoint_cache_anchor import checkpoint_anchor_binding
    value = checkpoint_anchor_binding(brain, anchor)
    if value is None: return None
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def persistent_cache_signer_available(brain):
    """Negative-work hint only; never enough to adopt a persisted pointer."""
    value = _binding(brain)
    return value is not None and bootstrap_can_sign(value.bootstrap)


def _cache_signer_continuity(brain):
    # Two bounded stat observations around an actual authorized read. This
    # neither admits a Store pointer nor verifies or issues a new proof.
    value = _binding(brain)
    if value is None:
        return None
    stamp = signer_file_stamp(value.bootstrap)
    if stamp is None or _binding(brain) is not value:
        return None
    return value, stamp


def _claims(brain, anchor, claims):
    if (type(claims) is not dict or set(claims) != _DIGESTS | {"cut"}
            or type(claims["cut"]) is not int or not 0 <= claims["cut"] <= (1 << 53) - 1
            or any(type(claims[name]) is not str or not _SHA.fullmatch(claims[name]) for name in _DIGESTS)):
        return None
    source = persistent_cache_source_sha256(brain, anchor)
    if source is None or claims["sourceSha256"] != source: return None
    return {**claims}


def sign_persistent_cache(brain, anchor, claims):
    value = _binding(brain)
    if value is None or not bootstrap_can_sign(value.bootstrap): return None
    try:
        with _metadata(value, "Persistent exact cache authentication metadata"):
            body = _claims(brain, anchor, claims)
            if body is None: return None
            proof = sign_bound_claims(value.bootstrap, body)
            return proof if _claims(brain, anchor, body) is not None else None
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, RuntimeError):
        return None


def verify_persistent_cache(brain, anchor, expected_claims, proof):
    value = _binding(brain)
    if value is None or not bootstrap_can_sign(value.bootstrap): return False
    try:
        with _metadata(value, "Persistent exact cache verification metadata"):
            body = _claims(brain, anchor, expected_claims)
            return (body is not None and verify_bound_claims(value.bootstrap, body, proof)
                and _claims(brain, anchor, body) is not None)
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def revoke_persistent_cache(brain):
    """Explicit clear/forget only; never ordinary unload/pressure retirement.

    A missing signer cannot certify old data. A configured signer's durable
    epoch write failure propagates: no caller may announce successful forgetting
    while a prior restart proof could still authenticate.
    """
    value = _binding(brain)
    if value is None: return False
    with _metadata(value, "Private persistent cache revocation metadata"):
        return revoke_bound_claims(value.bootstrap)


def sign_persistent_cleanup(brain, claims):
    """Only the authenticated index helper signs an app-created inode journal."""
    value = _binding(brain)
    if value is None or not bootstrap_can_sign(value.bootstrap): return None
    try:
        with _metadata(value, "Private prefix cleanup authentication metadata"):
            return sign_cleanup_claims(value.bootstrap, claims)
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, RuntimeError): return None


def verify_persistent_cleanup(brain, expected_claims, proof):
    """Deletion only: old epoch/source is allowed, never cached-data adoption."""
    value = _binding(brain)
    if value is None or not bootstrap_can_sign(value.bootstrap): return False
    try:
        with _metadata(value, "Private prefix cleanup verification metadata"):
            return verify_cleanup_claims(value.bootstrap, expected_claims, proof)
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, RuntimeError): return False
