"""Private fd3 launch capability; stdlib-only and never read from brain JSON.

Main supplies one bounded packet to the exact neural worker. The pipe closes
before SDK/neural imports, so helper children never inherit its secret stream.
Private installation state is independent of model/derived-cache formats.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import stat
import threading
import weakref


_ISSUER = object()
_RECORDS = weakref.WeakKeyDictionary()
_LOCK = threading.RLock()
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_EPOCH = re.compile(r"[a-f0-9]{32}\Z")
_DOMAIN = b"omni-device-private-persistent-prefix-v1\0"
_CLEANUP_DOMAIN = b"omni-device-private-prefix-cleanup-v1\0"
_CLAIMS = {"sourceSha256", "runtimeSha256", "coordinatesSha256", "prefixSha256", "cueSha256",
    "statePointerSha256", "cacheMetadataSha256", "cut"}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError("duplicate private authority field")
        result[key] = value
    return result


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _claims(value):
    return (type(value) is dict and set(value) == _CLAIMS and type(value["cut"]) is int
        and 0 <= value["cut"] <= (1 << 53) - 1
        and all(type(value[name]) is str and _SHA.fullmatch(value[name]) for name in _CLAIMS - {"cut"}))


class _Bootstrap:
    __slots__ = ("__weakref__",)
    def __init__(self, issuer, record):
        if issuer is not _ISSUER: raise TypeError("private cache bootstrap has no serialized issuer")
        with _LOCK: _RECORDS[self] = record
    def __reduce_ex__(self, _protocol): raise TypeError("private cache signing authority cannot be serialized")
    def __deepcopy__(self, _memo): return None


def _record(bootstrap):
    with _LOCK: return _RECORDS.get(bootstrap) if type(bootstrap) is _Bootstrap else None


def _safe_parent(path):
    if not path.is_absolute(): raise ValueError("private cache authority is not absolute")
    root = path.parent.stat(follow_symlinks=False)
    if os.name != "nt" and (root.st_mode & 0o077 or root.st_uid != os.getuid()):
        raise ValueError("private cache authority directory is not device-private")
    for parent in (path.parent, *path.parent.parents):
        info = parent.stat(follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode) or parent.is_symlink(): raise ValueError("private authority parent is unsafe")


def _read_private(path):
    _safe_parent(path)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if (not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= 1024
                or os.name != "nt" and (before.st_mode & 0o077 or before.st_uid != os.getuid())):
            raise ValueError("private authority file is unsafe")
        raw = os.read(descriptor, 1025)
        after, current = os.fstat(descriptor), path.stat(follow_symlinks=False)
        signature = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if len(raw) != before.st_size or signature(before) != signature(after) or signature(before) != signature(current):
            raise ValueError("private authority changed during read")
        return json.loads(raw, object_pairs_hook=_object)
    finally: os.close(descriptor)


def _key_state(record):
    owner, path, _epoch_path, key_id, secret = record
    if secret is None: raise ValueError("private cache signing key is unavailable")
    value = _read_private(path)
    if (type(value) is not dict or set(value) != {"format", "version", "brainId", "keyId", "secret"}
            or value["format"] != "omni-private-cache-auth-key" or type(value["version"]) is not int or value["version"] != 1
            or value["brainId"] != owner or value["keyId"] != key_id
            or type(value["secret"]) is not str or not hmac.compare_digest(value["secret"], base64.b64encode(secret).decode("ascii"))):
        raise ValueError("private cache key no longer matches its trusted launch")
    return value


def _epoch_state(record):
    value = _read_private(record[2])
    if (type(value) is not dict or set(value) != {"format", "version", "brainId", "epoch"}
            or value["format"] != "omni-private-cache-auth-epoch" or type(value["version"]) is not int or value["version"] != 1
            or value["brainId"] != record[0] or type(value["epoch"]) is not str or not _EPOCH.fullmatch(value["epoch"])):
        raise ValueError("private cache epoch is unavailable")
    return value


def capture_owned_cache_auth_bootstrap():
    """Only main-script neural startup calls this before external imports."""
    expected = os.environ.pop("OMNI_PERSISTENT_CACHE_AUTH_EXPECTED", "") == "1"
    role = os.environ.get("OMNI_WORKER_ROLE", "").strip().lower()
    owner = os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID", "")
    owned = role == "neural" and os.environ.get("OMNI_MEMORY_OWNER_SCOPE") == "brain-worker-family" and bool(_ID.fullmatch(owner))
    failed = _Bootstrap(_ISSUER, (owner, None, None, None, None)) if expected and owned else None
    if os.environ.get("OMNI_PERSISTENT_CACHE_AUTH_FD") != "3": return failed
    # Consume/close only our dedicated launch pipe, never arbitrary env paths.
    try:
        if not owned: return None
        info = os.fstat(3)
        if not (stat.S_ISFIFO(info.st_mode) or stat.S_ISSOCK(info.st_mode)): return failed
        raw = bytearray()
        while len(raw) <= 8192:
            block = os.read(3, min(1024, 8193 - len(raw)))
            if not block: break
            raw.extend(block)
            if b"\n" in block: break
        if not raw.endswith(b"\n") or len(raw) > 8192 or raw.count(b"\n") != 1: return failed
        value = json.loads(raw, object_pairs_hook=_object)
        if (type(value) is not dict or set(value) != {"format", "version", "brainId", "authorityPath", "epochPath", "keyId", "secret"}
                or value["format"] != "omni-private-cache-auth-bootstrap" or type(value["version"]) is not int or value["version"] != 1
                or value["brainId"] != owner or type(value["authorityPath"]) is not str or len(value["authorityPath"]) > 4096
                or type(value["epochPath"]) is not str or len(value["epochPath"]) > 4096):
            return failed
        path, epoch_path = Path(value["authorityPath"]), Path(value["epochPath"])
        if (not path.is_absolute() or not epoch_path.is_absolute() or ".." in path.parts or ".." in epoch_path.parts
                or path.parent != epoch_path.parent or path.name != owner + ".key.json" or epoch_path.name != owner + ".epoch.json"):
            return failed
        key_id, secret = None, None
        if value["keyId"] is not None or value["secret"] is not None:
            if (type(value["keyId"]) is not str or not _SHA.fullmatch(value["keyId"])
                    or type(value["secret"]) is not str or len(value["secret"]) != 44): return failed
            candidate = base64.b64decode(value["secret"], validate=True)
            if len(candidate) != 32 or hashlib.sha256(candidate).hexdigest() != value["keyId"]: return failed
            candidate_record = (owner, path, epoch_path, value["keyId"], candidate)
            try:
                _key_state(candidate_record)
                key_id, secret = value["keyId"], candidate
            except (OSError, ValueError, TypeError, UnicodeError):
                pass  # Keep only the Main-issued private revocation path.
        record = (owner, path, epoch_path, key_id, secret)
        return _Bootstrap(_ISSUER, record)
    except (OSError, ValueError, TypeError, UnicodeError):
        return failed
    finally:
        try: os.close(3)
        except OSError: pass
        os.environ.pop("OMNI_PERSISTENT_CACHE_AUTH_FD", None)


def bootstrap_owner(bootstrap):
    record = _record(bootstrap)
    return None if record is None else record[0]


def bootstrap_can_sign(bootstrap):
    record = _record(bootstrap)
    return record is not None and record[4] is not None


def signer_file_stamp(bootstrap):
    """Continuity only for a proof checked between two such observations."""
    record = _record(bootstrap)
    if record is None or record[4] is None:
        return None
    try:
        def file_mark(path):
            info = path.stat(follow_symlinks=False)
            if (not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 1024 or not info.st_ino
                    or os.name != "nt" and (info.st_mode & 0o077 or info.st_uid != os.getuid())):
                raise ValueError("private signer file has no stable identity")
            return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        parent = record[1].parent.stat(follow_symlinks=False)
        if (not stat.S_ISDIR(parent.st_mode) or not parent.st_ino
                or os.name != "nt" and (parent.st_mode & 0o077 or parent.st_uid != os.getuid())):
            return None
        return ((parent.st_dev, parent.st_ino), file_mark(record[1]), file_mark(record[2]))
    except InterruptedError:
        raise
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def sign_bound_claims(bootstrap, body):
    record = _record(bootstrap)
    if record is None or not _claims(body): return None
    try:
        _key_state(record)
        state = _epoch_state(record)
        payload = {"format": "omni-device-private-prefix-proof", "version": 1, "brainId": record[0],
            "keyId": record[3], "epoch": state["epoch"], "claims": body}
        encoded = _canonical(payload)
        if len(encoded) > 4096: return None
        payload["mac"] = hmac.new(record[4], _DOMAIN + encoded, hashlib.sha256).hexdigest()
        # Never publish an old-epoch proof across a concurrent clear/forget.
        _key_state(record)
        if _epoch_state(record)["epoch"] != state["epoch"]: return None
        return payload
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, UnicodeError): return None


def verify_bound_claims(bootstrap, body, proof):
    record = _record(bootstrap)
    if record is None or not _claims(body): return False
    try:
        if (type(proof) is not dict or set(proof) != {"format", "version", "brainId", "keyId", "epoch", "claims", "mac"}
                or proof["format"] != "omni-device-private-prefix-proof" or type(proof["version"]) is not int or proof["version"] != 1
                or proof["brainId"] != record[0] or proof["keyId"] != record[3] or proof["claims"] != body
                or type(proof["mac"]) is not str or not _SHA.fullmatch(proof["mac"])):
            return False
        _key_state(record)
        epoch = _epoch_state(record)["epoch"]
        if proof["epoch"] != epoch: return False
        payload = {key: proof[key] for key in ("format", "version", "brainId", "keyId", "epoch", "claims")}
        encoded = _canonical(payload)
        if len(encoded) > 4096: return False
        expected = hmac.new(record[4], _DOMAIN + encoded, hashlib.sha256).hexdigest()
        _key_state(record)
        return hmac.compare_digest(proof["mac"], expected) and _epoch_state(record)["epoch"] == epoch
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, UnicodeError): return False


def _cleanup_claims(value):
    return (type(value) is dict and set(value) == {"cacheRootSha256", "relativePath", "journalSha256", "cacheMetadataSha256"}
        and all(type(value[name]) is str and _SHA.fullmatch(value[name]) for name in ("cacheRootSha256", "journalSha256", "cacheMetadataSha256"))
        and type(value["relativePath"]) is str and re.fullmatch(r"p-[1-9][0-9]{0,15}-[a-f0-9]{64}", value["relativePath"]) is not None)


def sign_cleanup_claims(bootstrap, body):
    """Delete-only domain: never an epoch/checkpoint or neural read proof."""
    record = _record(bootstrap)
    if record is None or not _cleanup_claims(body): return None
    try:
        _key_state(record)
        value = {"format": "omni-private-prefix-cleanup-proof", "version": 1, "brainId": record[0], "keyId": record[3], "claims": body}
        encoded = _canonical(value)
        value["mac"] = hmac.new(record[4], _CLEANUP_DOMAIN + encoded, hashlib.sha256).hexdigest()
        _key_state(record)
        return value
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, UnicodeError): return None


def verify_cleanup_claims(bootstrap, body, proof):
    record = _record(bootstrap)
    if record is None or not _cleanup_claims(body): return False
    try:
        if (type(proof) is not dict or set(proof) != {"format", "version", "brainId", "keyId", "claims", "mac"}
                or proof["format"] != "omni-private-prefix-cleanup-proof" or type(proof["version"]) is not int or proof["version"] != 1
                or proof["brainId"] != record[0] or proof["keyId"] != record[3] or proof["claims"] != body
                or type(proof["mac"]) is not str or not _SHA.fullmatch(proof["mac"])):
            return False
        _key_state(record)
        expected = sign_cleanup_claims(bootstrap, body)
        return expected is not None and hmac.compare_digest(expected["mac"], proof["mac"])
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, UnicodeError): return False


def revoke_bound_claims(bootstrap):
    record = _record(bootstrap)
    if record is None: return False
    if record[2] is None:
        raise RuntimeError("Configured private cache revocation is unavailable; restart its trusted owner before clearing context")
    # Failure is deliberately not converted into a successful clear. The
    # forgetting caller cannot announce durable revocation if it did not land.
    # This path is Main-issued even if the signing key is unavailable. Epochs
    # are deliberately separate: recovering a key cannot undo a context clear.
    value = {"format": "omni-private-cache-auth-epoch", "version": 1, "brainId": record[0], "epoch": secrets.token_hex(16)}
    path = record[2]
    _safe_parent(path)
    temporary = path.with_name(path.name + "." + secrets.token_hex(16) + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    published = False
    try:
        raw = _canonical(value)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); published = True
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try: os.fsync(directory)
            finally: os.close(directory)
        return True
    finally:
        if not published:
            try: temporary.unlink()
            except FileNotFoundError: pass
