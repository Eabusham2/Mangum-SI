"""Authenticated immutable prefix pointers and delete-only inode journals.

Read adoption requires a CURRENT issued checkpoint/epoch; cleanup has a
separate MAC domain and can never supply a data pointer or restore capability.
All paths are derived under this actual brain's fixed cache namespace, never
from imported AUTH data. Existing Store checks/quota custody stay authoritative.
"""
from __future__ import annotations

import hashlib
import errno
import json
import os
from pathlib import Path
import re
import threading
import weakref

from .ultra_state_store import (UltraStateStore, StatePointer, UltraStateError, _Directory, _safe_ancestors,
    _regular, _json, _VERIFIED_PAGE_HASH_BYTES)
from . import persistent_cache_auth as auth


_SHA = re.compile(r"[a-f0-9]{64}\Z")
_LEAF = re.compile(r"p-[1-9][0-9]{0,15}-[a-f0-9]{64}\Z")
_GEN = re.compile(r"gen-[a-f0-9]{32}\Z")
_BLOB = re.compile(r"[a-f0-9]{64}\.bin\Z")
_BINDING = {"sourceSha256", "runtimeSha256", "controlsSha256", "coordinatesSha256", "cueSha256"}
_MAX = 32768
MAX_LINEAGE_EDGES = 16
_METADATA = _MAX * 32 + 65536
_LEGACY_SPAN = 8192
_MAX_READ_SPAN = 256 * 1024
_GUARDS = weakref.WeakKeyDictionary()
_READS = weakref.WeakKeyDictionary()
_LOCK = threading.RLock()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _sha(value): return hashlib.sha256(_canonical(value)).hexdigest()


def _key(value):
    if (type(value) not in (tuple, list) or len(value) != 3 or type(value[1]) is not int
            or not 0 < value[1] <= (1 << 53) - 1
            or any(type(value[index]) is not str or not _SHA.fullmatch(value[index]) for index in (0, 2))):
        raise ValueError("prefix index needs its exact digest/cut key")
    return tuple(value)


def _lineage(value, key):
    """Compressed same-group edges: earlier cut and cumulative digest only."""
    if type(value) not in (tuple, list) or len(value) > MAX_LINEAGE_EDGES:
        raise ValueError("prefix lineage exceeds its bounded edge inventory")
    result, previous = [], 0
    for edge in value:
        if type(edge) not in (tuple, list) or len(edge) != 2:
            raise ValueError("prefix lineage edge needs a cut and digest")
        _, cut, digest = _key((key[0], *edge))
        if not previous < cut < key[1]:
            raise ValueError("prefix lineage cuts must increase strictly before the leaf")
        result.append((cut, digest))
        previous = cut
    return tuple(result)


def _root(ops, *, create=False):
    engine = getattr(ops.brain, "engine_path", None)
    if not isinstance(engine, Path) or not engine.is_absolute(): raise ValueError("prefix index has no actual engine owner")
    _safe_ancestors(engine)
    if create:
        parent = engine
        for name in ("state", "pure-prefix-cache"):
            with _Directory.root(parent) as directory:
                try: child = directory.child(name)
                except FileNotFoundError: child = directory.child(name, create=True)
                child.close()
            parent = parent / name
    return _safe_ancestors(engine / "state" / "pure-prefix-cache")


def _leaf_name(key):
    key = _key(key)
    return "p-" + str(key[1]) + "-" + _sha(key)


def _path(ops, key):
    name = _leaf_name(key)
    return _root(ops) / name


def persistent_owner_scope(ops): return "derived-prefix:" + ops.brain.brain_id + ":persistent-v1"


def _anchor(ops, binding):
    if (type(binding) is not dict or set(binding) != _BINDING
            or any(type(value) is not str or not _SHA.fullmatch(value) for value in binding.values())
            or ops.brain.resource_policy is not ops.policy or not ops.unchanged()): return None
    from .checkpoint_cache_anchor import current_checkpoint_anchor
    anchor = current_checkpoint_anchor(ops.brain)
    return anchor if anchor is not None and auth.persistent_cache_source_sha256(ops.brain, anchor) == binding["sourceSha256"] else None


def choose_directory(ops, key, binding):
    try:
        if not auth.persistent_cache_signer_available(ops.brain) or _anchor(ops, binding) is None: return None
        _root(ops, create=True)
        path = _path(ops, key)
        if path.exists() or path.is_symlink(): return None  # Never overwrite/adopt a leaf during creation.
        return path
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError): return None


def _birth(info):
    value = getattr(info, "st_birthtime_ns", None)
    return value if value is not None else int(info.st_birthtime * 1e9) if hasattr(info, "st_birthtime") else None


def _directory_signature(info): return [info.st_dev, info.st_ino, _birth(info)]
def _file_signature(info): return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, _birth(info)]


def _valid_signature(value, *, directory=False):
    return (type(value) is list and len(value) == (3 if directory else 6)
        and type(value[1]) is int and value[1] > 0
        and all(type(item) is int and 0 <= item < (1 << 128) for item in value[:-1])
        and (value[-1] is None or type(value[-1]) is int and 0 <= value[-1] < (1 << 128)))


def _journal(store, pointer):
    if (type(store) is not UltraStateStore or store._closed or store._read_only
            or getattr(store, "_ephemeral_identity", None) != tuple(_directory_signature(store._directory.stat())[:2])
            or len(store._ephemeral_generations) != 1): raise ValueError("prefix writer has no exclusive created journal")
    generation = store._ephemeral_generations[0]
    if generation["name"] != pointer.generation: raise ValueError("prefix pointer does not own its only generation")
    files = {}
    if set(store._ephemeral_root_files) != {"OWNER.json", "LOCK", "CURRENT"}: raise ValueError("prefix root has an unknown file")
    for name, identity in store._ephemeral_root_files.items():
        info = store._directory.stat(name); _regular(info)
        if (info.st_dev, info.st_ino) != identity: raise ValueError("prefix root inode changed")
        files[name] = _file_signature(info)
    with store._directory.child(generation["name"]) as gen, gen.child("blobs") as blobs:
        gen_files, blob_files = {}, {}
        for name, identity in generation["files"].items():
            info = gen.stat(name); _regular(info)
            if (info.st_dev, info.st_ino) != identity: raise ValueError("prefix generation inode changed")
            gen_files[name] = _file_signature(info)
        for name, identity in generation["blobs"].items():
            info = blobs.stat(name); _regular(info)
            if (info.st_dev, info.st_ino) != identity: raise ValueError("prefix blob inode changed")
            blob_files[name] = _file_signature(info)
        return {"format": "omni-prefix-inode-journal", "version": 1, "root": _directory_signature(store._directory.stat()),
            "files": files, "generations": [{"name": generation["name"], "directory": _directory_signature(gen.stat()),
                "files": gen_files, "blobsDirectory": _directory_signature(blobs.stat()), "blobs": blob_files}]}


def _parse_journal(value):
    if (type(value) is not dict or set(value) != {"format", "version", "root", "files", "generations"}
            or value["format"] != "omni-prefix-inode-journal" or type(value["version"]) is not int or value["version"] != 1
            or not _valid_signature(value["root"], directory=True) or type(value["files"]) is not dict
            or set(value["files"]) != {"OWNER.json", "LOCK", "CURRENT"}
            or any(not _valid_signature(item) for item in value["files"].values())
            or type(value["generations"]) is not list or len(value["generations"]) != 1): raise ValueError("invalid signed prefix journal")
    gen = value["generations"][0]
    if (type(gen) is not dict or set(gen) != {"name", "directory", "files", "blobsDirectory", "blobs"}
            or type(gen["name"]) is not str or not _GEN.fullmatch(gen["name"])
            or not _valid_signature(gen["directory"], directory=True) or not _valid_signature(gen["blobsDirectory"], directory=True)
            or type(gen["files"]) is not dict or set(gen["files"]) != {"generation.json", "manifest.json"}
            or any(not _valid_signature(item) for item in gen["files"].values()) or type(gen["blobs"]) is not dict
            or any(type(name) is not str or not _BLOB.fullmatch(name) or not _valid_signature(item) for name, item in gen["blobs"].items())):
        raise ValueError("invalid signed prefix generation inventory")
    return value


def _signed_read_span(journal):
    """Fit the signed blob hash table in the same admitted metadata window.

    The signature authenticates actual file lengths and the complete
    SHA-256 manifest. Chunk hashes are built on read, not part of the
    checkpoint format. Keep the original read sequence wherever it fits.
    """
    generation = journal["generations"][0]
    remaining = _MAX - generation["files"]["manifest.json"][2]
    span = _LEGACY_SPAN
    while span <= _MAX_READ_SPAN:
        pages = sum((signature[2] + span - 1) // span for signature in generation["blobs"].values())
        if pages * _VERIFIED_PAGE_HASH_BYTES <= remaining:
            return span
        span *= 2
    return _LEGACY_SPAN  # Unadmittable inventories retain the ordinary refusal.


class _Guard:
    def __init__(self, store, journal, auth_signature, lease):
        self.store, self.root, self.journal, self.lease = weakref.ref(store), store.root, journal, lease
        self.closed = False
        self.finalizer = None
        gen = journal["generations"][0]
        self.files = {**journal["files"], "AUTH.json": auth_signature,
            **{gen["name"] + "/" + name: value for name, value in gen["files"].items()},
            **{gen["name"] + "/blobs/" + name: value for name, value in gen["blobs"].items()}}
        self.directories = {".": journal["root"], gen["name"]: gen["directory"], gen["name"] + "/blobs": gen["blobsDirectory"]}
    def preflight(self):
        if self.closed: raise UltraStateError("prefix cleanup authority retired; authenticate a fresh journal")
        store = self.store()
        if store is None: raise UltraStateError("prefix cleanup owner retired")
        _validate(store, self.journal, self.files["AUTH.json"], missing=True)
    def before(self, parent, name, identity, *, directory=False):
        if self.closed: raise UltraStateError("prefix cleanup authority retired; authenticate a fresh journal")
        relative = str((parent.path / name).relative_to(self.root)).replace("\\", "/")
        expected = (self.directories if directory else self.files).get(relative)
        if expected is None or tuple(expected[:2]) != identity: raise UltraStateError("cleanup target is not in its signed journal")
        try: info = parent.stat(name)
        except FileNotFoundError: return
        if directory:
            with parent.child(name) as child:
                if _directory_signature(child.stat()) != expected: raise UltraStateError("cleanup directory identity changed; evidence preserved")
        else:
            descriptor = parent.open(name)
            try:
                if (_file_signature(os.fstat(descriptor)) != expected or _file_signature(parent.stat(name)) != expected):
                    raise UltraStateError("cleanup file changed; evidence preserved")
            finally: os.close(descriptor)
    def close(self):
        if self.lease is None: return
        lease, self.lease = self.lease, None
        try: lease.release()
        except Exception:
            auth.retain_failed_optional_metadata(lease)
            raise


class _AbandonedMetadata:
    """Only exact owned descriptors/RAM; never deletes a file or reads data."""
    def __init__(self, lease, directory, lock_fd, root_identity, lock_identity):
        self.lease, self.directory, self.lock_fd = lease, directory, lock_fd
        self.root_identity, self.lock_identity = root_identity, lock_identity
    @staticmethod
    def _same(fd, identity):
        try: info = os.fstat(fd)
        except OSError as error:
            if error.errno == errno.EBADF: return False
            raise
        return (info.st_dev, info.st_ino) == identity
    def release(self):
        if self.lock_fd is not None:
            if self._same(self.lock_fd, self.lock_identity): os.close(self.lock_fd)
            self.lock_fd = None
        if self.directory is not None:
            if self.directory.fd is not None and not self._same(self.directory.fd, self.root_identity):
                self.directory.fd = None  # Preserve an unrelated reused descriptor.
            self.directory.close(); self.directory = None
        if self.lease is not None:
            self.lease.release(); self.lease = None


def _abandon_guard(guard, directory, lock_fd):
    # Python finalization queues custody only. The existing bounded metadata
    # reaper performs real close/release and retains every failed ACK.
    lease, guard.lease = guard.lease, None
    holder = _AbandonedMetadata(lease, directory, lock_fd,
        tuple(guard.directories["."][:2]), tuple(guard.files["LOCK"][:2]))
    guard.closed = True
    guard.files, guard.directories, guard.journal = {}, {}, None
    auth.retain_failed_optional_metadata(holder)


def _require_unlink_guard(store, guard):
    with _LOCK: actual = _GUARDS.get(store)
    if type(guard) is not _Guard or actual is not guard or guard.store() is not store or guard.root != store.root:
        raise UltraStateError("prefix cleanup guard has no actual issued owner")
    return guard


def _retire_unlink_guard(store, guard):
    value = _require_unlink_guard(store, guard)
    value.closed = True
    if value.finalizer is not None:
        value.finalizer.detach(); value.finalizer = None
    try: value.close()
    finally:
        # Keep a tiny refusal-only tombstone on a still-referenced closed Store.
        # Removing it would revive the reconstructed inode journal without its
        # stronger signature checks. Parsed metadata no longer consumes RAM.
        value.files, value.directories, value.journal = {}, {}, None
        with _LOCK: _READS.pop(store, None)


def _validate(store, journal, auth_signature, *, missing=False):
    gen = journal["generations"][0]
    guard = _Guard(store, journal, auth_signature, None)
    with _Directory.root(store.root) as directory:
        if _directory_signature(directory.stat()) != journal["root"]: raise ValueError("signed prefix root changed")
        allowed = set(journal["files"]) | {"AUTH.json", gen["name"]}
        names = directory.names(len(allowed))
        if (not names <= allowed or not missing and names != allowed): raise ValueError("prefix root closure changed")
        for name in names & (set(journal["files"]) | {"AUTH.json"}): guard.before(directory, name, tuple(guard.files[name][:2]))
        if gen["name"] in names:
            with directory.child(gen["name"]) as generation:
                if _directory_signature(generation.stat()) != gen["directory"]: raise ValueError("prefix generation changed")
                expected = set(gen["files"]) | {"blobs"}; actual = generation.names(len(expected))
                if not actual <= expected or not missing and actual != expected: raise ValueError("prefix generation closure changed")
                for name in actual & set(gen["files"]): guard.before(generation, name, tuple(gen["files"][name][:2]))
                if "blobs" in actual:
                    with generation.child("blobs") as blobs:
                        if _directory_signature(blobs.stat()) != gen["blobsDirectory"]: raise ValueError("prefix blobs changed")
                        actual_blobs = blobs.names(len(gen["blobs"]))
                        if not actual_blobs <= set(gen["blobs"]) or not missing and actual_blobs != set(gen["blobs"]):
                            raise ValueError("prefix blob closure changed")
                        for name in actual_blobs: guard.before(blobs, name, tuple(gen["blobs"][name][:2]))
    return guard


def _claims(binding, key, metadata):
    return {"sourceSha256": binding["sourceSha256"], "runtimeSha256": _sha([binding["runtimeSha256"], binding["controlsSha256"]]),
        "coordinatesSha256": binding["coordinatesSha256"], "prefixSha256": key[2], "cueSha256": binding["cueSha256"],
        "statePointerSha256": _sha(metadata["pointer"]), "cacheMetadataSha256": _sha(metadata), "cut": key[1]}


def _cleanup_claims(root, name, metadata, claims, proof):
    return {"cacheRootSha256": _sha(str(root.parent)), "relativePath": name, "journalSha256": _sha(metadata["journal"]),
        "cacheMetadataSha256": _sha({"metadata": metadata, "claims": claims, "proof": proof})}


def _install(store, guard, lease):
    if getattr(store, "_authenticated_prefix_unlink_guard", None) is not None: raise ValueError("prefix journal was already adopted")
    journal = guard.journal; gen = journal["generations"][0]
    store._ephemeral_identity = tuple(journal["root"][:2])
    store._ephemeral_root_files = {name: tuple(value[:2]) for name, value in journal["files"].items()}
    store._ephemeral_root_files["AUTH.json"] = tuple(guard.files["AUTH.json"][:2])
    store._ephemeral_generations = [dict(name=gen["name"], identity=tuple(gen["directory"][:2]),
        files={name: tuple(value[:2]) for name, value in gen["files"].items()},
        blobs={name: tuple(value[:2]) for name, value in gen["blobs"].items()}, blobs_identity=tuple(gen["blobsDirectory"][:2]))]
    guard.lease = lease
    with _LOCK: _GUARDS[store] = guard
    store._authenticated_prefix_unlink_guard = guard
    guard.finalizer = weakref.finalize(store, _abandon_guard, guard, store._directory, store._lock_fd)


def _release(lease):
    if lease is None: return
    try: lease.release()
    except InterruptedError:
        auth.retain_failed_optional_metadata(lease)
        raise
    except Exception: auth.retain_failed_optional_metadata(lease)


def _finish_open(ops, store, lease, original):
    """Retire the unpublished Store and unattached metadata independently."""
    if store is not None and lease is not None:
        # A Stop can follow native guard installation but precede the
        # caller's lease=None assignment. That still belongs to the Store
        # (or its guard's reaper), not to both cleanup paths.
        guard = getattr(store, "_authenticated_prefix_unlink_guard", None)
        with _LOCK: installed = _GUARDS.get(store)
        if (type(guard) is _Guard and guard is installed and guard.store() is store
                and (guard.lease is lease or guard.closed and guard.lease is None)):
            lease = None
    close_error = release_stop = None
    try:
        if store is not None:
            try: store.close()
            except Exception as error:
                ops.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(store)
                close_error = error
    finally:
        # This lease is not part of an uninstalled Store's close. Its
        # native token must be released (or held by the existing reaper)
        # even if the Store's actual descriptor has refused retirement.
        try: _release(lease)
        except InterruptedError as error: release_stop = error
    stop = original if original is not None else (
        close_error if isinstance(close_error, InterruptedError) else release_stop)
    if stop is None: return
    try:
        if close_error is not None:
            stop.cleanup_retirement_owner = ops.brain
            if close_error is not stop: stop.cleanup_error = close_error
            if release_stop is not None and release_stop is not stop and release_stop is not close_error:
                close_error.cleanup_error = release_stop
        elif release_stop is not None and release_stop is not stop:
            stop.cleanup_error = release_stop
    except BaseException:
        pass  # Error annotation cannot replace an already-active Stop.
    if original is None: raise stop


def _issue_read(ops, store, pointer, key, binding, claims, proof, span, lineage=()):
    if (type(store.chunk_bytes) is not int or store.chunk_bytes != span
            or type(store.metadata_budget_bytes) is not int or store.metadata_budget_bytes != _MAX):
        raise ValueError("signed prefix read geometry changed before issuance")
    store._issued_prefix_read_geometry = (span, _MAX)
    with _LOCK:
        _READS[store] = (weakref.ref(ops.brain), weakref.ref(ops.policy), pointer, tuple(key), dict(binding),
            dict(claims), json.loads(_canonical(proof)), tuple(store._spill_leases.items()),
            span, _MAX, lineage)


def issued_index_lineage(ops, store, pointer, key):
    """Return held signed hints only; no other leaf gets read authority."""
    if type(store) is not UltraStateStore: return ()
    with _LOCK: record = _READS.get(store)
    if (record is None or store._closed or record[0]() is not ops.brain
            or record[1]() is not ops.policy or record[2] is not pointer or record[3] != key):
        return ()
    return record[10]


def revalidate_index(ops, store, pointer, key, binding):
    """Fresh live proof check; no lease re-adoption or directory traversal."""
    try:
        with _LOCK: record = _READS.get(store)
        if (record is None or type(store) is not UltraStateStore or store._closed
                or record[0]() is not ops.brain or record[1]() is not ops.policy or pointer is not record[2]
                or _key(key) != record[3] or binding != record[4] or store.root != _path(ops, key)
                or store.owner_scope != persistent_owner_scope(ops) or store._pending_disk_commits
                or type(store.chunk_bytes) is not int or store.chunk_bytes != record[8]
                or type(store.metadata_budget_bytes) is not int or store.metadata_budget_bytes != record[9]
                or getattr(store, "_issued_prefix_read_geometry", None) != record[8:10]
                or len(store._spill_leases) != len(record[7])
                or any(store._spill_leases.get(identity) is not lease for identity, lease in record[7])):
            return False
        anchor = _anchor(ops, binding)
        return (anchor is not None and auth.verify_persistent_cache(ops.brain, anchor, record[5], record[6])
            and _anchor(ops, binding) is anchor)
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError): return False


def publish_index(ops, store, pointer, key, setup_ns, binding, *, lineage=()):
    lease = None
    try:
        key = _key(key); anchor = _anchor(ops, binding)
        lineage = _lineage(lineage, key)
        if (not auth.persistent_cache_signer_available(ops.brain) or anchor is None or type(pointer) is not StatePointer or type(setup_ns) is not int or setup_ns < 0
                or type(store) is not UltraStateStore or store.root != _path(ops, key)
                or store.owner_scope != persistent_owner_scope(ops) or pointer.owner_scope != store.owner_scope
                or not callable(store.reserve_spill) or store._pending_disk_commits): return False
        lease = ops.policy.reserve_ram(_METADATA, "authenticated prefix publication metadata")
        journal = _parse_journal(_journal(store, pointer))
        # Preserve the existing v1 leaf when the optional digest edges would
        # exceed the signed metadata envelope. No file is written in either trial.
        for edges in ((lineage, ()) if lineage else ((),)):
            metadata = dict(key=list(key), setupNs=setup_ns, pointer=pointer.record(), journal=journal)
            if edges: metadata["lineage"] = [list(edge) for edge in edges]
            claims = _claims(binding, key, metadata)
            proof = auth.sign_persistent_cache(ops.brain, anchor, claims)
            if proof is None: return False
            cleanup = auth.sign_persistent_cleanup(ops.brain, _cleanup_claims(store.root, store.root.name, metadata, claims, proof))
            if cleanup is None: return False
            value = dict(format="omni-authenticated-prefix-index", version=2 if edges else 1,
                **metadata, claims=claims, proof=proof, cleanup=cleanup)
            encoded = _canonical(value)
            if len(encoded) <= _MAX: break
        else:
            return False
        store._write_file(store._directory, "AUTH.json", encoded); store._directory.fsync()
        info = store._directory.stat("AUTH.json"); _regular(info)
        guard = _validate(store, journal, _file_signature(info))
        if any(tuple(signature[:2]) not in store._spill_leases for signature in guard.files.values()): return False
        if _anchor(ops, binding) is not anchor: return False
        _install(store, guard, lease); lease = None
        # This writer still owns its only generation; no verified leaves
        # have been returned. Issue the same bounded span as a cold reopen.
        span = _signed_read_span(journal)
        store.chunk_bytes = span
        _issue_read(ops, store, pointer, key, binding, claims, proof, span, edges)
        return True
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError): return False
    finally: _release(lease)


def _read(ops, name):
    if type(name) is not str or not _LEAF.fullmatch(name): raise ValueError("invalid private prefix leaf")
    root = _root(ops) / name
    with _Directory.root(root) as directory:
        descriptor = directory.open("AUTH.json")
        try:
            before = os.fstat(descriptor)
            if not 0 < before.st_size <= _MAX: raise ValueError("prefix auth metadata window exceeded")
            raw = UltraStateStore._read_exact(descriptor, before.st_size)
            if os.read(descriptor, 1): raise ValueError("prefix auth grew while reading")
            if _file_signature(before) != _file_signature(os.fstat(descriptor)) or _file_signature(before) != _file_signature(directory.stat("AUTH.json")):
                raise ValueError("prefix auth changed while reading")
            value = _json(raw, 16)
        finally: os.close(descriptor)
    if type(value) is not dict or type(value.get("version")) is not int or value["version"] not in (1, 2):
        raise ValueError("invalid authenticated prefix index version")
    fields = {"format", "version", "key", "setupNs", "pointer", "journal", "claims", "proof", "cleanup"}
    if value["version"] == 2: fields.add("lineage")
    if (set(value) != fields or value["format"] != "omni-authenticated-prefix-index"
            or type(value["setupNs"]) is not int or value["setupNs"] < 0): raise ValueError("invalid authenticated prefix index")
    key = _key(value["key"])
    if value["version"] == 2 and not _lineage(value["lineage"], key):
        raise ValueError("a lineage index needs at least one edge")
    if _path(ops, key) != root: raise ValueError("prefix key/path mismatch")
    _parse_journal(value["journal"])
    return root, value, _file_signature(before)


def _metadata(value):
    result = {key: value[key] for key in ("key", "setupNs", "pointer", "journal")}
    if value["version"] == 2: result["lineage"] = value["lineage"]
    return result


def _attach_custody(ops, store, guard):
    for relative, signature in guard.files.items():
        path = store.root / relative
        lease = ops.policy.reserve_spill(0, "authenticated existing prefix inode custody")
        if lease is None: raise ValueError("prefix inode has no current spill custody")
        identity = tuple(signature[:2])
        store._spill_leases[identity] = lease; store._pending_disk_commits[identity] = (lease, path)
        lease.bind_path(path); lease.commit(path=path)
        store._pending_disk_commits.pop(identity, None)


def open_index(ops, key, binding):
    lease = store = original = None
    try:
        key = _key(key); anchor = _anchor(ops, binding)
        if not auth.persistent_cache_signer_available(ops.brain) or anchor is None or not callable(getattr(ops.policy, "reserve_spill", None)): return None
        lease = ops.policy.reserve_ram(_METADATA, "authenticated prefix adoption metadata")
        root, value, auth_signature = _read(ops, _path(ops, key).name)
        if _key(value["key"]) != key: return None
        metadata = _metadata(value); claims = _claims(binding, key, metadata)
        if value["claims"] != claims or not auth.verify_persistent_cache(ops.brain, anchor, claims, value["proof"]): return None
        if not auth.verify_persistent_cleanup(ops.brain, _cleanup_claims(root, root.name, metadata, claims, value["proof"]), value["cleanup"]): return None
        pointer = StatePointer.from_record(value["pointer"])
        if pointer.owner_scope != persistent_owner_scope(ops) or pointer.generation != value["journal"]["generations"][0]["name"]: return None
        span = _signed_read_span(value["journal"])
        store = UltraStateStore.open_immutable(root, pointer.owner_scope, metadata_budget_bytes=_MAX,
            chunk_bytes=span, reserve=ops.policy.reserve_ram)
        guard = _validate(store, value["journal"], auth_signature)
        _attach_custody(ops, store, guard)
        _validate(store, value["journal"], auth_signature)
        if _anchor(ops, binding) is not anchor or not auth.verify_persistent_cache(ops.brain, anchor, claims, value["proof"]): return None
        _install(store, guard, lease); lease = None
        _issue_read(ops, store, pointer, key, binding, claims, value["proof"], span, _lineage(value.get("lineage", ()), key))
        # Build the complete return owner before relinquishing cleanup custody.
        result = store, pointer, value["setupNs"]
        store = None
        return result
    except InterruptedError as stop:
        original = stop
        raise
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError): return None
    finally: _finish_open(ops, store, lease, original)


class _Cleanup:
    """No data-load/pointer API: this capability can only close or erase."""
    def __init__(self, store, policy): self._store, self._policy = store, policy
    def close(self):
        if self._store is not None: self._store.close(); self._store = None
    def discard_ephemeral(self):
        if self._store is None: return
        self._store.discard_ephemeral(); self._store.close()
        reconcile = getattr(self._policy, "reconcile_shared_owner", None)
        if callable(reconcile): reconcile(max_entries=256)
        self._store = None
    def __reduce_ex__(self, _protocol): raise TypeError("prefix deletion authority cannot be serialized")
    def __enter__(self): return self
    def __exit__(self, *_args): self.close()


def open_cleanup_index(ops, key_or_name):
    """Authenticate one closed leaf for DELETE only, even at an old epoch."""
    lease = store = original = None
    try:
        if ops.policy is not ops.brain.resource_policy or not auth.persistent_cache_signer_available(ops.brain): return None
        name = key_or_name if type(key_or_name) is str else _path(ops, _key(key_or_name)).name
        lease = ops.policy.reserve_ram(_METADATA, "delete-only prefix journal metadata")
        root, value, auth_signature = _read(ops, name)
        metadata = _metadata(value)
        claims = _cleanup_claims(root, name, metadata, value["claims"], value["proof"])
        if not auth.verify_persistent_cleanup(ops.brain, claims, value["cleanup"]): return None
        store = UltraStateStore.open_immutable(root, persistent_owner_scope(ops), metadata_budget_bytes=_MAX, chunk_bytes=8192, reserve=ops.policy.reserve_ram)
        guard = _validate(store, value["journal"], auth_signature, missing=True)
        _install(store, guard, lease); lease = None
        result, store = _Cleanup(store, ops.policy), None
        return result
    except InterruptedError as stop:
        original = stop
        raise
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError): return None
    finally: _finish_open(ops, store, lease, original)
