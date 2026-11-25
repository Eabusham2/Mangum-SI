"""Ultra Store2 catalog and authenticated, bounded, load-free source ranges.

The index is derived inspection data, never learned or restore authority. It
binds exact child manifests (not a cyclic parent checkpoint), and authenticates
selected 64 KiB payload ranges. Publishing scans each child blob once; querying
does not load a brain, construct a tensor, or hash a whole parameter payload.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import struct
import tempfile
import threading

from .whole_brain_catalog import (FORMAT, SHARD_BYTES, _address,
    _sha, canonical, check_cancel, digest, read_owned_json)
from .ultra_state_store import StatePointer, _Directory

BINDING_FORMAT = "omni-ultra-store2-catalog-binding"
ROOTS = {"neural": "ultra-state/neural", "memory": "ultra-state/memory"}
ROLES = ("I", "II", "III", "IV", "V", "VI")
_MAX_RECORD = 16 * 1024 * 1024


def _native_base_binding(metadata):
    neural = metadata.get("mutable_state")
    memory = (metadata.get("substrate") or {}).get("persistence")
    if not isinstance(neural, dict) or neural.get("format") != "omni-ultra-native-neural-component":
        return None
    if neural.get("version") != 1 or not isinstance(memory, dict) or memory.get("format") != "omni-ultra-native-memory-component" or memory.get("version") != 1:
        raise ValueError("Ultra catalog needs exact native neural and memory components")
    first, second = StatePointer.from_record(neural.get("pointer")), StatePointer.from_record(memory.get("pointer"))
    # Neural page pools and memory have deliberately distinct owner scopes.
    # Their exact pair is authorized by the held parent save, not by inventing
    # one shared string or trusting a renderer-supplied scope.
    return {"format": BINDING_FORMAT, "version": 1, "neural": first.record(), "memory": second.record()}


def native_source_binding(metadata, *, _current_sources=None):
    base = _native_base_binding(metadata)
    if base is None or metadata.get("ultra_connected") is None: return base
    from .ultra_connected_complete_header import validate_connected_complete_header
    header = validate_connected_complete_header(metadata["ultra_connected"], metadata=metadata)
    if _current_sources is None:
        existing = ((metadata.get("whole_brain_catalog") or {}).get("binding") or {}).get("nativeSource")
        validate_native_binding(existing)
        if (existing.get("version") != 2 or existing["neural"] != base["neural"] or existing["memory"] != base["memory"]
                or existing["connectedStateSha256"] != digest(header) or existing["rootMemoryRegionId"] != header["ownership"]["bridgeRegionId"]):
            raise ValueError("connected native catalog lacks its exact CURRENT memory source binding")
        return existing
    scope, records = _current_sources
    result = {**base, "version": 2, "rootMemoryRegionId": scope, "connectedStateSha256": digest(header), "currentMemories": records}
    validate_native_binding(result)
    return result


def validate_native_binding(value):
    fields = {"format", "version", "neural", "memory"}
    if type(value) is dict and value.get("version") == 2: fields |= {"rootMemoryRegionId", "connectedStateSha256", "currentMemories"}
    if type(value) is not dict or set(value) != fields or value["format"] != BINDING_FORMAT or type(value["version"]) is not int or value["version"] not in (1, 2):
        raise ValueError("invalid Ultra catalog binding")
    left, right = StatePointer.from_record(value["neural"]), StatePointer.from_record(value["memory"])
    if value["version"] == 2:
        if type(value["rootMemoryRegionId"]) is not str or not value["rootMemoryRegionId"] or not _sha(value["connectedStateSha256"]) or type(value["currentMemories"]) is not list:
            raise ValueError("connected Ultra catalog memory closure differs")
        seen, paths = {value["rootMemoryRegionId"]}, set()
        for source in value["currentMemories"]:
            if (type(source) is not dict or set(source) != {"regionId", "enginePath", "brainId", "metadataSha256", "parent", "memory"}
                    or type(source["regionId"]) is not str or not source["regionId"] or source["regionId"] in seen
                    or type(source["enginePath"]) is not str or source["enginePath"] in paths
                    or not _sha(source["metadataSha256"])): raise ValueError("invalid or duplicated CURRENT memory source")
            parts = source["enginePath"].split("/")
            if (len(parts) % 5 or any(parts[index] != "ultra-connected" or not _sha(parts[index + 1]) or parts[index + 2] != "current"
                    or not parts[index + 3].startswith("gen-") or len(parts[index + 3]) != 36 or not _sha(parts[index + 3][4:] + "0" * 32)
                    or parts[index + 4] != "engine" for index in range(0, len(parts), 5))):
                raise ValueError("CURRENT memory engine must use immutable generation-qualified paths")
            from .ultra_connected_complete_header import _parent
            _parent(source["parent"], source["brainId"]); StatePointer.from_record(source["memory"])
            seen.add(source["regionId"]); paths.add(source["enginePath"])
    # Validate both strict pointers without conflating their owner namespaces.
    return value


@dataclass(frozen=True)
class Blob:
    component: str
    sha256: str
    size: int


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum: raise ValueError("invalid Ultra inspection " + label)
    return value


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _owned_fd(engine, relative, size):
    root = Path(engine).resolve()
    if not isinstance(relative, str) or "\\" in relative or any(part in ("", ".", "..") for part in relative.split("/")):
        raise ValueError("unsafe Ultra inspection source path")
    path = root.joinpath(*relative.split("/")); before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or path.is_symlink() or before.st_size != size:
        raise ValueError("Ultra inspection source file/size differs")
    path.resolve().relative_to(root)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if _identity(os.fstat(descriptor)) != _identity(before): raise ValueError("Ultra source changed before opening")
        yield descriptor
        path.resolve().relative_to(root)
        if _identity(os.fstat(descriptor)) != _identity(before) or _identity(path.lstat()) != _identity(before):
            raise ValueError("Ultra source changed during inspection")
    finally: os.close(descriptor)


def read_manifest(engine, component, pointer_record, admit, cancelled=None, *, _retained_bytes=0, _charge=None, _source_guard=None, _engine_prefix="", _source_component=None):
    outer_admit = admit
    admit = lambda size, label: outer_admit(_retained_bytes + size, label)
    pointer = StatePointer.from_record(pointer_record)
    root = (_engine_prefix + "/" if _engine_prefix else "") + ROOTS[component]
    def metadata(relative, expected=None):
        if _source_guard is not None: _source_guard.prepare(relative)
        return read_owned_json(engine, relative, admit=admit, cancelled=cancelled, expected_sha=expected, _verified_source=_source_guard)
    owner, _ = metadata(root + "/OWNER.json")
    if owner != {"format": "omni-ultra-state-owner", "version": 1, "owner": pointer.owner_scope}:
        raise ValueError("Ultra inspection store owner differs")
    prefix = root + "/" + pointer.generation
    marker, _ = metadata(prefix + "/generation.json")
    if marker != {"format": "omni-ultra-state-generation", "version": 1, "owner": pointer.owner_scope,
                  "generation": pointer.generation, "revision": pointer.revision}:
        raise ValueError("Ultra inspection generation marker differs")
    manifest, _ = metadata(prefix + "/manifest.json", pointer.manifest_sha256)
    fields = {"format", "version", "owner", "generation", "revision", "payloadBytes", "nodeCount", "blobs", "tree"}
    if (set(manifest) != fields or manifest["format"] != "omni-ultra-state" or type(manifest["version"]) is not int or manifest["version"] != 1
            or manifest["owner"] != pointer.owner_scope or manifest["generation"] != pointer.generation or type(manifest["revision"]) is not int or manifest["revision"] != pointer.revision
            or type(manifest["blobs"]) is not list): raise ValueError("Ultra inspection manifest differs")
    _integer(manifest["nodeCount"], "metadata node count", 1); _integer(manifest["payloadBytes"], "payload bytes")
    # Parsed typed metadata is real RAM even though the byte leaves stay on
    # disk. Admit its conservative object/frontier envelope before decoding,
    # and carry already-held child metadata into the next child admission.
    charge = len(canonical(manifest)) * 12 + manifest["nodeCount"] * 512 + len(manifest["blobs"]) * 512 + 4 * SHARD_BYTES
    admit(charge, "Ultra retained typed source metadata and inventory")
    if _charge is not None: _charge.append(charge)
    inventory, seen, nodes = {}, set(), 0
    for item in manifest["blobs"]:
        if type(item) is not dict or set(item) != {"sha256", "size"} or not _sha(item["sha256"]) or item["sha256"] in inventory:
            raise ValueError("Ultra inspection blob inventory differs")
        inventory[item["sha256"]] = Blob(_source_component or component, item["sha256"], _integer(item["size"], "blob size"))
    if sum(blob.size for blob in inventory.values()) != manifest["payloadBytes"]: raise ValueError("Ultra inspection payload closure differs")
    def decode(node, depth=0):
        nonlocal nodes
        nodes += 1
        if depth > 128 or nodes > manifest["nodeCount"] or type(node) is not list or not node: raise ValueError("Ultra inspection tree bound differs")
        tag = node[0]
        if tag == "n" and len(node) == 1: return None
        if len(node) != 2: raise ValueError("Ultra inspection tree shape differs")
        value = node[1]
        if tag == "d" and type(value) is list:
            result = {}
            for entry in value:
                if type(entry) is not list or len(entry) != 2 or type(entry[0]) is not str or entry[0] in result: raise ValueError("Ultra tree dictionary differs")
                result[entry[0]] = decode(entry[1], depth + 1)
            return result
        if tag in ("l", "t") and type(value) is list:
            result = [decode(item, depth + 1) for item in value]
            return tuple(result) if tag == "t" else result
        if tag == "x" and value in inventory: seen.add(value); return inventory[value]
        if tag == "s" and type(value) is str or tag == "b" and type(value) is bool: return value
        if tag == "f" and type(value) is float and math.isfinite(value): return value
        if tag == "i" and type(value) is str and len(value) <= 128:
            integer = int(value)
            if str(integer) == value: return integer
        raise ValueError("Ultra inspection tree tag differs")
    state = decode(manifest["tree"])
    if nodes != manifest["nodeCount"] or seen != set(inventory): raise ValueError("Ultra inspection blob/node closure differs")
    return state, inventory


def _relative(binding, blob):
    if blob.component in ROOTS:
        pointer = StatePointer.from_record(binding[blob.component]); prefix = ROOTS[blob.component]
    else:
        from .ultra_inspection_memory_sources import memory_component_key
        source = next((source for source in binding.get("currentMemories", ()) if memory_component_key(source["regionId"]) == blob.component), None)
        if source is None: raise ValueError("selected native memory source is outside its exact current binding")
        pointer = StatePointer.from_record(source["memory"]); prefix = source["enginePath"] + "/" + ROOTS["memory"]
    return prefix + "/" + pointer.generation + "/blobs/" + blob.sha256 + ".bin"


def stream_descriptor(value):
    if type(value) is not Blob: raise ValueError("Ultra inspection expected actual Store2 byte source")
    return [{"blob": value.sha256, "offset": 0, "length": value.size}]


def matrix_streams(matrix):
    """Exact resident/paged byte lanes; no decoded numerical master."""
    shape = matrix.get("shape")
    if type(shape) not in (list, tuple) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("Ultra inspected matrix geometry differs")
    rows, columns = shape
    if "streams" in matrix:
        streams = {}
        for role, record in matrix["streams"].items():
            parts = []
            for page in record["pages"]:
                blob = page.get("blob")
                if type(blob) is not Blob or page["size"] != blob.size or page["sha256"] != blob.sha256:
                    raise ValueError("Ultra inspected page source differs")
                parts.extend(stream_descriptor(blob))
            if sum(part["length"] for part in parts) != record["length"]: raise ValueError("Ultra inspected stream length differs")
            streams[role] = parts
        parallel = matrix["parallel"]
        slots, active = parallel["slots"], parallel["active"]
    else:
        streams = {role: stream_descriptor(matrix[role]) for role in ("signs", "strengths", "resistance")}
        parallel = matrix["parallel"]
        streams.update({"parallel_" + role: stream_descriptor(parallel[role]) for role in ("endpoints", "signs", "strengths", "resistance")})
        slots = sum(part["length"] for part in streams["parallel_endpoints"]) // 24
        active = slots
    for role, bits in (("signs", 2), ("strengths", 5), ("resistance", 4)):
        if sum(p["length"] for p in streams[role]) != rows * ((columns * bits + 7) // 8): raise ValueError("Ultra base bitlane geometry differs")
        if sum(p["length"] for p in streams["parallel_" + role]) != (slots * bits + 7) // 8: raise ValueError("Ultra parallel bitlane geometry differs")
    if sum(p["length"] for p in streams["parallel_endpoints"]) != slots * 24 or "parallel_flags" in streams and sum(p["length"] for p in streams["parallel_flags"]) != slots:
        raise ValueError("Ultra contact endpoint geometry differs")
    return rows, columns, slots, active, streams


class UltraCatalogCleanupError(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.committed, self.operation_error = owner, False, cause
        self.derived_published = owner.published
        super().__init__("Ultra catalog retains exact derived-file resource custody")


class _Scratch:
    """Entered metadata escrow with retryable failure-atomic lease retirement."""
    def __init__(self, resources, retain):
        self.resources, self.retain, self.leases = resources, retain, []
        self.high_water, self.published, self._retained, self._callback = 0, False, False, False
    def admit(self, size, label):
        if type(size) is not int or size < 0: raise ValueError("invalid Ultra catalog metadata admission")
        if self._callback: raise RuntimeError("Ultra catalog metadata admission cannot reenter")
        if size > self.high_water:
            self._callback = True
            try:
                lease = self.resources.reserve_ram(size - self.high_water, label)
                if lease is None or not callable(getattr(lease, "release", None)): raise TypeError("Ultra metadata requires a native release lease")
                self.leases.append(lease); self.high_water = size
            finally: self._callback = False
    def close(self):
        if self._callback: raise RuntimeError("Ultra catalog metadata release cannot reenter")
        try:
            while self.leases:
                self._callback = True
                try: self.leases[0].release()
                finally: self._callback = False
                self.leases.pop(0)
        except BaseException as cause:
            if self.retain is not None and not self._retained: self.retain(self, method="close"); self._retained = True
            raise UltraCatalogCleanupError(self, cause) from cause
    def __enter__(self): return self
    def __exit__(self, *_error): self.close()


class _SourceGuard(_Scratch):
    """Unserializable exact child-file proof held through the parent's CAS.

    Hashing records each opened FD's identity while verified. Final checks
    reopen those exact paths through one owned root directory; they perform
    no resource callbacks or payload reads and do not keep one FD per page.
    """
    def __init__(self, engine, resources, retain):
        super().__init__(resources, retain)
        self.engine, self.thread, self.directory = Path(engine).resolve(), threading.get_ident(), None
        self.records, self.prepared, self._active, self._building, self._closed = {}, set(), False, True, False
        try:
            self.admit(32768, "Ultra held child-file source guard")
            self.directory = _Directory.root(self.engine)
            info = self.directory.stat(); self._root_identity = info.st_dev, info.st_ino
        except BaseException:
            self.close(); raise
    def __enter__(self):
        if self._closed or self._active or threading.get_ident() != self.thread: raise RuntimeError("Ultra child-file guard is closed/reentered/foreign-thread")
        self._active = True; return self
    def _owned(self):
        if self._closed or not self._active or self._callback or threading.get_ident() != self.thread:
            raise RuntimeError("Ultra child-file proof is not its exact active owner/thread")
        actual, path = self.directory.stat(), self.engine.lstat()
        if self.engine.is_symlink() or not stat.S_ISDIR(path.st_mode) or (actual.st_dev, actual.st_ino) != self._root_identity or (path.st_dev, path.st_ino) != self._root_identity:
            raise ValueError("Ultra child-file guard's exact engine root was replaced")
    def prepare(self, relative):
        self._owned()
        if not self._building or not isinstance(relative, str) or "\\" in relative or any(part in ("", ".", "..") for part in relative.split("/")):
            raise ValueError("Ultra child-file source entry cannot be added outside its build scope")
        if relative not in self.prepared:
            self.admit(self.high_water + 2048 + len(relative) * 4, "Ultra admitted exact immutable child-file identity")
            self.prepared.add(relative)
    def record(self, relative, descriptor, signature, checksum):
        self._owned()
        if not self._building or relative not in self.prepared or not _sha(checksum) or _identity(os.fstat(descriptor)) != signature:
            raise ValueError("Ultra child-file FD changed outside its verified read")
        value = signature, checksum
        if relative in self.records and self.records[relative] != value: raise ValueError("Ultra child-file source changed between verified reads")
        self.records[relative] = value
    def seal(self):
        self._owned()
        if not self._building or set(self.records) != self.prepared: raise ValueError("Ultra child-file source closure is incomplete")
        self._building = False; self.validate()
    def validate(self):
        self._owned()
        if self._building: raise RuntimeError("Ultra child-file source guard is not yet complete")
        # _Directory owns the exact engine and rejects symlink/replaced
        # directory components. Only fixed-depth handles are open at once.
        from contextlib import ExitStack
        for relative, (signature, _checksum) in self.records.items():
            with ExitStack() as stack:
                directory = self.directory
                parts = relative.split("/")
                for part in parts[:-1]: directory = stack.enter_context(directory.child(part))
                descriptor = directory.open(parts[-1])
                try:
                    if _identity(os.fstat(descriptor)) != signature: raise ValueError("Ultra saved child file changed after its exact SHA verification")
                finally: os.close(descriptor)
    def close(self):
        self._active, self._closed = False, True
        self.records.clear(); self.prepared.clear()
        if self.directory is not None: self.directory.close(); self.directory = None
        super().close()


class _Build:
    """Small batches, native named-file spill accounting, retryable custody."""
    def __init__(self, engine, resources, retain, *, source_guard=None):
        self.engine, self.resources, self.retain, self.source_guard = Path(engine).resolve(), resources, retain, source_guard
        self.pending, self.retired, self.files, self.temporary, self.published = [], [], {}, {}, False
        self.database, self.path, self.ram = None, None, None
        self.count, self.root_lease, self.final_path, self._retained = 0, None, None, False
        directory = self.engine / "whole-brain-catalog" / "index"; directory.mkdir(parents=True, exist_ok=True)
        try:
            self.ram = resources.reserve_ram(1024 * 1024, "Ultra catalog bounded SQLite/source transfer scratch")
            lease = self.reserve(512 * 1024, "Ultra catalog index creation")
            fd, name = tempfile.mkstemp(prefix=".ultra-", suffix=".sqlite3", dir=directory); os.close(fd)
            self.path = Path(name); self.track(lease, self.path)
            self.database = sqlite3.connect(self.path)
            self.database.executescript("""PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-128; PRAGMA mmap_size=0; PRAGMA temp_store=MEMORY;
                CREATE TABLE records(id TEXT PRIMARY KEY,kind TEXT,shard TEXT,ordinal INTEGER,owner_id TEXT,region_id TEXT,parent_id TEXT,source_id TEXT,target_id TEXT,rank INTEGER);
                CREATE INDEX records_order ON records(rank,id); CREATE INDEX records_owner ON records(owner_id,id);
                CREATE INDEX records_region ON records(region_id,owner_id); CREATE INDEX records_parent ON records(parent_id,id);
                CREATE TABLE native_binding(body TEXT NOT NULL); CREATE TABLE native_summary(body TEXT NOT NULL);
                CREATE TABLE native_ranges(component TEXT,blob TEXT,chunk INTEGER,sha TEXT,size INTEGER,PRIMARY KEY(component,blob,chunk));
                CREATE TABLE native_modules(id TEXT PRIMARY KEY,body TEXT,group_name TEXT,source_kind TEXT);
                CREATE INDEX native_modules_group ON native_modules(group_name,id);
                CREATE TABLE native_memory(kind TEXT,id TEXT,ordinal INTEGER,offset INTEGER,length INTEGER,batch_index INTEGER,sign_offset INTEGER,strength_offset INTEGER,slot INTEGER,region TEXT,label TEXT,activation REAL,source TEXT,target TEXT,sign INTEGER,strength INTEGER,resistance INTEGER,PRIMARY KEY(kind,id));
                CREATE INDEX native_memory_order ON native_memory(kind,ordinal); CREATE INDEX native_memory_region ON native_memory(kind,region,ordinal);
                CREATE INDEX native_memory_source ON native_memory(kind,source,ordinal); CREATE INDEX native_memory_target ON native_memory(kind,target,ordinal);
                CREATE TABLE native_attention(kind TEXT,id TEXT,PRIMARY KEY(kind,id));
                CREATE TABLE native_members(assembly TEXT,kind TEXT,ordinal INTEGER,member TEXT,PRIMARY KEY(assembly,kind,ordinal));
                CREATE TABLE native_graph_blocks(component TEXT,block INTEGER,offset INTEGER,PRIMARY KEY(component,block));
                CREATE TABLE native_memory_sources(kind TEXT,id TEXT,component TEXT,original TEXT,scope TEXT,legacy_active INTEGER,PRIMARY KEY(kind,id));""")
            self.database.execute("CREATE TABLE native_pathways(source_region TEXT,target_region TEXT,count INTEGER,negative INTEGER,zero_count INTEGER,positive INTEGER,PRIMARY KEY(source_region,target_region))")
            self.flush()
        except BaseException as cause:
            try: self.close()
            except BaseException as cleanup: raise cleanup from cause
            raise

    def reserve(self, size, label):
        lease = self.resources.reserve_spill(max(65536, size), label)
        if lease is None or any(not callable(getattr(lease, name, None)) for name in ("bind_path", "commit", "release")):
            raise TypeError("Ultra catalog requires native file bind/commit/release leases")
        self.pending.append([lease, None]); return lease

    def track(self, lease, path):
        for item in self.pending:
            if item[0] is lease: item[1] = Path(path); break
        info = Path(path).lstat(); self.files[str(path)] = (info.st_dev, info.st_ino)
        lease.bind_path(path)

    def admit_write(self, size=8192):
        if self.count >= 32: self.flush()
        lease = self.reserve(size + 65536, "Ultra catalog bounded derived-index growth")
        self.track(lease, self.path); self.count += 1

    def execute(self, sql, args=()):
        self.admit_write(8192 + sum(len(item) * 4 if isinstance(item, str) else 32 for item in args))
        return self.database.execute(sql, args)

    def flush(self):
        if self.database is not None: self.database.commit()
        while self.pending:
            lease, path = self.pending[0]
            if path is not None and path.exists():
                info = path.lstat()
                if self.files[str(path)] != (info.st_dev, info.st_ino): raise ValueError("Ultra catalog owned file was replaced")
                keep = self.root_lease is None and path == self.path
                lease.commit(path=path, retain_open_backing=keep)
                if keep: self.root_lease = lease
                else: self.retired.append(lease)
            else: self.retired.append(lease)
            self.pending.pop(0)
        while self.retired:
            self.retired[0].release(); self.retired.pop(0)
        self.count = 0

    def shard(self, body, admit):
        encoded = canonical(body); admit(len(encoded) * 4 + SHARD_BYTES, "Ultra catalog selected shard encoding")
        sha = hashlib.sha256(encoded).hexdigest()
        path = self.engine / "whole-brain-catalog" / "blobs" / (sha + ".json"); path.parent.mkdir(parents=True, exist_ok=True)
        lease = self.reserve(len(encoded) + 4096, "Ultra catalog immutable shard publication")
        temporary = None
        try:
            fd, temporary = tempfile.mkstemp(prefix=".ultra-", dir=path.parent)
            info = os.fstat(fd); self.temporary[str(temporary)] = (info.st_dev, info.st_ino)
            with os.fdopen(fd, "wb") as out:
                self.track(lease, temporary)
                out.write(encoded); out.flush(); os.fsync(out.fileno())
            lease.commit(path=Path(temporary))
            try: os.link(temporary, path)
            except FileExistsError: read_owned_json(self.engine, str(path.relative_to(self.engine)), admit=admit, expected_sha=sha)
            for item in self.pending:
                if item[0] is lease: item[1] = path
            info = path.lstat(); self.files[str(path)] = (info.st_dev, info.st_ino)
            Path(temporary).unlink(); self.temporary.pop(str(temporary)); temporary = None
            lease.bind_path(path); lease.commit(path=path)
            with _Directory.root(path.parent) as directory: directory.fsync()
            self.pending.remove(next(item for item in self.pending if item[0] is lease)); self.retired.append(lease)
            self.flush()
            if self.source_guard is not None:
                relative = str(path.relative_to(self.engine)); self.source_guard.prepare(relative)
                read_owned_json(self.engine, relative, admit=admit, expected_sha=sha, _verified_source=self.source_guard)
            return sha
        finally:
            if temporary is not None:
                expected = self.files.get(str(temporary)); info = Path(temporary).lstat()
                if expected == (info.st_dev, info.st_ino): Path(temporary).unlink(); self.temporary.pop(str(temporary), None)

    def finish(self):
        self.flush(); self.database.close(); self.database = None
        checksum = hashlib.sha256()
        with self.path.open("rb") as source:
            while True:
                block = source.read(SHARD_BYTES)
                if not block: break
                checksum.update(block)
            os.fsync(source.fileno())
        sha, size = checksum.hexdigest(), self.path.stat().st_size
        target = self.path.parent / (sha + ".sqlite3")
        try: os.link(self.path, target)
        except FileExistsError:
            from .whole_brain_catalog_index import catalog_index
            with catalog_index(self.engine, {"path": "whole-brain-catalog/index/" + sha + ".sqlite3", "sha256": sha, "bytes": size}, admit=lambda *_: None): pass
        self.published, self.final_path = True, target
        if self.root_lease is not None:
            self.root_lease.bind_path(target); self.root_lease.commit(path=target, retain_open_backing=False)
            self.retired.append(self.root_lease); self.root_lease = None
        self.path.unlink(); self.path = None
        with _Directory.root(target.parent) as directory: directory.fsync()
        self.close()
        if self.source_guard is not None:
            relative = str(target.relative_to(self.engine)); self.source_guard.prepare(relative)
            checksum = hashlib.sha256()
            with _owned_fd(self.engine, relative, size) as descriptor:
                for offset in range(0, size, SHARD_BYTES):
                    data = os.pread(descriptor, min(SHARD_BYTES, size - offset), offset)
                    if len(data) != min(SHARD_BYTES, size - offset): raise ValueError("Ultra catalog index changed before its source seal")
                    checksum.update(data)
                if checksum.hexdigest() != sha: raise ValueError("Ultra catalog index checksum changed before its source seal")
                self.source_guard.record(relative, descriptor, _identity(os.fstat(descriptor)), sha)
        return {"path": "whole-brain-catalog/index/" + sha + ".sqlite3", "sha256": sha, "bytes": size}

    def close(self):
        try:
            if self.database is not None: self.database.close(); self.database = None
            if self.final_path is not None and self.root_lease is not None:
                # A link may be durable even if its accounting acknowledgement
                # was lost. Keep the exact retained inode until this succeeds.
                self.root_lease.commit(path=self.final_path, retain_open_backing=False)
                self.retired.append(self.root_lease); self.root_lease = None
            if self.path is not None and self.path.exists():
                info = self.path.lstat()
                if self.files.get(str(self.path)) != (info.st_dev, info.st_ino): raise ValueError("Ultra catalog cleanup file was replaced")
                self.path.unlink(); self.path = None
            for name, expected in tuple(self.temporary.items()):
                path = Path(name)
                if path.exists():
                    info = path.lstat()
                    if path.is_symlink() or (info.st_dev, info.st_ino) != expected: raise ValueError("Ultra catalog temporary backing was replaced")
                    path.unlink()
                self.temporary.pop(name)
            while self.pending:
                lease, path = self.pending[0]
                if path is not None and path.exists() and str(path) != str(self.path):
                    info = path.lstat()
                    if self.files.get(str(path)) != (info.st_dev, info.st_ino): raise ValueError("Ultra immutable catalog backing was replaced")
                    lease.commit(path=path, retain_open_backing=False)
                lease.release(); self.pending.pop(0)
            if self.root_lease is not None: self.root_lease.release(); self.root_lease = None
            while self.retired: self.retired[0].release(); self.retired.pop(0)
            if self.ram is not None: self.ram.release(); self.ram = None
        except BaseException as cause:
            if self.retain is not None and not self._retained: self.retain(self, method="close"); self._retained = True
            raise UltraCatalogCleanupError(self, cause) from cause


class NativeSource:
    def __init__(self, engine, binding, database, admit, cancelled=None, *, metadata=None, _build=None, _source_guard=None):
        self.engine, self.binding, self.database, self.admit, self.cancelled = Path(engine), validate_native_binding(binding), database, admit, cancelled
        self.states, self.blobs, self.metadata_bytes, self._range_cache, self.memories = {}, {}, 0, OrderedDict(), []
        self.components = {"neural": {"role": "neural", "pointer": binding["neural"], "scope": None},
            "memory": {"role": "memory", "pointer": binding["memory"], "scope": binding.get("rootMemoryRegionId")}}
        if binding["version"] == 2:
            from .ultra_inspection_memory_sources import current_memory_bindings, memory_component_key
            if type(metadata) is not dict: raise ValueError("connected inspection needs actual current parent metadata")
            current = current_memory_bindings(engine, metadata, admit, cancelled, source_guard=_source_guard)
            if native_source_binding(metadata, _current_sources=current) != binding:
                raise ValueError("connected memory sources differ from their actual recursive CURRENT files")
            for record in binding["currentMemories"]:
                self.components[memory_component_key(record["regionId"])] = {"role": "memory", "pointer": record["memory"],
                    "scope": record["regionId"], "prefix": record["enginePath"], "brainId": record["brainId"]}
        for component in ROOTS:
            charge = []
            state, inventory = read_manifest(engine, component, binding[component], admit, cancelled,
                _retained_bytes=self.metadata_bytes, _charge=charge, _source_guard=_source_guard)
            self.metadata_bytes += charge[0]
            self.states[component] = state
            self.blobs.update({(component, sha): blob for sha, blob in inventory.items()})
            if _build is not None: _proofs(_build, engine, binding, component, inventory, cancelled, _source_guard)
        for component, record in self.components.items():
            if component in ROOTS: continue
            charge = []
            state, inventory = read_manifest(engine, "memory", record["pointer"], admit, cancelled,
                _retained_bytes=self.metadata_bytes, _charge=charge, _source_guard=_source_guard,
                _engine_prefix=record["prefix"], _source_component=component)
            self.metadata_bytes += charge[0]; self.states[component] = state
            self.blobs.update({(component, sha): blob for sha, blob in inventory.items()})
            if _build is not None: _proofs(_build, engine, binding, component, inventory, cancelled, _source_guard)
        learned = set()
        if binding["version"] == 2:
            from .ultra_inspection_connected import connected_neural_metadata
            connected, _addresses = connected_neural_metadata(self.states["neural"])
            if connected is None or canonical(connected) != canonical(metadata["ultra_connected"]["ownership"]):
                raise ValueError("connected current memory header differs from actual neural ownership")
            learned = {tuple(address) for record in connected["components"] for address in record["qualifiedOwnerAddresses"]}
        for component, record in self.components.items():
            if record["role"] != "memory": continue
            state = self.states[component]
            if state.get("owner") != record["pointer"]["owner"] or record["scope"] is not None and (record["scope"], state["owner"]) not in learned:
                raise ValueError("current memory source is not an actual qualified learned owner")
            self.memories.append((component, record["scope"], state))

    def memory_identity(self, component, identifier):
        record = self.components[component]
        return identifier if record["scope"] is None else "ultra-memory:" + digest([record["scope"], identifier])

    def range(self, component, sha, offset, length):
        blob = self.blobs.get((component, sha))
        if blob is None or type(offset) is not int or type(length) is not int or min(offset, length) < 0 or offset + length > blob.size:
            raise ValueError("Ultra selected byte range is outside its exact manifest")
        self.admit(self.metadata_bytes + 6 * SHARD_BYTES + length * 2, "Ultra authenticated selected native byte range")
        output = bytearray()
        with _owned_fd(self.engine, _relative(self.binding, blob), blob.size) as descriptor:
            signature = _identity(os.fstat(descriptor))
            for chunk in range(offset // SHARD_BYTES, (offset + length + SHARD_BYTES - 1) // SHARD_BYTES):
                check_cancel(self.cancelled)
                proof = self.database.execute("SELECT sha,size FROM native_ranges WHERE component=? AND blob=? AND chunk=?", (component, sha, chunk)).fetchone()
                expected = min(SHARD_BYTES, blob.size - chunk * SHARD_BYTES)
                if proof is None or proof[1] != expected: raise ValueError("Ultra selected range has no exact catalog proof")
                key = component, sha, chunk, signature, proof[0]
                data = self._range_cache.get(key)
                if data is None:
                    data = os.pread(descriptor, expected, chunk * SHARD_BYTES)
                    if len(data) != expected or hashlib.sha256(data).hexdigest() != proof[0]: raise ValueError("Ultra selected native range checksum differs")
                    self._range_cache[key] = data
                    while len(self._range_cache) > 4: self._range_cache.popitem(last=False)
                else: self._range_cache.move_to_end(key)
                first, end = max(offset, chunk * SHARD_BYTES) - chunk * SHARD_BYTES, min(offset + length, (chunk + 1) * SHARD_BYTES) - chunk * SHARD_BYTES
                output.extend(data[first:end])
        return bytes(output)

    def stream(self, component, parts, offset, length):
        total = sum(part["length"] for part in parts)
        if min(offset, length) < 0 or offset + length > total: raise ValueError("Ultra selected lane range differs")
        output, start = bytearray(), 0
        for part in parts:
            end = start + part["length"]
            if start < offset + length and end > offset:
                first = max(start, offset) - start; size = min(end, offset + length) - max(start, offset)
                output.extend(self.range(component, part["blob"], part["offset"] + first, size))
            start = end
            if start >= offset + length: break
        return bytes(output)

    def blob_range(self, blob, offset, length): return self.range(blob.component, blob.sha256, offset, length)


def _proofs(build, engine, binding, component, inventory, cancelled, source_guard=None):
    for blob in inventory.values():
        checksum = hashlib.sha256()
        relative = _relative(binding, blob)
        if source_guard is not None: source_guard.prepare(relative)
        with _owned_fd(engine, relative, blob.size) as descriptor:
            for chunk, offset in enumerate(range(0, blob.size, SHARD_BYTES)):
                check_cancel(cancelled); block = os.pread(descriptor, min(SHARD_BYTES, blob.size - offset), offset)
                if len(block) != min(SHARD_BYTES, blob.size - offset): raise ValueError("Ultra publication source shortened")
                checksum.update(block)
                build.execute("INSERT INTO native_ranges VALUES(?,?,?,?,?)", (component, blob.sha256, chunk, hashlib.sha256(block).hexdigest(), len(block)))
            if checksum.hexdigest() != blob.sha256: raise ValueError("Ultra catalog publication blob checksum differs")
            if source_guard is not None: source_guard.record(relative, descriptor, _identity(os.fstat(descriptor)), blob.sha256)


def _module(identifier, owner, alias, field, source_kind, rows, columns, streams, *, repeated=False, slots=0, active=0, control=None):
    controls = control is not None
    selected = {key: value for key, value in streams.items() if key.startswith("parallel_") == repeated}
    packed = sum(part["length"] for key, parts in selected.items() for part in parts if key.endswith("signs"))
    state = sum(part["length"] for key, parts in selected.items() for part in parts if key.endswith(("strengths", "resistance")))
    structure = sum(part["length"] for key, parts in selected.items() for part in parts if key.endswith(("endpoints", "flags")))
    return {"id": identifier, "module": alias, "role": "ultra-neural", "field": field, "group": alias.split(".")[0],
        "nativeOwnerId": owner, "sourceKind": source_kind, "encoding": "signed26-neuron-control" if controls else "sign2-strength5-resistance4",
        "strengthLevels": None if controls else 26, "rows": rows, "columns": columns, "packedColumns": (columns * 2 + 7) // 8,
        "packedBytes": packed, "connectionStateBytes": state, "structuralBytes": structure,
        "logicalShape": None if repeated or controls else [rows, columns], "logicalParameters": None if repeated or controls else rows * columns,
        "layout": "neuron-control-codes" if controls else "repeated-contact-slots" if repeated else "row-packed",
        "storageKind": "neuron-control" if controls else "repeated-contact-page" if repeated else "base-projection",
        "shapeEvidence": "actual-ultra-store2-owner", "activityOwner": owner, "activationObserved": False, "activation": None,
        "controlFamily": control[1] if controls else None, "circuitRole": control[0] if controls else None,
        "controlValues": columns if controls else 0, "repeatedLiveContacts": active if repeated else 0,
        "source": {"component": "neural", "streams": selected, "slots": slots}}


def _catalog_neural(state, append, build, brain_id, root_id, source, admit):
    from .ultra_inspection_connected import connected_neural_metadata, connected_neural_topology
    connected, addresses = connected_neural_metadata(state)
    native_regions, exchanges = connected_neural_topology(state, connected, addresses)
    owners, owner_paths, connected_regions = {}, {}, {}
    if connected is not None:
        for component in connected["components"]:
            region_id = _address("region", brain_id, ["ultra-connected-region", component["regionId"]])
            connected_regions[component["regionId"]] = region_id
            regional = native_regions.get((component["regionId"],))
            lineage = {"nativeRegionId": component["regionId"], "parentIds": list(component["parentIds"]),
                "completeSha256": component["completeSha256"], "runtimeSha256": component["runtimeSha256"],
                "connectedOwnershipSha256": connected["sha256"]}
            if regional:
                lineage.update(nativeConnectedRegionPath=list(regional["regionPath"]), nativeRegionParentId=regional["parentId"],
                    sourceGenerationSha256=regional["sourceGenerationSha256"], dModel=regional["dModel"],
                    ideaDimensions=regional["ideaDimensions"], vsaDimensions=regional["vsaDimensions"])
            append({"kind": "region", "id": region_id, "parentRegionId": root_id, "label": component["regionId"],
                "regionKind": "ultra-connected-region", "lineage": lineage,
                "evidence": "actual-ultra-connected-ownership"})
        for path, regional in sorted(native_regions.items(), key=lambda pair: (len(pair[0]), pair[0])):
            if len(path) == 1: continue
            region_id = _address("region", brain_id, ["ultra-native-region", list(path)])
            parent_scope = native_regions[path[:-1]]["nativeRegionId"]
            if parent_scope not in connected_regions: raise ValueError("native regional map hierarchy has no exact parent")
            connected_regions[regional["nativeRegionId"]] = region_id
            append({"kind": "region", "id": region_id, "parentRegionId": connected_regions[parent_scope], "label": path[-1],
                "regionKind": "ultra-native-region", "lineage": {"nativeRegionId": regional["nativeRegionId"],
                    "nativeConnectedRegionPath": list(path), "nativeRegionParentId": regional["parentId"],
                    "sourceGenerationSha256": regional["sourceGenerationSha256"], "dModel": regional["dModel"],
                    "ideaDimensions": regional["ideaDimensions"], "vsaDimensions": regional["vsaDimensions"],
                    "connectedOwnershipSha256": connected["sha256"]}, "evidence": "actual-ultra-NativeRegion-view"})
    def regional_id(address):
        return connected_regions.get(address["regionId"], connected_regions[address["componentId"]])
    summary = {"moduleCount": 0, "packedBytes": 0, "logicalParameters": 0, "connectionStateBytes": 0, "structuralBytes": 0,
        "repeatedContactPages": 0, "allocatedRepeatedContactSlots": 0, "repeatedLiveContacts": 0, "controlValues": 0, "groups": []}
    def owner(entry, kind):
        identity, aliases = entry["ownerId"], sorted(entry["paths"])
        if not aliases or identity in owners: raise ValueError("Ultra catalog native owner/aliases differ")
        alias = aliases[0]; identifier = _address("owner", brain_id, ["ultra-neural", identity]); owners[identity] = identifier
        owner_paths[identity] = tuple(aliases)
        address = addresses.get(identity)
        append({"kind": "owner", "id": identifier, "canonicalAlias": alias, "className": kind,
            "packedFields": [], "nativeOwnerId": identity, "evidence": "actual-ultra-store2-owner",
            **({"nativeRegionId": address["regionId"], "originalNativeOwnerId": address["originalOwnerId"], "sourceStateVersion": 3,
                "connectedOwnershipSha256": connected["sha256"]} if address else {})})
        for name in aliases:
            append({"kind": "alias", "id": _address("alias", brain_id, [identity, name]), "ownerId": identifier, "alias": name,
                "evidence": "same-actual-registered-object"})
        append({"kind": "membership", "id": _address("membership", brain_id, [root_id, identity]), "regionId": root_id,
                "ownerId": identifier, "evidence": "actual-registered-containment-not-semantic-neuron-overlap"})
        if address:
            component_id = regional_id(address)
            append({"kind": "membership", "id": _address("membership", brain_id, [component_id, identity]), "regionId": component_id,
                "ownerId": identifier, "evidence": "actual-registered-containment-not-semantic-neuron-overlap"})
        return identity, alias, identifier
    def add_module(value, owner_id):
        component = value["source"]["component"]
        value["sourceComponent"] = source.components[component]["role"]
        value["sourceManifestSha256"] = source.components[component]["pointer"]["manifestSha256"]
        address = addresses.get(value["nativeOwnerId"]) if source.components[component]["role"] == "neural" else None
        if address: value.update(nativeRegionId=address["regionId"], originalNativeOwnerId=address["originalOwnerId"],
            sourceStateVersion=3, connectedOwnershipSha256=connected["sha256"])
        summary["moduleCount"] += 1
        for key in ("packedBytes", "connectionStateBytes", "structuralBytes", "controlValues"): summary[key] += value[key]
        summary["logicalParameters"] += value["logicalParameters"] or 0
        if value["group"] not in summary["groups"]: summary["groups"].append(value["group"])
        if value["storageKind"] == "repeated-contact-page":
            summary["repeatedContactPages"] += 1; summary["allocatedRepeatedContactSlots"] += value["columns"]; summary["repeatedLiveContacts"] += value["repeatedLiveContacts"]
        build.execute("INSERT INTO native_modules VALUES(?,?,?,?)", (value["id"], canonical(value).decode(), value["group"], value["sourceKind"]))
        append({"kind": "inspection", "id": _address("inspection", brain_id, [value["role"], value["id"]]),
            "ownerId": owner_id, "role": value["role"], "nativeOwnerId": value["nativeOwnerId"], "sourceKind": value["sourceKind"],
            "sourceComponent": value["sourceComponent"], "sourceManifestSha256": value["sourceManifestSha256"],
            **({key: value[key] for key in ("nativeRegionId", "originalNativeOwnerId", "sourceStateVersion", "connectedOwnershipSha256")} if address else {}),
            **({"nativeVectorId": value["nativeVectorId"]} if value.get("nativeVectorId") is not None else {}),
            **{key: value[key] for key in ("memoryRegionId", "nativeMemoryOwnerId", "originalNativeVectorOwnerId") if key in value},
            "moduleId": value["id"], "field": value["field"], "evidence": "actual-ultra-store2-owner"})
    def matrix(value, identity, alias, owner_id, field, kind, suffix=""):
        rows, columns, slots, active, streams = matrix_streams(value)
        identifier = _address("native-field", brain_id, [identity, field, suffix])
        add_module(_module(identifier, identity, alias, field, kind, rows, columns, streams), owner_id)
        if slots:
            parallel_module = _module(identifier + "-parallel", identity, alias, field, kind, 1, slots, streams,
                               repeated=True, slots=slots, active=active)
            parallel_module.update(parentRows=rows, parentColumns=columns)
            add_module(parallel_module, owner_id)
    for entry in state["projections"]:
        identity, alias, oid = owner(entry, "UltraTorchMatrixOwner")
        matrix(entry["state"]["matrix"], identity, alias, oid, "weight", "projection")
        if entry["state"]["bias"] is not None: matrix(entry["state"]["bias"], identity, alias, oid, "bias", "projection")
    for entry in state["recurrences"]:
        identity, alias, oid = owner(entry, "UltraSTDPSynapses")
        for layer in entry["state"]["layers"]:
            matrix(layer["matrix"], identity, alias, oid, "weight", "recurrence", layer["key"])
    for entry in state["cortical"]:
        identity, alias, oid = owner(entry, "UltraCorticalControlOwner"); controls = entry["state"]
        if controls.get("format") != "omni-ultra-tensor-cortical-controls" or controls.get("version") != 2 or set(controls["codes"]) != set(ROLES):
            raise ValueError("Ultra cortical control inspection source differs")
        for role in ROLES:
            region_id = _address("region", brain_id, ["ultra-cortical-role", identity, role])
            parent = regional_id(addresses[identity]) if identity in addresses else root_id
            append({"kind": "region", "id": region_id, "parentRegionId": parent, "label": alias + " · " + role,
                "regionKind": "ultra-cortical-role", "lineage": {"nativeControlOwnerId": identity, "circuitRole": role},
                "evidence": "actual-ultra-cortical-role"})
            append({"kind": "membership", "id": _address("membership", brain_id, [region_id, identity]), "regionId": region_id,
                "ownerId": oid, "evidence": "actual-registered-containment-not-semantic-neuron-overlap"})
            if set(controls["codes"][role]) != set(controls["remainders"][role]): raise ValueError("Ultra code/remainder families differ")
            for family, code in controls["codes"][role].items():
                remainder = controls["remainders"][role][family]; width = controls["width"]
                if code.size != width or remainder.size != width * 2: raise ValueError("Ultra control width differs")
                streams = {"codes": stream_descriptor(code), "remainders": stream_descriptor(remainder)}
                identifier = _address("native-field", brain_id, [identity, role, family])
                add_module(_module(identifier, identity, alias, "control", "cortical-control", 1, width, streams, control=(role, family)), oid)
    # The exact source view records name real projection owner IDs and role
    # endpoints. Never infer a six-layer graph from class/path spelling.
    for view in state["views"]:
        config = view.get("configuration", {})
        if view.get("type") != "UltraTorchCorticalRegion" or "controlOwner" not in config or view.get("aliasOf") != view.get("path"): continue
        def actual_owner(original):
            if connected is None: return original
            candidates = [identity for identity, address in addresses.items() if address["originalOwnerId"] == original
                and identity in owner_paths and any(path == view["path"] or path.startswith(view["path"] + ".") for path in owner_paths[identity])]
            if len(candidates) != 1: raise ValueError("qualified cortical view does not name one exact registered child owner")
            return candidates[0]
        control = actual_owner(config["controlOwner"])
        for source_role, target_role, projection in config["projections"]:
            projection = actual_owner(projection)
            if source_role not in ROLES or target_role not in ROLES or projection not in owners or control not in owners:
                raise ValueError("Ultra actual cortical projection endpoints differ")
            left = _address("region", brain_id, ["ultra-cortical-role", control, source_role])
            right = _address("region", brain_id, ["ultra-cortical-role", control, target_role])
            append({"kind": "bridge", "id": _address("bridge", brain_id, [projection, left, right]), "sourceRegionId": left,
                "targetRegionId": right, "ownerId": owners[projection], "exchange": "ultra-role-projection",
                "evidence": "actual-ultra-cortical-role-projection", "learnedNonzeroObserved": False, "firingObserved": False})
    for edge in exchanges:
        left = connected_regions[native_regions[edge["sourceRegionPath"]]["nativeRegionId"]]
        right = connected_regions[native_regions[edge["targetRegionPath"]]["nativeRegionId"]]
        identity = edge["projectionOwner"]
        append({"kind": "bridge", "id": _address("bridge", brain_id, [identity, left, right]), "sourceRegionId": left,
            "targetRegionId": right, "ownerId": owners[identity], "exchange": "ultra-region-projection",
            "nativeProjectionOwnerId": identity, "nativeProjectionSlot": edge["projectionSlot"],
            "nativeExchangeKind": edge["kind"], "nativeConnectedRegionPath": list(edge["regionPath"]),
            "sourceManifestSha256": source.components["neural"]["pointer"]["manifestSha256"],
            "evidence": "actual-ultra-RegionExchange-view", "learnedNonzeroObserved": False, "firingObserved": False})
    return summary, add_module, connected_regions


def _catalog_memory(state, source, build, admit, *, append, add_module, brain_id, root_id, component="memory", scope=None, regions=None):
    if state.get("format") != "omni-ultra-neural-substrate" or state.get("version") != 2: raise ValueError("Ultra memory inspection source version differs")
    blobs = state["blobs"]
    def qualified(identifier): return source.memory_identity(component, identifier)
    def remember(kind, original):
        identifier = qualified(original)
        build.execute("INSERT INTO native_memory_sources VALUES(?,?,?,?,?,?)", (kind, identifier, component, original, scope, int(state["attention"]["legacyRawActive"])))
        return identifier
    def take(blob, offset, size):
        if size > _MAX_RECORD: raise ValueError("Ultra inspection record exceeds explicit decode window")
        admit(source.metadata_bytes + 1024 * 1024 + size * 12, "Ultra bounded memory metadata record")
        return source.blob_range(blob, offset, size)
    for kind in ("neurons", "assemblies"):
        blob, offset = blobs[kind], 0
        for ordinal in range(state["counts"][kind]):
            size = struct.unpack("<Q", take(blob, offset, 8))[0]; offset += 8
            record = json.loads(take(blob, offset, size)); original = record.get("id")
            if not isinstance(original, str) or not original: raise ValueError("Ultra source record has no identity")
            identifier = remember(kind, original)
            label = str(record.get("label", record.get("source_label", record.get("kind", ""))))
            region = str(record.get("region", "assembly" if kind == "assemblies" else "semantic"))
            activation = float(record.get("activation", 0))
            if not math.isfinite(activation): raise ValueError("Ultra source activity is non-finite")
            build.execute("INSERT INTO native_memory VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (kind, identifier, ordinal, offset, size, None, None, None, None, region, label, activation, None, None, None, None, None))
            if kind == "assemblies":
                for member_kind, field in (("neuron", "neuron_ids"), ("assembly", "child_assembly_ids")):
                    for position, member in enumerate(record.get(field, ())):
                        if not isinstance(member, str) or not member: raise ValueError("Ultra assembly member is invalid")
                        build.execute("INSERT INTO native_members VALUES(?,?,?,?)", (identifier, member_kind, position, qualified(member)))
            offset += size
        if offset != blob.size: raise ValueError("Ultra memory metadata record closure differs")
    graph = blobs["graphPacked"]; offset = 0
    for block in state["graphGeometry"]["allocatedBlocks"]:
        index, width = struct.unpack("<QQ", take(graph, offset, 16)); offset += 16
        if index != block or width != 256: raise ValueError("Ultra graph block geometry differs")
        build.execute("INSERT INTO native_graph_blocks VALUES(?,?,?)", (component, index, offset)); offset += sum((width * bits + 7) // 8 for bits in (2, 5, 4))
    if offset != graph.size: raise ValueError("Ultra graph block byte closure differs")
    blob, offset, ordinal = blobs["synapses"], 0, 0
    while offset < blob.size:
        count, length = struct.unpack("<QQ", take(blob, offset, 16)); offset += 16
        if not 1 <= count <= 256: raise ValueError("Ultra contact metadata batch differs")
        batch_offset = offset; records = json.loads(take(blob, offset, length)); offset += length
        if type(records) is not list or len(records) != count: raise ValueError("Ultra contact batch count differs")
        sign_offset, strength_offset = offset, offset + (count + 3) // 4
        offset = strength_offset + (count * 5 + 7) // 8
        signs, strengths = take(blob, sign_offset, (count + 3) // 4), take(blob, strength_offset, (count * 5 + 7) // 8)
        for index, record in enumerate(records):
            identifier, left, right = record.get("id"), record.get("source_id"), record.get("target_id")
            if any(not isinstance(item, str) or not item for item in (identifier, left, right)): raise ValueError("Ultra contact source identity differs")
            identifier, left, right = remember("synapses", identifier), qualified(left), qualified(right)
            slot = _integer(record.get("_ultraSlot"), "contact slot")
            sign = ((signs[index // 4] >> (index % 4 * 2)) & 3) - 1
            bit = index * 5; byte = bit // 8
            strength = (int.from_bytes(strengths[byte:byte + 2], "little") >> (bit % 8) & 31) + 1
            block = build.database.execute("SELECT offset FROM native_graph_blocks WHERE component=? AND block=?", (component, slot // 256)).fetchone()
            if block is None: raise ValueError("Ultra contact slot has no actual packed block")
            resistance_offset = block[0] + 64 + 160 + (slot % 256) // 2
            resistance = take(graph, resistance_offset, 1)[0] >> (slot % 2 * 4) & 15
            if sign not in (-1, 0, 1) or not 1 <= strength <= 26: raise ValueError("Ultra graph contains reserved codes")
            build.execute("INSERT INTO native_memory VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", ("synapses", identifier, ordinal, batch_offset, length, index,
                sign_offset, strength_offset, slot, "", str(record.get("kind", "associates")), 0., left, right, sign, strength, resistance)); ordinal += 1
            endpoint_regions = []
            for endpoint in (left, right):
                actual = build.database.execute("SELECT region FROM native_memory WHERE id=? AND kind IN ('neurons','assemblies') ORDER BY kind DESC LIMIT 1", (endpoint,)).fetchone()
                if actual is None: raise ValueError("Ultra contact metadata has no actual memory endpoint")
                endpoint_regions.append(actual[0])
            build.execute("INSERT INTO native_pathways VALUES(?,?,?,?,?,?) ON CONFLICT(source_region,target_region) DO UPDATE SET count=count+1,negative=negative+excluded.negative,zero_count=zero_count+excluded.zero_count,positive=positive+excluded.positive",
                (*endpoint_regions, 1, int(sign < 0), int(sign == 0), int(sign > 0)))
    if offset != blob.size or ordinal != state["counts"]["synapses"]: raise ValueError("Ultra contact byte/count closure differs")
    attention = blobs["attentionIDs"]; offset = 0
    from .ultra_substrate_activity import KINDS
    while offset < attention.size:
        code = take(attention, offset, 1)[0]; length = struct.unpack("<Q", take(attention, offset + 1, 8))[0]; offset += 9
        if code >= len(KINDS) or not 1 <= length <= 2048: raise ValueError("Ultra attention frame differs")
        identifier = take(attention, offset, length).decode(); offset += length
        build.execute("INSERT INTO native_attention VALUES(?,?)", (KINDS[code], qualified(identifier)))
    # VSA parameters are the same memory's exact packed rows. Inspecting them
    # does not construct vectors, decode floats, or introduce a second model.
    from .ultra_vsa_row import HEADER, HEADER_BYTES, MAGIC
    vectors, offset = blobs["vectors"], 0
    for ordinal in range(state["counts"]["vectors"]):
        identifier_bytes, payload_bytes, updates = struct.unpack("<QQQ", take(vectors, offset, 24)); offset += 24
        identifier = take(vectors, offset, identifier_bytes).decode(); offset += identifier_bytes
        if not identifier or not build.database.execute("SELECT 1 FROM native_memory WHERE kind IN ('neurons','assemblies') AND id=? LIMIT 1", (qualified(identifier),)).fetchone():
            raise ValueError("Ultra VSA row has no actual memory record owner")
        header = take(vectors, offset, HEADER_BYTES)
        magic, width, slots = HEADER.unpack_from(header)
        if magic != MAGIC or width != state["dimensions"]: raise ValueError("Ultra VSA row encoding/dimensions differ")
        sizes = tuple((width * bits + 7) // 8 for bits in (2, 5, 4)) + (slots * 24,) + tuple((slots * bits + 7) // 8 for bits in (2, 5, 4))
        if payload_bytes != HEADER_BYTES + sum(sizes): raise ValueError("Ultra VSA row byte closure differs")
        streams, position = {}, offset + HEADER_BYTES
        for name, length in zip(("signs", "strengths", "resistance", "parallel_endpoints", "parallel_signs", "parallel_strengths", "parallel_resistance"), sizes):
            streams[name] = [{"blob": vectors.sha256, "offset": position, "length": length}]; position += length
        original_id = "memory-vector:" + digest([state["owner"], identifier])
        native_id = original_id if scope is None else json.dumps((scope, original_id), separators=(",", ":"))
        owner_id = _address("owner", brain_id, ["ultra-memory-vector", scope, state["owner"], identifier]) if scope is not None else _address("owner", brain_id, ["ultra-memory-vector", state["owner"], identifier])
        alias = "memory.neuron_vectors/" + identifier
        qualifiers = {"memoryRegionId": scope, "nativeMemoryOwnerId": state["owner"], "originalNativeVectorOwnerId": original_id} if scope is not None else {}
        append({"kind": "owner", "id": owner_id, "canonicalAlias": alias, "className": "UltraPackedVsaRow",
            "nativeOwnerId": native_id, "nativeVectorId": identifier, **qualifiers, "packedFields": [], "evidence": "actual-ultra-store2-owner"})
        append({"kind": "membership", "id": _address("membership", brain_id, [root_id, native_id]), "regionId": root_id,
            "ownerId": owner_id, "evidence": "actual-registered-containment-not-semantic-neuron-overlap"})
        if scope is not None:
            # Memory's qualified learned owner names its actual retained
            # component even when that component is a new bridge, not a
            # NativeRegion decoder. Never invent a semantic connection.
            region = scope
            while region not in regions:
                try: path = json.loads(region)
                except (TypeError, ValueError): raise ValueError("native memory owner has no actual map component")
                if type(path) is not list or len(path) != 2: raise ValueError("native memory component scope differs")
                region = path[0]
            region_id = regions[region]
            append({"kind": "membership", "id": _address("membership", brain_id, [region_id, native_id]), "regionId": region_id,
                "ownerId": owner_id, "evidence": "actual-registered-containment-not-semantic-neuron-overlap"})
        for repeated in (False, True) if slots else (False,):
            value = _module(_address("native-field", brain_id, [native_id, "weight", "parallel" if repeated else "base"]), native_id,
                alias, "weight", "memory-vector", 1, slots if repeated else width, streams, repeated=repeated, slots=slots, active=slots)
            value.update(role="ultra-memory", group="memory", nativeVectorId=identifier, updateCount=updates,
                shapeEvidence="actual-ultra-store2-memory-vector-row", **qualifiers)
            value["source"]["component"] = component
            if repeated: value.update(parentRows=1, parentColumns=width)
            add_module(value, owner_id)
        offset += payload_bytes
    if offset != vectors.size: raise ValueError("Ultra VSA row count/byte closure differs")


def publish_ultra_whole_brain_catalog(brain, metadata, engine_path, *, neural_store, memory_store, neural_boundary, memory_boundary, resources, retain=None, _hold_source_guard=None):
    """Called inside the same exact source fences as the final brain.json CAS."""
    from .whole_brain_catalog import binding_from_metadata
    native = _native_base_binding(metadata)
    if native is None or getattr(brain, "brain_id", None) != metadata.get("brain_id"): raise ValueError("Ultra catalog needs its current actual brain owner")
    for name, store in (("neural", neural_store), ("memory", memory_store)):
        pointer = StatePointer.from_record(native[name])
        if store.owner_scope != pointer.owner_scope or Path(store.root).resolve() != (Path(engine_path) / ROOTS[name]).resolve():
            raise ValueError("Ultra catalog store authority differs from exact child pointer")
    from .ultra_native_neural_state import _StreamedNeuralSaveBoundary
    from .ultra_substrate_checkpoint import UltraSubstrateSaveBoundary
    if type(neural_boundary) is not _StreamedNeuralSaveBoundary or type(memory_boundary) is not UltraSubstrateSaveBoundary or neural_boundary._store is not neural_store:
        raise ValueError("Ultra catalog publication requires its exact typed live source boundaries")
    def validate():
        neural_boundary.validate(); memory_boundary.validate()
    # This builder runs before the complete parent's final validation windows
    # open. GPU byte validation must borrow its already prepared bounded read
    # workspace here; the final parent validator still performs no admission.
    with neural_boundary.read_scope():
        validate()
        return _publish_verified_catalog(metadata, engine_path, resources=resources, retain=retain, validate=validate, hold_source_guard=_hold_source_guard)


def _publish_verified_catalog(metadata, engine_path, *, resources, retain, validate, hold_source_guard=None):
    """Private common builder; only actual live/persisted proof owners call it."""
    from .whole_brain_catalog import binding_from_metadata
    if _native_base_binding(metadata) is None: raise ValueError("Ultra catalog needs exact Store2 source pointers")
    build, guard, external_guard = None, _SourceGuard(engine_path, resources, retain), False
    try:
        if hold_source_guard is not None:
            if not callable(hold_source_guard) or hold_source_guard(guard) is not guard or not guard._active:
                raise TypeError("Ultra child-file guard must be entered by its exact parent scope")
            external_guard = True
        else: guard.__enter__()
        build = _Build(engine_path, resources, retain, source_guard=guard)
        with _Scratch(resources, retain) as scratch:
            admit = scratch.admit
            from .ultra_inspection_memory_sources import current_memory_bindings
            native = native_source_binding(metadata, _current_sources=current_memory_bindings(engine_path, metadata, admit, source_guard=guard))
            binding = binding_from_metadata(metadata, _native_source=native)
            build.execute("INSERT INTO native_binding VALUES(?)", (canonical(native).decode(),))
            source = NativeSource(engine_path, native, build.database, admit, metadata=metadata, _build=build, _source_guard=guard)
            states = source.states
            counts = {name: 0 for name in ("regions", "owners", "aliases", "memberships", "bridges", "inspections")}
            kinds = {"region": "regions", "owner": "owners", "alias": "aliases", "membership": "memberships", "bridge": "bridges", "inspection": "inspections"}
            page, page_bytes, tail, shards, total = [], 0, None, 0, 0
            def flush():
                nonlocal page, page_bytes, tail, shards
                if not page: return
                tail = build.shard({"format": FORMAT, "version": 1, "previousSha256": tail, "records": page}, admit)
                for ordinal, row in enumerate(page):
                    rank = {"region": 1, "owner": 3, "alias": 4, "membership": 5, "inspection": 6, "bridge": 7}[row["kind"]]
                    if row.get("regionKind") == "whole-brain": rank = 0
                    build.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?)", (row["id"], row["kind"], tail, ordinal,
                        row["id"] if row["kind"] == "owner" else row.get("ownerId"), row.get("regionId"), row.get("parentRegionId"), row.get("sourceRegionId"), row.get("targetRegionId"), rank))
                shards += 1; page, page_bytes = [], 0
            def append(row):
                nonlocal page_bytes, total
                size = len(canonical(row))
                if size > SHARD_BYTES: raise ValueError("Ultra catalog record requires a larger explicit metadata shard")
                if page_bytes + size > SHARD_BYTES - 1024: flush()
                page.append(row); page_bytes += size; total += 1; counts[kinds[row["kind"]]] += 1
            root_id = _address("region", binding["brainId"], ["whole-brain"])
            append({"kind": "region", "id": root_id, "parentRegionId": None, "label": "Whole brain", "regionKind": "whole-brain", "lineage": {"brainId": binding["brainId"]}, "evidence": "actual-brain-owner"})
            summary, add_module, regions = _catalog_neural(states["neural"], append, build, binding["brainId"], root_id, source, admit)
            for component, scope, state in source.memories:
                _catalog_memory(state, source, build, admit, append=append, add_module=add_module,
                    brain_id=binding["brainId"], root_id=root_id, component=component, scope=scope, regions=regions)
            summary["groups"].sort(); build.execute("INSERT INTO native_summary VALUES(?)", (canonical(summary).decode(),))
            flush(); validate()
            index = build.finish()
            scratch.published = True
            guard.published = True
            guard.seal(); validate(); guard.validate()
            return {"format": FORMAT, "version": 1, "brainId": binding["brainId"], "binding": binding, "bindingSha256": digest(binding),
                "tailSha256": tail, "shards": shards, "records": total, "counts": counts, "index": index,
                "semanticAxisMapping": False, "activityObserved": False}
    except BaseException as cause:
        try:
            if build is not None: build.close()
        except BaseException as cleanup: raise cleanup from cause
        raise
    finally:
        if not external_guard: guard.close()


def rebuild_persisted_ultra_whole_brain_catalog(source_engine, destination_engine, rebased_metadata, *, resources, retain=None, _hold_source_guard=None):
    """Rebase only derived graph addresses after an exact child-closure copy.

    The source's globally committed parent authenticates the original metadata;
    destination manifests/payloads are verified by the same streaming builder.
    No caller boolean or fabricated live boundary can supply this authority.
    The destination's new global parent is the composing caller's next CAS.
    """
    if Path(source_engine).resolve() == Path(destination_engine).resolve():
        raise ValueError("persisted Ultra catalog rebind needs a distinct owned staging engine")
    with _Scratch(resources, retain) as scratch:
        source, source_sha = read_owned_json(source_engine, "brain.json", admit=scratch.admit)
        parent = source.get("ultra_state")
        if type(parent) is not dict or set(parent) != {"format", "version", "pointer", "metadataSha256"} or parent["format"] != "omni-ultra-complete-brain-state" or parent["version"] != 1:
            raise ValueError("Ultra catalog rebind requires an actual complete committed source parent")
        pointer = StatePointer.from_record(parent["pointer"])
        expected_owner = "brain-ultra-complete:" + hashlib.sha256(source["brain_id"].encode()).hexdigest()
        if pointer.owner_scope != expected_owner or digest({key: value for key, value in source.items() if key != "ultra_state"}) != parent["metadataSha256"]:
            raise ValueError("Ultra catalog rebind source parent/metadata identity differs")
        native = native_source_binding(source)
        if native is None or native_source_binding(rebased_metadata) != native:
            raise ValueError("Ultra catalog rebind cannot replace learned child owner/generation identities")
        if type(rebased_metadata.get("brain_id")) is not str or not rebased_metadata["brain_id"]:
            raise ValueError("Ultra catalog rebind needs an explicit runtime brain identity")
        # Verify the actual parent manifest hash without decoding activity or
        # touching a learned tensor. Existing source wrappers are never reused.
        parent_root = "ultra-state/host/" + pointer.generation
        owner, _ = read_owned_json(source_engine, "ultra-state/host/OWNER.json", admit=scratch.admit)
        marker, _ = read_owned_json(source_engine, parent_root + "/generation.json", admit=scratch.admit)
        manifest, _ = read_owned_json(source_engine, parent_root + "/manifest.json", admit=scratch.admit, expected_sha=pointer.manifest_sha256)
        if owner != {"format": "omni-ultra-state-owner", "version": 1, "owner": expected_owner} or marker != {"format": "omni-ultra-state-generation", "version": 1, "owner": expected_owner, "generation": pointer.generation, "revision": pointer.revision} or any(manifest.get(key) != value for key, value in (("owner", expected_owner), ("generation", pointer.generation), ("revision", pointer.revision))):
            raise ValueError("Ultra catalog rebind source parent manifest differs")
        rebased_sha = digest(rebased_metadata)
        def validate():
            _, current_sha = read_owned_json(source_engine, "brain.json", admit=scratch.admit)
            if current_sha != source_sha or digest(rebased_metadata) != rebased_sha:
                raise ValueError("Ultra catalog rebind source/staged metadata changed during derived publication")
            for component in ROOTS:
                # Source and copied destination independently match the exact
                # same immutable manifest. The common builder hashes every
                # destination byte leaf before its range proofs are published.
                read_manifest(source_engine, component, native[component], scratch.admit)
        validate()
        return _publish_verified_catalog(rebased_metadata, destination_engine, resources=resources, retain=retain, validate=validate, hold_source_guard=_hold_source_guard)


@contextmanager
def native_source(engine, metadata, admit, cancelled=None):
    from .whole_brain_catalog import validate_catalog_pointer
    from .whole_brain_catalog_index import catalog_index
    pointer = validate_catalog_pointer(metadata.get("whole_brain_catalog"), metadata)
    binding = pointer["binding"].get("nativeSource")
    if binding is None: raise ValueError("native inspection requires an exact Ultra source binding")
    with catalog_index(engine, pointer["index"], admit=admit, cancelled=cancelled) as index:
        index.database.execute("PRAGMA trusted_schema=OFF")
        expected_tables = {
            "native_binding": ("body",), "native_summary": ("body",),
            "native_ranges": ("component", "blob", "chunk", "sha", "size"),
            "native_modules": ("id", "body", "group_name", "source_kind"),
            "native_memory": ("kind", "id", "ordinal", "offset", "length", "batch_index", "sign_offset", "strength_offset", "slot", "region", "label", "activation", "source", "target", "sign", "strength", "resistance"),
            "native_attention": ("kind", "id"), "native_members": ("assembly", "kind", "ordinal", "member"),
            "native_graph_blocks": ("component", "block", "offset"), "native_pathways": ("source_region", "target_region", "count", "negative", "zero_count", "positive"),
            "native_memory_sources": ("kind", "id", "component", "original", "scope", "legacy_active")}
        for table, columns in expected_tables.items():
            declared = index.database.execute("SELECT type FROM sqlite_schema WHERE name=?", (table,)).fetchone()
            actual = tuple(row[1] for row in index.database.execute("PRAGMA table_info(" + table + ")"))
            if declared != ("table",) or actual != columns: raise ValueError("Ultra native inspection index schema differs")
        saved = index.database.execute("SELECT body FROM native_binding").fetchall()
        if len(saved) != 1 or json.loads(saved[0][0]) != binding: raise ValueError("Ultra catalog index binding differs")
        source = NativeSource(engine, binding, index.database, admit, cancelled, metadata=metadata)
        yield source, index, pointer
