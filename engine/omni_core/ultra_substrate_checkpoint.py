"""Held, exact Ultra memory checkpoint boundary for a global host commit.

The final validator reads bounded raw records and immutable page files. It
does not call resource hooks, decode a corpus, or consult Store CURRENT.
Ordinary tiers and their state codecs are not involved.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from contextlib import ExitStack
import hashlib
import json
import math
import os
import struct

from .ultra_connections import UltraConnectionMatrix
from .ultra_paged_connections import UltraPagedConnectionMatrix
from .ultra_state_store import (UltraStateStore, _Directory, _canonical,
    _OWNER_FORMAT, _GENERATION_FORMAT, VERSION as STORE_VERSION)
from .ultra_substrate_graph import _Retirement
from .ultra_vsa_vectors import UltraPackedTernaryVectors


_CHUNK = 4096
_MAX_RECORD = 16 * 1024 * 1024


def _raw(digest, value, depth=0):
    """Fixed-window identity/value guard, without whole-string JSON copies."""
    if depth > 64: raise ValueError("Ultra checkpoint metadata is too deeply nested")
    kind = type(value)
    if value is None: digest.update(b"n"); return
    if kind is bool: digest.update(b"t" if value else b"f"); return
    if kind is int:
        if value.bit_length() > 4096: raise ValueError("Ultra checkpoint integer is too large")
        raw = str(value).encode(); digest.update(b"i" + struct.pack("<Q", len(raw))); digest.update(raw); return
    if kind is float:
        if not math.isfinite(value): raise ValueError("Ultra checkpoint activity is nonfinite")
        digest.update(b"d" + struct.pack("<d", value)); return
    if kind in (str, bytes):
        digest.update((b"s" if kind is str else b"b") + struct.pack("<Q", len(value)))
        for offset in range(0, len(value), 512 if kind is str else _CHUNK):
            part = value[offset:offset + (512 if kind is str else _CHUNK)]
            digest.update(part.encode() if kind is str else part)
        return
    if isinstance(value, Mapping):
        digest.update(b"m" + struct.pack("<Q", len(value)))
        for key, item in value.items():
            if type(key) not in (str, int): raise ValueError("Ultra checkpoint mapping key is invalid")
            _raw(digest, key, depth + 1); _raw(digest, item, depth + 1)
        return
    if isinstance(value, (list, tuple)):
        digest.update(b"l" + struct.pack("<Q", len(value)))
        for item in value: _raw(digest, item, depth + 1)
        return
    raise ValueError("Ultra checkpoint contains foreign metadata")


def _file_bytes(directory, name, maximum):
    descriptor = directory.open(name)
    try:
        size = os.fstat(descriptor).st_size
        if size > maximum: raise ValueError("Ultra immutable metadata exceeds its held read window")
        output = bytearray()
        while len(output) < size:
            part = os.read(descriptor, min(_CHUNK, size - len(output)))
            if not part: raise ValueError("Ultra immutable metadata was truncated")
            output.extend(part)
        if os.read(descriptor, 1): raise ValueError("Ultra immutable metadata grew")
        return bytes(output)
    finally: os.close(descriptor)


def _verify_page(page):
    """Descriptor-anchored bounded validation; intentionally no Store hooks."""
    blob, store = page.blob, page.batch.store
    if blob.store is not store or store._closed or page.batch.removed or blob.sha256 != page.digest or blob.size != page.size:
        raise ValueError("Ultra checkpoint page owner/binding changed")
    pointer = blob.pointer
    if pointer.owner_scope != store.owner_scope: raise ValueError("Ultra checkpoint page pointer has a foreign owner")
    journal = next((entry for entry in store._ephemeral_generations if entry["name"] == pointer.generation), None)
    if journal is None: raise ValueError("Ultra checkpoint page lacks its owned file journal")
    def exact(directory, name, expected):
        info = directory.stat(name)
        if (info.st_dev, info.st_ino) != expected: raise ValueError("Ultra checkpoint page file identity changed")
    with _Directory.root(store.root) as root:
        info, original = root.stat(), store._directory.stat()
        if (info.st_dev, info.st_ino) != (original.st_dev, original.st_ino):
            raise ValueError("Ultra checkpoint page root directory changed")
        exact(root, "OWNER.json", store._ephemeral_root_files["OWNER.json"])
        expected = dict(format=_OWNER_FORMAT, version=STORE_VERSION, owner=store.owner_scope)
        if _file_bytes(root, "OWNER.json", 4096) != _canonical(expected):
            raise ValueError("Ultra immutable page owner changed")
        with root.child(pointer.generation) as generation:
            info = generation.stat()
            if (info.st_dev, info.st_ino) != journal["identity"]: raise ValueError("Ultra checkpoint page generation identity changed")
            if generation.names(3) != {"generation.json", "manifest.json", "blobs"}:
                raise ValueError("Ultra immutable generation closure changed")
            for name in ("generation.json", "manifest.json"): exact(generation, name, journal["files"][name])
            marker = dict(format=_GENERATION_FORMAT, version=STORE_VERSION, owner=store.owner_scope,
                generation=pointer.generation, revision=pointer.revision)
            if _file_bytes(generation, "generation.json", 4096) != _canonical(marker):
                raise ValueError("Ultra immutable page marker changed")
            # A pool batch is bounded to at most64 page leaves. This bound is
            # independent of the number of corpus generations pinned below.
            raw = _file_bytes(generation, "manifest.json", min(store.metadata_budget_bytes, 512 * 1024))
            if hashlib.sha256(raw).hexdigest() != pointer.manifest_sha256:
                raise ValueError("Ultra immutable page manifest changed")
            manifest = json.loads(raw)
            if _canonical(manifest) != raw or type(manifest.get("blobs")) is not list or len(manifest["blobs"]) > 64:
                raise ValueError("Ultra immutable page inventory changed")
            inventory = {}
            for record in manifest["blobs"]:
                if (type(record) is not dict or set(record) != {"sha256", "size"}
                        or type(record["sha256"]) is not str or len(record["sha256"]) != 64
                        or any(c not in "0123456789abcdef" for c in record["sha256"])
                        or type(record["size"]) is not int or record["size"] < 0
                        or record["sha256"] in inventory):
                    raise ValueError("Ultra immutable page inventory is malformed")
                inventory[record["sha256"]] = record["size"]
            if inventory.get(blob.sha256) != blob.size: raise ValueError("Ultra immutable page is outside its manifest")
            with generation.child("blobs") as blobs:
                info = blobs.stat()
                if (info.st_dev, info.st_ino) != journal["blobs_identity"]:
                    raise ValueError("Ultra checkpoint page blob directory identity changed")
                if blobs.names(len(inventory)) != {digest + ".bin" for digest in inventory}:
                    raise ValueError("Ultra immutable page directory closure changed")
                exact(blobs, blob.sha256 + ".bin", journal["blobs"][blob.sha256 + ".bin"])
                descriptor = blobs.open(blob.sha256 + ".bin")
                try:
                    if os.fstat(descriptor).st_size != blob.size: raise ValueError("Ultra immutable page size changed")
                    checksum, remaining = hashlib.sha256(), blob.size
                    for expected_hash in blob.chunk_hashes:
                        count = min(remaining, store.chunk_bytes)
                        page_hash = hashlib.sha256()
                        while count:
                            part = os.read(descriptor, min(_CHUNK, count))
                            if not part: raise ValueError("Ultra immutable page was truncated")
                            checksum.update(part); page_hash.update(part); count -= len(part); remaining -= len(part)
                        if page_hash.hexdigest() != expected_hash: raise ValueError("Ultra immutable page chunk changed")
                    if remaining or os.read(descriptor, 1) or checksum.hexdigest() != blob.sha256:
                        raise ValueError("Ultra immutable page bytes changed")
                finally: os.close(descriptor)


def _matrix(digest, matrix, verify_pages):
    _raw(digest, (id(matrix), matrix.rows, matrix.columns, matrix.parallel.next_id))
    if type(matrix) is UltraConnectionMatrix:
        for role in ("signs", "strengths", "resistance"):
            raw = getattr(matrix, role)
            if type(raw) is not bytes: raise ValueError("Ultra resident authority is not immutable bytes")
            _raw(digest, (role, raw))
        for role in ("endpoints", "signs", "strengths", "resistance"):
            _raw(digest, (role, getattr(matrix.parallel, role)))
        return
    if type(matrix) is not UltraPagedConnectionMatrix: raise ValueError("Ultra checkpoint matrix type is foreign")
    matrix._check_open()
    _raw(digest, (id(matrix.pool), id(matrix._streams), matrix.parallel.slots, len(matrix.parallel)))
    for role, stream in matrix._streams.items():
        _raw(digest, (role, stream.length, id(stream)))
        for page in stream.pages:
            _raw(digest, (id(page), id(page.batch), id(page.blob.store), page.digest, page.size,
                page.blob.pointer.record(), page.blob.chunk_hashes))
            if verify_pages: _verify_page(page)


def _identifier(name):
    if type(name) is not str or not name or len(name) > 128 or not all(c.isalnum() or c == "_" for c in name):
        raise ValueError("Ultra checkpoint SQL identifier is outside its closed schema")
    return '"' + name + '"'


def _sql_table(digest, connection, table, keys, columns):
    names, order = ",".join(_identifier(k) for k in keys), ",".join(_identifier(k) for k in keys)
    quoted = _identifier(table)
    if len(columns) > 32 or not keys: raise ValueError("Ultra checkpoint SQL shape exceeds its metadata window")
    # Check bounds before materializing identifiers, even after a hostile raw
    # callback bypassed the public owner fence.
    for key in keys:
        maximum = connection.execute("SELECT COALESCE(MAX(LENGTH(CAST(%s AS BLOB))),0) FROM %s" % (_identifier(key), quoted)).fetchone()[0]
        if maximum > 2048: raise ValueError("Ultra checkpoint SQL identity exceeds its read window")
    _raw(digest, (table, columns, keys))
    for identity in connection.execute("SELECT %s FROM %s ORDER BY %s" % (names, quoted, order)):
        _raw(digest, identity)
        where = " AND ".join(_identifier(key) + "=?" for key in keys)
        for column in columns:
            field = _identifier(column)
            kind, count = connection.execute("SELECT typeof(%s),LENGTH(CAST(%s AS BLOB)) FROM %s WHERE %s" %
                (field, field, quoted, where), identity).fetchone()
            _raw(digest, (column, kind, count))
            if kind in ("null", "integer", "real"):
                _raw(digest, connection.execute("SELECT %s FROM %s WHERE %s" % (field, quoted, where), identity).fetchone()[0])
            elif kind in ("blob", "text"):
                if type(count) is not int or count > _MAX_RECORD + 128: raise ValueError("Ultra checkpoint SQL record exceeds its bounded profile")
                for offset in range(0, count, _CHUNK):
                    part = connection.execute("SELECT substr(CAST(%s AS BLOB),?,?) FROM %s WHERE %s" %
                        (field, quoted, where), (offset + 1, min(_CHUNK, count - offset), *identity)).fetchone()[0]
                    if type(part) is not bytes or len(part) != min(_CHUNK, count - offset): raise ValueError("Ultra checkpoint SQL field changed")
                    digest.update(part)
            else: raise ValueError("Ultra checkpoint SQL field type is invalid")


def _sql(digest, cache):
    cache._record_files()
    connection = cache._connection
    if connection is None or connection.in_transaction: raise RuntimeError("Ultra final read needs its quiescent SQLite owner")
    connection.execute("BEGIN")
    try:
        count, maximum = connection.execute("SELECT COUNT(*),COALESCE(MAX(LENGTH(CAST(name AS BLOB))),0) FROM sqlite_master").fetchone()
        if count > 1024 or maximum > 512: raise ValueError("Ultra SQL schema exceeds its held metadata window")
        _sql_table(digest, connection, "sqlite_master", ("rowid",), ("type", "name", "tbl_name", "rootpage", "sql"))
        for (_ordinal, table) in connection.execute("SELECT rowid,name FROM sqlite_master WHERE type='table' ORDER BY rowid"):
            columns = connection.execute("PRAGMA table_info(" + _identifier(table) + ")").fetchall()
            if not columns or len(columns) > 32: raise ValueError("Ultra SQL table shape is invalid")
            keys = tuple(row[1] for row in sorted(columns, key=lambda row: row[5]) if row[5]) or ("rowid",)
            _sql_table(digest, connection, table, keys, tuple(row[1] for row in columns))
    finally: connection.rollback()


def _signature(owner, *, verify_pages):
    digest = hashlib.sha256()
    vectors, graph, activity = owner.neuron_vectors, owner.synapses, owner._activity()
    bundle = owner._paged_authority
    view = owner.assembly_vectors
    if (view.backing is not vectors or activity.source is not owner or graph.pool is not owner.pool
            or graph.resources is not owner._internal_resources):
        raise ValueError("Ultra checkpoint memory authority aliases changed")
    _raw(digest, (owner.owner_id, owner.space.dimensions, owner.space.seed, vectors.zero_deadband,
        owner.growth_events, owner.growth_pauses, owner.state_revision,
        id(owner.neurons), id(vectors), id(owner.assemblies), id(view), id(graph), id(activity), id(bundle),
        graph.graph_revision, graph.state_revision, graph.next_slot, graph.block_contacts))
    if bundle is None:
        if type(vectors) is not UltraPackedTernaryVectors: raise ValueError("Ultra checkpoint requires complete paging, not a partially replaced row store")
        _raw(digest, owner.neurons); _raw(digest, owner.assemblies)
        _raw(digest, (vectors._revision, vectors.source_format_version))
        for identifier, (matrix, updates, _lease) in vectors._entries.items():
            _raw(digest, (identifier, updates)); _matrix(digest, matrix, verify_pages)
        _raw(digest, graph._slots)
        for kind, entries in activity._root.entries.items():
            _raw(digest, (kind, len(entries)))
            for identifier in entries: _raw(digest, identifier)
        _raw(digest, (activity._root.epoch, activity._root.legacy, activity._root.revision))
    else:
        from .ultra_substrate_paging import UltraPagingBundle
        if (type(bundle) is not UltraPagingBundle or graph.cache is not bundle.cache
                or vectors._owner_cache is not bundle.cache or owner.neurons._owner_cache is not bundle.cache
                or owner.assemblies.index is not bundle.cache.index or view.index is not bundle.cache.index
                or activity.cache is not bundle.cache or bundle.cache.owner_id != owner.owner_id
                or bundle.cache.dimensions != owner.space.dimensions or bundle.cache.seed != owner.space.seed
                or bundle.cache.resources is not owner._internal_resources):
            raise ValueError("Ultra checkpoint complete paging closure changed")
        _raw(digest, (id(bundle.cache), bundle.cache.cache_id, bundle.cache.binding))
        _sql(digest, bundle.cache)
        _raw(digest, (graph._epoch_counter, graph._epochs))
    for index, block in graph._blocks.items():
        if (owner.pool is None and type(block.matrix) is not UltraConnectionMatrix
                or owner.pool is not None and (type(block.matrix) is not UltraPagedConnectionMatrix or block.matrix.pool is not owner.pool)):
            raise ValueError("Ultra checkpoint graph block uses a foreign allocation scope")
        _raw(digest, index); _matrix(digest, block.matrix, verify_pages)
        if bundle is None: _raw(digest, block.records)
    return digest.hexdigest()


class _BoundaryRetirement:
    def __init__(self): self.actions = deque()
    def release(self):
        while self.actions:
            self.actions[0].release(); self.actions.popleft()


class UltraSubstrateSaveBoundary:
    """Exact held memory closure; release only after global CAS/abort.

    ``validate`` is callback-free. ``mark_committed`` is a nonallocating phase
    acknowledgement after the parent pointer publication; cleanup failures then
    report committed=True and keep their concrete source retirement owner.
    """
    def __init__(self, source, *, _before_fence=None):
        from .ultra_substrate import UltraNeuralSubstrate
        if type(source) is not UltraNeuralSubstrate: raise TypeError("Ultra save boundary needs its exact plain memory owner")
        if _before_fence is not None and not callable(_before_fence): raise TypeError("Ultra pre-fence callback must be callable")
        self.source, self.committed, self._active, self._used = source, False, False, False
        self._before_fence, self.before_fence_result = _before_fence, None
        self._stack, self._retirement = ExitStack(), _BoundaryRetirement()
        self._activity, self._cache, self._baseline = None, None, None

    def __enter__(self):
        if self._used: raise RuntimeError("Ultra memory boundary is single-use")
        self._used = True
        try:
            if self._before_fence is not None:
                self._stack.enter_context(self.source._lock)
                graph, vectors = self.source.synapses, self.source.neuron_vectors
                self._stack.enter_context(graph._lock)
                cache = getattr(vectors, "_owner_cache", None)
                if cache is not None: self._stack.enter_context(cache._lock)
                elif type(vectors) is UltraPackedTernaryVectors: self._stack.enter_context(vectors._lock)
                else: raise ValueError("Ultra pre-fence capture requires its complete exact memory storage")
                if self.source._closed or self.source._busy or self.source._admitting or graph._busy:
                    raise RuntimeError("Ultra pre-fence capture needs quiescence")
                guard = _signature(self.source, verify_pages=False)
                self.before_fence_result = self._before_fence()
                if _signature(self.source, verify_pages=False) != guard:
                    raise RuntimeError("Ultra memory changed during collective pre-fence observation")
            self._stack.enter_context(self.source._learned_phase())
            activity = self.source._activity()
            if activity._busy or activity._retired or activity._pending or activity._closed:
                raise RuntimeError("Ultra attention is not quiescent")
            self._activity, activity._busy = activity, True
            bundle = self.source._paged_authority
            if bundle is not None:
                cache = bundle.cache
                if cache._depth or cache._retired or cache._pending_disk or cache._accounting_failed or getattr(cache, "_save_boundary", None) is not None:
                    raise RuntimeError("Ultra memory cache awaits quiescence/accounting")
                self._cache, cache._save_boundary = cache, self
            # Bootstrap guard uses existing admitted owner metadata and fixed
            # <=4KiB scalar chunks; payload pages are verified only after the
            # transfer window and independent reader pins have been admitted.
            self._baseline = _signature(self.source, verify_pages=False)
            lease = self.source._internal_resources.acquire(self.source._snapshot_scratch_bytes() + 2 * 1024 * 1024,
                "Ultra held complete memory checkpoint read window")
            self._retirement.actions.append(_Retirement(lease))
            for block in self.source.synapses._blocks.values():
                if type(block.matrix) is UltraPagedConnectionMatrix:
                    pin = block.matrix.pin()
                    self._retirement.actions.appendleft(_Retirement(pin, "close"))
            if self._cache is not None:
                reader = self._cache.pin_reader()
                self._retirement.actions.appendleft(_Retirement(reader, "close"))
            self._active = True
            self.validate()
            return self
        except BaseException as error:
            self._finish(error)
            raise

    def validate(self):
        if not self._active: raise RuntimeError("Ultra memory save boundary is not held")
        if self.source._admitting or getattr(self.source.pool, "_in_callback", False):
            raise RuntimeError("Ultra memory validation cannot run inside a resource callback")
        if _signature(self.source, verify_pages=True) != self._baseline:
            raise RuntimeError("Ultra memory learned/activity/source bytes changed during held checkpoint")
        return True

    def save(self, store, revision):
        if type(store) is not UltraStateStore or store.owner_scope != self.source.owner_id:
            raise ValueError("Ultra held save needs its exact owner-scoped store")
        self.validate()
        return store.save(self.source._capture(store.chunk_bytes), revision, validate_source=self.validate)

    def mark_committed(self):
        if not self._active: raise RuntimeError("Ultra memory boundary is not held")
        self.committed = True

    def _finish(self, operation_error=None):
        from .ultra_substrate import UltraSubstrateCleanupError
        failure = None
        try: self._retirement.release()
        except BaseException as cause:
            self.source._retired.append(self._retirement)
            failure = UltraSubstrateCleanupError(self.source, committed=self.committed)
            failure.operation_error = operation_error; failure.__cause__ = cause
        finally:
            self._active = False
            if self._cache is not None: self._cache._save_boundary = None
            if self._activity is not None: self._activity._busy = False
            self._stack.close()
        if failure is not None: raise failure

    def __exit__(self, kind, value, traceback):
        self._finish(value)
        return False
