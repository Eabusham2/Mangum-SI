"""Exact Ultra attention memberships: admitted RAM or the owned metadata DB.

These are temporary native activity memberships, not learned weights. The
ordinary native16 sets are untouched. Paged replacement stages bounded SQL
pages under an unselected generation and publishes one active-generation row
only after all endpoint/count checks pass. No raw source text is retained.
"""
from __future__ import annotations

from collections import deque
from collections.abc import MutableSet, Mapping
from contextlib import contextmanager
import json
import struct
import uuid


FORMAT = "omni-ultra-attention-overlay"
VERSION = 1
KINDS = ("neuron", "assembly", "synapse")
FIELDS = ("activeNeuronIds", "recalledAssemblyIds", "eligibleSynapseIds")
_U64 = struct.Struct("<Q")


class UltraAttentionCleanupError(RuntimeError):
    def __init__(self, owner, *, committed):
        self.retirement_owner, self.committed = owner, committed
        self.pending_retirements = len(owner._retired) + len(owner._pending)
        super().__init__("Ultra attention retains owned cleanup; committed=" + str(committed))


def _identifier(value):
    if type(value) is not str or not value or len(value) > 512 or any(ord(c) < 33 or ord(c) == 127 for c in value):
        raise ValueError("Ultra attention identity is invalid")
    return value


def _header(value):
    if (type(value) is not dict or set(value) != {"format", "version", "epoch", "legacyRawActive", "counts"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION
            or type(value["epoch"]) is not int or value["epoch"] < 0 or type(value["legacyRawActive"]) is not bool
            or type(value["counts"]) is not dict or set(value["counts"]) != set(KINDS)
            or any(type(n) is not int or n < 0 for n in value["counts"].values())):
        raise ValueError("Ultra attention header/epoch/count closure differs")
    return value


class _Root:
    def __init__(self, epoch, legacy, lease):
        self.epoch, self.legacy, self.lease = epoch, legacy, lease
        self.entries = {kind: {} for kind in KINDS}
        self.revision = 0
    def release(self):
        for entries in self.entries.values():
            while entries:
                identifier = next(iter(entries))
                entries[identifier].release(); del entries[identifier]
        if self.lease is not None: self.lease.release(); self.lease = None


class _Entries:
    def __init__(self, entries): self.entries = entries
    def release(self):
        while self.entries:
            identifier = next(iter(self.entries))
            self.entries[identifier].release(); del self.entries[identifier]


class _Members(MutableSet):
    def __init__(self, owner, kind): self.owner, self.kind = owner, kind
    def __len__(self): return self.owner.counts()[self.kind]
    def __contains__(self, value): return self.owner.contains(self.kind, value)
    def __iter__(self): return self.owner.identifiers(self.kind)
    def add(self, value): self.owner.add(self.kind, value)
    def discard(self, value): self.owner.discard(self.kind, value)
    def clear(self): self.owner.clear_kind(self.kind)


class UltraAttentionOverlay:
    def __init__(self, source, *, cache=None):
        self.source, self.resources, self.cache = source, source._internal_resources, cache
        self._root, self._retired, self._pending = None, deque(), deque()
        self._closed, self._busy = False, False
        self.views = tuple(_Members(self, kind) for kind in KINDS)
        if cache is None:
            lease = self.resources.acquire(2048, "Ultra resident attention owner")
            self._root = _Root(0, False, lease)
        else:
            with cache.transaction(write=True) as connection:
                cache._reserve_disk(128 * 1024, "Ultra attention schema")
                connection.execute("CREATE TABLE ultra_attention_meta(singleton INTEGER PRIMARY KEY CHECK(singleton=1),generation TEXT NOT NULL,epoch INTEGER NOT NULL,legacy INTEGER NOT NULL,revision INTEGER NOT NULL)")
                connection.execute("CREATE TABLE ultra_attention_ids(generation TEXT NOT NULL,kind TEXT NOT NULL,identifier TEXT NOT NULL,PRIMARY KEY(generation,kind,identifier)) WITHOUT ROWID")
                connection.execute("INSERT INTO ultra_attention_meta VALUES(1,?,0,0,0)", (uuid.uuid4().hex,))

    @contextmanager
    def _phase(self, capability=None):
        with self.source._lock:
            selected = (getattr(getattr(self.source, "_paged_authority", None), "attention", None)
                or getattr(self.source, "_attention", None))
            parameter_fenced = self.source._parameter_capability is not None
            candidate_access = selected is not self and capability is self.source._parameter_capability and capability is not None
            if (self._closed or self._busy or self.source._closed or self.source._admitting
                    or (parameter_fenced or self.source._busy) and not candidate_access or self._retired or self._pending
                    or self.cache is not None and self.cache._admitting):
                raise RuntimeError("Ultra attention is closed/reentered or awaits cleanup")
            self._busy = True
            try: yield
            finally: self._busy = False

    def _available(self, kind):
        return (self.source.neurons if kind == "neuron" else self.source.assembly_vectors
                if kind == "assembly" else self.source.synapses)

    def _validate_member(self, kind, value):
        if kind not in KINDS or _identifier(value) not in self._available(kind):
            raise ValueError("Ultra attention has a missing or foreign endpoint")

    @staticmethod
    def _meta(connection):
        rows = connection.execute("SELECT singleton,generation,epoch,legacy,revision FROM ultra_attention_meta").fetchall()
        if len(rows) != 1: raise ValueError("Ultra attention metadata closure differs")
        singleton, generation, epoch, legacy, revision = rows[0]
        if (singleton != 1 or type(generation) is not str or len(generation) != 32
                or any(c not in "0123456789abcdef" for c in generation)
                or type(epoch) is not int or epoch < 0 or legacy not in (0, 1)
                or type(revision) is not int or revision < 0):
            raise ValueError("Ultra attention metadata is invalid")
        return generation, epoch, bool(legacy), revision

    def counts(self):
        if self.cache is None: return {kind: len(self._root.entries[kind]) for kind in KINDS}
        with self.cache.transaction() as connection:
            generation = self._meta(connection)[0]
            counts = dict.fromkeys(KINDS, 0)
            for kind, count in connection.execute("SELECT kind,COUNT(*) FROM ultra_attention_ids WHERE generation=? GROUP BY kind", (generation,)):
                if kind not in KINDS: raise ValueError("Ultra attention contains an unknown membership kind")
                counts[kind] = count
            return counts

    def header(self):
        epoch, legacy = self.scalar_state()
        return dict(format=FORMAT, version=VERSION, epoch=epoch, legacyRawActive=legacy, counts=self.counts())

    def scalar_state(self):
        if self.cache is None: return self._root.epoch, self._root.legacy
        with self.cache.transaction() as connection:
            _generation, epoch, legacy, _revision = self._meta(connection)
            return epoch, legacy

    def signature(self):
        if self.cache is None: revision = self._root.revision
        else:
            with self.cache.transaction() as connection: revision = self._meta(connection)[3]
        header = self.header()
        return header["epoch"], header["legacyRawActive"], revision, *(header["counts"][kind] for kind in KINDS)

    def inventory(self):
        amount = 0 if self.cache is not None else 2048 + sum(512 + len(identifier) * 4
            for entries in self._root.entries.values() for identifier in entries)
        return dict(format=FORMAT, version=VERSION, storage="paged" if self.cache is not None else "resident",
            counts=self.counts(), metadataReserveBytes=amount, learnedWeightBytes=0,
            residentMembershipMirror=self.cache is None, processRssMeasured=False)

    def contains(self, kind, value):
        if type(value) is not str: return False
        if self.cache is None: return value in self._root.entries[kind]
        with self.cache.transaction() as connection:
            generation = self._meta(connection)[0]
            return connection.execute("SELECT 1 FROM ultra_attention_ids WHERE generation=? AND kind=? AND identifier=?", (generation, kind, value)).fetchone() is not None

    def identifiers(self, kind):
        if kind not in KINDS: raise ValueError("unknown Ultra attention kind")
        if self.cache is None:
            yield from self._root.entries[kind]; return
        with self.cache.transaction() as connection: generation, _epoch, _legacy, revision = self._meta(connection)
        after = ""
        while True:
            with self.cache.transaction() as connection:
                if self._meta(connection) != (generation, _epoch, _legacy, revision):
                    raise ValueError("Ultra attention changed during bounded traversal")
                self.cache._reserve_memory(4096 + 128 * 4096, "Ultra attention ID page")
                rows = connection.execute("SELECT identifier FROM ultra_attention_ids WHERE generation=? AND kind=? AND identifier>? ORDER BY identifier LIMIT 128", (generation, kind, after)).fetchall()
            if not rows: return
            for (identifier,) in rows:
                after = _identifier(identifier); yield identifier

    def parts(self):
        for index, kind in enumerate(KINDS):
            if self.cache is None:
                with self.source._snapshot_window(4096 + len(self._root.entries[kind]) * 16, "Ultra resident attention ordering"):
                    identifiers = sorted(self._root.entries[kind])
                    for identifier in identifiers:
                        raw = identifier.encode(); yield bytes((index,)); yield _U64.pack(len(raw)); yield raw
            else:
                for identifier in self.identifiers(kind):
                    raw = identifier.encode(); yield bytes((index,)); yield _U64.pack(len(raw)); yield raw

    def _cleanup(self, *, committed):
        while self._retired:
            try: self._retired[0].release()
            except BaseException as cause: raise UltraAttentionCleanupError(self, committed=committed) from cause
            self._retired.popleft()
        while self._pending:
            try:
                with self.cache.transaction(write=True) as connection:
                    if self._meta(connection)[0] == self._pending[0]: raise ValueError("cannot retire the active attention generation")
                    self.cache._reserve_disk(65536, "Ultra abandoned attention staging cleanup")
                    connection.execute("DELETE FROM ultra_attention_ids WHERE generation=?", (self._pending[0],))
            except BaseException as cause: raise UltraAttentionCleanupError(self, committed=committed) from cause
            self._pending.popleft()

    def retry_cleanup(self):
        with self.source._lock:
            if self._busy or self.source._admitting: raise RuntimeError("cannot retry active Ultra attention")
            if self.cache is not None: self.cache.retry_cleanup()
            self._cleanup(committed=False)

    def restore(self, header, members, *, capability=None):
        """Exact replacement from a checked membership iterator, all-or-none."""
        header = _header(header)
        with self._phase(capability):
            if self.cache is None:
                root = _Root(header["epoch"], header["legacyRawActive"], self.resources.acquire(2048, "Ultra attention candidate owner"))
                try:
                    for kind, value in members:
                        self._validate_member(kind, value)
                        if value in root.entries[kind]: raise ValueError("Ultra attention contains a duplicate identity")
                        lease = self.resources.acquire(512 + len(value) * 4, "Ultra resident attention identity")
                        try: root.entries[kind][value] = lease
                        except BaseException: self._retired.append(lease); raise
                    if {kind: len(root.entries[kind]) for kind in KINDS} != header["counts"]:
                        raise ValueError("Ultra attention membership count differs")
                    prior = self._root
                    root.revision = prior.revision + 1
                    self._root = root
                except BaseException:
                    self._retired.append(root); self._cleanup(committed=False); raise
                self._retired.append(prior); self._cleanup(committed=True)
                return
            generation = uuid.uuid4().hex; published = False
            try:
                iterator, done = iter(members), False
                while not done:
                    with self.cache.transaction(write=True) as connection:
                        self.cache._reserve_memory(4096 + 128 * 4096, "Ultra attention restore membership window")
                        self.cache._reserve_disk(1024 * 1024, "Ultra attention staged membership page")
                        for _ in range(128):
                            try: kind, value = next(iterator)
                            except StopIteration: done = True; break
                            self._validate_member(kind, value)
                            connection.execute("INSERT INTO ultra_attention_ids VALUES(?,?,?)", (generation, kind, value))
                with self.cache.transaction(write=True) as connection:
                    actual = dict.fromkeys(KINDS, 0)
                    actual.update(connection.execute("SELECT kind,COUNT(*) FROM ultra_attention_ids WHERE generation=? GROUP BY kind", (generation,)))
                    if actual != header["counts"]: raise ValueError("Ultra attention membership count differs")
                    previous, _epoch, _legacy, revision = self._meta(connection)
                    self.cache._reserve_disk(65536, "Ultra attention generation publication")
                    connection.execute("UPDATE ultra_attention_meta SET generation=?,epoch=?,legacy=?,revision=? WHERE singleton=1",
                        (generation, header["epoch"], int(header["legacyRawActive"]), revision + 1))
                published = True
                self._pending.append(previous)
                self._cleanup(committed=True)
            except BaseException as error:
                # A post-commit accounting error must not roll back an active
                # generation. Raw metadata can be read under the held owner
                # fence even while the cache awaits accounting retry.
                active = self._meta(self.cache._connection)[0]
                if active == generation:
                    if not published: self._pending.append(previous)
                    raise UltraAttentionCleanupError(self, committed=True) from error
                self._pending.append(generation)
                self._cleanup(committed=False)
                raise

    def configure(self, epoch, overlay):
        if type(epoch) is not int or epoch < 0: raise ValueError("Ultra attention epoch invalid")
        if overlay is None:
            self.restore(dict(format=FORMAT, version=VERSION, epoch=epoch, legacyRawActive=epoch == 0,
                counts=dict.fromkeys(KINDS, 0)), ()); return
        if (not isinstance(overlay, Mapping) or overlay.get("format") != "omni-substrate-attention-overlay"
                or overlay.get("formatVersion") != 1 or overlay.get("epoch") != epoch
                or type(overlay.get("legacyRawActive")) is not bool):
            raise ValueError("Ultra native attention overlay differs")
        # Native API takes lists; duplicate input memberships have normal set
        # semantics. Deduplication itself is admitted, never a hidden mirror.
        for field in FIELDS:
            raw = overlay.get(field, [])
            if type(raw) is not list or any(type(item) is not str for item in raw): raise ValueError("Ultra attention memberships must be lists")
        values = []
        with self.source._snapshot_window(8192 + sum(len(overlay.get(field, ())) * 64 for field in FIELDS), "Ultra attention configure input index"):
            for kind, field in zip(KINDS, FIELDS):
                raw = overlay.get(field, [])
                values.append((kind, dict.fromkeys(raw)))
            header = dict(format=FORMAT, version=VERSION, epoch=epoch, legacyRawActive=overlay["legacyRawActive"],
                counts={kind: len(items) for kind, items in values})
            self.restore(header, ((kind, value) for kind, items in values for value in items))

    def add(self, kind, value):
        with self._phase():
            self._validate_member(kind, value)
            if self.contains(kind, value): return
            if self.cache is None:
                lease = self.resources.acquire(512 + len(value) * 4, "Ultra resident attention identity")
                try: self._root.entries[kind][value] = lease; self._root.revision += 1
                except BaseException: self._retired.append(lease); self._cleanup(committed=False); raise
            else:
                with self.cache.transaction(write=True) as connection:
                    generation, _epoch, _legacy, _revision = self._meta(connection)
                    self.cache._reserve_disk(65536 + len(value) * 16, "Ultra attention membership admission")
                    connection.execute("INSERT INTO ultra_attention_ids VALUES(?,?,?)", (generation, kind, value))
                    connection.execute("UPDATE ultra_attention_meta SET revision=revision+1 WHERE singleton=1")

    def discard(self, kind, value):
        with self._phase():
            if not self.contains(kind, value): return
            if self.cache is None:
                lease = self._root.entries[kind].pop(value); self._root.revision += 1
                self._retired.append(lease); self._cleanup(committed=True)
            else:
                with self.cache.transaction(write=True) as connection:
                    generation = self._meta(connection)[0]
                    self.cache._reserve_disk(65536, "Ultra attention membership removal")
                    connection.execute("DELETE FROM ultra_attention_ids WHERE generation=? AND kind=? AND identifier=?", (generation, kind, value))
                    connection.execute("UPDATE ultra_attention_meta SET revision=revision+1 WHERE singleton=1")

    def clear_kind(self, kind):
        # The native full clear uses restore() once for all kinds. This is
        # exposed only for explicit MutableSet-compatible single-kind edits.
        if kind not in KINDS: raise ValueError("unknown Ultra attention kind")
        with self._phase():
            if self.cache is None:
                previous = self._root.entries[kind]
                self._root.entries[kind] = {}; self._root.revision += 1
                self._retired.append(_Entries(previous)); self._cleanup(committed=True)
            else:
                with self.cache.transaction(write=True) as connection:
                    generation = self._meta(connection)[0]
                    amount = connection.execute("SELECT COALESCE(SUM(LENGTH(identifier)),0) FROM ultra_attention_ids WHERE generation=? AND kind=?", (generation, kind)).fetchone()[0]
                    self.cache._reserve_disk(65536 + amount * 4, "Ultra single-kind attention clear")
                    connection.execute("DELETE FROM ultra_attention_ids WHERE generation=? AND kind=?", (generation, kind))
                    connection.execute("UPDATE ultra_attention_meta SET revision=revision+1 WHERE singleton=1")

    def close(self):
        with self.source._lock:
            if self._busy or self.source._admitting: raise RuntimeError("cannot close active Ultra attention")
            self._closed = True
            if self._root is not None:
                self._retired.append(self._root); self._root = None
            self._cleanup(committed=True)

