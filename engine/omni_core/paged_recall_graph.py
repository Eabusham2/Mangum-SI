"""Exact, incrementally maintained disk graph for recurrent sparse recall.

This expendable execution index is never neural recovery state. It contains
only structural IDs and exact ternary signs from the actual synapse mapping.
Missing endpoints are retained but cannot fire; membership deltas revisit only
incident rows. A missed notification or unsupported source forces a checked
full rebuild, never silently incomplete spreading.
"""

from __future__ import annotations

import sqlite3
import tempfile
import hashlib
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable

from .paged_merkle_kv import SqliteMerkleMap
from .weighted_substrate_state import validate_contribution, synapse_contribution


_SQL_CONNECT = sqlite3.connect
_SQL_CONNECTION = sqlite3.Connection


class PagedRecallGraph:
    def __init__(self, directory: Path, *, reserve: Callable[[int, str], Any], strength_levels=16,
                 scratch_owner_factory=None) -> None:
        validate_contribution(0, strength_levels=strength_levels)
        self.strength_levels = strength_levels
        self.reserve = reserve
        self._connection_exposed = False
        self._connection_native = False
        self._counts_epoch = 0
        self._counts_building = False
        self._source_counts = None
        self._counts_borrower = None
        self._file_owner = scratch_owner_factory("recall-graph") if scratch_owner_factory is not None else None
        self.closed = False
        self._require(65536, "paged recall graph initialization")
        if self._file_owner is None:
            directory.mkdir(parents=True, exist_ok=True)
            self._temporary = tempfile.TemporaryDirectory(prefix=".recurrent-graph-", dir=directory)
            self.path = Path(self._temporary.name) / "graph.sqlite3"
            self._connection = sqlite3.connect(self.path)
            self._connection_native = sqlite3.connect is _SQL_CONNECT and type(self._connection) is _SQL_CONNECTION
        else:
            self._temporary, self.path, self._connection = self._file_owner, self._file_owner.path, self._file_owner.connection
        self._connection.execute("PRAGMA journal_mode=OFF")
        self._connection.execute("PRAGMA synchronous=OFF")
        if self._file_owner is None: self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA cache_size=-256")
        self._connection.execute("PRAGMA mmap_size=0")
        self._connection.execute(
            "CREATE TABLE raw_edges(edge_id TEXT PRIMARY KEY,ordinal INTEGER NOT NULL UNIQUE," +
            ("source_id TEXT NOT NULL,target_id TEXT NOT NULL,level INTEGER NOT NULL CHECK(level BETWEEN -%d AND %d AND level!=0)," % (strength_levels, strength_levels)) +
            "eligible INTEGER NOT NULL CHECK(eligible IN (0,1))) WITHOUT ROWID"
        )
        self._connection.execute("CREATE INDEX graph_edge_source ON raw_edges(source_id,ordinal)")
        self._connection.execute("CREATE INDEX graph_edge_target ON raw_edges(target_id,ordinal)")
        self._connection.execute(
            "CREATE VIEW edges AS SELECT ordinal,source_id,target_id,level FROM raw_edges WHERE eligible=1"
        )
        self._connection.execute("CREATE TABLE incoming(node_id TEXT PRIMARY KEY,count INTEGER NOT NULL) WITHOUT ROWID")
        SqliteMerkleMap.ensure_schema(self._connection)
        self.pending_map = SqliteMerkleMap("recurrent-graph-changes")
        self.pending_root = self.pending_map.empty()
        for event, old, new in (("INSERT", False, True), ("DELETE", True, False), ("UPDATE", True, True)):
            statements = []
            if old:
                statements.extend((
                    "UPDATE incoming SET count=count-ABS(OLD.level) WHERE node_id=OLD.target_id AND OLD.eligible=1;",
                    "DELETE FROM incoming WHERE node_id=OLD.target_id AND count=0;",
                ))
            if new:
                statements.append(
                    "INSERT INTO incoming SELECT NEW.target_id,ABS(NEW.level) WHERE NEW.eligible=1 "
                    "ON CONFLICT(node_id) DO UPDATE SET count=count+excluded.count;"
                )
            self._connection.execute(
                "CREATE TRIGGER graph_degree_%s AFTER %s ON raw_edges BEGIN %s END"
                % (event.lower(), event, " ".join(statements))
            )
        self.next_ordinal = 0
        self.eligible_edges = 0
        self.inhibitory_edges = 0
        self.applied_synapse_revision = None
        self.applied_neuron_revision = None
        self.queued_synapse_revision = None
        self.queued_neuron_revision = None
        self.invalid = False
        self.closed = False
        if self._file_owner is not None: self._file_owner.finish_initialization()

    @property
    def connection(self):
        # Preserve the debug/legacy handle, but an exposed connection is no
        # longer proven free of reentrant writes or observation hooks.
        self._connection_exposed = True
        return self._connection

    @connection.setter
    def connection(self, value):
        self._connection_exposed = True
        self._connection = value

    def _borrow_source_counts(self, policy, borrower, *, stopped=None):
        from .recall_source_counts import OrdinaryRecallSourceCounts, build_ordinary_source_counts
        if (self.closed or self.invalid or not self._connection_native or self._connection_exposed
                or self._file_owner is not None or self._counts_building or self._counts_borrower is not None):
            return None
        current = self._source_counts
        if current is not None:
            if current.policy is policy and current.valid(self):
                self._counts_borrower = borrower
                return current
        self._counts_building = True
        try:
            if current is not None:
                current.close()
                self._source_counts = None
            current = build_ordinary_source_counts(self, policy, stopped=stopped)
        except BaseException as error:
            for name in ("retirement_owner", "cleanup_retirement_owner"):
                retained = getattr(error, name, None)
                if type(retained) is OrdinaryRecallSourceCounts:
                    self._source_counts = retained
                    break
            raise
        finally:
            self._counts_building = False
        if current is not None:
            self._source_counts, self._counts_borrower = current, borrower
        return current

    def _return_source_counts(self, borrower):
        if self._counts_borrower is not borrower:
            raise RuntimeError("ordinary recall returned another count-file borrow")
        self._counts_borrower = None

    def _require(self, size: int, operation: str, *, reserve=None) -> None:
        if self._file_owner is not None:
            self._file_owner.admit_write(max(1, int(size)), operation); return
        admit = self.reserve if reserve is None else reserve
        if admit(max(1, int(size)), operation) is False:
            raise RuntimeError("%s paused at resource reserve" % operation)

    def _replace(self, identifier: str, source: str, target: str, level: int, *, node_exists, reserve=None) -> None:
        validate_contribution(level, strength_levels=self.strength_levels)
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("recall graph edge identity/sign is invalid")
        if self._counts_building or self._source_counts is not None:
            self._counts_epoch += 1
        old = self._connection.execute(
            "SELECT ordinal,level,eligible FROM raw_edges WHERE edge_id=?", (identifier,),
        ).fetchone()
        size = 4096 + 4 * (len(identifier) + len(source) + len(target))
        if reserve is None:
            self._require(size, "recall graph edge delta")
        else:
            self._require(size, "recall graph edge delta", reserve=reserve)
        if old is not None:
            self.eligible_edges -= int(old[2])
            self.inhibitory_edges -= int(old[2] and old[1] < 0)
        if not level:
            self._connection.execute("DELETE FROM raw_edges WHERE edge_id=?", (identifier,))
            return
        eligible = int(node_exists(source) and node_exists(target))
        ordinal = old[0] if old is not None else self.next_ordinal
        if old is None:
            self.next_ordinal += 1
        self._connection.execute(
            "INSERT INTO raw_edges VALUES(?,?,?,?,?,?) ON CONFLICT(edge_id) DO UPDATE SET "
            "source_id=excluded.source_id,target_id=excluded.target_id,level=excluded.level,eligible=excluded.eligible",
            (identifier, ordinal, source, target, level, eligible),
        )
        self.eligible_edges += eligible
        self.inhibitory_edges += int(eligible and level < 0)

    def load(self, edges: Iterable[tuple[str, str, str, int]], *, node_exists,
             synapse_revision, neuron_revision, read_stores=(), cancelled=None,
             node_exists_many=None) -> None:
        from .paged_read_session import ReadSession, keeper_eligible_stores
        with ReadSession(keeper_eligible_stores(read_stores), cancelled=cancelled):
            def verify_nodes():
                for store in read_stores:
                    revision = getattr(store, 'graph_revision', None)
                    if revision is not None and neuron_revision is not None and revision != neuron_revision:
                        raise ValueError('native recall node generation changed during graph load')
            verify_nodes()
            if node_exists_many is None:
                for identifier, source, target, level in edges:
                    if cancelled is not None and cancelled():
                        raise InterruptedError('native recall graph load cancelled')
                    self._replace(identifier, source, target, level, node_exists=node_exists)
            else:
                # The keeper above already removes repeated connection setup.
                # This independent bounded window removes the remaining 2E
                # membership SQL queries, without retaining a node-ID mirror.
                iterator = iter(edges)
                exhausted = False
                while not exhausted:
                    self._require(32 * 1024, 'recall graph endpoint page')
                    page = []
                    for _position in range(64):
                        if cancelled is not None and cancelled():
                            raise InterruptedError('native recall graph load cancelled')
                        try:
                            page.append(next(iterator))
                        except StopIteration:
                            exhausted = True
                            break
                    if not page:
                        break
                    verify_nodes()
                    endpoints = {}
                    for _identifier, source, target, level in page:
                        validate_contribution(level, strength_levels=self.strength_levels)
                        if level:
                            endpoints[source] = None
                            endpoints[target] = None
                    requested = tuple(endpoints)
                    present = node_exists_many(requested)
                    if (
                        not isinstance(present, frozenset)
                        or not present <= endpoints.keys()
                    ):
                        raise ValueError('native recall membership page returned invalid IDs')
                    verify_nodes()
                    for identifier, source, target, level in page:
                        if cancelled is not None and cancelled():
                            raise InterruptedError('native recall graph load cancelled')
                        self._replace(identifier, source, target, level,
                                      node_exists=present.__contains__)
                    verify_nodes()
            verify_nodes()
        self._connection.commit()
        self.applied_synapse_revision = synapse_revision
        self.queued_synapse_revision = synapse_revision
        self.applied_neuron_revision = neuron_revision
        self.queued_neuron_revision = neuron_revision

    def queue_change(self, identifier: str | None, revision: int) -> None:
        """A source mutation cannot fail just because its optional index failed."""

        try:
            if self._counts_building or self._source_counts is not None:
                self._counts_epoch += 1
            if not identifier or self.invalid or self.closed or revision != self.queued_synapse_revision + 1:
                self.invalid = True
                return
            self._require(4096 + 4 * len(identifier), "recall graph change journal")
            key = "edge:" + identifier
            root = self.pending_map.put(self._connection, self.pending_root, key,
                                        hashlib.sha256(str(revision).encode()).hexdigest())
            self._connection.commit()
            self.pending_root = root
            self.queued_synapse_revision = revision
        except Exception:
            self.invalid = True

    def queue_membership_change(self, identifiers: tuple[str, ...] | None, revision: int) -> None:
        try:
            if self._counts_building or self._source_counts is not None:
                self._counts_epoch += 1
            if not identifiers or self.invalid or self.closed or revision != self.queued_neuron_revision + 1:
                self.invalid = True
                return
            root = self.pending_root
            for identifier in identifiers:
                self._require(4096 + 4 * len(identifier), "recall graph membership journal")
                root = self.pending_map.put(self._connection, root, "node:" + identifier,
                                           hashlib.sha256(str(revision).encode()).hexdigest())
            self._connection.commit()
            self.pending_root = root
            self.queued_neuron_revision = revision
        except Exception:
            self.invalid = True

    def refresh(self, synapses, neurons, *, reserve=None) -> bool:
        """Apply notified deltas; this request's admission never owns mutation journals."""

        synapse_revision = getattr(synapses, "graph_revision", None)
        neuron_revision = getattr(neurons, "graph_revision", None)
        if self.invalid or synapse_revision is None or neuron_revision is None or (
            synapse_revision != self.queued_synapse_revision or neuron_revision != self.queued_neuron_revision
        ):
            return False
        try:
            replace = self._replace if reserve is None else partial(self._replace, reserve=reserve)
            for key, _digest in self.pending_map.iter_items(self._connection, self.pending_root):
                kind, _separator, identifier = key.partition(":")
                if kind == "edge":
                    record = synapses.get(identifier)
                    if record is None:
                        replace(identifier, "", "", 0, node_exists=lambda _identifier: False)
                    else:
                        from .vsa import NeuralSubstrate
                        replace(identifier, str(record["source_id"]), str(record["target_id"]),
                                synapse_contribution(record, strength_levels=self.strength_levels),
                                node_exists=lambda value: value in neurons)
                elif kind == "node":
                    if self._file_owner is None:
                        queries = (("SELECT edge_id,source_id,target_id,level FROM raw_edges WHERE source_id=? OR target_id=?", (identifier, identifier)),)
                    else:
                        # Two indexed streams avoid SQLite's corpus-sized OR
                        # duplicate rowset. A self-edge is visited only once.
                        queries = (("SELECT edge_id,source_id,target_id,level FROM raw_edges WHERE source_id=? ORDER BY ordinal", (identifier,)),
                            ("SELECT edge_id,source_id,target_id,level FROM raw_edges WHERE target_id=? AND source_id!=? ORDER BY ordinal", (identifier, identifier)))
                    for query, parameters in queries:
                        for edge_id, source, target, level in self._connection.execute(query, parameters):
                            replace(edge_id, source, target, int(level), node_exists=lambda value: value in neurons)
                else:
                    raise ValueError("recurrent graph delta kind is invalid")
            if synapse_revision != getattr(synapses, "graph_revision", None) or (
                neuron_revision != getattr(neurons, "graph_revision", None)
            ):
                raise ValueError("recurrent graph source changed during delta application")
            root = self.pending_map.clear(self._connection)
            self._connection.commit()
            self.pending_root = root
            self.applied_synapse_revision = synapse_revision
            self.applied_neuron_revision = neuron_revision
            return True
        except InterruptedError as stop:
            # Refusal of an optional graph is a rebuild signal; Stop is not.
            # Keep a partially refreshed graph invalid even if rollback fails.
            self.invalid = True
            try:
                self._connection.rollback()
            except BaseException as cleanup:
                stop.cleanup_error = cleanup
                stop.cleanup_retirement_owner = self
            raise
        except Exception:
            # A partially updated execution cache is never queried. The
            # source still owns every valid mutation; its next build is exact.
            self._connection.rollback()
            self.invalid = True
            return False

    def close(self) -> None:
        if self.closed:
            return
        if self._counts_building or self._counts_borrower is not None:
            error = RuntimeError("ordinary recall graph still has an acquired count-file owner")
            error.retirement_owner = self
            raise error
        if self._source_counts is not None:
            self._source_counts.close()
            self._source_counts = None
        if self._file_owner is not None:
            self._file_owner.close(); self.closed = True; return
        self.closed = True
        self._connection.close()
        self._temporary.cleanup()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
