"""Exact synchronous recurrent spreading with a disk-backed active frontier.

This is a numerical execution scratch, not learned state or answer storage.
No hop, edge, active-node or top-k limit is introduced. Every eligible signed
ternary contribution participates until the existing contraction settles.
"""

from __future__ import annotations

import math
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
import json
from pathlib import Path
from typing import Any, Optional
from .weighted_substrate_state import validate_contribution


_SQL_CONNECT = sqlite3.connect
_SQL_CONNECTION = sqlite3.Connection
_TRACE, _PROFILE = sys.gettrace, sys.getprofile
_trace, _profile = partial(_TRACE), partial(_PROFILE)
_COUNTS_OUTGOING = (
    "SELECT COALESCE(SUM(c.positive+c.negative),0) FROM activation AS a "
    "CROSS JOIN omni_recall_counts.exact_outgoing AS c ON c.source_id=a.node_id WHERE ABS(a.value)>1e-12"
)
_COUNTS_INHIBITORY = (
    "SELECT COALESCE(SUM(CASE WHEN a.value>0 THEN c.negative ELSE c.positive END),0) FROM activation AS a "
    "CROSS JOIN omni_recall_counts.exact_outgoing AS c ON c.source_id=a.node_id WHERE ABS(a.value)>1e-12"
)


def _retain_count_cleanup(error, owner, close):
    try: close()
    except BaseException as cleanup:
        try:
            if getattr(error, "cleanup_error", None) is None: error.cleanup_error = cleanup
            error.cleanup_retirement_owner = owner
            if getattr(error, "retirement_owner", None) is None: error.retirement_owner = owner
        except BaseException:
            pass


class _OrdinaryCountReader:
    def __init__(self, state, graph, policy, *, automatic):
        self.state, self.graph, self.policy = state, graph, policy
        self.automatic = automatic
        self.index, self.ram, self.attached = None, None, False

    def _quiet(self):
        if (not self.state._connection_native or self.state._connection_exposed
                or sys.gettrace is not _TRACE or sys.getprofile is not _PROFILE
                or _trace() is not None or _profile() is not None): return False
        if self.automatic:
            from .recall_source_counts import ordinary_counts_runtime_ready
            from .trusted_backend_extensions import ordinary_native_observers_qualified
            if not ordinary_counts_runtime_ready() or not ordinary_native_observers_qualified(): return False
            # The known 3.11 runtime has no LOCAL parallel monitor slots. Do
            # not add audited id() probes in the automatically used lane.
            if sys.version_info[:2] == (3, 11): return getattr(sys, "monitoring", None) is None
        from .execution_instrumentation import python_callbacks_clear
        return python_callbacks_clear(_COUNTS_OBSERVED_CODE)

    def valid(self):
        return (self._quiet() and self.index is not None and self.index.valid(self.graph)
            and self.graph._counts_borrower is self and not self.state._connection_exposed)

    def open(self, *, stopped):
        if not self._quiet(): return False
        self.index = self.graph._borrow_source_counts(self.policy, self, stopped=stopped)
        if not self.valid(): return False
        # The static tiny private schema is the only read during ATTACH.
        # Pay its own reader allowance and cap the cache before count scans.
        self.ram = self.policy.reserve_ram(self.index.reader_reserve_bytes, "ordinary recall count-file read cache")
        if not self.valid(): return False
        connection = self.state._connection
        connection.execute("ATTACH DATABASE ? AS omni_recall_counts", (self.index.path.as_uri() + "?mode=ro",))
        self.attached = True
        connection.execute("PRAGMA omni_recall_counts.cache_size=-%d" % self.index.reader_cache_kib)
        connection.execute("PRAGMA omni_recall_counts.mmap_size=0")
        return self.valid()

    def close(self, *, connection_closed=False):
        if self.attached:
            if not connection_closed: self.state._connection.execute("DETACH DATABASE omni_recall_counts")
            self.attached = False
        if self.index is not None:
            self.graph._return_source_counts(self)
            self.index = None
        if self.ram is not None:
            self.ram.release()
            self.ram = None
        self.state = self.graph = self.policy = None


class PagedRecurrentState:
    """Own one expendable SQLite frontier with constant-size Python buffers."""

    def __init__(
        self, directory: Path, *, reserve: Optional[Callable[[int, str], Any]] = None, strength_levels=16,
        scratch_owner_factory=None,
    ) -> None:
        validate_contribution(0, strength_levels=strength_levels)
        self.strength_levels = strength_levels
        self.reserve = reserve
        self._connection_exposed = False
        self._connection_native = False
        self._connection_closed = False
        self._count_reader = None
        self._count_settling = False
        self.count_round_reads = 0
        self._file_owner = scratch_owner_factory("recurrent-frontier") if scratch_owner_factory is not None else None
        self.closed = False
        self._require(65536, "recurrent frontier initialization")
        if self._file_owner is None:
            Path(directory).mkdir(parents=True, exist_ok=True)
            self._temporary = tempfile.TemporaryDirectory(prefix=".recurrent-frontier-", dir=directory)
            self.path = Path(self._temporary.name) / "frontier.sqlite3"
            self._connection = sqlite3.connect(self.path, uri=True)
            self._connection_native = sqlite3.connect is _SQL_CONNECT and type(self._connection) is _SQL_CONNECTION
        else:
            self._temporary, self.path, self._connection = self._file_owner, self._file_owner.path, self._file_owner.connection
        self._connection.execute("PRAGMA journal_mode=OFF")
        self._connection.execute("PRAGMA synchronous=OFF")
        if self._file_owner is None: self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA cache_size=-256")
        self._connection.execute("PRAGMA mmap_size=0")
        for table, columns in (
            ("seeds", "node_id TEXT PRIMARY KEY,value REAL NOT NULL"),
            ("activation", "node_id TEXT PRIMARY KEY,value REAL NOT NULL"),
            ("admitted", "node_id TEXT PRIMARY KEY"),
            ("drives", "node_id TEXT PRIMARY KEY,value REAL NOT NULL"),
            ("settled", "node_id TEXT PRIMARY KEY,value REAL NOT NULL"),
            ("incoming", "node_id TEXT PRIMARY KEY,count INTEGER NOT NULL"),
            ("edges", "ordinal INTEGER PRIMARY KEY,source_id TEXT NOT NULL,target_id TEXT NOT NULL,"
                      "level INTEGER NOT NULL CHECK(level BETWEEN -%d AND %d AND level!=0)" % (strength_levels, strength_levels)),
            ("recalled", "position INTEGER PRIMARY KEY,assembly_id TEXT NOT NULL UNIQUE,payload BLOB NOT NULL"),
        ):
            self._connection.execute("CREATE TABLE %s (%s)" % (table, columns))
        self._connection.execute("CREATE INDEX recurrent_edge_source ON edges(source_id,ordinal)")
        self.rounds = 0
        self.convergence_delta = 0.0
        self.eligible_edges = 0
        self.inhibitory_edges = 0
        self.inhibitory_signals = 0
        self.active_count = 0
        self.seed_count = 0
        self.suppressed_seeds = 0
        self.closed = False
        self.recalled_count = 0
        if self._file_owner is not None:
            from .ultra_sql_spreading import prepare_tables
            prepare_tables(self); self._file_owner.finish_initialization()

    @property
    def connection(self):
        self._connection_exposed = True
        return self._connection

    @connection.setter
    def connection(self, value):
        self._connection_exposed = True
        if self._count_reader is not None:
            raise RuntimeError("cannot replace a frontier's borrowed count connection")
        self._connection = value

    def _require(self, size: int, operation: str) -> None:
        if self._file_owner is not None:
            self._file_owner.admit_write(max(1, int(size)), operation); return
        if self.reserve is not None and self.reserve(max(1, size), operation) is False:
            raise RuntimeError("%s paused at resource reserve" % operation)

    def load(
        self, seeds: Iterable[tuple[str, float]], edges: Iterable[tuple[str, str, int]],
        *, node_exists: Callable[[str], bool],
    ) -> None:
        connection = self._connection
        for identifier, value in seeds:
            if not isinstance(identifier, str) or not identifier or not math.isfinite(float(value)):
                raise ValueError("recurrent seed is invalid")
            self._require(4096 + len(identifier) * 4, "recurrent seed page")
            connection.execute("INSERT INTO seeds VALUES(?,?)", (identifier, float(value)))
            self.seed_count += 1
        for source, target, level in edges:
            validate_contribution(level, strength_levels=self.strength_levels)
            if level == 0 or not node_exists(source) or not node_exists(target):
                continue
            self._require(4096 + 4 * (len(source) + len(target)), "recurrent edge page")
            connection.execute("INSERT INTO edges VALUES(?,?,?,?)",
                               (self.eligible_edges, source, target, level))
            connection.execute(
                "INSERT INTO incoming VALUES(?,?) ON CONFLICT(node_id) DO UPDATE SET count=count+excluded.count",
                (target, abs(level)),
            )
            self.eligible_edges += 1
            self.inhibitory_edges += int(level < 0)
        connection.execute("INSERT INTO activation SELECT * FROM seeds")
        connection.execute("INSERT INTO admitted SELECT node_id FROM seeds")
        connection.commit()
        self.active_count = self.seed_count

    def use_graph(self, graph: Any) -> None:
        """Share a verified same-revision read-only graph, never copy its corpus."""

        if getattr(graph, "strength_levels", 16) != self.strength_levels:
            raise ValueError("recurrent scratch and graph strength profiles differ")
        if (self._file_owner is None) != (getattr(graph, "_file_owner", None) is None):
            raise ValueError("owned recurrent execution must share an owned graph lifetime")
        if self._file_owner is not None:
            self._file_owner.hold_dependency(graph._file_owner.pin())
        self._connection.execute("DROP TABLE edges")
        self._connection.execute("DROP TABLE incoming")
        self._connection.execute("ATTACH DATABASE ? AS graph_index", (graph.path.as_uri() + "?mode=ro",))
        self._connection.execute("CREATE TEMP VIEW edges AS SELECT * FROM graph_index.edges")
        self._connection.execute("CREATE TEMP VIEW incoming AS SELECT * FROM graph_index.incoming")
        self.eligible_edges = graph.eligible_edges
        self.inhibitory_edges = graph.inhibitory_edges
        self._graph_owner = graph  # Keep its owned scratch alive for this result.

    def load_seeds(self, seeds: Iterable[tuple[str, float]]) -> None:
        for identifier, value in seeds:
            if not isinstance(identifier, str) or not identifier or not math.isfinite(float(value)):
                raise ValueError("recurrent seed is invalid")
            self._require(4096 + len(identifier) * 4, "recurrent seed page")
            self._connection.execute("INSERT INTO seeds VALUES(?,?)", (identifier, float(value)))
            self.seed_count += 1
        self._connection.execute("INSERT INTO activation SELECT * FROM seeds")
        self._connection.execute("INSERT INTO admitted SELECT node_id FROM seeds")
        self._connection.commit()
        self.active_count = self.seed_count

    def settle(self, *, slots: int, adaptive_floor: float, _source_counts_policy=None, _source_counts_stopped=None,
               _automatic_outgoing_floor=None) -> None:
        if slots < 1 or not math.isfinite(adaptive_floor) or adaptive_floor <= 0:
            raise ValueError("recurrent pressure configuration is invalid")
        if self._file_owner is not None:
            from .ultra_sql_spreading import settle
            return settle(self, slots=slots, adaptive_floor=adaptive_floor)
        if self._count_reader is not None:
            raise RuntimeError("ordinary recall already has an unretired count reader")
        if _source_counts_policy is None:
            return self._settle_ordinary(slots, adaptive_floor, None)
        from .offload import ResourcePolicy
        from .paged_recall_graph import PagedRecallGraph
        graph = getattr(self, "_graph_owner", None)
        if (self._connection_exposed or not self._connection_native or self._connection.in_transaction
                or type(graph) is not PagedRecallGraph or type(_source_counts_policy) is not ResourcePolicy):
            return self._settle_ordinary(slots, adaptive_floor, None)
        self._count_settling = True
        try: return self._settle_with_count_reader(slots, adaptive_floor, graph, _source_counts_policy,
            _source_counts_stopped, _automatic_outgoing_floor)
        finally: self._count_settling = False

    def _try_count_reader(self, reader, stopped):
        from .offload import NeuralStateResourcePause
        try: admitted = reader.open(stopped=stopped)
        except (NeuralStateResourcePause, sqlite3.OperationalError): admitted = False
        if admitted: return reader
        self._retire_count_reader()
        return None

    def _settle_with_count_reader(self, slots, adaptive_floor, graph, policy, stopped, outgoing_floor):
        automatic = outgoing_floor is not None
        reader = self._count_reader = _OrdinaryCountReader(self, graph, policy, automatic=automatic)
        try:
            active = None if automatic else self._try_count_reader(reader, stopped)
            pending = (reader, stopped, outgoing_floor) if automatic else None
            self._settle_ordinary(slots, adaptive_floor, active, pending=pending)
        except BaseException as operation:
            if getattr(operation, "cleanup_retirement_owner", None) is not self:
                _retain_count_cleanup(operation, self, self._retire_count_reader)
            raise
        self._retire_count_reader()

    def _retire_count_reader(self):
        if self._count_reader is not None:
            try: self._count_reader.close(connection_closed=self._connection_closed)
            except BaseException as error:
                try: error.cleanup_retirement_owner = self
                except BaseException: pass
                raise
            self._count_reader = None

    def _settle_ordinary(self, slots, adaptive_floor, counts, *, pending=None):
        connection = self._connection
        while self.active_count:
            pressure = max(1.0, self.active_count / float(slots))
            floor = max(1e-5, adaptive_floor * (0.02 + 0.03 * math.log2(pressure + 1.0)))
            if counts is not None and counts.valid():
                outgoing = int(connection.execute(_COUNTS_OUTGOING).fetchone()[0])
                self.count_round_reads += 1
            else:
                outgoing = int(connection.execute(
                    "SELECT COUNT(*) FROM activation AS a CROSS JOIN edges AS e ON e.source_id=a.node_id "
                    "WHERE ABS(a.value)>1e-12"
                ).fetchone()[0])
            self._require(65536 + 256 * (self.active_count + outgoing), "recurrent settling disk round")
            if pending is not None:
                reader, stopped, floor_outgoing = pending
                pending = None
                # Keep the first literal count and the real Stop/resource
                # boundary. A large but inactive graph cannot justify a
                # separately paid sidecar, and no write is underway yet.
                if outgoing >= floor_outgoing:
                    counts = self._try_count_reader(reader, stopped)
                else:
                    self._retire_count_reader()
            connection.execute("DELETE FROM drives")
            # Edge ordinal retains the exact source topology's order. SQLite
            # performs the sum on disk; no all-frontier Python dict is formed.
            connection.execute(
                "INSERT INTO drives SELECT e.target_id,SUM(a.value*e.level) "
                "FROM activation AS a CROSS JOIN edges AS e ON e.source_id=a.node_id "
                "WHERE ABS(a.value)>1e-12 GROUP BY e.target_id"
            )
            if counts is not None and counts.valid():
                self.inhibitory_signals = int(connection.execute(_COUNTS_INHIBITORY).fetchone()[0])
                self.count_round_reads += 1
            else:
                self.inhibitory_signals = int(connection.execute(
                    "SELECT COUNT(*) FROM activation AS a CROSS JOIN edges AS e ON e.source_id=a.node_id "
                    "WHERE ABS(a.value)>1e-12 AND a.value*e.level<0"
                ).fetchone()[0])
            connection.execute("DELETE FROM settled")
            connection.execute(
                "INSERT INTO settled "
                "SELECT c.node_id,MAX(-1.0,MIN(1.0,COALESCE(s.value,0.0)"
                "+0.52*COALESCE(d.value,0.0)/MAX(1,COALESCE(i.count,0)))) "
                "FROM (SELECT node_id FROM admitted UNION SELECT node_id FROM seeds "
                "UNION SELECT node_id FROM drives) AS c "
                "LEFT JOIN seeds AS s ON s.node_id=c.node_id "
                "LEFT JOIN drives AS d ON d.node_id=c.node_id "
                "LEFT JOIN incoming AS i ON i.node_id=c.node_id "
                "WHERE EXISTS(SELECT 1 FROM admitted AS old WHERE old.node_id=c.node_id) "
                "OR ABS(MAX(-1.0,MIN(1.0,COALESCE(s.value,0.0)"
                "+0.52*COALESCE(d.value,0.0)/MAX(1,COALESCE(i.count,0)))))>=?", (floor,),
            )
            self.convergence_delta = float(connection.execute(
                "SELECT COALESCE(MAX(ABS(COALESCE(s.value,0)-COALESCE(a.value,0))),0) "
                "FROM (SELECT node_id FROM settled UNION SELECT node_id FROM activation) AS c "
                "LEFT JOIN settled AS s ON s.node_id=c.node_id "
                "LEFT JOIN activation AS a ON a.node_id=c.node_id"
            ).fetchone()[0])
            connection.execute("INSERT OR IGNORE INTO admitted SELECT node_id FROM settled")
            connection.execute("DELETE FROM activation")
            connection.execute("INSERT INTO activation SELECT * FROM settled")
            self.active_count = int(connection.execute("SELECT COUNT(*) FROM activation").fetchone()[0])
            connection.commit()
            self.rounds += 1
            if self.convergence_delta <= max(1e-7, floor * 0.001):
                break
        self.suppressed_seeds = int(connection.execute(
            "SELECT COUNT(*) FROM seeds AS s LEFT JOIN activation AS a ON a.node_id=s.node_id "
            "WHERE s.value>=? AND COALESCE(a.value,0)<?", (adaptive_floor, adaptive_floor),
        ).fetchone()[0])

    def iter_activation(self, *, positive_only: bool = False) -> Iterator[tuple[str, float]]:
        condition = "WHERE value>0" if positive_only else ""
        for identifier, value in self._connection.execute(
            "SELECT node_id,value FROM activation %s ORDER BY value DESC,node_id" % condition
        ):
            yield identifier, float(value)

    def activation(self, identifier: str) -> float:
        row = self._connection.execute("SELECT value FROM activation WHERE node_id=?", (identifier,)).fetchone()
        return float(row[0]) if row else 0.0

    def append_recalled(self, record: dict[str, Any]) -> None:
        encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self._require(4096 + 4 * len(encoded), "recurrent recalled metadata page")
        self._connection.execute("INSERT INTO recalled VALUES(?,?,?)",
                                (self.recalled_count, record["assembly_id"], encoded))
        self.recalled_count += 1

    def recalled(self) -> "PagedRecalledAssemblies":
        self._connection.commit()
        return PagedRecalledAssemblies(self)

    def close(self) -> None:
        if self.closed:
            return
        if self._count_settling:
            raise RuntimeError("cannot close the frontier during an active count-reader operation")
        if self._file_owner is not None:
            self._file_owner.close(); self.closed = True; return
        if not self._connection_closed:
            self._connection.close()
            self._connection_closed = True
        self._retire_count_reader()
        self._temporary.cleanup()
        self.closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_COUNTS_OBSERVED_CODE = (PagedRecurrentState.settle.__code__, PagedRecurrentState._settle_with_count_reader.__code__,
    PagedRecurrentState._try_count_reader.__code__,
    PagedRecurrentState._settle_ordinary.__code__,
    _OrdinaryCountReader.open.__code__, _OrdinaryCountReader.valid.__code__, _OrdinaryCountReader._quiet.__code__)


class PagedRecalledAssemblies(Sequence[dict[str, Any]]):
    """Unbounded addressable result with bounded per-record decoding."""

    def __init__(self, state: PagedRecurrentState) -> None:
        self.state = state
        self._reader_pin = state._file_owner.pin() if state._file_owner is not None else None

    def __len__(self) -> int:
        return self.state.recalled_count

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self._reader_pin is not None:
            for position in range(len(self)): yield self[position]
            return
        for (encoded,) in self.state.connection.execute("SELECT payload FROM recalled ORDER BY position"):
            yield json.loads(encoded)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if self._reader_pin is not None:
                positions = range(start, stop, step)
                if not positions: return []
                first, last = min(positions[0], positions[-1]), max(positions[0], positions[-1])
                amount = self.state.connection.execute("SELECT COALESCE(SUM(LENGTH(payload)),0),COUNT(*) FROM recalled WHERE position BETWEEN ? AND ? AND (position-?)%?=0", (first, last, positions[0], abs(step))).fetchone()
                with self.state._file_owner.temporary(8192 + amount[0] * 8 + amount[1] * 1024,
                        "Ultra explicit recalled slice", reader_pin=self._reader_pin):
                    return [self[position] for position in positions]
            result = []
            for position in range(start, stop, step):
                result.append(self[position])
            return result
        if type(index) is not int:
            raise TypeError("recalled position must be an integer")
        position = index + len(self) if index < 0 else index
        if self._reader_pin is not None:
            if self._reader_pin.closed: raise RuntimeError("owned recalled reader is closed")
            amount = self.state.connection.execute("SELECT LENGTH(payload) FROM recalled WHERE position=?", (position,)).fetchone()
            if amount is None: raise IndexError("recalled position is out of range")
            with self.state._file_owner.temporary(4096 + amount[0] * 8, "Ultra recalled record decode", reader_pin=self._reader_pin):
                return json.loads(self.state.connection.execute("SELECT payload FROM recalled WHERE position=?", (position,)).fetchone()[0])
        row = self.state.connection.execute("SELECT payload FROM recalled WHERE position=?", (position,)).fetchone()
        if row is None:
            raise IndexError("recalled position is out of range")
        return json.loads(row[0])

    def close(self):
        if self._reader_pin is not None: self._reader_pin.release()
    def __del__(self):
        try: self.close()
        except Exception: pass
