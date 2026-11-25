"""Owned optional integer counters over one committed ordinary recall graph.

This sidecar never owns an edge, floating-point drive, or learned state. It is
populated on a separate read-only source handle and published only when the
actual graph, its revisions, and the original backing are still current.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import sys
import stat
import tempfile
import threading
import weakref

from .offload import NeuralStateResourcePause, ResourcePolicy
from .shared_resource_ledger import SharedAllocationLease


_PAGE_BYTES = 4096
_FILE_OVERHEAD = 64 * 1024
_MAX_FILE_BYTES = 8 * 1024 * 1024
_SOURCE_KEY_BYTES = 512
_CACHE_KIB = 64
_BUILD_RAM = 512 * 1024
_IDLE_READER_RAM = 256 * 1024
_SQLITE_CONNECT = sqlite3.connect
_SQLITE_CONNECTION = sqlite3.Connection
_RESERVE_RAM = ResourcePolicy.reserve_ram
_RESERVE_SPILL = ResourcePolicy.reserve_spill
_REQUIRE_DISK = ResourcePolicy.require_disk
_ARM64_HOST = sys.platform == "darwin" and os.uname().machine == "arm64"
AUTO_OUTGOING_FLOOR = 2048
_GROUP_SQL = (
    "SELECT source_id,SUM(level>0),SUM(level<0),COUNT(*) "
    "FROM raw_edges INDEXED BY graph_edge_source WHERE eligible=1 "
    "GROUP BY source_id ORDER BY source_id"
)


def ordinary_counts_runtime_ready():
    """Only the closed worker's measured macOS CPU/SQLite release profile."""
    # Ordinary source/library hosts may have installed arbitrary audit hooks;
    # Python provides no read-only way to enumerate them. Do not assume a
    # plain Python process is the app's controlled frozen environment.
    return (getattr(sys, "frozen", False) is True and _ARM64_HOST and sys.implementation.name == "cpython"
        and sys.version_info[:3] == (3, 11, 9) and sqlite3.sqlite_version_info == (3, 46, 0))


def native_ordinary_recall_policy(index):
    disk = getattr(index, "_disk_reserve", None)
    policy = getattr(disk, "__self__", None)
    return policy if type(policy) is ResourcePolicy and getattr(disk, "__func__", None) is _REQUIRE_DISK else None


def automatic_ordinary_recall_policy(index, graph, frontier, cancelled):
    from .paged_recall_graph import PagedRecallGraph
    from .trusted_backend_extensions import ordinary_native_observers_qualified

    # Unknown callback semantics may depend on the original number of Stop
    # polls. Never add count-build calls to such a request. The first ordinary
    # round will also check its actual outgoing count and run original admission
    # before creating or attaching optional data.
    if (cancelled is not None or type(graph) is not PagedRecallGraph or graph._file_owner is not None
            or graph._connection_exposed or frontier._connection_exposed
            or not ordinary_counts_runtime_ready() or not ordinary_native_observers_qualified()
            or not (8000 <= graph.eligible_edges <= 24576 and 256 <= frontier.seed_count <= 1024)):
        return None
    return native_ordinary_recall_policy(index)


class _Unavailable(Exception):
    pass


class OrdinaryRecallSourceCountsCleanupError(RuntimeError):
    """The exact failed scratch owner remains retryable."""

    def __init__(self, owner, *, operation_error=None, cleanup_error=None):
        self.retirement_owner = owner
        self.operation_error = operation_error
        self.cleanup_error = cleanup_error
        super().__init__("ordinary recall source counts retain their original cleanup owner")


def _stamp(path, *, directory=False):
    info = path.lstat()
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise _Unavailable("ordinary recall scratch directory is not an owned directory")
        return info.st_dev, info.st_ino
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise _Unavailable("ordinary recall scratch backing must be an unaliased regular file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _graph_stamp(graph):
    from .paged_recall_graph import PagedRecallGraph

    if (type(graph) is not PagedRecallGraph or graph.closed or graph.invalid
            or graph._file_owner is not None or getattr(graph, "_connection_native", None) is not True
            or getattr(graph, "_connection_exposed", None) is not False
            or type(graph._connection) is not _SQLITE_CONNECTION or graph._connection.in_transaction):
        return None
    synapses, neurons = graph.applied_synapse_revision, graph.applied_neuron_revision
    epoch = getattr(graph, "_counts_epoch", None)
    eligible, inhibitory = graph.eligible_edges, graph.inhibitory_edges
    if (any(type(value) is not int or value < 0 for value in (epoch, synapses, neurons, eligible, inhibitory))
            or type(graph.queued_synapse_revision) is not int or type(graph.queued_neuron_revision) is not int
            or synapses != graph.queued_synapse_revision or neurons != graph.queued_neuron_revision
            or not 0 <= inhibitory <= eligible or eligible == 0):
        return None
    path = graph.path.absolute()
    return (path, _stamp(path), epoch, synapses, neurons, eligible, inhibitory)


def _ordinary_policy_matches(policy, device):
    if (type(policy) is not ResourcePolicy or sqlite3.connect is not _SQLITE_CONNECT
            or sqlite3.Connection is not _SQLITE_CONNECTION
            or getattr(policy.reserve_ram, "__func__", None) is not _RESERVE_RAM
            or getattr(policy.reserve_spill, "__func__", None) is not _RESERVE_SPILL):
        return False
    if policy.device_resources is not None:
        from .device_resources import DeviceResourceManager

        manager = policy.device_resources
        if (type(manager) is not DeviceResourceManager or manager.policy is not policy
                or type(manager.settings) is not dict or manager.settings.get("allowStorageSpill") is not True):
            return False
    # The native spill admission checks the policy's actual probe volume.
    # Do not allocate the optional file on some other attached drive.
    probe = policy.probe_path.absolute()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return probe.stat().st_dev == device


class OrdinaryRecallSourceCounts:
    """One immutable backing. Consumers must detach before owner retirement."""

    reader_cache_kib = _CACHE_KIB
    reader_reserve_bytes = _IDLE_READER_RAM

    def __init__(self, graph, policy, source_stamp):
        self.policy, self._graph, self._source_stamp = policy, weakref.ref(graph), source_stamp
        self._thread = threading.current_thread()
        self.path = self._directory = None
        self._directory_identity = self._inode = self._published = None
        self._disk = self._ram = self._source = self._writer = self._descriptor = None
        self._unlink_attempted = self._unlinked = self._rmdir_attempted = self._directory_removed = False
        self._retiring = self._closed = False

    def _source_current(self, graph):
        return (self._graph is not None and graph is self._graph() and threading.current_thread() is self._thread
                and _graph_stamp(graph) == self._source_stamp)

    def valid(self, graph):
        if self._closed or self._retiring or self._published is None:
            return False
        try:
            return (self._source_current(graph) and _stamp(self.path) == self._published
                    and _stamp(self._directory, directory=True) == self._directory_identity
                    and _ordinary_policy_matches(self.policy, self._source_stamp[1][0]))
        except InterruptedError:
            raise
        except (OSError, _Unavailable):
            return False

    def _close_builder(self):
        if self._source is not None:
            self._source.close()
            self._source = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None
        if self._ram is not None:
            self._ram.release()
            self._ram = None

    def close(self):
        if self._closed:
            return
        self._retiring = True
        try:
            if threading.current_thread() is not self._thread:
                raise RuntimeError("ordinary recall counts must retire on their actual source thread")
            self._close_builder()
            if self._directory is not None and not self._directory_removed:
                try:
                    directory = _stamp(self._directory, directory=True)
                except FileNotFoundError:
                    if not self._rmdir_attempted:
                        raise
                else:
                    if directory != self._directory_identity:
                        raise _Unavailable("ordinary recall scratch directory was replaced")
                    if self._inode is not None and not self._unlinked:
                        try:
                            current = _stamp(self.path)
                        except FileNotFoundError:
                            if not self._unlink_attempted:
                                raise
                        else:
                            if current[:2] != self._inode:
                                raise _Unavailable("ordinary recall scratch file was replaced")
                            self._unlink_attempted = True
                            self.path.unlink()
                        self._unlinked = True
                    # Never recursively remove unknown SQLite side files or
                    # adopt anything after a failed exclusive open.
                    self._rmdir_attempted = True
                    self._directory.rmdir()
                self._directory_removed = True
            if self._disk is not None:
                native = self._disk._lease
                if type(native) is not SharedAllocationLease:
                    raise RuntimeError("ordinary recall lost its actual spill acknowledgement owner")
                if self._inode is not None:
                    self._disk.backing_closed()
                elif self.path is None:
                    self._disk.release()
                elif not self._disk.release_unopened_spill(self.path):
                    raise RuntimeError("ordinary recall unopened spill release did not acknowledge")
                # The native close can return without releasing an entry
                # (e.g. while a drive disappears). Never drop custody merely
                # because the call returned normally or our name is gone.
                with native.ledger._transaction() as db:
                    if db.execute("SELECT 1 FROM leases WHERE token=?", (native.token,)).fetchone() is not None:
                        raise RuntimeError("ordinary recall count backing still awaits its spill acknowledgement")
                self._disk = None
        except BaseException as error:
            raise OrdinaryRecallSourceCountsCleanupError(self, cleanup_error=error) from error
        self._closed = True
        self._graph = None

    def _build(self, stopped):
        source_path, _identity, _epoch, _s, _n, eligible, inhibitory = self._source_stamp
        limit = min(_MAX_FILE_BYTES, max(_FILE_OVERHEAD, eligible * 256 + _FILE_OVERHEAD))
        pages = (limit + _PAGE_BYTES - 1) // _PAGE_BYTES
        budget = pages * _PAGE_BYTES + _FILE_OVERHEAD

        def check():
            if stopped is not None and stopped():
                raise InterruptedError("ordinary recall source-count build stopped")

        def require_source():
            if not self._source_current(self._graph()):
                raise _Unavailable("ordinary recall graph changed during counter admission")

        check()
        self._ram = self.policy.reserve_ram(_BUILD_RAM, "ordinary recall source-count build RAM")
        self._disk = self.policy.reserve_spill(budget, "ordinary recall source-count backing")
        check(); require_source()
        self._directory = Path(tempfile.mkdtemp(prefix=".source-counts-", dir=source_path.parent))
        self._directory_identity = _stamp(self._directory, directory=True)
        self.path = self._directory / "counts.sqlite3"
        self._disk.bind_path(self.path)
        check(); require_source()
        self._descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        info = os.fstat(self._descriptor)
        self._inode = info.st_dev, info.st_ino
        if _stamp(self.path)[:2] != self._inode:
            raise _Unavailable("ordinary recall source-count backing changed after its exclusive open")
        # SQLite owns its own descriptor, no direct writes through the
        # creation descriptor. Close the latter up front for Windows.
        os.close(self._descriptor)
        self._descriptor = None
        self._source = sqlite3.connect(source_path.as_uri() + "?mode=ro", uri=True, timeout=0)
        self._writer = sqlite3.connect(self.path, timeout=0)
        if (type(self._source) is not _SQLITE_CONNECTION or type(self._writer) is not _SQLITE_CONNECTION
                or _stamp(self.path)[:2] != self._inode):
            raise _Unavailable("ordinary recall counters require exact native SQLite handles")
        progress_error = None

        def progress():
            nonlocal progress_error
            try:
                check()
                return 0
            except BaseException as error:
                progress_error = error
                return 1

        if stopped is not None:
            self._source.set_progress_handler(progress, 4096)
            self._writer.set_progress_handler(progress, 4096)
        try:
            self._source.execute("PRAGMA query_only=ON")
            for connection in (self._source, self._writer):
                connection.execute("PRAGMA cache_size=-%d" % _CACHE_KIB)
                connection.execute("PRAGMA mmap_size=0")
                connection.execute("PRAGMA temp_store=MEMORY")
            # No second SQLite file/cache/sorter is allowed to grow under
            # the single backing allowance. The source index streams groups.
            plan = self._source.execute("EXPLAIN QUERY PLAN " + _GROUP_SQL).fetchmany(4)
            if (len(plan) != 1 or "USING INDEX graph_edge_source" not in plan[0][3]
                    or "TEMP" in plan[0][3].upper()):
                raise _Unavailable("ordinary recall counter source does not use the bounded source index")
            self._source.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 64 * 1024)
            self._writer.execute("PRAGMA page_size=%d" % _PAGE_BYTES)
            if (self._writer.execute("PRAGMA journal_mode=OFF").fetchone() != ("off",)
                    or self._writer.execute("PRAGMA page_size").fetchone() != (_PAGE_BYTES,)
                    or self._writer.execute("PRAGMA max_page_count=%d" % pages).fetchone() != (pages,)):
                raise _Unavailable("ordinary recall counters could not bind the hard SQLite page cap")
            self._writer.execute("PRAGMA synchronous=OFF")
            self._writer.execute("CREATE TABLE exact_outgoing(source_id TEXT PRIMARY KEY,"
                "positive INTEGER NOT NULL, negative INTEGER NOT NULL) WITHOUT ROWID")
            self._ram.mark_allocated(_BUILD_RAM)
            total, negative_total = 0, 0
            for name, positive, negative, count in self._source.execute(_GROUP_SQL):
                check()
                if (type(name) is not str or len(name.encode("utf-8")) > _SOURCE_KEY_BYTES
                        or type(positive) is not int or type(negative) is not int or type(count) is not int
                        or positive < 0 or negative < 0 or count <= 0 or positive + negative != count):
                    raise _Unavailable("ordinary recall counter row is outside its verified bounds")
                total += count
                negative_total += negative
                self._writer.execute("INSERT INTO exact_outgoing VALUES(?,?,?)", (name, positive, negative))
            if (total, negative_total) != (eligible, inhibitory):
                raise _Unavailable("ordinary recall per-source counts differ from the committed graph totals")
            check(); require_source()
            self._writer.commit()
        except sqlite3.Error:
            if progress_error is not None:
                raise progress_error
            raise
        self._close_builder()
        check(); require_source()
        stamp = _stamp(self.path)
        info = self.path.lstat()
        allocated = int(info.st_blocks) * 512 if hasattr(info, "st_blocks") else info.st_size
        if stamp[:2] != self._inode or info.st_size > pages * _PAGE_BYTES or allocated > budget:
            raise _Unavailable("ordinary recall source-count backing exceeded its original promise")
        self._disk.commit(path=self.path, actual_allocated_bytes=allocated, retain_open_backing=True)
        check(); require_source()
        if _stamp(self.path) != stamp or _stamp(self._directory, directory=True) != self._directory_identity:
            raise _Unavailable("ordinary recall source-count backing changed during publication")
        self._published = stamp


def build_ordinary_source_counts(graph, policy, *, stopped=None):
    """Build a bounded optional sidecar; never mutate, replace or adopt a graph."""
    if stopped is not None and not callable(stopped):
        raise TypeError("ordinary recall source-count cancellation must be callable")
    try:
        stamp = _graph_stamp(graph)
        if stamp is None or not _ordinary_policy_matches(policy, stamp[1][0]):
            return None
    except InterruptedError:
        raise
    except (OSError, _Unavailable):
        return None
    owner = OrdinaryRecallSourceCounts(graph, policy, stamp)
    try:
        owner._build(stopped)
        return owner
    except BaseException as error:
        try:
            owner.close()
        except OrdinaryRecallSourceCountsCleanupError as cleanup:
            if isinstance(error, InterruptedError):
                if getattr(error, "cleanup_error", None) is None:
                    error.cleanup_error = cleanup
                if getattr(error, "retirement_owner", None) is None:
                    error.retirement_owner = owner
                error.cleanup_retirement_owner = owner
                raise error from None
            raise OrdinaryRecallSourceCountsCleanupError(owner,
                operation_error=error, cleanup_error=cleanup) from error
        if isinstance(error, InterruptedError):
            raise
        if isinstance(error, (_Unavailable, OSError, sqlite3.Error, NeuralStateResourcePause)):
            return None
        raise
