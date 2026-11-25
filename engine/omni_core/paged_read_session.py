"""Admitted operation-local SQLite keepers for native READ-ONLY traversals.

No corpus-sized mirror or long frozen transaction is introduced. Existing
per-operation transactions become read savepoints; generation/revision checks
still see later commits. Primary connected learning transactions take priority.
"""
from __future__ import annotations

from contextvars import ContextVar
from contextlib import contextmanager
from collections import OrderedDict
import errno
from pathlib import Path
import os
import sqlite3
import threading
import time
from types import SimpleNamespace
import weakref

from .acceleration import acceleration_enabled
from .connected_transaction import _ConnectionLease


_READ = ContextVar('omni_native_paged_read_session', default=None)
_ACTIVITY_READ = ContextVar('omni_ephemeral_activity_file_read_session', default=None)
_CACHE_BYTES = 256 * 1024
_CONNECTION_ENVELOPE_BYTES = _CACHE_BYTES + 64 * 1024
_ACTIVITY_FILE_SLOTS = 2
_ACTIVITY_FILE_METADATA_BYTES = 32 * 1024


def activity_file_identity(info):
    """Descriptor identity only, NEVER a checksum or SQLite authentication."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _key(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('native read keeper cannot follow a database symbolic link')
    return str(path.resolve())


def _identity(path):
    info = Path(path).stat()
    return info.st_dev, info.st_ino


def keeper_eligible_stores(stores):
    """Automatic retention requires escrow or an explicitly unmanaged store.

    A boolean-only custom row guard cannot hold a cache RAM lease. Such CLI
    stores retain their original unkept reads rather than being forced to
    allocate an extra cache or fail a previously valid tiny row budget.
    """
    if not acceleration_enabled():
        return []
    result = []
    for store in stores:
        if store is None or not hasattr(store, 'path'):
            continue
        bound = getattr(getattr(store, '_disk_reserve', None), '__self__', None)
        if callable(getattr(bound, 'reserve_ram', None)) or getattr(store, '_memory_reserve', None) is None:
            result.append(store)
    return result


class _ReadLease(_ConnectionLease):
    def __init__(self, owner, participant):
        self.owner = owner
        super().__init__(participant)

    def execute(self, statement, parameters=()):
        self.owner.check(self._participant.key)
        normalized = statement.strip().rstrip(';').upper()
        if normalized.startswith(('BEGIN IMMEDIATE', 'BEGIN EXCLUSIVE', 'PRAGMA WAL_CHECKPOINT')) \
                or normalized.startswith('PRAGMA QUERY_ONLY') and ('=' in normalized or '(' in normalized):
            raise RuntimeError('write/checkpoint control is forbidden in a native read-only traversal')
        return super().execute(statement, parameters)

    def executemany(self, statement, parameters):
        self.owner.check(self._participant.key)
        return super().executemany(statement, parameters)


class ReadSession:
    def __init__(self, stores, *, cancelled=None, activity_pagers=()):
        self.owners = {}
        for store in stores:
            if store is None or not hasattr(store, 'path'):
                continue
            key = _key(store.path)
            bound = getattr(getattr(store, '_disk_reserve', None), '__self__', None)
            policy = bound if callable(getattr(bound, 'reserve_ram', None)) else None
            if key not in self.owners:
                self.owners[key] = (policy, getattr(store, '_memory_reserve', None))
        self.cancelled, self.connections, self.leases = cancelled, {}, []
        self.token, self.parent = None, None
        self.next_pressure, self.checks = 0., 0
        self.opened_connections = 0
        self.activity_pagers = {id(pager): pager for pager in activity_pagers}
        if len(self.activity_pagers) > 1:
            raise ValueError('one activity operation retains descriptors for one exact pager')
        self._activity_files = OrderedDict()
        self._activity_lease, self._activity_token, self._activity_thread = None, None, None
        self._activity_disabled, self._activity_active = False, False
        self._retirement_next = None
        self._retirement_pending = False
        self.opened_activity_files, self.reused_activity_files = 0, 0

    def __enter__(self):
        if self.activity_pagers and (self._activity_active or self._activity_files or self._retirement_pending):
            raise RuntimeError('activity read operation cannot reenter or revive retained descriptors')
        parent = _READ.get()
        self.parent = parent
        if parent is not None:
            if not set(self.owners) <= set(parent.owners):
                raise ValueError('nested native read keeper addresses a different owner set')
            self._begin_activity()
            return parent
        if self.owners or not self.activity_pagers:
            self.token = _READ.set(self)
        # A raw-only attention window must not interpose itself on unrelated
        # SQLite reads/callbacks. Existing parent SQL ownership is unchanged.
        try:
            self._begin_activity()
        except BaseException:
            if self.token is not None:
                _READ.reset(self.token); self.token = None
            raise
        return self

    def _begin_activity(self):
        if self.activity_pagers:
            if self._activity_active or self._activity_files:
                raise RuntimeError('activity read operation cannot reenter or revive retained descriptors')
            self._activity_thread = threading.get_ident()
            self._activity_active = True
            try:
                self._activity_token = _ACTIVITY_READ.set(self)
            except BaseException:
                self._activity_active, self._activity_thread = False, None
                raise

    def _activity_allowed(self, pager):
        return (self._activity_active and self._activity_thread == threading.get_ident()
            and _ACTIVITY_READ.get() is self and self.activity_pagers.get(id(pager)) is pager
            and not self._activity_disabled)

    def _admit_activity_metadata(self, pager):
        if self._activity_lease is not None:
            return True
        policy = getattr(pager, 'resource_policy', None)
        reserve = getattr(policy, 'reserve_ram', None)
        if policy is None:
            return True  # Explicitly unmanaged CLI/component page owner.
        if not callable(reserve):
            self._activity_disabled = True
            return False
        from .offload import NeuralStateResourcePause
        try:
            lease = reserve(_ACTIVITY_FILE_METADATA_BYTES, 'two operation-local activity file descriptors')
        except NeuralStateResourcePause:
            self._activity_disabled = True
            return False  # Optional metadata never tightens a valid tile budget.
        if not callable(getattr(lease, 'release', None)):
            self._activity_disabled = True
            return False
        self._activity_lease = lease
        return True

    @contextmanager
    def activity_file(self, pager, page, binding, opener):
        """Two raw descriptors only; the pager still verifies ALL byte proofs.

        No buffer, Tensor, raw fact, digest shortcut or cross-operation state
        is retained. A borrowed descriptor is never evicted or shared with a
        reentrant read; that read uses its original independent open instead.
        """
        if not self._activity_allowed(pager) or not self._admit_activity_metadata(pager):
            with ordinary_activity_file(opener, binding) as entry:
                yield entry
            return
        key = id(pager), id(page)
        entry = self._activity_files.get(key)
        if entry is not None and entry.borrowed:
            with ordinary_activity_file(opener, binding) as nested:
                yield nested
            return
        if entry is None:
            if len(self._activity_files) >= _ACTIVITY_FILE_SLOTS:
                available = next((item for item, value in self._activity_files.items() if not value.borrowed), None)
                if available is None:
                    with ordinary_activity_file(opener, binding) as nested:
                        yield nested
                    return
                self._retire_activity_file(available, self._activity_files[available])
                del self._activity_files[available]
            entry = SimpleNamespace(handle=None, descriptor=None, descriptor_retired=False,
                binding=binding, identity=None, borrowed=0, retained=False)
            self._activity_files[key] = entry
            try:
                # Existing page ownership, not a second data allocation. A
                # sequence may retire while this FD lives: disk quota remains
                # charged until the descriptor closes and this ref releases.
                pager.retain_page(page.identifier)
                entry.retained = True
                def acquired(descriptor):
                    # Own the raw FD before either fstat or FileIO creation
                    # can fail. The wrapper never owns/automatically closes it.
                    entry.descriptor = descriptor
                    entry.identity = activity_file_identity(os.fstat(descriptor))
                entry.handle = opener(retained=True, acquired=acquired)
            except BaseException as operation_error:
                try:
                    self._retire_activity_file(key, entry)
                    del self._activity_files[key]
                except BaseException as cleanup_error:
                    from .working_attention_paging import WorkingAttentionCancelled
                    if not isinstance(operation_error, (InterruptedError, WorkingAttentionCancelled)):
                        error = RuntimeError('operation-local activity read cleanup awaits retirement')
                        error.retirement_owner, error.operation_error = self, operation_error
                        raise error from cleanup_error
                    # Keep the open's original Stop so __exit__ can hand the
                    # unreturned, still-paid descriptor to its actual pager.
                    try:
                        operation_error.cleanup_error, operation_error.retirement_owner = cleanup_error, self
                    except BaseException:
                        pass
                raise
            self.opened_activity_files += 1
        else:
            if entry.binding != binding:
                raise ValueError('working activity source changed during its read operation')
            if entry.handle is None or entry.handle.closed or not entry.retained:
                raise RuntimeError('activity descriptor is awaiting retirement, not readable')
            self._activity_files.move_to_end(key)
            self.reused_activity_files += 1
        entry.borrowed += 1
        try:
            yield entry
        finally:
            entry.borrowed -= 1

    def _retire_activity_file(self, key, entry):
        if entry.descriptor is not None and not entry.descriptor_retired:
            try:
                current = os.fstat(entry.descriptor)
            except OSError as error:
                if error.errno != errno.EBADF:
                    raise
                entry.descriptor_retired = True
            else:
                # Contents may have been corrupted (already rejected by the
                # pager). Cleanup closes only the original inode, never a
                # foreign FD reused after ambiguous close/EINTR. Unknown
                # identity keeps its page ref and metadata in explicit custody.
                if entry.identity is None or (current.st_dev, current.st_ino) != entry.identity[:2]:
                    raise ValueError('activity read refuses closing a reused foreign descriptor')
                os.close(entry.descriptor)
                entry.descriptor_retired = True
        if entry.handle is not None:
            # Cached FileIO has closefd=False. Even a successfully closed FD
            # number later reused by the OS cannot be closed by its finalizer.
            entry.handle.close()
        if entry.retained:
            self.activity_pagers[key[0]].release_page(entry.binding[0])
            entry.retained = False

    def close_activity_files(self):
        """Close before crediting metadata; failed cleanup stays reachable."""
        failure = None
        for key, entry in tuple(self._activity_files.items()):
            try:
                if entry.borrowed:
                    raise RuntimeError('cannot close an in-flight activity read descriptor')
                self._retire_activity_file(key, entry)
                del self._activity_files[key]
            except BaseException as error:
                failure = error
        if not self._activity_files and self._activity_lease is not None:
            try:
                self._activity_lease.release()
                self._activity_lease = None
            except BaseException as error:
                failure = error
        if failure is not None:
            error = RuntimeError('operation-local activity read cleanup awaits retirement')
            error.retirement_owner = self
            raise error from failure

    @contextmanager
    def activate(self):
        """Keep caches between generator reads without leaking caller scope."""
        if self.activity_pagers:
            # Raw activity is ONE entered operation, never a retained generator
            # cache or a source of authority between caller yields.
            with self as active:
                yield active
            return
        parent = _READ.get()
        if parent is not None:
            if not set(self.owners) <= set(parent.owners):
                raise ValueError('nested native read keeper addresses a different owner set')
            yield parent
            return
        token = _READ.set(self)
        try:
            yield self
        finally:
            _READ.reset(token)

    def check(self, key):
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError('native paged read traversal cancelled')
        item = self.connections.get(key)
        if item is not None and _identity(key) != item.identity:
            raise ValueError('native paged database was replaced during read traversal')
        self.checks += 1
        now = time.monotonic()
        if now >= self.next_pressure or self.checks >= 256:
            policy = self.owners[key][0]
            if policy is not None:
                policy.check_active_pressure('native paged read traversal')
            self.next_pressure, self.checks = now + .25, 0

    def borrow(self, key):
        if key not in self.owners:
            return None
        self.check(key)
        item = self.connections.get(key)
        return self._lease(item) if item is not None else None

    def enlist(self, key, connection):
        if key not in self.owners:
            return connection
        self.check(key)
        if key in self.connections:
            connection.close()
            return self._lease(self.connections[key])
        policy, reserve = self.owners[key]
        allocation = None
        try:
            if policy is not None:
                allocation = policy.reserve_ram(_CONNECTION_ENVELOPE_BYTES, 'native read keeper cache')
            elif reserve is not None and reserve(_CONNECTION_ENVELOPE_BYTES, 'native read keeper cache') is False:
                from .offload import NeuralStateResourcePause
                raise NeuralStateResourcePause('native read keeper cache awaits RAM admission',
                    {'paused': True, 'recoverable': True, 'requiredBytes': _CONNECTION_ENVELOPE_BYTES})
            connection.execute('PRAGMA cache_size=-256')
            connection.execute('PRAGMA mmap_size=0')
            connection.execute('PRAGMA query_only=ON')
            def read_authority(action, first, second, _database, _source):
                if action in {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
                        sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH}:
                    return sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_TRANSACTION and str(first).upper() == 'BEGIN':
                    return sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_PRAGMA and (str(first).lower() == 'wal_checkpoint'
                        or str(first).lower() in {'query_only', 'writable_schema', 'journal_mode', 'locking_mode',
                            'mmap_size', 'temp_store', 'synchronous', 'cache_size', 'busy_timeout'} and second is not None):
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            connection.set_authorizer(read_authority)
            item = SimpleNamespace(connection=connection, serial=0, abort_only=False,
                leases=weakref.WeakSet(), identity=_identity(key), key=key)
            self.connections[key] = item
            if allocation is not None:
                self.leases.append(allocation)
            self.opened_connections += 1
            return self._lease(item)
        except BaseException:
            connection.close()
            if allocation is not None:
                allocation.release()
            raise

    def _lease(self, item):
        return _ReadLease(self, item)

    def __exit__(self, _kind, operation_error, _traceback):
        if self._activity_token is not None:
            _ACTIVITY_READ.reset(self._activity_token)
            self._activity_token = None
        self._activity_active = False
        if self.token is not None:
            _READ.reset(self.token)
            self.token = None
        try:
            try:
                self.close_activity_files()
            finally:
                if self.parent is None:
                    self._close_connections()
        except BaseException as cleanup:
            if not isinstance(operation_error, InterruptedError):
                if not self.activity_pagers:
                    raise
                from .working_attention_paging import WorkingAttentionCancelled, WorkingAttentionPager
                if not isinstance(operation_error, WorkingAttentionCancelled):
                    raise
                # The generation controller can consume this Stop. Keep its
                # refused raw-only reader on the exact original single pager.
                if (not self.owners and len(self.activity_pagers) == 1
                        and (self._activity_files or self._activity_lease is not None)):
                    pager = next(iter(self.activity_pagers.values()))
                    if type(pager) is WorkingAttentionPager:
                        pager._defer_activity_reader(self)
            # Keep the active Stop and the real owner for stopped cleanup.
            try:
                operation_error.cleanup_error, operation_error.retirement_owner = cleanup, self
            except BaseException: pass
        return False

    def _close_connections(self):
        try:
            for key, item in tuple(self.connections.items()):
                for lease in list(item.leases):
                    lease.close()
                if item.connection.in_transaction:
                    item.connection.rollback()
                item.connection.close()
                del self.connections[key]
            # The original admission covered every enlisted SQLite cache.
            # Unknown close custody must not return any of that escrow.
            settled = 0
            try:
                for allocation in self.leases:
                    allocation.release()
                    settled += 1
            finally:
                if settled: del self.leases[:settled]
        except BaseException as error:
            try: error.retirement_owner = self
            except BaseException: pass
            raise


@contextmanager
def ordinary_activity_file(opener, binding):
    """Original independent read handle; no retained metadata reservation."""
    handle = opener()
    try:
        yield SimpleNamespace(handle=handle, binding=binding,
            identity=activity_file_identity(os.fstat(handle.fileno())), borrowed=1)
    finally:
        handle.close()


@contextmanager
def activity_page_file(pager, page, binding, opener):
    current = _ACTIVITY_READ.get()
    if type(current) is ReadSession:
        with current.activity_file(pager, page, binding, opener) as entry:
            yield entry
    else:
        with ordinary_activity_file(opener, binding) as entry:
            yield entry


def borrow_read_connection(path):
    current = _READ.get()
    return current.borrow(_key(path)) if current is not None else None


def enlist_read_connection(path, connection):
    current = _READ.get()
    return current.enlist(_key(path), connection) if current is not None else connection


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
