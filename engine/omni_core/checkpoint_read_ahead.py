"""Bounded positional read-ahead for an already held checkpoint file.

Adapted from TensorFold's checkpoint_read_ahead design: one owned reader and
scratch buffer, reads at known byte coordinates, and a joined lifetime. The
caller still verifies every ordered byte and publishes the only checkpoint
receipt. A finished buffer is usable only on the same current file identity;
otherwise the original sequential read owns the result or error.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import hashlib
import os
import stat
import sys
import threading
from types import MethodType

from .acceleration import acceleration_enabled
from .shared_resource_ledger import SharedAllocationLease, SharedQuotaPause, SharedResourceLedger


_MIB = 1024 * 1024
_THREAD_ALLOWANCE = 8 * _MIB
_APPLE_ARM64 = sys.platform == "darwin" and os.uname().machine == "arm64"
_QUALIFIED_RUNTIME = _APPLE_ARM64 and sys.implementation.name == "cpython" and sys.version_info[:3] == (3, 11, 9)
_ONE_PREADV = getattr(os, "preadv", None)
_NO_PROFILE, _NO_TRACE = sys.getprofile, sys.gettrace
_DUP, _CLOSE = os.dup, os.close
_FSTAT, _SEEK = os.fstat, os.lseek
_SHA256 = hashlib.sha256
_LEDGER_RESERVE = SharedResourceLedger.reserve
_LEDGER_RESERVE_CODE = _LEDGER_RESERVE.__code__


def _identity(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _Reader:
    def __init__(self, store, descriptor, size, chunk, stack_binding):
        self.store, self.size, self.chunk = store, size, chunk
        # Reserve ownership slots before issuing a grant, FD, thread or job.
        self.descriptor = None
        self.parent = descriptor
        self.lease = self.executor = self.future = self.scratch = self.request = None
        self.loaded = None
        self.next_slot = 0
        self.stack_binding = stack_binding
        self.used_identity = None
        self.stopping = threading.Event()
        self.disabled, self.active = False, True

    def start(self):
        self.scratch = (bytearray(_MIB), bytearray(_MIB))
        self.descriptor = _DUP(self.parent)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omni-checkpoint-ahead")

    def _read_next(self, start, count, slot):
        if self.stopping.is_set():
            return False
        before = _FSTAT(self.descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size != self.size:
            return False
        contents = remaining = memoryview(self.scratch[slot])[:count]
        try:
            while remaining and not self.stopping.is_set():
                received = _ONE_PREADV(self.descriptor, (remaining,), start)
                if received <= 0:
                    return None
                start += received
                remaining = remaining[received:]
            if remaining:
                return None
            # The page checksum is independent of the issuer's ordered
            # whole-blob checksum. Prepare it while the previous page is
            # folded into that original authoritative whole-blob digest.
            digests = tuple(_SHA256(contents[offset:offset + self.chunk]).hexdigest()
                for offset in range(0, count, self.chunk))
            stamp = _identity(before)
            return (stamp, digests) if _identity(_FSTAT(self.descriptor)) == stamp else None
        except (OSError, ValueError):
            return None

    def take(self, start, count):
        if self.disabled or not _quiet():
            return None
        try:
            if self.loaded is None or start >= self.loaded[0] + self.loaded[1]:
                if self.future is None or self.request[0] != start:
                    return None
                receipt = self.future.result()
                if not receipt:
                    self.disabled = True
                    return None
                self.loaded = (*self.request, *receipt)
                self.future = self.request = None
            first, size, slot, identity, digests = self.loaded
            offset = start - first
            if (offset < 0 or offset % self.chunk or count != min(self.chunk, size - offset)
                    or _identity(_FSTAT(self.parent)) != identity
                    or self.used_identity is not None and self.used_identity != identity):
                self.disabled = True
                return None
            # The positional worker never advances the issuer's descriptor.
            # Bring the original sequential position to exactly where a
            # successful literal read would have left it (including EOF).
            _SEEK(self.parent, start + count, os.SEEK_SET)
        except InterruptedError:
            raise
        except (OSError, ValueError):
            self.disabled = True
            return None
        self.used_identity = identity
        # The next offer uses the other slot while the verifier hashes this
        # one. A view never escapes the verifier or becomes an authority.
        return memoryview(self.scratch[slot])[offset:offset + count], digests[offset // self.chunk]

    def unchanged(self):
        return self.used_identity is None or _identity(_FSTAT(self.parent)) == self.used_identity

    def offer(self, start):
        if self.loaded is not None:
            start = max(start, self.loaded[0] + self.loaded[1])
        if self.disabled or start >= self.size:
            return
        # The literal consumer never waits for warming before it needs bytes.
        if self.future is not None:
            if self.request[0] == start:
                return
            if not self.future.done():
                return
            try:
                if not self.future.result():
                    self.disabled = True
                    return
            except (OSError, ValueError):
                self.disabled = True
                return
        if not _quiet():
            self.disabled = True
            return
        if not self.executor._threads:
            from .cooperative_projection import _cpu_row_worker_binding
            if _cpu_row_worker_binding() != self.stack_binding:
                self.disabled = True
                return
        try:
            count = min(_MIB, self.size - start)
            self.request = start, count, self.next_slot
            self.future = self.executor.submit(self._read_next, *self.request)
            self.next_slot ^= 1
        except (RuntimeError, OSError, MemoryError):
            # submit can enqueue before thread creation fails. The owning
            # shutdown below, not just a returned Future, settles that case.
            self.disabled = True

    def close(self):
        if self.active:
            raise RuntimeError("checkpoint read-ahead still belongs to the live verifier")
        self.stopping.set()
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = self.future = None
        if self.descriptor is not None:
            _CLOSE(self.descriptor)
            self.descriptor = None
        self.scratch = None
        if self.lease is not None:
            self.lease.release()
            self.lease = None


def _quiet():
    from .trusted_backend_extensions import ordinary_native_observers_qualified

    return (getattr(sys, "frozen", False) is True and _QUALIFIED_RUNTIME
        and _ONE_PREADV is not None and os.preadv is _ONE_PREADV and os.dup is _DUP and os.close is _CLOSE
        and os.fstat is _FSTAT and os.lseek is _SEEK
        and hashlib.sha256 is _SHA256
        and sys.getprofile is _NO_PROFILE and sys.gettrace is _NO_TRACE
        and _NO_PROFILE() is None and _NO_TRACE() is None
        and getattr(sys, "monitoring", None) is None and not gc.callbacks
        and threading.getprofile() is None and threading.gettrace() is None
        and ordinary_native_observers_qualified())


@contextmanager
def checkpoint_read_ahead(store, descriptor, size, chunk, *, permitted, verified_source=None):
    if not permitted or not acceleration_enabled() or not _quiet():
        yield None
        return
    composed = verified_source is not None
    if composed:
        # Do not add optional I/O to a custom proof adapter. The real typed
        # proof still prepares and records the caller's original descriptor.
        module = sys.modules.get(__package__ + ".ultra_verified_store_source")
        if (type(verified_source) is not getattr(module, "UltraVerifiedStoreSource", None)
                or vars(verified_source).get("store") is not store):
            yield None
            return
    from .offload import ResourcePolicy, _optional_prefix_ladder_reserve
    from .cooperative_projection import _cpu_row_worker_binding
    from .ultra_host_resources import UltraHostResources
    from .ultra_source_initialization import _SOURCE

    reserve = store.reserve
    origin, function = getattr(reserve, "__self__", None), getattr(reserve, "__func__", None)
    if type(origin) is ResourcePolicy and function is ResourcePolicy.reserve_ram:
        policy = origin
    elif (type(origin) is UltraHostResources and function is UltraHostResources.reserve_ram
            and type(origin.policy) is ResourcePolicy and _SOURCE.get() is None
            and getattr(origin.policy.reserve_ram, "__func__", None) is ResourcePolicy.reserve_ram):
        policy = origin.policy
    else:
        yield None
        return
    if composed and type(origin) is UltraHostResources and (origin._closed or origin._closing):
        yield None
        return
    protected = composed or getattr(store, "_issued_prefix_read_geometry", None) is not None
    # A failed acknowledgement remains with this actual Store; no new
    # workers can enter until the exact old owner is settled.
    pending = getattr(store, "_checkpoint_read_ahead_pending", None)
    if pending is not None:
        if pending.active:
            yield None
            return
        pending.close()
        store._checkpoint_read_ahead_pending = None
    acquire = reserve
    if protected:
        # Signed and composed loads must not reclaim unrelated state for an
        # optional reader. Outside source initialization the original host
        # delegates RAM acquisition to this same native policy.
        from .jsonl_span_runtime import matches
        ledger = policy._shared_ledger_instance
        held = getattr(ledger, "reserve", None)
        if (type(ledger) is not SharedResourceLedger or type(held) is not MethodType
                or held.__self__ is not ledger or held.__func__ is not _LEDGER_RESERVE
                or not matches(_LEDGER_RESERVE, id(_LEDGER_RESERVE_CODE))):
            yield None
            return
        acquire = _optional_prefix_ladder_reserve(policy, policy.reserve_ram if composed else reserve)
        if acquire is None:
            yield None
            return
    stack = _cpu_row_worker_binding()
    if stack is None:
        yield None
        return
    reader = _Reader(store, descriptor, size, chunk, stack)
    store._checkpoint_read_ahead_pending = reader
    operation = None
    try:
        label = "Ultra checkpoint positional read-ahead"
        amount = max(_THREAD_ALLOWANCE, stack[0]) + 2 * _MIB + 65536
        try:
            reader.lease = acquire(amount, label)
        except BaseException as error:
            if not _known_refusal_or_recover(reader, error, policy, amount, label, protected=protected):
                raise
        if reader.lease is not None and _quiet():
            try:
                reader.start()
            except (OSError, RuntimeError, MemoryError):
                reader.disabled = True
        else:
            reader.disabled = True
        yield None if reader.disabled else reader
    except BaseException as error:
        operation = error
        raise
    finally:
        reader.active = False
        try:
            reader.close()
        except BaseException as cleanup:
            if not isinstance(operation, InterruptedError):
                raise
            operation.checkpoint_read_ahead_cleanup_error = cleanup
            operation.retirement_owner = reader
            raise operation from cleanup
        store._checkpoint_read_ahead_pending = None


def _known_refusal_or_recover(reader, error, policy, amount, label, *, protected):
    """Do not offer an ordinary retry after an unknown grant outcome."""
    from .offload import NeuralStateResourcePause, ResourcePolicy, _PolicyResourceLease

    tb = error.__traceback__
    _, code_id = ResourcePolicy._ram_reservation_definition
    ledger = policy._shared_ledger_instance
    while tb is not None:
        frame = tb.tb_frame
        if id(frame.f_code) == code_id and frame.f_locals.get("self") is policy:
            values = frame.f_locals
            if (values.get("estimated_bytes") != amount or values.get("operation") != label
                    or values.get("_optional_coalesced") is not protected):
                return False
            raw, wrapped = values.get("lease"), values.get("result")
            if type(raw) is SharedAllocationLease and raw.ledger is ledger and raw.kind == "ram":
                reader.lease = raw
                if type(wrapped) is _PolicyResourceLease:
                    wrapped._lease = raw
                    reader.lease = wrapped
                return False
            status = values.get("status")
            if ("result" not in values and type(error) is NeuralStateResourcePause and error.__cause__ is None
                    and type(status) is dict and status == error.status and status.get("memoryPressure") is True):
                return True
            break
        tb = tb.tb_next
    if tb is None or type(ledger) is not SharedResourceLedger:
        return False
    cause = error.__cause__
    quota = type(error) is NeuralStateResourcePause and type(cause) is SharedQuotaPause
    trace = cause.__traceback__ if quota else tb.tb_next
    while trace is not None:
        frame = trace.tb_frame
        if frame.f_code is _LEDGER_RESERVE_CODE:
            values = frame.f_locals
            raw, token = values.get("lease"), values.get("token")
            if (values.get("self") is ledger and values.get("owner") == policy.shared_resource_owner_id
                    and values.get("kind") == "ram" and values.get("byte_count") == amount
                    and type(raw) is SharedAllocationLease and raw.ledger is ledger and raw.kind == "ram"
                    and type(token) is str and len(token) == 32 and raw.token == token):
                # Own the original token before a proof query or cleanup can fail.
                reader.lease = raw
                if quota and protected:
                    with ledger._transaction() as db:
                        absent = db.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone() is None
                    if absent:
                        reader.lease = None
                        return True
                return False
        trace = trace.tb_next
    return False
