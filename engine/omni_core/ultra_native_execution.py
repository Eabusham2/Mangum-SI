"""Owned execution leases for an explicitly constructed Ultra native domain.

Leases cover compute, never suspended generators, network waits or retained
page/cursor lifetimes. A binding is an immutable topology identity; retaining
one does not prevent growth. Reuse must validate it inside a new read lease.
This gate deliberately has no read-to-write upgrade or callback inheritance of
a topology publication capability.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import threading


class UltraExecutionError(RuntimeError):
    """The requested operation cannot run in this domain execution phase."""


class UltraExecutionRecoveryRequired(UltraExecutionError):
    def __init__(self, owner):
        self.recovery_owner, self.recoverable, self.paused = owner, True, True
        super().__init__("Ultra execution is paused until its retained all-neural learning recovery is completed")


@dataclass(frozen=True)
class UltraExecutionBinding:
    domain_identity: object
    topology_revision: int


@dataclass(frozen=True)
class UltraExecutionReceipt:
    binding: UltraExecutionBinding
    kind: str
    exclusive: bool


class UltraExecutionGate:
    """Writer-fair, owner-scoped read/compute/slow/topology boundary."""

    def __init__(self, domain):
        self.domain = domain
        self._identity = object()
        self._condition = threading.Condition(threading.RLock())
        self._readers = {}
        self._writer_thread = None
        self._writer_stack = []
        self._writer_receipts = []
        self._waiting_writers = 0
        self._recovery_owner = None
        self._recovery_kind = None

    def _open(self, *, allow_closing=False, recovery_owner=None):
        lifetime = self.domain.lifetime
        if lifetime._closed or (lifetime._closing and not allow_closing):
            raise UltraExecutionError("Ultra execution lifetime is closed or closing")
        if self._recovery_owner is not None and not allow_closing and self._recovery_owner is not recovery_owner:
            raise UltraExecutionRecoveryRequired(self._recovery_owner)

    def binding(self):
        with self._condition:
            self._open()
            return UltraExecutionBinding(self._identity, self.domain._mutation_revision)

    def validate(self, binding):
        if type(binding) is not UltraExecutionBinding:
            raise UltraExecutionError("Ultra cursor needs its exact owned execution binding")
        with self._condition:
            self._open()
            if binding.domain_identity is not self._identity:
                raise UltraExecutionError("Ultra execution binding belongs to another domain")
            if binding.topology_revision != self.domain._mutation_revision:
                raise UltraExecutionError("Ultra topology changed; explicitly rebind or rebase the retained cursor before reuse")
            return binding

    def status(self):
        with self._condition:
            return {"activeReadLeases": sum(self._readers.values()),
                "readerThreads": len(self._readers), "waitingWriters": self._waiting_writers,
                "exclusiveKind": self._writer_stack[-1] if self._writer_stack else None,
                "exclusiveDepth": len(self._writer_stack), "topologyRevision": self.domain._mutation_revision,
                "recoveryRequired": self._recovery_owner is not None}

    def block_recovery(self, owner):
        with self._condition:
            if self._writer_thread != threading.get_ident() or not self._writer_stack or self._writer_stack[-1] not in ("learning", "restore"):
                raise UltraExecutionError("only the actual held learning/restore writer can retain a recovery block")
            if self._recovery_owner is not None and self._recovery_owner is not owner:
                raise UltraExecutionError("another all-neural recovery already owns this execution block")
            self._recovery_owner = owner
            self._recovery_kind = self._writer_stack[-1]

    def clear_recovery(self, owner):
        with self._condition:
            if self._recovery_owner is None: return
            if self._recovery_owner is not owner:
                raise UltraExecutionError("foreign owner cannot clear an Ultra execution recovery block")
            if not self.domain.lifetime._closed and (self._writer_thread != threading.get_ident() or not self._writer_stack or self._writer_stack[-1] != self._recovery_kind):
                raise UltraExecutionError("recovery block clearing requires the actual recovery writer")
            self._recovery_owner = None
            self._recovery_kind = None
            self._condition.notify_all()

    def retain_source_recovery(self, owner, dependency):
        """A real enclosing slow writer retains its failed inner journal."""
        with self._condition:
            if (self._writer_thread != threading.get_ident() or not self._writer_stack
                    or self._writer_stack[-1] not in ("slow", "restore")
                    or self._recovery_owner is not dependency):
                raise UltraExecutionError("source recovery custody needs its actual enclosing slow/restore writer and exact dependency")
            self._recovery_owner, self._recovery_kind = owner, "restore"

    @contextmanager
    def recovery_write(self, owner):
        with self._condition:
            if owner is None or self._recovery_owner is not owner:
                raise UltraExecutionError("recovery resume needs the exact retained all-neural owner")
            kind = self._recovery_kind
        with self.exclusive(kind, _recovery_owner=owner) as receipt:
            yield receipt

    def owns(self, kind):
        with self._condition:
            return self._writer_thread == threading.get_ident() and bool(self._writer_stack) and self._writer_stack[-1] == kind

    def validate_receipt(self, receipt, kind):
        with self._condition:
            if (self._writer_thread != threading.get_ident() or not self._writer_receipts
                    or self._writer_receipts[-1] is not receipt or self._writer_stack[-1] != kind):
                raise UltraExecutionError("Ultra internal snapshot needs the exact active execution receipt")
            return receipt

    @contextmanager
    def read(self, *, kind="forward"):
        if type(kind) is not str or not kind:
            raise TypeError("Ultra execution read kind must be a nonempty string")
        thread = threading.get_ident()
        with self._condition:
            self._open()
            if self._writer_thread == thread:
                if self._writer_stack[-1] not in ("learning", "slow"):
                    raise UltraExecutionError("Ultra topology/restore callbacks cannot start compute")
            else:
                # Existing readers may nest while a writer waits; blocking
                # their recursive compute would deadlock that same reader.
                while self._writer_thread is not None or (self._waiting_writers and thread not in self._readers):
                    self._condition.wait()
                    self._open()
            self._readers[thread] = self._readers.get(thread, 0) + 1
            try: receipt = UltraExecutionReceipt(self.binding(), kind, False)
            except BaseException:
                count = self._readers[thread] - 1
                if count: self._readers[thread] = count
                else: del self._readers[thread]
                self._condition.notify_all()
                raise
        try:
            yield receipt
        finally:
            with self._condition:
                count = self._readers[thread] - 1
                if count: self._readers[thread] = count
                else: del self._readers[thread]
                self._condition.notify_all()

    @contextmanager
    def exclusive(self, kind, *, cancelled=None, _recovery_owner=None):
        if kind not in ("learning", "slow", "snapshot", "topology", "restore", "close"):
            raise ValueError("Ultra execution write kind is unsupported")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("Ultra execution cancellation must be callable")
        thread, waiting, acquired, claimed = threading.get_ident(), False, False, False
        try:
            if cancelled is not None and cancelled():
                raise InterruptedError("Ultra exclusive execution was cancelled before admission")
            with self._condition:
                if _recovery_owner is not None and (kind != self._recovery_kind or self._recovery_owner is not _recovery_owner):
                    raise UltraExecutionError("recovery bypass requires its exact retained learning owner")
                self._open(allow_closing=kind == "close", recovery_owner=_recovery_owner)
                if thread in self._readers:
                    raise UltraExecutionError("Ultra read-to-write execution upgrades are unsupported; defer mutation to a safe boundary")
                if self._writer_thread == thread:
                    # Only a real outer slow transaction may run separate
                    # complete updates or a between-step topology/restore.
                    if self._writer_stack != ["slow"] or kind in ("slow", "close"):
                        raise UltraExecutionError("Ultra exclusive execution is not reentrant at this compute boundary")
                else:
                    self._waiting_writers += 1; waiting = True
                    while self._writer_thread is not None or self._readers:
                        self._condition.wait(0.05 if cancelled is not None else None)
                        self._open(allow_closing=kind == "close", recovery_owner=_recovery_owner)
                        if cancelled is not None:
                            # No publication token is held during user code.
                            self._condition.release()
                            try:
                                if cancelled(): raise InterruptedError("Ultra exclusive execution was cancelled while waiting")
                            finally: self._condition.acquire()
                    self._open(allow_closing=kind == "close", recovery_owner=_recovery_owner)
                    self._waiting_writers -= 1; waiting = False
                    self._writer_thread = thread; claimed = True
                try:
                    # A retrying close may own an already-closing lifetime;
                    # no other operation may acquire that binding.
                    binding = UltraExecutionBinding(self._identity, self.domain._mutation_revision)
                    receipt = UltraExecutionReceipt(binding, kind, True)
                    self._writer_stack.append(kind)
                    try: self._writer_receipts.append(receipt)
                    except BaseException:
                        self._writer_stack.pop()
                        raise
                    acquired = True
                except BaseException:
                    if claimed: self._writer_thread = None
                    raise
            yield receipt
        finally:
            with self._condition:
                if waiting:
                    self._waiting_writers -= 1
                if acquired:
                    if self._writer_thread != thread or self._writer_stack[-1] != kind:
                        raise UltraExecutionError("Ultra exclusive execution lease ended out of order")
                    self._writer_stack.pop()
                    self._writer_receipts.pop()
                    if not self._writer_stack: self._writer_thread = None
                self._condition.notify_all()


__all__ = ["UltraExecutionGate", "UltraExecutionBinding", "UltraExecutionReceipt", "UltraExecutionError", "UltraExecutionRecoveryRequired"]
