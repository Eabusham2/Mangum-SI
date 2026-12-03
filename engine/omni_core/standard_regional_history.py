"""Owned causal regional history, independent of disposable attention/KV.

Only this brain's existing StandardRegionalRevisiting is used. Window rebasing
does not replay admitted source positions; changed cues can reinterpret the
last frontier from its retained predecessor. Private trials publish one root
pointer only after their actual source still validates.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import re
import threading
import weakref

import torch

from .standard_regional import (StandardRegionalRevisiting, StandardRegionalStateImage,
    StandardRegionalCleanupError)
from .standard_regional_eligibility import (StandardRegionalContribution, validate_contribution,
    contribution_values, copy_contribution)
from .accelerator_storage import OPTIONAL_STORAGE_BACKENDS


FORMAT = "omni-standard-regional-history"
VERSION = 3


def _sha(value): return hashlib.sha256(value).hexdigest()


def _tensor_sha(value, *, reader=None):
    if reader is not None: return reader.digest(value)
    if value is None: return _sha(b"no-regional-cue")
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
        raise ValueError("Standard source identity needs its bounded admitted device-read adapter")
    digest = hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode())
    def tiles(part):
        if part.ndim > 1:
            for index in range(part.shape[0]): yield from tiles(part[index])
        else:
            row = part.reshape(1) if part.ndim == 0 else part
            for start in range(0, row.numel(), 1024): yield row[start:start + 1024]
    for row in tiles(value):
        # A one-element strided view is considered contiguous by Torch but
        # dtype reinterpretation still requires unit stride. Own this bounded
        # identity tile explicitly; no neural arithmetic is moved to the CPU.
        digest.update(row.detach().clone(memory_format=torch.contiguous_format).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class StandardRegionalSource:
    """One actual token window plus absolute source positions, never text replay."""
    def __init__(self, runtime, window, *, generated_length, window_start=0, exact_count=0,
            exact_proof=None, cue=None, internal_cycle=0):
        if (type(runtime) is not StandardRegionalRevisiting or not isinstance(window, torch.Tensor) or window.ndim != 2 or window.shape[0] < 1
                or window.shape[1] < 1 or window.dtype != torch.long
                or window.device.type not in {"cpu", "mps", "cuda"} | OPTIONAL_STORAGE_BACKENDS
                or any(type(value) is not int or value < 0 for value in (generated_length, window_start, exact_count, internal_cycle))
                or window_start >= generated_length or window.shape[1] != generated_length - window_start + exact_count):
            raise ValueError("Standard regional source has another exact token frontier")
        binding = None
        if exact_count:
            names = ("snapshotSha256", "encodingSha256", "contextRevision")
            if (type(exact_proof) is not dict or any(type(exact_proof.get(name)) is not str
                    or len(exact_proof[name]) != 64 or any(c not in "0123456789abcdef" for c in exact_proof[name]) for name in names)):
                raise ValueError("Standard exact side lane needs its actual source proof")
            binding = _sha(json.dumps([exact_proof[name] for name in names], separators=(",", ":")).encode())
        elif exact_proof is not None:
            raise ValueError("Standard regional source has a proof without exact source values")
        if cue is not None and (not isinstance(cue, torch.Tensor) or cue.device != window.device
                or cue.ndim not in (1, 2) or cue.shape[-1] != runtime.width
                or cue.ndim == 2 and cue.shape[0] not in (1, window.shape[0])):
            raise ValueError("Standard original regional cue has another actual source geometry")
        self._custody, self._closed, self.runtime = None, False, runtime
        cue_bytes = 0 if cue is None else cue.numel() * cue.element_size() if isinstance(cue, torch.Tensor) else 0
        from .standard_regional_tensor_read import standard_source_read_fence
        originals = (window,) if cue is None else (window, cue)
        try:
            with runtime._operation("actual-regional-source-admission"), standard_source_read_fence(originals):
                # The runtime retains its own64KiB validation scratch promise.
                # Hash strided originals in <=1024-element tiles before any
                # resource callback can alter even this first source admission.
                before = runtime.source_digest(window), runtime.source_digest(cue)
                self._custody = runtime._acquire(65536 + window.shape[1] * (1024 + window.shape[0] * 16) + cue_bytes * 2,
                    "Standard bounded original regional source identities")
                if before != (runtime.source_digest(window), runtime.source_digest(cue)):
                    self.close()
                    raise ValueError("Standard original regional source changed during admission")
            self.window, self.cue = window, cue
            self.generated_length, self.window_start, self.exact_count = generated_length, window_start, exact_count
            self.internal_cycle, self.exact_binding = internal_cycle, binding
            with standard_source_read_fence(originals):
                self.keys = tuple(("exact:%s:%d" % (binding, column)) if column < exact_count
                    else "text:%d" % (window_start + column - exact_count) for column in range(window.shape[1]))
                self.records = tuple(zip(self.keys, runtime._source_reader.column_digests(window)))
                self.cue_sha = runtime.source_digest(cue)
                self.window_sha = before[0]
                if self.window_sha != runtime.source_digest(window) or self.cue_sha != before[1]:
                    raise ValueError("Standard original regional source changed during column admission")
                self._seal = (id(window), self.generated_length, self.window_start, self.exact_count,
                    self.internal_cycle, self.exact_binding, self.keys, self.records, self.cue_sha, self.window_sha)
        except BaseException as error:
            # A failed retirement in the original byte-mismatch branch is
            # already queued on this runtime. Do not immediately retry it.
            try:
                if self._custody not in runtime._retired: self.close()
            except BaseException as cleanup:
                from .working_attention_paging import WorkingAttentionCancelled
                if not isinstance(error, (InterruptedError, WorkingAttentionCancelled)):
                    cleanup.operation_error = error
                    raise
                error.cleanup_error, error.cleanup_retirement_owner = cleanup, runtime
            finally:
                if self._custody in runtime._retired:
                    # Only the runtime may retry the exact unacknowledged
                    # lease, even when this failed source is finalized.
                    self._custody, self._closed = None, True
            raise
    def validate(self):
        from .standard_regional_tensor_read import standard_source_read_fence
        current = (id(self.window), self.generated_length, self.window_start, self.exact_count,
            self.internal_cycle, self.exact_binding, self.keys, self.records, self.cue_sha, self.window_sha)
        originals = (self.window,) if self.cue is None else (self.window, self.cue)
        with standard_source_read_fence(originals):
            if (self._closed or current != self._seal or self.runtime.source_digest(self.cue) != self.cue_sha
                    or self.runtime.source_digest(self.window) != self.window_sha):
                raise ValueError("Standard regional source changed before its private transition was admitted")
    def close(self):
        if self._closed: return
        reader = getattr(self, "_block_reader", None)
        if reader is not None and reader() is not None:
            raise RuntimeError("cannot retire a Standard source borrowed by active prefill blocks")
        if self._custody is not None: self._custody.close(); self._custody = None
        self._closed = True
    def fork(self):
        """Same immutable source values, independent admitted metadata custody."""
        self.validate()
        result = object.__new__(StandardRegionalSource)
        result._custody, result._closed, result.runtime = None, False, self.runtime
        cue_bytes = 0 if self.cue is None else self.cue.numel() * self.cue.element_size()
        try:
            with self.runtime._operation("original-regional-source-fork"):
                result._custody = self.runtime._acquire(65536 + self.window.shape[1] * (1024 + self.window.shape[0] * 16)
                    + cue_bytes * 2, "Standard independent original source identity fork")
            self.validate()
            for name in ("window", "cue", "generated_length", "window_start", "exact_count", "internal_cycle", "exact_binding",
                    "keys", "records", "cue_sha", "window_sha", "_seal"):
                setattr(result, name, getattr(self, name))
            return result
        except BaseException: result.close(); raise
    def __del__(self):
        try: self.close()
        except BaseException: pass


class _HistoryRoot:
    def __init__(self, *, state, predecessor, readout, source_frontier, exact_binding,
            records, cue_sha, cycle, revision, custody, contribution):
        self.state, self.predecessor, self.readout = state, predecessor, readout
        self.source_frontier, self.exact_binding = source_frontier, exact_binding
        self.records = tuple((key, digest) for key, digest in records)
        self.cue_sha, self.cycle, self.revision, self.custody = cue_sha, cycle, revision, custody
        self.contribution = contribution
    def close(self):
        if self.contribution is not None: self.contribution.close(); self.contribution = None
        if self.predecessor is not None: self.predecessor.close(); self.predecessor = None
        if self.state is not None: self.state.close(); self.state = None
        self.readout = None
        self.custody.close()


def _root_record(root):
    return None if root is None else {"state": root.state.record(), "predecessor": root.predecessor.record(),
        "readout": root.readout, "sourceFrontier": root.source_frontier,
        "exactBinding": root.exact_binding, "records": [list(item) for item in root.records],
        "cueSha256": root.cue_sha, "cycle": root.cycle, "revision": root.revision,
        "contribution": root.contribution.record()}


def _root_values(root):
    if root is None: return ()
    return tuple(part[name] for part in (root["state"], root["predecessor"])
        for name in ("activity", "recentInput", "branches") if part[name] is not None) + (root["readout"],) + contribution_values(root["contribution"])


class _PrivateWork:
    """Exact temporary frontier custody survives every cleanup failure."""
    def __init__(self, custody): self.states, self.custody = [], custody
    def own(self, state): self.states.append(state); return state
    def retire(self, state):
        state.close()
        self.states.remove(state)
    def adopt(self, state): self.states.remove(state); return state
    def close(self):
        failed, failure = [], None
        for state in reversed(self.states):
            try: state.close()
            except BaseException as error: failed.append(state); failure = failure or error
        self.states = list(reversed(failed))
        if self.custody is not None:
            try: self.custody.close(); self.custody = None
            except BaseException as error: failure = failure or error
        if failure is not None: raise failure


class StandardRegionalTrial:
    def __init__(self, owner, original, candidate, source, signature):
        self.owner, self.original, self.candidate, self.source = owner, original, candidate, source
        self.signature = signature
        self.committed, self.closed = False, False
    @property
    def readout(self):
        if self.closed or self.candidate is None: raise RuntimeError("Standard regional trial is closed")
        return self.candidate.readout
    def commit(self):
        with self.owner._operation("publish-regional-source"):
            if self.closed or self.committed or self.owner._root is not self.original:
                raise RuntimeError("Standard regional trial lost its exact publication predecessor")
            self.source.validate()
            if self.owner.runtime.generation_signature() != self.signature:
                raise RuntimeError("Standard regional learned authority changed before source publication")
            candidate = self.candidate
            self.owner._root, self.candidate = candidate, None
            self.committed, self.closed = True, True
            if self.original is not None: self.owner._retire(self.original, committed=True)
    def close(self):
        if self.closed: return
        if self.candidate is not None:
            self.owner._retire(self.candidate, committed=False)
            self.candidate = None
        self.closed = True
    def __del__(self):
        try: self.close()
        except BaseException: pass


class _RegionalBlockContinuation:
    """Same-thread private state; one completed block per advance, no effects."""

    def __init__(self, history, source, chunks, *, resumable):
        from .generation_invocation import current_generation_invocation
        if type(source) is not StandardRegionalSource or source.runtime is not history.runtime or source._closed:
            raise ValueError("Standard prefill blocks need their live original source")
        reader = getattr(source, "_block_reader", None)
        if reader is not None and reader() is not None:
            raise RuntimeError("Standard prefill source already has an active block reader")
        self._thread, self._frame = threading.get_ident(), current_generation_invocation()
        self._source, self._busy = source, False
        self._steps = history._trial_block_steps(source, chunks, revalidate=resumable)
        if resumable:
            source._block_reader = weakref.ref(self)

    def _require_owner(self, *, resume):
        from .generation_invocation import current_generation_invocation
        if (self._busy or threading.get_ident() != self._thread
                or resume and current_generation_invocation() is not self._frame):
            raise RuntimeError("Standard prefill blocks crossed their active owner")

    def _retired(self):
        reader = getattr(self._source, "_block_reader", None)
        if reader is not None and reader() is self:
            del self._source._block_reader
        self._steps = self._source = self._frame = None

    def advance(self):
        """Consume one original block or return the final uncommitted trial."""
        self._require_owner(resume=True)
        if self._steps is None:
            raise RuntimeError("Standard prefill block continuation is retired")
        if torch.is_grad_enabled():
            raise RuntimeError("Standard private source history is inference-only")
        self._busy = True
        try:
            return next(self._steps)
        except StopIteration as complete:
            self._retired()
            if type(complete.value) is not StandardRegionalTrial:
                raise RuntimeError("Standard prefill blocks did not produce their exact trial")
            return complete.value
        except BaseException:
            self._retired()
            raise
        finally:
            self._busy = False

    def cancel(self, stop):
        """Roll back only this private frontier and propagate the exact Stop."""
        from .working_attention_paging import WorkingAttentionCancelled
        if not isinstance(stop, (InterruptedError, WorkingAttentionCancelled)):
            raise TypeError("Standard prefill cancellation requires the original Stop")
        self._require_owner(resume=True)
        if self._steps is None:
            raise RuntimeError("Standard prefill block continuation is retired")
        self._busy = True
        try:
            self._steps.throw(stop)
        except StandardRegionalCleanupError as cleanup:
            if getattr(cleanup, "operation_error", None) is not stop: raise
            stop.cleanup_error, stop.cleanup_retirement_owner = cleanup, cleanup.retirement_owner
            raise stop from cleanup
        finally:
            self._retired()
            self._busy = False

    def close(self):
        if self._steps is None: return
        self._require_owner(resume=False)
        self._busy = True
        try: self._steps.close()
        finally:
            self._retired()
            self._busy = False

    def __reduce__(self): raise TypeError("Standard prefill blocks are invocation-local")


class StandardRegionalHistory:
    """One invocation-private history; forks share learned owners, not activity."""
    @property
    def _root(self):
        binding = self.__dict__.get("_connected_root_binding")
        if binding is not None:
            from .standard_connected_runtime import connected_history_root
            return connected_history_root(self, binding)
        return self.__dict__["_root"]
    @_root.setter
    def _root(self, value):
        if self.__dict__.get("_connected_root_binding") is not None:
            raise RuntimeError("a connected leaf cannot independently publish an accepted root")
        self.__dict__["_root"] = value
    def __init__(self, runtime, *, best_pick=False):
        if type(runtime) is not StandardRegionalRevisiting:
            raise ValueError("Standard history needs its actual registered native16 regional owner")
        self.runtime, self._root, self._retired, self._retired_work = runtime, None, [], []
        if type(best_pick) is not bool: raise ValueError("Standard history needs its exact Best Pick mode")
        self.best_pick = best_pick
        self._lock, self._phase, self._closed = threading.RLock(), None, False
    @contextmanager
    def _operation(self, name):
        with self._lock:
            if self._phase is not None or self._closed:
                raise RuntimeError("Standard regional history is closed or recursively entered")
            self._phase = name
            try: yield
            finally: self._phase = None
    def _retire(self, root, *, committed):
        try: root.close()
        except BaseException as error:
            if root not in self._retired: self._retired.append(root)
            failure = StandardRegionalCleanupError(self, committed=committed)
            raise failure from error
    @property
    def source_frontier(self): return 0 if self._root is None else self._root.source_frontier
    @property
    def transition_frontier(self): return 0 if self._root is None else self._root.state.position
    def _root_custody(self, source, batch, element_bytes):
        # Source identities and a current readout are bounded by the actual
        # selected context, never accumulated once for every historical token.
        count = len(source.records)
        with self.runtime._operation("regional-history-admission"):
            return self.runtime._acquire(65536 + count * 1024 + batch * self.runtime.width * element_bytes,
                "Standard exact regional source frontier and readout")
    def trial(self, source, hidden, *, context=None):
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or
                tuple(hidden.shape[:2]) != tuple(source.window.shape)):
            raise ValueError("Standard regional hidden has another actual source geometry")
        return self.trial_chunks(source, ((0, hidden, context),))
    def trial_chunks(self, source, chunks):
        """Consume actual bounded prefill chunks, retaining only chosen steps.

        A rebuilt KV prefix may be streamed again, but already admitted source
        positions are not new regional inputs. Incremental work may omit that
        leading prefix only when every required new/reinterpreted position is
        present exactly once. No whole hidden-window master is constructed.
        """
        work = _RegionalBlockContinuation(self, source, chunks, resumable=False)
        try:
            while True:
                value = work.advance()
                if type(value) is StandardRegionalTrial: return value
        finally:
            work.close()

    def begin_trial_blocks(self, source, chunks):
        """Retain the original per-block consumer without publishing a candidate."""
        return _RegionalBlockContinuation(self, source, chunks, resumable=True)

    def _trial_block_steps(self, source, chunks, *, revalidate):
        with self._operation("private-regional-source"):
            if torch.is_grad_enabled():
                raise RuntimeError("Standard private source history is inference-only")
            if type(source) is not StandardRegionalSource or source.runtime is not self.runtime:
                raise ValueError("Standard regional work needs an exact actual source window")
            source.validate()
            signature = self.runtime.generation_signature()
            original = self._root
            if original is not None:
                if source.generated_length < original.source_frontier:
                    raise ValueError("Standard regional source frontier cannot rewind its accepted history")
                prior = dict(original.records)
                if any(key in prior and prior[key] != digest for key, digest in source.records):
                    raise ValueError("Standard regional retained source values changed")
                if source.internal_cycle < original.cycle or source.internal_cycle > original.cycle + 1:
                    raise ValueError("Standard internal regional time cannot skip/repeat requested cycles")
            old_frontier = 0 if original is None else original.source_frontier
            columns = [column for column, key in enumerate(source.keys)
                if key.startswith("text:") and int(key.split(":")[1]) >= old_frontier
                or key.startswith("exact:") and (original is None or source.exact_binding != original.exact_binding)]
            text_new = source.generated_length - old_frontier
            if sum(source.keys[column].startswith("text:") for column in columns) != text_new:
                raise ValueError("Standard cannot invent already-evicted unseen source history")
            # New exact evidence needs a current interpretation readout after
            # its real admission; this is not another invented text token.
            if columns and columns[-1] != len(source.keys) - 1: columns.append(len(source.keys) - 1)
            reinterpret = not columns and original is not None and source.internal_cycle == original.cycle
            if reinterpret: columns = [len(source.keys) - 1]
            elif not columns: columns = [len(source.keys) - 1]
            custody, current, predecessor, candidate, work, contribution = None, None, None, None, None, None
            expected, consumed, end, dtype = set(columns), set(), None, None
            try:
                for position, hidden, context in chunks:
                    if (type(position) is not int or position < 0 or end is not None and position != end
                            or not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[1] < 1
                            or hidden.shape[0] != source.window.shape[0] or hidden.shape[2] != self.runtime.width
                            or position + hidden.shape[1] > source.window.shape[1]
                            or hidden.device != source.window.device or not hidden.is_floating_point()
                            or dtype is not None and hidden.dtype != dtype
                            or context is not None and (not isinstance(context, torch.Tensor) or context.shape != hidden.shape
                                or context.device != hidden.device or context.dtype != hidden.dtype)):
                        raise ValueError("Standard streamed regional hidden/context lost its exact source coverage")
                    end, dtype = position + hidden.shape[1], hidden.dtype
                    if work is None:
                        custody = self._root_custody(source, hidden.shape[0], hidden.element_size())
                        work = _PrivateWork(custody)
                        if original is None:
                            current = work.own(self.runtime.initial_state(hidden.shape[0], device=hidden.device, dtype=hidden.dtype,
                                best_pick=self.best_pick))
                        else:
                            base = original.predecessor if reinterpret else original.state
                            if base is None: raise ValueError("Standard regional rebind lost its retained predecessor")
                            current = work.own(base.fork())
                    for local in range(hidden.shape[1]):
                        column = position + local
                        if column not in expected: continue
                        if predecessor is not None: work.retire(predecessor)
                        predecessor = work.own(current.fork())
                        if column == columns[-1]:
                            contribution = work.own(StandardRegionalContribution(self.runtime, hidden.shape[0], hidden.device,
                                best_pick=self.best_pick, source_tokens=len(source.records)))
                        from .standard_action_selection import capture_standard_transition
                        from contextlib import nullcontext
                        with (capture_standard_transition(self.runtime, hidden[:, local], current,
                                context=None if context is None else context[:, local], best_pick=self.best_pick)
                                if column == columns[-1] else nullcontext(None)) as selected:
                            readout, next_state = self.runtime.step(hidden[:, local], current,
                                context=None if context is None else context[:, local], best_pick=self.best_pick,
                                _contributions=contribution if column == columns[-1] else None)
                            if selected is not None: selected.finish(readout)
                        work.own(next_state)
                        work.retire(current); current = next_state
                        consumed.add(column)
                    # Report only this completed cut. The original FP stages,
                    # transition order and partial-state owner stay unchanged.
                    yield end
                    if revalidate:
                        source.validate()
                        if self._root is not original or self.runtime.generation_signature() != signature:
                            raise RuntimeError("Standard prefill authority changed while its next block was paused")
                if consumed != expected:
                    raise ValueError("Standard streamed regional source omitted a required actual transition")
                source.validate()
                if self.runtime.generation_signature() != signature:
                    raise RuntimeError("Standard regional learned authority changed during private computation")
                candidate = _HistoryRoot(state=current, predecessor=predecessor, readout=readout,
                    source_frontier=source.generated_length, exact_binding=source.exact_binding,
                    records=source.records, cue_sha=source.cue_sha, cycle=source.internal_cycle,
                    revision=1 if original is None else original.revision + 1, custody=custody, contribution=contribution)
                contribution.record()
                work.adopt(current); work.adopt(predecessor); work.adopt(contribution); work.custody = None
                current = predecessor = custody = None
                return StandardRegionalTrial(self, original, candidate, source, signature)
            except BaseException as operation_error:
                if candidate is not None: self._retire(candidate, committed=False)
                if work is not None:
                    try: work.close()
                    except BaseException as cleanup_error:
                        self._retired_work.append(work)
                        failure = StandardRegionalCleanupError(self, committed=False)
                        failure.operation_error = operation_error
                        raise failure from cleanup_error
                elif custody is not None: custody.close()
                raise
    def fork(self):
        with self._operation("private-history-fork"):
            result = StandardRegionalHistory(self.runtime, best_pick=self.best_pick)
            if self._root is None: return result
            root = self._root
            from .standard_regional_tensor_read import standard_source_read_fence
            with standard_source_read_fence(_root_values(_root_record(root))):
                return self._fork_root(result, root)

    def fork_pending(self, trial):
        """Owned prospective continuation; NEVER publish/select the trial.

        Only this actual history's still-pending computed result can supply
        the successor. Connected leaves must keep their complete-family CAS;
        they cannot borrow this standalone continuation operation.
        """
        with self._operation("pending-history-fork"):
            if (self.__dict__.get("_connected_root_binding") is not None
                    or type(trial) is not StandardRegionalTrial or trial.owner is not self
                    or trial.closed or trial.committed or trial.original is not self._root
                    or trial.candidate is None):
                raise ValueError("Standard pending continuation lost its actual unselected predecessor")
            trial.source.validate()
            if self.runtime.generation_signature() != trial.signature:
                raise ValueError("Standard pending continuation has changed learned authority")
            result = StandardRegionalHistory(self.runtime, best_pick=self.best_pick)
            try:
                from .standard_regional_tensor_read import standard_source_read_fence
                with standard_source_read_fence(_root_values(_root_record(trial.candidate))):
                    self._fork_root(result, trial.candidate)
                trial.source.validate()
                if (trial.closed or trial.committed or self._root is not trial.original
                        or self.runtime.generation_signature() != trial.signature):
                    raise ValueError("Standard pending continuation changed during admission")
                return result
            except BaseException as operation:
                try: result.close()
                except BaseException as cleanup:
                    failure = StandardRegionalCleanupError(result, committed=False)
                    failure.operation_error = operation
                    raise failure from cleanup
                raise

    def _fork_root(self, result, root):
            fake = type("_CountedSource", (), {"records": root.records})()
            custody = self._root_custody(fake, root.state.activity.shape[0], root.state.activity.element_size())
            work = _PrivateWork(custody)
            try:
                state = work.own(root.state.fork())
                predecessor = work.own(root.predecessor.fork())
                contribution = work.own(root.contribution.fork())
                result._root = _HistoryRoot(state=state, predecessor=predecessor, readout=root.readout.clone(),
                    source_frontier=root.source_frontier, exact_binding=root.exact_binding, records=root.records,
                    cue_sha=root.cue_sha, cycle=root.cycle, revision=root.revision, custody=custody, contribution=contribution)
                work.adopt(state); work.adopt(predecessor); work.adopt(contribution); work.custody = None
                return result
            except BaseException as operation_error:
                try: work.close()
                except BaseException as error:
                    result._retired_work.append(work)
                    failure = StandardRegionalCleanupError(result)
                    failure.operation_error = operation_error
                    raise failure from error
                raise
    def record(self):
        with self._operation("capture-exact-regional-history"):
            root = self._root
            return {"format": FORMAT, "version": VERSION, "owner": self.runtime.owner_id,
                "geometry": dict(self.runtime.geometry), "bestPick": self.best_pick, "root": _root_record(root)}
    def portable(self):
        captured = self.fork()
        try: return StandardRegionalHistoryImage(captured.record(), owned=captured, source_reader=self.runtime._source_reader)
        except BaseException: captured.close(); raise
    def close(self):
        binding = self.__dict__.get("_connected_root_binding")
        if binding is not None:
            from .standard_connected_runtime import close_connected_history
            return close_connected_history(self, binding)
        with self._lock:
            if self._phase is not None: raise RuntimeError("cannot close active Standard regional history")
            self._phase = "history-retirement"
            try:
                while self._retired_work:
                    self._retired_work[0].close(); self._retired_work.pop(0)
                while self._retired:
                    self._retired[0].close(); self._retired.pop(0)
                if self._root is not None: self._root.close(); self._root = None
                self.runtime.retry_cleanup()
                self._closed = True
            finally: self._phase = None
    def __del__(self):
        try: self.close()
        except BaseException: pass


class StandardRegionalHistoryImage:
    """Closed persisted activity; no learned matrices or executable callbacks."""
    def __init__(self, record, *, owned=None, source_reader=None, source_policy=None):
        self._validate(record)
        self._source_reader = None
        # Own metadata containers without duplicating admitted Tensor storage.
        self._record, self._owned = self._copy(record), owned
        root = self._record["root"]
        gpu = root is not None and root["state"]["activity"].device.type != "cpu"
        from .standard_regional_tensor_read import StandardRegionalTensorReader, standard_source_read_fence
        values = _root_values(root)
        try:
            with standard_source_read_fence(values):
                if source_reader is not None:
                    if type(source_reader) is not StandardRegionalTensorReader:
                        raise ValueError("Standard history requires its exact bounded source reader")
                    self._source_reader = source_reader.retain()
                elif gpu: self._source_reader = StandardRegionalTensorReader.allocate(source_policy)
                self._seal = self._signature(self._record, reader=self._source_reader)
        except BaseException as operation_error:
            try: self.close()
            except BaseException as cleanup_error:
                cleanup_error.operation_error = operation_error
                cleanup_error.retirement_owner = self
                raise cleanup_error from operation_error
            raise
    @staticmethod
    def _copy(record):
        root = record["root"]
        return dict(record, geometry=dict(record["geometry"]), root=None if root is None else dict(root,
            state=dict(root["state"], geometry=dict(root["state"]["geometry"])),
            predecessor=dict(root["predecessor"], geometry=dict(root["predecessor"]["geometry"])),
            records=[list(item) for item in root["records"]], contribution=copy_contribution(root["contribution"])))
    @staticmethod
    def _signature(record, *, reader=None):
        root = record["root"]
        metadata = (record["format"], record["version"], record["owner"], tuple(sorted(record["geometry"].items())), record["bestPick"])
        if root is None: return metadata, None
        from .standard_regional_tensor_read import standard_source_read_fence
        with standard_source_read_fence(_root_values(root)):
            return metadata, (root["sourceFrontier"], root["exactBinding"], tuple(tuple(item) for item in root["records"]),
                root["cueSha256"], root["cycle"], root["revision"],
                tuple((part["owner"], tuple(sorted(part["geometry"].items())), part["position"],
                    tuple((name, None if part[name] is None else (id(part[name]), _tensor_sha(part[name], reader=reader)))
                        for name in ("activity", "recentInput", "branches"))) for part in (root["state"], root["predecessor"])),
                id(root["readout"]), _tensor_sha(root["readout"], reader=reader),
                (root["contribution"]["owner"], tuple(sorted(root["contribution"]["geometry"].items())),
                    root["contribution"]["bestPick"], root["contribution"]["batch"],
                    tuple((part["owner"], tuple((name, id(part[name]), _tensor_sha(part[name], reader=reader))
                        for name in ("pre", "post", "scale"))) for part in root["contribution"]["factors"])))
    @staticmethod
    def _validate(record):
        fields = {"format", "version", "owner", "geometry", "bestPick", "root"}
        if (type(record) is not dict or set(record) != fields or record["format"] != FORMAT
                or type(record["version"]) is not int or record["version"] != VERSION or type(record["owner"]) is not str
                or not record["owner"] or len(record["owner"].encode("utf-8")) > 4096
                or "\0" in record["owner"] or type(record["geometry"]) is not dict or type(record["bestPick"]) is not bool):
            raise ValueError("Standard regional history has an unknown closed format")
        from .standard_regional_layout import validate_standard_regional_geometry
        geometry = record["geometry"]
        if geometry != validate_standard_regional_geometry(geometry):
            raise ValueError("Standard history has another declared regional geometry")
        root = record["root"]
        if root is not None:
            names = {"state", "predecessor", "readout", "sourceFrontier", "exactBinding", "records", "cueSha256", "cycle", "revision", "contribution"}
            if (type(root) is not dict or set(root) != names or
                    any(type(root[name]) is not int or root[name] < 0 for name in ("sourceFrontier", "cycle", "revision"))
                    or root["sourceFrontier"] < 1 or root["revision"] < 1
                    or type(root["cueSha256"]) is not str or re.fullmatch("[a-f0-9]{64}", root["cueSha256"]) is None
                    or root["exactBinding"] is not None and (type(root["exactBinding"]) is not str
                        or re.fullmatch("[a-f0-9]{64}", root["exactBinding"]) is None)
                    or type(root["records"]) is not list or not root["records"]):
                raise ValueError("Standard history lost its exact source/frontier metadata")
            current = StandardRegionalStateImage(root["state"])
            previous = StandardRegionalStateImage(root["predecessor"])
            try:
                a, b = current.record(), previous.record()
                if (a["owner"] != record["owner"] or b["owner"] != record["owner"]
                        or a["geometry"] != geometry or b["geometry"] != geometry
                        or a["position"] != b["position"] + 1 or a["position"] < root["sourceFrontier"]
                        or a["activity"].shape != b["activity"].shape or a["activity"].dtype != b["activity"].dtype
                        or a["activity"].device != b["activity"].device):
                    raise ValueError("Standard history lost its causal predecessor state")
                if record["bestPick"] and (a["branches"] is None or b["branches"] is None):
                    raise ValueError("Standard Best Pick history lost its original independent compartments")
                validate_contribution(root["contribution"], geometry=geometry, best_pick=record["bestPick"],
                    batch=a["activity"].shape[0], device=a["activity"].device)
                if root["contribution"]["owner"] != record["owner"]:
                    raise ValueError("Standard contribution lost its original stable regional owner")
                readout = root["readout"]
                if (not isinstance(readout, torch.Tensor) or tuple(readout.shape) != (a["activity"].shape[0], geometry["width"])
                        or readout.dtype != a["activity"].dtype or readout.device != a["activity"].device
                        or not bool(torch.isfinite(readout).all())):
                    raise ValueError("Standard history readout has another exact geometry")
            finally: current.close(); previous.close()
            seen, text, exact = set(), [], []
            for item in root["records"]:
                if (type(item) is not list or len(item) != 2 or type(item[0]) is not str or type(item[1]) is not str
                        or re.fullmatch("[a-f0-9]{64}", item[1]) is None or item[0] in seen):
                    raise ValueError("Standard history has malformed or repeated source identity")
                seen.add(item[0])
                if re.fullmatch(r"text:[0-9]+", item[0]): text.append(int(item[0].split(":")[1]))
                elif root["exactBinding"] is not None and re.fullmatch(r"exact:" + root["exactBinding"] + r":[0-9]+", item[0]):
                    exact.append(int(item[0].split(":")[2]))
                else: raise ValueError("Standard history source namespace differs")
            if (not text or len(text) != root["sourceFrontier"] - text[0]
                    or any(value != text[0] + index for index, value in enumerate(text))
                    or any(value != index for index, value in enumerate(exact))):
                raise ValueError("Standard history source chronology has a gap")
    def record(self):
        if self._record is None: raise ValueError("Standard history image is closed")
        self._validate(self._record)
        if self._signature(self._record, reader=self._source_reader) != self._seal:
            raise ValueError("Standard history image changed its exact admitted activity")
        return self._copy(self._record)
    def bind_verified(self, runtime):
        record = self.record()
        if (type(runtime) is not StandardRegionalRevisiting or runtime.owner_id != record["owner"]
                or runtime.geometry != record["geometry"]):
            raise ValueError("Standard history requires its exact verified learned owner")
        result = StandardRegionalHistory(runtime, best_pick=record["bestPick"])
        root = record["root"]
        if root is None: return result
        from .standard_regional_tensor_read import standard_source_read_fence
        with standard_source_read_fence(_root_values(root)):
            return self._bind_root(runtime, record, result, root)
    def _bind_root(self, runtime, record, result, root):
        fake = type("_CountedSource", (), {"records": root["records"]})()
        custody = result._root_custody(fake, root["state"]["activity"].shape[0], root["state"]["activity"].element_size())
        work = _PrivateWork(custody)
        try:
            state = work.own(runtime.restore_state(root["state"]))
            predecessor = work.own(runtime.restore_state(root["predecessor"]))
            contribution = work.own(StandardRegionalContribution.restore(runtime, root["contribution"], source_tokens=len(root["records"])))
            # Resource callbacks during staging cannot replace even a finite
            # source Tensor or change original metadata before publication.
            self.record()
            result._root = _HistoryRoot(state=state, predecessor=predecessor, readout=root["readout"].clone(),
                source_frontier=root["sourceFrontier"], exact_binding=root["exactBinding"], records=root["records"],
                cue_sha=root["cueSha256"], cycle=root["cycle"], revision=root["revision"], custody=custody, contribution=contribution)
            work.adopt(state); work.adopt(predecessor); work.adopt(contribution); work.custody = None
            return result
        except BaseException:
            try: work.close()
            except BaseException as error:
                result._retired_work.append(work)
                raise StandardRegionalCleanupError(result) from error
            raise
    def close(self):
        if self._owned is not None: self._owned.close(); self._owned = None
        if self._source_reader is not None: self._source_reader.close(); self._source_reader = None
        self._record = None
    def __del__(self):
        try: self.close()
        except BaseException: pass


__all__ = ["StandardRegionalSource", "StandardRegionalHistory", "StandardRegionalTrial", "StandardRegionalHistoryImage"]
