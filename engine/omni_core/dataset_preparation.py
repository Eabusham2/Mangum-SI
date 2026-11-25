"""Bounded input-only preparation; one caller still owns every neural update.

The general pipeline overlaps one parser with its consumer. Independently framed
JSONL rows additionally use two decoding workers. Neither path calls a tokenizer,
model, learner or checkpoint writer. Coverage is delivered in source order.
"""
from __future__ import annotations

import copy
import errno
import functools
import hashlib
import io
import os
import queue
import sqlite3
import sys
import tempfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from contextvars import Context, ContextVar
from dataclasses import dataclass
from pathlib import Path

from .acceleration import acceleration_enabled
from .text_spool import DatasetResourcePause, INLINE_TEXT_BYTES, TextPayload, parser_admission, parser_cancellation, require_parser_resources
from . import jsonl_plain_spans as _plain_jsonl
from . import jsonl_span_runtime as _jsonl_runtime


COPY_BLOCK_BYTES = 64 * 1024
PREPARATION_RAM_BYTES = 12 * 1024 * 1024
_SCOPE = ContextVar("dataset_preparation_owner", default=None)
_JSONL = ContextVar("dataset_jsonl_workers", default=None)
_COUNTERS = ("discovered_files", "completed_files", "rejected_files", "discovered_records",
             "processed_records", "rejected_records", "processed_bytes", "shards", "error_count")


class _PreparationCancelled(BaseException):
    pass


class DatasetPreparationFailure(DatasetResourcePause):
    """A failed handoff/admission is never an invalid source row to skip."""

    def __init__(self, message):
        super().__init__(message, {"failureKind": "input-preparation", "sourceRecordsSkipped": False})


@contextmanager
def preparation_scope():
    with ExitStack() as scope:
        token = _SCOPE.set(scope)
        try:
            yield scope
        finally:
            _SCOPE.reset(token)


def managed_dataset_preparation(function):
    """Close/join input workers before an ingest returns, including exceptions."""
    @functools.wraps(function)
    def run(*args, **kwargs):
        with preparation_scope():
            return function(*args, **kwargs)
    return run


class _Admission:
    def __init__(self, callback, stopped):
        self.callback, self.stopped = callback, stopped
        self.lock = threading.RLock()
        self.pending = {}

    def check_cancelled(self):
        if self.stopped.is_set():
            raise _PreparationCancelled()

    def check(self, stage, ram_bytes=0, disk_bytes=0):
        self.check_cancelled()
        identity = threading.get_ident()
        with self.lock:
            before = self.pending.get(identity, (0, 0))
            self.pending[identity] = (max(before[0], ram_bytes), max(before[1], disk_bytes))
            others = [value for key, value in self.pending.items() if key != identity]
            if self.callback:
                try:
                    self.callback(stage, ram_bytes + sum(value[0] for value in others),
                                  disk_bytes + sum(value[1] for value in others))
                except DatasetResourcePause:
                    raise
                except Exception as error:
                    raise DatasetPreparationFailure("%s admission failed: %s" % (stage, error)) from error
            else:
                # Use the ordinary measured parser gate, without recursive context.
                Context().run(require_parser_resources, stage,
                              ram_bytes=ram_bytes + sum(value[0] for value in others),
                              disk_bytes=disk_bytes + sum(value[1] for value in others))

    @contextmanager
    def worker(self):
        try:
            with parser_admission(self.check), parser_cancellation(self.check_cancelled):
                yield
        finally:
            with self.lock:
                self.pending.pop(threading.get_ident(), None)


@dataclass
class _CoverageDelta:
    counts: dict
    modalities: dict
    added_errors: list
    rewritten_errors: list
    truncated: bool
    incomplete: bool

    @classmethod
    def between(cls, previous, current):
        return cls({key: getattr(current, key) - getattr(previous, key) for key in _COUNTERS},
                   {key: value - previous.modality_counts.get(key, 0) for key, value in current.modality_counts.items()},
                   copy.deepcopy(current.errors[len(previous.errors):]),
                   [(copy.deepcopy(old), copy.deepcopy(new)) for old, new in zip(previous.errors, current.errors) if old != new],
                   current.errors_truncated, current.traversal_incomplete)

    def apply(self, target):
        # Add parser changes rather than replacing the caller's state. Learning
        # can independently reclassify a delivered record as rejected.
        for key, amount in self.counts.items():
            setattr(target, key, getattr(target, key) + amount)
        for key, amount in self.modalities.items():
            target.modality_counts[key] = target.modality_counts.get(key, 0) + amount
        for old, new in self.rewritten_errors:
            for index, value in enumerate(target.errors):
                if value == old:
                    target.errors[index] = copy.deepcopy(new)
                    break
        for value in self.added_errors:
            if len(target.errors) < target._ERROR_SAMPLE_LIMIT:
                target.errors.append(copy.deepcopy(value))
            else:
                target.errors_truncated = True
        target.errors_truncated = target.errors_truncated or self.truncated
        target.traversal_incomplete = target.traversal_incomplete or self.incomplete


def _stat_key(path):
    value = os.stat(path, follow_symlinks=False)
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _lease_links_available(admission):
    """Avoid copying giant sealed records only because this FS cannot link."""
    if admission:
        admission("input lease capability metadata", 0, 8192)
    with tempfile.TemporaryDirectory(prefix="omni-preparation-probe-") as directory:
        source, target = Path(directory) / "source", Path(directory) / "linked"
        source.touch()
        try:
            os.link(source, target)
        except OSError:
            return False
    return True


def _retain_file(source, destination, *, immutable=False, offset=0, length=None, expected_sha=""):
    """Link only sealed parser-owned bytes; otherwise take an admitted exact copy."""
    before = _stat_key(source)
    if immutable:
        require_parser_resources("prepared immutable lease link", disk_bytes=4096)
        try:
            os.link(source, destination)
        except OSError as error:
            if error.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, getattr(errno, "ENOTSUP", errno.EPERM)}:
                raise
        else:
            if _stat_key(source) != before or _stat_key(destination) != before:
                raise DatasetPreparationFailure("sealed parser spool changed during lease retention")
            return offset
    digest = hashlib.sha256()
    remaining = before[2] - offset if length is None else length
    with open(source, "rb") as incoming, open(destination, "xb") as outgoing:
        incoming.seek(offset)
        while remaining:
            require_parser_resources("prepared snapshot buffer", ram_bytes=COPY_BLOCK_BYTES * 2)
            block = incoming.read(min(COPY_BLOCK_BYTES, remaining))
            if not block:
                raise DatasetPreparationFailure("prepared source ended before its exact declared bytes")
            require_parser_resources("prepared exact snapshot", disk_bytes=len(block))
            outgoing.write(block)
            digest.update(block)
            remaining -= len(block)
    if _stat_key(source) != before:
        raise DatasetPreparationFailure("source changed during prepared snapshot")
    if expected_sha and digest.hexdigest() != expected_sha:
        raise DatasetPreparationFailure("prepared snapshot differs from the record's exact content hash")
    return 0


class _FrozenDialogue:
    """No producer SQLite connection crosses threads; each query owns its reader."""
    def __init__(self, source, directory):
        if not getattr(source, "sealed", False):
            raise ValueError("dialogue targets must be sealed before preparation handoff")
        self.path = str(directory / "dialogue.utf8")
        self.index_path = str(directory / "dialogue.sqlite3")
        _retain_file(source.path, self.path, immutable=True)
        _retain_file(source.index_path, self.index_path, immutable=True)
        self.pair_count, self.message_count = source.pair_count, source.message_count
        self.excluded, self.sha256 = dict(source.excluded), source.sha256
        self.sealed = True

    def pair(self, ordinal):
        uri = Path(self.index_path).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            row = connection.execute("SELECT human_offset,human_bytes,human_sha,response_offset,response_bytes,response_sha FROM pairs WHERE ordinal=?", (int(ordinal),)).fetchone()
        if row is None:
            raise ValueError("typed dialogue pair cursor exceeds its literal target index")
        return (TextPayload(path=self.path, offset=row[0], bytes=row[1], sha256=row[2]),
                TextPayload(path=self.path, offset=row[3], bytes=row[4], sha256=row[5]))

    def close(self):
        for path in (self.path, self.index_path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


class _OwnedRecord:
    def __init__(self, source):
        self.directory = None
        self.record = copy.copy(source)
        self.record.provenance = copy.deepcopy(source.provenance)
        self.record.text_payload = None
        try:
            payload = source.text_payload
            if source.local_path or payload is not None and (payload.path or payload.dialogue is not None):
                require_parser_resources("prepared record lease directory", disk_bytes=4096)
                self.directory = tempfile.TemporaryDirectory(prefix="omni-prepared-record-")
            directory = Path(self.directory.name) if self.directory else None
            if payload is not None:
                retained = copy.copy(payload)
                retained.path, retained.dialogue = "", None
                self.record.text_payload = retained
                if payload.path:
                    destination = directory / "text.utf8"
                    retained.offset = _retain_file(payload.path, destination, immutable=payload.immutable_spool,
                                                  offset=payload.offset, length=payload.bytes, expected_sha=payload.sha256)
                    retained.path, retained.immutable_spool = str(destination), True
                if payload.dialogue is not None:
                    retained.dialogue = _FrozenDialogue(payload.dialogue, directory)
            if source.local_path:
                destination = directory / ("media" + Path(source.local_path).suffix)
                provenance = source.provenance
                expected = provenance.get("media_sha256") or provenance.get("audio_sha256") or source.content_sha256
                _retain_file(source.local_path, destination, immutable=source.immutable_local_path, expected_sha=expected)
                self.record.local_path, self.record.immutable_local_path = str(destination), True
        except BaseException:
            self.close()
            raise

    def close(self):
        payload, self.record.text_payload = self.record.text_payload, None
        directory, self.directory = self.directory, None
        try:
            if payload is not None:
                payload.close()
        finally:
            if directory is not None:
                directory.cleanup()


@dataclass
class _Delivery:
    delta: _CoverageDelta
    lease: object = None
    error: object = None
    final: bool = False


class _PreparedRecords:
    def __init__(self, path, kwargs, coverage, admission, reservation, jsonl_workers):
        self.path, self.kwargs, self.coverage = path, kwargs, coverage
        self.stopped = threading.Event()
        self.admission = _Admission(admission, self.stopped)
        self.reservation = reservation
        self.queue = queue.Queue(maxsize=1)
        self.current = None
        self.closed = False
        self.jsonl_workers = max(1, min(2, int(jsonl_workers)))
        self.mode = "parser-learning-overlap+framed-jsonl-%d" % self.jsonl_workers
        self.worker = threading.Thread(target=self._produce, name="omni-input-preparation", daemon=False)
        self.worker.start()

    def _put(self, delivery):
        while not self.stopped.is_set():
            try:
                self.queue.put(delivery, timeout=0.05)
                return True
            except queue.Full:
                pass
        if delivery.lease is not None:
            delivery.lease.close()
        return False

    def _produce(self):
        from .datasets import DatasetCoverage, iter_dataset_records
        state, published = DatasetCoverage(), DatasetCoverage()
        token = _JSONL.set((self.jsonl_workers, self.admission))
        try:
            with self.admission.worker():
                records = iter_dataset_records(self.path, coverage=state, _resource_admission=self.admission.check, **self.kwargs)
                with closing(records):
                    for record in records:
                        self.admission.check("prepared record handoff", 2 * 1024 * 1024, 0)
                        owned = _OwnedRecord(record)
                        delta = _CoverageDelta.between(published, state)
                        if not self._put(_Delivery(delta, owned)):
                            return
                        published = copy.deepcopy(state)
                self._put(_Delivery(_CoverageDelta.between(published, state), final=True))
        except _PreparationCancelled:
            pass
        except BaseException as error:
            # No failed/future record is reported as delivered. The writer's
            # last consumed prefix remains the only checkpointable frontier.
            failed = copy.deepcopy(published)
            failed.traversal_incomplete = True
            self._put(_Delivery(_CoverageDelta.between(published, failed), error=error, final=True))
        finally:
            _JSONL.reset(token)

    def __iter__(self):
        return self

    def __next__(self):
        if self.current is not None:
            self.current.close()
            self.current = None
        if self.closed:
            raise StopIteration
        delivery = self.queue.get()
        delivery.delta.apply(self.coverage)
        if delivery.final:
            self.close()
            if delivery.error is not None:
                raise delivery.error
            raise StopIteration
        self.current = delivery.lease
        return self.current.record

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stopped.set()
        # The producer observes Stop at parser allocation/record boundaries.
        # Join is deliberate: no work or producer-owned SQLite connection may
        # outlive this ingestion's source/permission/resource ownership.
        self.worker.join()
        # Attempt every owned cleanup even if one filesystem close fails. The
        # error still propagates; it must not strand other queues or RAM escrow.
        with ExitStack() as cleanup:
            if self.reservation is not None:
                cleanup.callback(self.reservation.__exit__, None, None, None)
                self.reservation = None
            if self.current is not None:
                cleanup.callback(self.current.close)
                self.current = None
            while True:
                try:
                    delivery = self.queue.get_nowait()
                except queue.Empty:
                    break
                if delivery.lease is not None:
                    cleanup.callback(delivery.lease.close)


def prepared_dataset_records(path, *, coverage, _resource_admission=None, reserve_preparation=None, jsonl_workers=2, **kwargs):
    """Return an explicitly scoped pipeline, or the original serial parser.

Failure to admit preparation overhead does not reduce learning or reject source
records. Actual parser failures after admission propagate in delivery order.
"""
    from .datasets import dataset_format, iter_dataset_records
    scope = _SCOPE.get()
    def serial():
        stream = iter_dataset_records(path, coverage=coverage, _resource_admission=_resource_admission, **kwargs)
        if scope is not None:
            scope.callback(stream.close)
        return stream
    if not acceleration_enabled() or scope is None or dataset_format(Path(path), kwargs.get("requested_kind", "")) in {"image", "audio", "video"}:
        # A lone binary source has no next independent record to overlap; do
        # not duplicate that whole file just for an empty read-ahead queue.
        return serial()
    reservation = None
    if reserve_preparation is not None:
        reservation = reserve_preparation(PREPARATION_RAM_BYTES)
        if reservation is None:
            return serial()
        reservation.__enter__()
    else:
        try:
            if _resource_admission:
                _resource_admission("parallel input preparation envelope", PREPARATION_RAM_BYTES, 0)
            else:
                require_parser_resources("parallel input preparation envelope", ram_bytes=PREPARATION_RAM_BYTES)
        except DatasetResourcePause:
            return serial()
    try:
        try:
            links_available = _lease_links_available(_resource_admission)
        except (DatasetResourcePause, OSError):
            links_available = False
        if not links_available:
            if reservation is not None:
                reservation.__exit__(None, None, None)
                reservation = None
            return serial()
        stream = _PreparedRecords(path, kwargs, coverage, _resource_admission, reservation, jsonl_workers)
    except BaseException:
        if reservation is not None:
            reservation.__exit__(None, None, None)
        raise
    scope.callback(stream.close)
    return stream


def parallel_jsonl_context():
    return _JSONL.get()


@dataclass
class _JsonlFrame:
    ordinal: int
    raw: bytes = b""
    directory: object = None
    path: object = None
    bytes: int = 0
    separators: int | None = None

    def open(self):
        return open(self.path, "rb") if self.path is not None else io.BytesIO(self.raw)

    def close(self):
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None


def _jsonl_frames(path):
    with path.open("rb") as stream:
        ordinal = 0
        while True:
            require_parser_resources("JSONL framing buffer", ram_bytes=INLINE_TEXT_BYTES * 2)
            first = stream.readline(INLINE_TEXT_BYTES + 1)
            if not first:
                return
            ordinal += 1
            frame = _JsonlFrame(ordinal, first)
            if len(first) > INLINE_TEXT_BYTES and not first.endswith(b"\n"):
                frame.directory = tempfile.TemporaryDirectory(prefix="omni-prepared-jsonl-")
                frame.path = Path(frame.directory.name) / "record.jsonl"
                frame.raw = b""
                frame.separators = 0 if _jsonl_runtime._witness is not None else None
                try:
                    with frame.path.open("xb") as outgoing:
                        block = first
                        while block:
                            require_parser_resources("independent JSONL frame", disk_bytes=len(block))
                            outgoing.write(block)
                            if (frame.separators is not None and sys.getprofile is _jsonl_runtime.PROFILE
                                    and sys.gettrace is _jsonl_runtime.TRACE and _jsonl_runtime.profile() is None
                                    and _jsonl_runtime.trace() is None
                                    and (_jsonl_runtime.legacy or (getattr(sys, "monitoring", None) is _jsonl_runtime.monitor
                                        and _jsonl_runtime.monitor.get_events is _jsonl_runtime.events
                                        and _jsonl_runtime.monitor.get_local_events is _jsonl_runtime.local
                                        and not _jsonl_runtime.any_event(_jsonl_runtime.map_event(_jsonl_runtime.events, _jsonl_runtime.slots))
                                        and not _jsonl_runtime.any_event(_jsonl_runtime.map_local(_jsonl_runtime.local, _jsonl_frame_pairs))))):
                                frame.separators = _plain_jsonl.count_separators(frame.separators, block)
                            else:
                                frame.separators = None
                            frame.bytes += len(block)
                            if block.endswith(b"\n"):
                                break
                            block = stream.readline(COPY_BLOCK_BYTES)
                except BaseException:
                    frame.close()
                    raise
            yield frame


_jsonl_frame_pairs = _plain_jsonl._observer_pairs + _jsonl_runtime.observer_pairs(_jsonl_frames)


def _decode_jsonl_frame(frame, source, admission):
    from .datasets import DatasetCoverage, _iter_jsonl_stream
    state, owned = DatasetCoverage(), None
    try:
        with admission.worker(), frame.open() as incoming:
            with closing(_iter_jsonl_stream(incoming, source.name, source.parent, state, start_line=frame.ordinal - 1,
                                           framed_source=(frame.path, frame.bytes, frame.separators) if frame.path is not None else None)) as records:
                for record in records:
                    if owned is not None:
                        raise ValueError("one independently framed JSONL line produced multiple records")
                    admission.check("independent decoded JSONL record", 2 * 1024 * 1024, 0)
                    try:
                        owned = _OwnedRecord(record)
                    except (DatasetResourcePause, DatasetPreparationFailure):
                        raise
                    except Exception as error:
                        raise DatasetPreparationFailure("independent record handoff failed: %s" % error) from error
            return _Delivery(_CoverageDelta.between(DatasetCoverage(), state), owned)
    except BaseException:
        if owned is not None:
            owned.close()
        raise
    finally:
        frame.close()


def iter_parallel_jsonl(path, coverage, context):
    """At most two independent row decoders; source-order publication only."""
    from .datasets import _iter_jsonl
    workers, admission = context
    if workers < 2:
        yield from _iter_jsonl(path, coverage)
        return
    pending = deque()
    frames = _jsonl_frames(path)
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="omni-jsonl-decode")
    current = None
    try:
        exhausted, framing_error = False, None
        while pending or not exhausted:
            while not exhausted and len(pending) < 2:
                try:
                    frame = next(frames)
                except StopIteration:
                    exhausted = True
                    break
                except BaseException as error:
                    exhausted, framing_error = True, error
                    break
                try:
                    pending.append(pool.submit(_decode_jsonl_frame, frame, path, admission))
                except BaseException:
                    frame.close()
                    raise
            if not pending:
                break
            # Waiting for the oldest future never promotes a faster later row.
            delivery = pending.popleft().result()
            delivery.delta.apply(coverage)
            current = delivery.lease
            if current is not None:
                try:
                    yield current.record
                finally:
                    current.close()
                    current = None
        if framing_error is not None:
            raise framing_error
    finally:
        first_failure = None
        def retire(action, **kwargs):
            nonlocal first_failure
            try:
                action(**kwargs)
            except BaseException as error:
                # Keep the original cleanup error, but do not strand another
                # owner just because this release had no acknowledgement.
                if first_failure is None:
                    first_failure = error

        retire(frames.close)
        # No cancellation of queued frames: every submitted task owns and
        # cleans its frame. Stop is cooperative through the shared admission.
        retire(pool.shutdown, wait=True)
        if current is not None:
            retire(current.close)
        for future in pending:
            try:
                result = future.result()
            except BaseException:
                continue
            if result.lease is not None:
                retire(result.lease.close)
        if first_failure is not None:
            raise first_failure
