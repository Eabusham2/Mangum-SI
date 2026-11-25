"""Owned, transient real-frame windows for Ultra's actual live sensory path.

Capture permissions and packet identity remain authoritative in the worker.
This owner never saves raw capture bytes, starts a capture, or supplies another
model. Stop/unload releases its windows; a restarted capture builds a partial
window from genuinely new frames instead of manufacturing repeated samples.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import threading

from .ultra_temporal import (ObservationStamp, ResourceHooks, UltraFrameWindow,
                             UltraTemporalCleanupError)


class UltraLiveVideoWindows:
    def __init__(self, owner_id, *, max_frames, resources=None):
        if type(owner_id) is not str or not owner_id or len(owner_id) > 256:
            raise ValueError("Ultra live video requires a bounded brain owner identity")
        if type(max_frames) is not int or max_frames < 1:
            raise ValueError("Ultra live video requires a positive real-frame window")
        self.owner_id, self.max_frames = owner_id, max_frames
        self.resources = resources or ResourceHooks()
        self._lock, self._busy, self._closed = threading.RLock(), True, False
        self._borrowed, self._in_callback = None, False
        self._sessions, self._retired, self._metadata = {}, deque(), None
        try:
            self._metadata = self.resources.acquire(4096, "Ultra live-video window registry")
        except BaseException:
            self._closed = True
            raise
        finally:
            self._busy = False

    def _cleanup(self):
        while self._retired:
            value = self._retired[0]
            try:
                if isinstance(value, UltraFrameWindow):
                    value.retry_retired_leases()
                    value.close()
                else:
                    value.release()
            except BaseException as cause:
                error = UltraTemporalCleanupError(len(self._retired), committed=False)
                error.retirement_owner = self
                raise error from cause
            self._retired.popleft()

    @contextmanager
    def _phase(self, *, cleanup=False):
        with self._lock:
            if self._busy or self._closed and not cleanup:
                raise RuntimeError("Ultra live-video state is closed or cannot reenter admission")
            self._busy = True
            try:
                if self._retired and not cleanup:
                    error = UltraTemporalCleanupError(len(self._retired), committed=False)
                    error.retirement_owner = self
                    raise error
                yield
            finally:
                self._busy = False

    @contextmanager
    def scratch(self, byte_count, purpose):
        """Use only inside the existing owner phase, never as a reentry gate."""
        if not self._busy or self._borrowed is None or self._in_callback:
            raise RuntimeError("live-video scratch needs its exact active owner boundary")
        self._in_callback = True
        try: lease = self.resources.acquire(byte_count, purpose)
        finally: self._in_callback = False
        try:
            yield
        finally:
            self._retired.append(lease)
            self._in_callback = True
            try: self._cleanup()
            finally: self._in_callback = False

    @contextmanager
    def borrow(self, stamp, payload, *, media_type):
        if type(stamp) is not ObservationStamp:
            raise TypeError("Ultra live video needs an actual capture stamp")
        with self._phase():
            record = self._sessions.get(stamp.session_id)
            if record is None:
                lease = self.resources.acquire(2048 + len(stamp.session_id) * 4,
                    "Ultra live-video capture window metadata")
                window = None
                try:
                    window = UltraFrameWindow(self.owner_id + ":frames", max_frames=self.max_frames,
                        # A numeric ceiling is not a second RAM allowance: each
                        # actual encoded frame still needs the shared RCC lease.
                        max_bytes=(1 << 53) - 1, resources=self.resources)
                    window.begin_session(stamp.session_id)
                    record = (window, lease)
                    self._sessions[stamp.session_id] = record
                except BaseException:
                    if window is not None: self._retired.append(window)
                    self._retired.append(lease)
                    self._cleanup()
                    raise
            window = record[0]
            admission = window.append(stamp, payload, media_type=media_type)
            if not admission.accepted and admission.status != "duplicate":
                raise ValueError("Ultra live-video frame was not admitted: " + admission.status)
            with window.borrow() as view:
                if not admission.accepted:
                    # A later decode/RCC refusal can leave the real frame
                    # retained but no neural observation committed. Reuse that
                    # exact source on retry; never append it twice or replace
                    # its bytes. The worker still owns neural exactly-once
                    # admission and rejects already acknowledged packets.
                    previous = next((frame for frame in view.frames if frame.stamp.identity == stamp.identity), None)
                    if (previous is None or previous.payload != payload or previous.media_type != media_type or
                            previous.stamp.monotonic_at != stamp.monotonic_at):
                        raise ValueError("Ultra live-video retry changed the retained capture identity")
                self._borrowed = view
                try: yield view
                finally: self._borrowed = None

    def close_session(self, session_id):
        with self._phase(cleanup=True):
            record = self._sessions.pop(session_id, None)
            if record is not None:
                self._retired.extend(record)
            self._cleanup()

    def retry_cleanup(self):
        with self._phase(cleanup=True):
            for window, _lease in self._sessions.values(): window.retry_retired_leases()
            self._cleanup()

    def close(self):
        with self._phase(cleanup=True):
            for record in self._sessions.values(): self._retired.extend(record)
            self._sessions.clear()
            if self._metadata is not None:
                self._retired.append(self._metadata)
                self._metadata = None
            self._closed = True
            self._cleanup()


__all__ = ["UltraLiveVideoWindows"]
