"""Worker-owned private search flags, independent of device-Auto authority.

Best Work already authorizes same-brain branch computation. These existing
reader Events grant no tool/world effects, placement changes or new budgets.
"""
from __future__ import annotations

import threading
import weakref


class BestWorkControlFlags:
    def __init__(self, brain, request_id, turn_id, sessions, key, session, cancellation, *, worker=None):
        self.brain, self.request_id, self.turn_id = brain, request_id, turn_id
        self.sessions, self.key, self.session = sessions, key, session
        self.events = cancellation, session.requested, session.suspension_requested
        self.active = True
        self.worker_ref = None if worker is None else weakref.ref(worker)

    def current(self):
        return (self.active and self.sessions.get(self.key) is self.session
            and self.key == (self.brain.brain_id, self.turn_id)
            and self.session.brain_id == self.brain.brain_id
            and self.session.stream_id == self.turn_id and self.session.request_id == self.request_id
            and self.session.claimed is True
            and self.session.requested is self.events[1] and self.session.suspension_requested is self.events[2]
            and getattr(self.brain, "_native_search_private_flags", None) is self
            and all(type(flag) is threading.Event for flag in self.events))

    def computation_stopped(self):
        # Suspend joins the admitted wave. Stop/Steer can terminate its safe
        # kernel boundaries; neither clears/replaces any Event.
        return not self.current() or any(flag.is_set() for flag in self.events[:2])


def bind_best_work_controls(brain, request_id, turn_id, *, sessions, key, session, cancellation, worker=None):
    request_id = str(request_id or "")
    if (not request_id or session is None or sessions.get(key) is not session
            or key != (brain.brain_id, turn_id) or session.brain_id != brain.brain_id
            or session.stream_id != turn_id or session.request_id != request_id or session.claimed is not True
            or any(type(flag) is not threading.Event for flag in
                (cancellation, session.requested, session.suspension_requested))):
        return None
    value = BestWorkControlFlags(brain, request_id, turn_id, sessions, key, session, cancellation, worker=worker)
    brain._native_search_private_flags = value
    return value


def retire_best_work_controls(brain, value):
    if value is None: return
    value.active = False
    if getattr(brain, "_native_search_private_flags", None) is value:
        del brain._native_search_private_flags
