"""Real request/Event identity only; no worker, Torch or model import."""
import importlib.util
import threading
import types
import unittest
from pathlib import Path

CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("inert_native_search_controls", CORE / "best_work_controls.py")
controls = importlib.util.module_from_spec(spec); spec.loader.exec_module(controls)


class BestWorkControlTests(unittest.TestCase):
    def fixture(self):
        brain = types.SimpleNamespace(brain_id="brain")
        session = types.SimpleNamespace(brain_id="brain", stream_id="turn", request_id="request", claimed=True,
            requested=threading.Event(), suspension_requested=threading.Event())
        cancel = threading.Event(); sessions = {("brain", "turn"): session}
        flags = controls.bind_best_work_controls(brain, "request", "turn", sessions=sessions,
            key=("brain", "turn"), session=session, cancellation=cancel)
        return brain, session, cancel, sessions, flags

    def test_default_request_does_not_need_or_create_device_auto_authority(self):
        brain, _session, _cancel, _sessions, flags = self.fixture()
        self.assertTrue(flags.current())
        self.assertFalse(flags.computation_stopped())
        self.assertFalse(hasattr(brain, "_native_operation_auto"))
        self.assertFalse(hasattr(brain, "_native_reply_private_flags"))

    def test_suspend_joins_but_stop_and_steer_interrupt_same_existing_events(self):
        _brain, session, cancel, _sessions, flags = self.fixture()
        session.suspension_requested.set()
        self.assertFalse(flags.computation_stopped())
        session.requested.set()
        self.assertTrue(flags.computation_stopped())
        _brain, _session, cancel, _sessions, flags = self.fixture()
        cancel.set(); self.assertTrue(flags.computation_stopped())

    def test_wrong_request_or_brain_cannot_bind(self):
        brain, session, cancel, sessions, _flags = self.fixture()
        for request, owner in (("wrong", brain), ("request", types.SimpleNamespace(brain_id="other"))):
            result = controls.bind_best_work_controls(owner, request, "turn", sessions=sessions,
                key=("brain", "turn"), session=session, cancellation=cancel)
            self.assertIsNone(result)

    def test_retired_replaced_session_or_event_cannot_keep_worker_authority(self):
        brain, _session, _cancel, _sessions, flags = self.fixture()
        controls.retire_best_work_controls(brain, flags)
        self.assertFalse(flags.current()); self.assertTrue(flags.computation_stopped())
        for change in ("session", "event", "request", "claimed"):
            brain, session, _cancel, sessions, flags = self.fixture()
            if change == "session": sessions[("brain", "turn")] = object()
            if change == "event": session.requested = threading.Event()
            if change == "request": session.request_id = "replacement"
            if change == "claimed": session.claimed = False
            self.assertFalse(flags.current(), change)

    def test_new_binding_invalidates_old_without_retiring_the_new_owner(self):
        brain, session, cancel, sessions, first = self.fixture()
        second = controls.bind_best_work_controls(brain, "request", "turn", sessions=sessions,
            key=("brain", "turn"), session=session, cancellation=cancel)
        self.assertFalse(first.current())
        controls.retire_best_work_controls(brain, first)
        self.assertTrue(second.current())


if __name__ == "__main__": unittest.main()
