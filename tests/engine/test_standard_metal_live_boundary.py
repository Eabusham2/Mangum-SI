"""The real CPython host gate, with no Metal compilation or brain."""
from contextlib import contextmanager
import ctypes
import gc
import os
import signal
import threading
from unittest.mock import patch

import pytest

from omni_core import standard_metal_decode_boundary as boundary
from worker_transport import ProtocolLineReader, serve_worker_stdio


@contextmanager
def parked_thread(name):
    ready, release = threading.Event(), threading.Event()

    def run():
        ready.set()
        release.wait(3)

    thread = threading.Thread(target=run, name=name)
    thread.start()
    try:
        assert ready.wait(1)
        yield thread
    finally:
        release.set()
        thread.join(timeout=1)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="Studio Metal uses Unix signals")
def test_live_chat_accepts_only_the_actual_worker_control_threads(monkeypatch):
    # Exercise the real host queries. Offer the startup witness directly so
    # this gate test does not need the pinned macOS/Torch build or a GPU.
    if not boundary._audit_delivery_clear():
        pytest.skip("test interpreter has an active audit observer")
    witness = boundary._InterpreterBoundary(ctypes.pythonapi, ctypes.c_void_p, threading.get_ident(),
        tuple(sorted(signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP})))
    monkeypatch.setattr(boundary, "_BOUNDARY", witness)
    assert gc.isenabled()
    signum = signal.SIGUSR1

    def worker_cancel(*_):
        pass

    previous = signal.signal(signum, worker_cancel)
    try:
        with parked_thread("omni-stdio-control") as control, parked_thread("omni-process-device-reporting") as reporter:
            assert not boundary.single_launch_allowed()
            with boundary.live_decode_dispatch("chat", control, reporter, signum, worker_cancel):
                assert boundary.single_launch_allowed()
                with parked_thread(control.name):
                    assert not boundary.single_launch_allowed()
                assert boundary.single_launch_allowed()
                gc.callbacks.append(worker_cancel)
                try:
                    assert not boundary.single_launch_allowed()
                finally:
                    gc.callbacks.remove(worker_cancel)
                with patch.object(boundary, "_audit_delivery_clear", return_value=False):
                    assert not boundary.single_launch_allowed()
                signal.signal(signum, lambda *_: None)
                assert not boundary.single_launch_allowed()
                signal.signal(signum, worker_cancel)
            assert not boundary.single_launch_allowed()
            with boundary.live_decode_dispatch("train", control, reporter, signum, worker_cancel):
                assert not boundary.single_launch_allowed()
    finally:
        signal.signal(signum, previous)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="Studio Metal uses Unix signals")
def test_stdio_scopes_only_normal_decode_keep_control_responsive(monkeypatch):
    if not boundary._audit_delivery_clear():
        pytest.skip("test interpreter has an active audit observer")
    monkeypatch.setattr(boundary, "_BOUNDARY",
        boundary._InterpreterBoundary(ctypes.pythonapi, ctypes.c_void_p, threading.get_ident(), (signal.SIGUSR1,)))
    chat = b'{"jsonrpc":"2.0","id":"chat","method":"chat","params":{}}\n'
    steer = b'{"jsonrpc":"2.0","id":"steer","method":"steer_chat","params":{}}\n'
    observations = []
    steered = threading.Event()
    reader, writer = os.pipe()

    def worker_cancel(*_):
        pass

    class WorkerFixture:
        running = True

        def dispatch(self, request):
            try:
                observations.append((request["id"], boundary.single_launch_allowed()))
                os.write(writer, steer)
                assert steered.wait(1)
            finally:
                # Keep the actual stdio thread alive during the check above.
                os.close(writer)

        def dispatch_control(self, request):
            observations.append((request["id"], boundary.single_launch_allowed()))
            steered.set()

    previous = signal.signal(signal.SIGUSR1, worker_cancel)
    try:
        os.write(writer, chat)
        serve_worker_stdio(WorkerFixture(), ProtocolLineReader(reader), lambda _: None, lambda: None,
            RuntimeError, normal_dispatch_scope=lambda request, control: boundary.live_decode_dispatch(
                request["method"], control, None, signal.SIGUSR1, worker_cancel))
        assert observations == [("chat", True), ("steer", False)]
        assert not boundary.single_launch_allowed()
    finally:
        os.close(reader)
        signal.signal(signal.SIGUSR1, previous)
