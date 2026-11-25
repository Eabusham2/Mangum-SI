"""Neural-free stdio/control concurrency fixtures; no brain or model is run."""
import json
import os
import queue
import random
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
sys.path.insert(0, str(ENGINE))
from worker_transport import ProtocolLineReader, serve_worker_stdio


class Fault(Exception):
    def __init__(self, code, message):
        self.code, self.message, self.data = code, message, None


class Pipe:
    def __init__(self):
        self.lines = queue.Queue()

    def readline(self, *_args):
        return self.lines.get(timeout=3)

    def send(self, method, request_id):
        self.lines.put(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": {}}).encode() + b"\n")


class TransportTests(unittest.TestCase):
    def test_fragmented_frame_scan_does_not_revisit_checked_bytes(self):
        class CountedBytes(bytes):
            scans = 0
            def find(self, *args):
                type(self).scans += len(self)
                return super().find(*args)
        chunks = [CountedBytes(b"a" * 1024) for _ in range(64)] + [CountedBytes(b"\nnext\n")]
        stream = ProtocolLineReader(42)
        with patch("worker_transport.os.read", side_effect=[*chunks, b""]):
            self.assertEqual(stream.readline(), b"a" * 65536 + b"\n")
            self.assertEqual(CountedBytes.scans, sum(map(len, chunks)))
            self.assertEqual(stream.readline(), b"next\n")
            self.assertEqual(stream.readline(), b"")

    def test_cached_newline_preserves_random_fragment_and_size_boundaries(self):
        import io
        rng = random.Random(405)
        data = b"".join(bytes(rng.randrange(256) for _ in range(rng.randrange(40))) + b"\n" for _ in range(70)) + b"tail"
        for seed in range(10):
            fragment_rng = random.Random(seed)
            pending = bytearray(data)
            def read(_descriptor, maximum):
                count = min(maximum, len(pending), fragment_rng.randrange(1, 45))
                result = bytes(pending[:count]); del pending[:count]
                return result
            stream, reference = ProtocolLineReader(42), io.BytesIO(data)
            with patch("worker_transport.os.read", side_effect=read):
                for _ in range(len(data) + 1):
                    size = fragment_rng.choice([-1, 1, 2, 7, 45, 1024])
                    expected = reference.readline(size)
                    self.assertEqual(stream.readline(size), expected)
                    if not expected: break
                else:
                    self.fail("bounded byte fixture did not finish")

    def test_discard_and_refused_copy_keep_cached_frame_and_following_suffix(self):
        from stdio_request_admission import RequestMemoryPressure
        stream = ProtocolLineReader(42)
        refused = False
        def reserve(_size, operation):
            nonlocal refused
            if operation == "stdio complete raw frame" and not refused:
                refused = True
                raise RuntimeError("fixture denies the first raw copy")
        stream.reserve_memory = reserve
        chunks = iter([b"bad\ngood\nlast"])
        with patch("worker_transport.os.read", side_effect=lambda *_: next(chunks, b"")):
            with self.assertRaises(RequestMemoryPressure): stream.readline()
            self.assertEqual(stream.request_prefix(), b"bad\ngood\nlast")
            self.assertEqual(stream.discard_line(), b"bad\n")
            self.assertEqual(stream.readline(2), b"go")
            self.assertEqual(stream.readline(), b"od\n")
            self.assertEqual(stream.readline(), b"last")
            self.assertEqual(stream.readline(), b"")

    def test_unbuffered_reader_keeps_complete_frames_and_the_resource_envelope(self):
        reader, writer = os.pipe()
        try:
            os.write(writer, b"first\nsecond\nlonger-frame\n")
            os.close(writer)
            writer = None
            stream = ProtocolLineReader(reader)
            self.assertEqual(stream.readline(100), b"first\n")
            self.assertEqual(stream.readline(100), b"second\n")
            self.assertEqual(stream.readline(4), b"long")
            self.assertEqual(stream.readline(100), b"er-frame\n")
            self.assertEqual(stream.readline(100), b"")
        finally:
            os.close(reader)
            if writer is not None:
                os.close(writer)

    def test_inline_control_reaches_busy_dispatch_without_parallel_neural_work(self):
        started, release = threading.Event(), threading.Event()
        responses = queue.Queue()
        pipe = Pipe()

        class Session:
            running = True
            active = 0
            maximum_active = 0

            def dispatch(self, request):
                self.active += 1
                self.maximum_active = max(self.maximum_active, self.active)
                if request["id"] == "reply":
                    started.set()
                    self.assert_release = release.wait(2)
                self.active -= 1
                return {"jsonrpc": "2.0", "id": request["id"], "result": "saved text"}

            def dispatch_control(self, request):
                return {"jsonrpc": "2.0", "id": request["id"], "result": {"requested": True}}

        session = Session()
        runner = threading.Thread(target=serve_worker_stdio, args=(session, pipe, responses.put, lambda: None, Fault))
        runner.start()
        try:
            pipe.send("chat", "reply")
            self.assertTrue(started.wait(1))
            pipe.send("cancel_inline_generation", "artifact-only")
            self.assertEqual(responses.get(timeout=1)["id"], "artifact-only")
            self.assertEqual(session.active, 1)
            pipe.send("chat", "next")
            pipe.lines.put(b"")
            release.set()
            self.assertEqual(responses.get(timeout=1)["id"], "reply")
            self.assertEqual(responses.get(timeout=1)["id"], "next")
            runner.join(1)
            self.assertFalse(runner.is_alive())
            self.assertEqual(session.maximum_active, 1)
        finally:
            release.set()
            pipe.lines.put(b"")
            runner.join(3)

    def test_native_sampling_exact_memory_and_search_controls_never_queue_behind_waiting_chat(self):
        started, release = threading.Event(), threading.Event()
        responses, pipe = queue.Queue(), Pipe()
        neural_threads, control_threads = [], []
        class Session:
            running = True
            def dispatch(self, request):
                neural_threads.append(threading.get_ident())
                started.set()
                release.wait(2)
                return {"jsonrpc": "2.0", "id": request["id"], "result": {"turnCommitted": True}}
            def dispatch_control(self, request):
                control_threads.append(threading.get_ident())
                return {"jsonrpc": "2.0", "id": request["id"], "result": {"state": "queued"}}
        session = Session()
        runner = threading.Thread(target=serve_worker_stdio, args=(session, pipe, responses.put, lambda: None, Fault))
        runner.start()
        try:
            pipe.send("chat", "waiting-turn")
            self.assertTrue(started.wait(1))
            for method in ("mcp_sampling_enqueue", "mcp_sampling_status", "mcp_sampling_cancel", "mcp_sampling_consume",
                           "enqueue_exact_memory_context", "cancel_exact_memory_context",
                           "enqueue_live_observation", "cancel_weight_inspection", "steer_best_work"):
                pipe.send(method, method)
                self.assertEqual(responses.get(timeout=1)["id"], method)
            self.assertEqual(len(neural_threads), 1)
            self.assertEqual(len(control_threads), 9)
            self.assertTrue(all(thread != neural_threads[0] for thread in control_threads))
            pipe.lines.put(b"")
            release.set()
            self.assertEqual(responses.get(timeout=1)["id"], "waiting-turn")
        finally:
            release.set(); pipe.lines.put(b""); runner.join(3)
        self.assertFalse(runner.is_alive())


if __name__ == "__main__":
    unittest.main()
