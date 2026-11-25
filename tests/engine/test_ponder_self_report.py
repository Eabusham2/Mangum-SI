import hashlib
import importlib
import sys
import types
import unittest
from pathlib import Path
from threading import Event, RLock
from unittest.mock import patch

import torch

PACKAGE = "_omni_ponder_self_report_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
sys.modules[PACKAGE] = package
PONDER = importlib.import_module(PACKAGE + ".ponder_self_report")
bind_chat_self_wait = importlib.import_module(PACKAGE + ".chat_self_wait").bind_chat_self_wait
assert_raises = unittest.TestCase().assertRaisesRegex
PRIVATE_CANDIDATE = PONDER.PRIVATE_CANDIDATE
decode_ponder_self_report = PONDER.decode_ponder_self_report
emit_registered_action = PONDER.emit_registered_action
finalize_registered_action = PONDER.finalize_registered_action
publication_frames = PONDER.publication_frames
validate_publication_frame = PONDER.validate_publication_frame
PonderPublicationTracker = PONDER.PonderPublicationTracker


class FakeHead:
    def __init__(self, arguments, *, grounded=1):
        self.arguments = arguments
        self.grounded_steps = torch.tensor(grounded)
        self.calls = []

    @staticmethod
    def schema_features(tool_id, action, schema):
        assert (tool_id, action) == ("brain.ponder", "self-report")
        assert schema["actionInputSchemas"][action]["required"] == ["emit"]
        return torch.zeros(64)

    def decode(self, neural_state, features, **options):
        self.calls.append((neural_state.clone(), features.clone(), dict(options)))
        return {"arguments": self.arguments, "meanTokenProbability": 0.99}


class FakeDecoder:
    def __init__(self, head):
        self.action_argument_head = head


def candidate(text="I can share a tentative summary of what changed."):
    head = FakeHead({"emit": True, "text": text})
    value = decode_ponder_self_report(
        FakeDecoder(head), torch.zeros((1, 8)), phase="pre-speech",
        max_output_bytes=100_000,
    )
    assert value is not None
    assert head.calls[0][2]["allow_declared_training"] is True
    assert head.calls[0][2]["minimum_mean_probability"] == 0.90
    return value


def test_grounded_model_can_choose_emit_or_silence_without_canned_text():
    value = candidate("my own exact report")
    assert value["text"] == "my own exact report"
    assert value["hiddenPromptUsed"] is False
    assert value["selfReportNotChainOfThought"] is True
    assert decode_ponder_self_report(
        FakeDecoder(FakeHead({"emit": False}, grounded=1)),
        torch.zeros((1, 8)), phase="pre-speech", max_output_bytes=100,
    ) is None
    assert decode_ponder_self_report(
        FakeDecoder(FakeHead({"emit": True, "text": "not grounded"}, grounded=0)),
        torch.zeros((1, 8)), phase="pre-speech", max_output_bytes=100,
    ) is None


def test_publication_is_utf8_safe_ordered_and_finally_hash_bound():
    text = "é" * 10_000
    action = {"kind": "ponder", "actionId": "a" * 32, "arguments": {PRIVATE_CANDIDATE: candidate(text)}}
    emitted = []
    emit_registered_action(lambda kind, value: emitted.append((kind, value)), action)
    assert emitted[0][0] == "action"
    frames = [validate_publication_frame(value) for kind, value in emitted[1:] if kind == "ponder-self-report"]
    assert len(frames) > 1
    assert "".join(frame["delta"] for frame in frames) == text
    assert [frame["chunkIndex"] for frame in frames] == list(range(len(frames)))
    assert frames[-1]["textSha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert frames[-1]["totalBytes"] == len(text.encode())
    assert action["arguments"]["ponderSelfReport"]["state"] == "complete"
    assert PRIVATE_CANDIDATE not in action["arguments"]


def test_stopped_publication_exposes_only_frames_accepted_before_stop():
    action = {"kind": "ponder", "actionId": "b" * 32, "arguments": {PRIVATE_CANDIDATE: candidate("z" * 40_000)}}
    emitted = []

    def stop_after_first(kind, value):
        emitted.append((kind, value))
        if kind == "ponder-self-report":
            raise RuntimeError("stop")

    with assert_raises(RuntimeError, "stop"):
        emit_registered_action(stop_after_first, action)
    frames = [value for kind, value in emitted if kind == "ponder-self-report"]
    assert len(frames) == 1
    assert frames[0]["publicationComplete"] is False
    assert "ponderSelfReport" not in action["arguments"]
    assert PRIVATE_CANDIDATE in action["arguments"]


def test_nonstream_finalization_retains_the_actual_model_report():
    action = {"kind": "ponder", "actionId": "c" * 32, "arguments": {PRIVATE_CANDIDATE: candidate("saved report")}}
    report = finalize_registered_action(action)
    assert report is not None
    assert report["text"] == "saved report"
    assert report["textSha256"] == hashlib.sha256(b"saved report").hexdigest()
    assert list(publication_frames(report))[-1]["publicationComplete"] is True


def test_worker_tracker_requires_preceding_action_exact_order_and_only_one_report():
    action = {"kind": "ponder", "actionId": "d" * 32}
    report = finalize_registered_action({"kind": "ponder", "actionId": "d" * 32,
        "arguments": {PRIVATE_CANDIDATE: candidate("tracked report")}})
    frames = list(publication_frames(report))
    tracker = PonderPublicationTracker()
    with assert_raises(ValueError, "preceding"):
        tracker.accept(frames[0], [])
    assert tracker.accept(frames[0], [action])["publicationComplete"] is True
    with assert_raises(ValueError, "order or identity"):
        tracker.accept(frames[0], [action])


def test_single_frame_stays_independent_and_installs_completion_only_after_publication():
    for text in ("x" * 1024, "aé🧠Z" * 128):
        issued = candidate(text)
        action = {"kind": "ponder", "actionId": "e" * 32, "arguments": {PRIVATE_CANDIDATE: issued}}
        tracker, visible, frames = PonderPublicationTracker(), [], []

        def emit(kind, value):
            assert action["arguments"] == {PRIVATE_CANDIDATE: issued}
            if kind == "action":
                visible.append(value["action"])
                assert value["action"]["arguments"]["ponderSelfReport"]["state"] == "publishing"
            else:
                assert kind == "ponder-self-report"
                frames.append(tracker.accept(value, visible))
                assert value["delta"] is not issued["text"]

        emit_registered_action(emit, action)
        assert len(frames) == 1
        frame, = frames
        assert (frame["delta"], frame["byteOffset"], frame["chunkIndex"], frame["publicationComplete"]) == (text, 0, 0, True)
        assert action["arguments"]["ponderSelfReport"]["state"] == "complete"


def test_genuine_action_callback_can_set_the_frame_cap_and_tracker_keeps_exact_offsets():
    text = "A🧠éZ🧠q"
    action = {"kind": "ponder", "actionId": "a" * 32, "arguments": {PRIVATE_CANDIDATE: candidate(text)}}
    tracker, visible, frames = PonderPublicationTracker(), [], []

    def emit(kind, value):
        if kind == "action":
            visible.append(value["action"])
            PONDER.FRAME_BYTES = 4
        else: frames.append(tracker.accept(value, visible))

    with patch.object(PONDER, "FRAME_BYTES", 16 * 1024): emit_registered_action(emit, action)
    assert [frame["delta"] for frame in frames] == ["A", "🧠", "éZ", "🧠", "q"]
    assert [frame["byteOffset"] for frame in frames] == [0, 1, 5, 8, 12]
    assert [frame["publicationComplete"] for frame in frames] == [False, False, False, False, True]


def test_original_stop_and_quiet_publication_callbacks_keep_the_same_effect_order():
    for boundary in ("action", "ponder-self-report", None):
        issued = candidate("short already-decoded report")
        action = {"kind": "ponder", "actionId": "a" * 32, "arguments": {PRIVATE_CANDIDATE: issued}}
        stop = InterruptedError("stop at the real publication callback")
        observed = []

        def emit(kind, _value):
            observed.append(kind)
            if kind == boundary: raise stop

        quiet = Event()
        if boundary is None: quiet.set()
        session = types.SimpleNamespace(self_wait_requested=quiet)
        lock = RLock()
        with bind_chat_self_wait(session, lock):
            if boundary is None:
                emit_registered_action(emit, action)
                assert observed == []
            else:
                with assert_raises(InterruptedError, "stop at the real publication") as caught:
                    emit_registered_action(emit, action)
                assert caught.exception is stop
                assert observed == (["action"] if boundary == "action" else ["action", "ponder-self-report"])
        assert action["arguments"] == {PRIVATE_CANDIDATE: issued}


def test_opaque_iterators_and_malformed_scalar_keep_the_literal_fallback():
    def report(text):
        return {"id": "fixture", "actionId": "a" * 32, "phase": "mid-generation", "text": text,
            "emittedBytes": 1, "textSha256": "ignored by direct framing"}

    class Custom(str):
        def __str__(self): return self
        def __iter__(self): return iter(("Q", "🧠", "X"))
        def __getitem__(self, _where): raise AssertionError("must not slice custom iterators")

    with patch.object(PONDER, "FRAME_BYTES", 4):
        assert [frame["delta"] for frame in publication_frames(report(Custom("unrelated input")))] == ["Q", "🧠", "X"]
        iterator = publication_frames(report("already valid chunks" + "\ud800" + "tail"))
        with assert_raises(UnicodeEncodeError, "surrogates not allowed") as caught: next(iterator)
        assert (caught.exception.object, caught.exception.start, caught.exception.end) == ("\ud800", 0, 1)


def test_framing_preserves_native_encode_observations_and_singleton_identity():
    text = "🧠😀"
    report = {"id": "fixture", "actionId": "a" * 32, "phase": "mid-generation", "text": text,
        "emittedBytes": 8, "textSha256": hashlib.sha256(text.encode()).hexdigest()}
    events, code = [], publication_frames.__code__
    stop = InterruptedError("stop on the second scalar encode")

    def observe(frame, kind, call):
        if frame.f_code is code and kind == "c_call" and call.__name__ == "encode": events.append(call.__self__)

    previous = sys.getprofile()
    with patch.object(PONDER, "FRAME_BYTES", 4):
        sys.setprofile(observe)
        try: frames = list(publication_frames(report))
        finally: sys.setprofile(previous)
        assert events == ["🧠", "😀", "🧠", "😀"]
        assert frames[0]["delta"] is events[0] is events[2]
        assert frames[1]["delta"] is events[1] is events[3]

        def stop_at_original_call(frame, kind, call):
            if frame.f_code is code and kind == "c_call" and call.__name__ == "encode" and call.__self__ == "😀": raise stop

        sys.setprofile(stop_at_original_call)
        try:
            with assert_raises(InterruptedError, "stop on the second scalar encode") as caught: next(publication_frames(report))
            assert caught.exception is stop
        finally: sys.setprofile(previous)


def load_tests(_loader, _tests, _pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(case) for name, case in globals().items() if name.startswith("test_"))


if __name__ == "__main__": unittest.main()
