"""Constructor-free coverage for the optional Native16 packed-row lane."""

import inspect
import math
import struct
import sys
import unittest
from unittest.mock import patch

from omni_core import jsonl_span_runtime as runtime
from omni_core import packed_vsa_vectors as validator
from omni_core import paged_vector_scoring as scorer
from omni_core import weighted_vsa_row as codec
from omni_core.acceleration import acceleration_scope


class Native16PagedScoreGroupsTests(unittest.TestCase):
    def _with_startup_witness(self):
        if not runtime.legacy:
            self.skipTest("The word lane is limited to the qualified legacy runtime")
        context = patch.object(runtime, "_witness", None)
        context.start()
        self.addCleanup(context.stop)
        if not runtime.initialize_at_worker_startup():
            self.skipTest("No compatible startup-owned code witness")

    @staticmethod
    def _row():
        dimensions = 1027
        # All three signs, distinct strengths, resistance, three-coordinate
        # tail and repeated opposite-sign contacts on the same coordinates.
        packed = bytes((0x24, 0x96, 0x49, 0x55)) * 64 + b"\x64"
        states = bytes(range(256)) * 4 + b"\xff\x70\xf3"
        contacts = (codec.CONTACT.pack(0, 0x56, 0xf0) + codec.CONTACT.pack(0, 0x54, 0x08)
                    + codec.CONTACT.pack(dimensions - 1, 0x56, 0x0f))
        cue = tuple((-1.0, 0.0, 1.0)[i % 3] for i in range(dimensions))
        return codec.make_payload(packed, states, contacts, dimensions), cue, math.sqrt(math.fsum(x * x for x in cue))

    def test_wide_native16_scores_have_identical_float_bits(self):
        self._with_startup_witness()
        payload, cue, norm = self._row()
        reference = scorer._packed_cosine(cue, norm, payload, len(cue),
            decoder=lambda raw, width: codec.iter_weighted_levels(raw, width))
        reads = []

        class RecordGroups(tuple):
            def __getitem__(self, index):
                reads.append(index)
                return super().__getitem__(index)

        with patch.object(codec, "_BASE_LEVELS", RecordGroups(codec._BASE_LEVELS)):
            candidate = scorer._packed_cosine(cue, norm, payload, len(cue))
        self.assertEqual(len(reads), 256)
        self.assertEqual(struct.pack("<d", reference), struct.pack("<d", candidate))
        reads.clear()
        with acceleration_scope(False), patch.object(codec, "_BASE_LEVELS", RecordGroups(codec._BASE_LEVELS)), patch.object(
                scorer, "_grouped_score_input", side_effect=AssertionError("optional paged scoring while Off")):
            baseline = scorer._packed_cosine(cue, norm, payload, len(cue))
            literal_levels = tuple(codec.iter_weighted_levels(payload, len(cue), _paged_score=codec._SCORE_KEY))
        self.assertEqual(reads, [])
        self.assertEqual(literal_levels, tuple(codec.iter_weighted_levels(payload, len(cue))))
        self.assertEqual(struct.pack("<d", reference), struct.pack("<d", baseline))

    def test_word_validation_is_bounded_and_preserves_error_precedence(self):
        self._with_startup_witness()
        widths = []
        from_bytes = validator._ROW_FROM_BYTES

        def read_word(value, order):
            widths.append(len(value))
            return from_bytes(value, order)

        complete, width = 513, 4 * 513 + 1
        good = b"\x55" * complete + b"\x54"
        with patch.object(validator, "_ROW_FROM_BYTES", read_word):
            validator._validate_packed_row(good, width)
            self.assertEqual(widths, [256, 256, 1])
            widths.clear()
            with self.assertRaisesRegex(ValueError, "row width"):
                validator._validate_packed_row(good + b"\xff", width)
            self.assertEqual(widths, [])
            with self.assertRaisesRegex(ValueError, "reserved two-bit code"):
                validator._validate_packed_row(b"\x55" * 256 + b"\xc0" + b"\x55" * 256 + b"\x00", width)
            self.assertEqual(widths, [256, 256])
            widths.clear()
            with self.assertRaisesRegex(ValueError, "non-canonical zero padding"):
                validator._validate_packed_row(b"\x55" * complete + b"\x00", width)
            self.assertEqual(widths, [256, 256, 1])

    def test_subclass_and_refused_optional_scratch_take_literal_validation(self):
        self._with_startup_witness()
        reads = []

        class ObservedRow(bytes):
            def __getitem__(self, index):
                reads.append(index)
                return super().__getitem__(index)

        good = b"\x55" * 513
        with patch.object(validator, "_ROW_FROM_BYTES", side_effect=MemoryError("optional scratch")) as attempt:
            validator._validate_packed_row(ObservedRow(good), 2049)
            self.assertEqual(reads, [slice(None, 512), -1])
            attempt.assert_not_called()
            validator._validate_packed_row(good, 2049)
            attempt.assert_called_once()
            with self.assertRaisesRegex(ValueError, "reserved two-bit code"):
                validator._validate_packed_row(b"\xff" + good[1:], 2049)

    def test_late_observer_preserves_stop_in_original_decoder(self):
        self._with_startup_witness()
        payload, cue, norm = self._row()
        decode = codec.iter_weighted_levels
        lines, first = inspect.getsourcelines(decode)
        terminal_line = first + next(i for i, line in enumerate(lines) if line == "    for coordinate in range(dimensions):\n")
        stopped = InterruptedError("original Native16 decoder Stop")
        original_parse = codec.payload_parts
        code = decode.__code__

        def observer(frame, event, _argument):
            if frame.f_code is code and event == "line" and frame.f_lineno == terminal_line:
                raise stopped
            return observer

        def parse(data, size):
            parts = original_parse(data, size)
            frame = sys._getframe(1)
            self.assertIs(frame.f_code, code)
            frame.f_trace = observer
            sys.settrace(observer)
            return parts

        try:
            with patch.object(codec, "payload_parts", parse), self.assertRaises(InterruptedError) as caught:
                scorer._packed_cosine(cue, norm, payload, len(cue))
            self.assertIs(caught.exception, stopped)
        finally:
            sys.settrace(None)

    def test_custom_decoder_boolean_keeps_enumerate_order(self):
        payload, cue, norm = self._row()

        def wrong(*_arguments):
            self.fail("the original enumerate must already have been selected")

        class FalseyDecoder:
            def __bool__(self):
                scorer.enumerate = wrong
                return False

        with patch.object(scorer, "enumerate", enumerate, create=True):
            reference = scorer._packed_cosine(cue, norm, payload, len(cue), decoder=lambda *args: codec.iter_weighted_levels(*args))
            result = scorer._packed_cosine(cue, norm, payload, len(cue), decoder=FalseyDecoder())
        self.assertEqual(struct.pack("<d", reference), struct.pack("<d", result))

    def test_changed_decoder_code_does_not_receive_private_argument(self):
        self._with_startup_witness()
        payload, cue, norm = self._row()

        def changed(data, size):
            yield 1

        original = codec.iter_weighted_levels
        reference = scorer._packed_cosine(cue, norm, payload, len(cue), decoder=changed)
        retained = original.__code__
        try:
            original.__code__ = changed.__code__
            result = scorer._packed_cosine(cue, norm, payload, len(cue))
        finally:
            original.__code__ = retained
        self.assertEqual(struct.pack("<d", reference), struct.pack("<d", result))


if __name__ == "__main__":
    unittest.main()
