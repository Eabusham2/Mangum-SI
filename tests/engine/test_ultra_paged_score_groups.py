"""Constructor-free contracts for the optional Ultra packed-row scorer."""

import math
import struct
import sys
import unittest
from unittest.mock import patch

from omni_core import jsonl_span_runtime as runtime
from omni_core import paged_vector_scoring as scoring
from omni_core import ultra_connections as connections
from omni_core import ultra_vsa_row as codec


class UltraPagedScoreGroupsTests(unittest.TestCase):
    def _with_startup_witness(self):
        if not runtime.legacy:
            self.skipTest("The grouped decoder is limited to the qualified legacy runtime")
        context = patch.object(runtime, "_witness", None)
        context.start()
        self.addCleanup(context.stop)
        if not runtime.initialize_at_worker_startup():
            self.skipTest("No compatible startup-owned code witness")

    @staticmethod
    def _row(dimensions=1025):
        signs = [i % 3 - 1 for i in range(dimensions)]
        strengths = [i % 26 + 1 for i in range(dimensions)]
        resistance = [i % 16 for i in range(dimensions)]
        matrix = connections.UltraConnectionMatrix.from_values(1, dimensions, signs, strengths, resistance)
        matrix = matrix.with_parallel_contacts((connections.UltraContact(0, 0, 1, 26, 12),
            connections.UltraContact(0, 0, -1, 5, 5), connections.UltraContact(0, dimensions - 1, -1, 3, 4)))
        cue = tuple(float(sign) for sign in signs)
        return codec.matrix_payload(matrix), cue, math.sqrt(math.fsum(item * item for item in cue))

    def test_wide_grouped_cosine_preserves_score_bits_repeats_and_tail(self):
        self._with_startup_witness()
        payload, cue, norm = self._row()
        # The wrapper forces the actual original two-argument decode path.
        reference = scoring._packed_cosine(cue, norm, payload, len(cue),
            decoder=lambda data, size: codec.iter_weighted_levels(data, size))
        with patch.object(codec, "_score_underlying_reads_are_literal",
                wraps=codec._score_underlying_reads_are_literal) as proof:
            result = scoring._packed_cosine(cue, norm, payload, len(cue), decoder=codec.iter_weighted_levels)
        self.assertEqual(proof.call_count, 1)
        self.assertEqual(struct.pack("<d", result), struct.pack("<d", reference))

    def test_custom_decoder_keeps_enumerate_resolution_order(self):
        def wrong(*_):
            self.fail("enumerate must have been picked before the custom decoder ran")

        def custom(_data, _size):
            scoring.enumerate = wrong
            return iter((1, -1))

        try:
            score = scoring._packed_cosine((1.0, -1.0), math.sqrt(2), b"", 2, decoder=custom)
            self.assertAlmostEqual(score, 1.0)
        finally:
            del scoring.enumerate

    def test_observer_installed_by_original_row_validation_keeps_stop(self):
        self._with_startup_witness()
        payload, cue, norm = self._row()
        read_code = connections._read.__code__
        contact_code = connections.UltraConnectionMatrix.contact.__code__
        original_parse = codec.row_matrix
        stop = InterruptedError("Stop in the original scalar read")

        def observe(frame, event, _argument):
            if event == "call" and frame.f_code is read_code and frame.f_back.f_code is contact_code:
                raise stop

        def parse(data, size):
            matrix = original_parse(data, size)
            sys.setprofile(observe)
            return matrix

        try:
            with patch.object(codec, "row_matrix", parse), self.assertRaises(InterruptedError) as caught:
                scoring._packed_cosine(cue, norm, payload, len(cue), decoder=codec.iter_weighted_levels)
            self.assertIs(caught.exception, stop)
        finally:
            sys.setprofile(None)


if __name__ == "__main__":
    unittest.main()
