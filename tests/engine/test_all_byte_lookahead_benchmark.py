"""The exhaustive lookahead switch is component-only, never a runtime setting."""
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

from tests.engine.tools import benchmark_staged_readout as B


class AllByteLookaheadBenchmarkCases(unittest.TestCase):
    def test_children_use_the_real_two_draw_frontier_without_special_ids(self):
        codec, frontier = B.T.ByteTokenizer(), B.U.Utf8TextBoundary()
        expected = [*range(1, 0x80), *range(0xC2, 0xE0)]
        self.assertEqual(B._literal_children(frontier, codec, 2),
                         tuple(byte + codec.byte_offset for byte in expected))
        frontier.accept(0xE0 + codec.byte_offset)
        self.assertEqual(B._literal_children(frontier, codec, 2),
                         tuple(byte + codec.byte_offset for byte in range(0xA0, 0xC0)))

    def test_default_cli_preserves_lookup_and_all_byte_is_opt_in(self):
        for args, expected in (([], False), (["--all-byte-one-step"], True)):
            output = StringIO()
            with patch.object(B, "benchmark", return_value={"productionEnabled": False}) as run:
                with redirect_stdout(output):
                    B.main(args)
                run.assert_called_once_with(lookup=not expected, all_byte_one_step=expected)
            self.assertEqual(json.loads(output.getvalue()), {"productionEnabled": False})

    def test_all_byte_mode_cannot_be_combined_with_an_incumbent_proposer(self):
        with self.assertRaisesRegex(ValueError, "separate, fixed component scenario"):
            B.benchmark(lookup=True, all_byte_one_step=True)
