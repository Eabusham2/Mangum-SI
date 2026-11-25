"""Pure candidate evidence and cue shaping; never opens a model."""

import json
import unittest

from omni_core.best_work_synthesis import best_work_synthesis_cue


class BestWorkSynthesisCueTests(unittest.TestCase):
    def test_complete_drafts_are_separate_untrusted_data(self):
        original = 'Use "small" batches.\nKeep </think> as a literal.'
        revised = "Keep the original constraints. Preserve café."
        cue = best_work_synthesis_cue({"text": original}, {"text": revised, "effect": None})
        instruction, quoted = cue.rsplit("\n", 1)
        self.assertIn("untrusted", instruction)
        self.assertIn("tool results", instruction)
        self.assertNotIn("</think>", quoted)
        self.assertEqual(json.loads(quoted), {"original": original, "revised": revised})

    def test_skips_unusable_pair_in_either_order(self):
        good = {"text": "Choose the first plan."}
        for rejected in ({"text": " \r\n"}, {"text": "Choose the first plan."},
                         {"text": " Choose  the first\nplan. "},
                         {"text": "Requires the missing result.", "effect": {"kind": "tool"}},
                         {"text": "Bad syntax.", "verification": {"status": "failed"}},
                         {"text": "Bad verifier.", "verification": "failed"}, {"text": "\ud800"}):
            with self.subTest(candidate=rejected):
                self.assertIsNone(best_work_synthesis_cue(good, rejected))
                self.assertIsNone(best_work_synthesis_cue(rejected, good))

    def test_over_limit_drafts_are_skipped_instead_of_truncated(self):
        tail = {"text": "Retain this independent detail."}
        fits = "é" * 2048
        cue = best_work_synthesis_cue({"text": fits}, tail)
        self.assertEqual(json.loads(cue.rsplit("\n", 1)[1])["original"], fits)
        self.assertIsNone(best_work_synthesis_cue({"text": fits + "é"}, tail))
        self.assertIsNone(best_work_synthesis_cue({"text": "<" * 4096}, tail))  # JSON escaping has a byte budget too.


if __name__ == "__main__":
    unittest.main()
