"""Bounded byte hints only: no brain construction or sampler calls."""
import unittest

from omni_core.heuristic_draft import mixed_lookup_paths


def tokens(text):
    return tuple(byte + 3 for byte in text)


class HeuristicDraftTests(unittest.TestCase):
    def test_preserves_two_real_offers_and_adds_a_deterministic_trie_hint(self):
        lookup = (tokens(b"er"), tokens(b"rn"), tokens(b"re"))
        expected = (*lookup[:2], tokens(b"n "))
        self.assertEqual(mixed_lookup_paths(tokens(b"    retur"), lookup, depth=2), expected)
        self.assertEqual(mixed_lookup_paths(tokens(b"    retur"), lookup, depth=2), expected)

    def test_repeats_fill_with_the_third_stock_offer(self):
        lookup = (tokens(b"n "), tokens(b"n "), tokens(b"rn"))
        self.assertEqual(mixed_lookup_paths(tokens(b"retur"), lookup, depth=2), (lookup[0], lookup[2]))
        lookup = (tokens(b"er"), tokens(b"rn"), tokens(b"re"))
        self.assertEqual(mixed_lookup_paths(tokens(b"?" * 64 + b"zz"), lookup, depth=2), lookup)

    def test_indentation_and_delimiters_are_only_bounded_guesses(self):
        self.assertEqual(mixed_lookup_paths(tokens(b"if x:\n"), (), depth=2), (tokens(b"  "),))
        self.assertEqual(mixed_lookup_paths(tokens(b"if x:\n  y\n "), (), depth=2), (tokens(b" "),))
        self.assertEqual(mixed_lookup_paths(tokens(b"f("), (), depth=2), (tokens(b")"),))
        self.assertEqual(mixed_lookup_paths(tokens(b"retur"), (tokens(b"xx"),), depth=1),
                         (tokens(b"x"), tokens(b"n")))

    def test_rules_never_read_across_a_structural_token(self):
        old = (tokens(b"go"), tokens(b"on"), tokens(b"it"))
        self.assertEqual(mixed_lookup_paths(tokens(b"retur") + (259,), old, depth=2), old)
        self.assertEqual(mixed_lookup_paths(tokens(b"retur"), (), depth=3), ())
        self.assertEqual(mixed_lookup_paths(tokens(b"impor"), (), depth=True), ())


if __name__ == "__main__":
    unittest.main()
