"""No Torch/model: validated provisional lookup versus a suffix oracle."""
import itertools
import sys
import unittest
from unittest.mock import patch

from omni_core import native_draft_lookup as draft_lookup
from omni_core.acceleration import acceleration_scope
from omni_core.native_draft_lookup import _walk_text_lookup, lookup_competitors, text_lookup_frontier
from omni_core.utf8_text_boundary import Utf8TextBoundary


def oracle(tokens, depth, eos):
    copy, suffix, votes = (0, 0), (0, 0), {}
    for end in range(1, len(tokens)):
        length = 0
        while length < end and tokens[end - length - 1] == tokens[-length - 1]:
            length += 1
        if length >= 2:
            suffix = max(suffix, (length, end))
            if len(tokens) - end >= depth:
                copy = max(copy, (length, end))
        if length >= 4:
            vote = tokens[end]
            votes[vote] = (votes.get(vote, (0, 0))[0] + 1, end)
    result = []
    for _, end in (copy, suffix, max(votes.values(), default=(0, 0))):
        if not end:
            continue
        path = []
        for token in tokens[end:end + depth]:
            path.append(token)
            if token == eos:
                break
        if tuple(path) not in result:
            result.append(tuple(path))
    return tuple(result)


class NativeDraftLookupTests(unittest.TestCase):
    def test_off_uses_the_reference_without_touching_a_loaded_native_drafter(self):
        tokens = (3, 4, 5, 6, 11, 3, 4, 5, 6, 13, 3, 4, 5, 6)
        expected = oracle(tokens, 4, 2)
        batch = tuple(oracle(tokens, depth, 2) for depth in range(1, 5))
        with patch.object(draft_lookup, "_PACKED_READY", True), \
                patch.object(draft_lookup, "_PACKED_COPY", return_value=expected) as native, \
                patch.object(draft_lookup, "_PACKED_DEPTHS", return_value=batch) as depths, \
                patch.object(draft_lookup, "_COPY_OBSERVERS_QUALIFIED", return_value=True):
            with acceleration_scope(False):
                self.assertEqual(lookup_competitors(tokens, vocabulary=261, depth=4), expected)
                self.assertEqual(draft_lookup.lookup_competitors_by_depth(tokens, vocabulary=261, max_depth=4), batch)
                native.assert_not_called()
                depths.assert_not_called()
            self.assertEqual(lookup_competitors(tokens, vocabulary=261, depth=4), expected)
            self.assertEqual(draft_lookup.lookup_competitors_by_depth(tokens, vocabulary=261, max_depth=4), batch)
            native.assert_called_once_with(tokens, 4, 2)
            depths.assert_called_once_with(tokens, 4, 2)

    def test_optional_copy_extension_is_probed_only_on_a_qualified_enabled_lookup(self):
        tokens = (3, 4, 5, 11, 3, 4, 5)
        with patch.object(draft_lookup, "_PACKED_READY", False), patch.object(draft_lookup, "_PACKED_COPY", None), \
                patch.object(draft_lookup, "_PACKED_DEPTHS", None), \
                patch.object(draft_lookup, "_packed_copy_lookup", return_value=None) as probe:
            with acceleration_scope(False):
                self.assertEqual(lookup_competitors(tokens, vocabulary=261, depth=2), oracle(tokens, 2, 2))
                probe.assert_not_called()
            lookup_competitors(tokens, vocabulary=261, depth=2)
            draft_lookup.lookup_competitors_by_depth(tokens, vocabulary=261, max_depth=4)
            probe.assert_called_once_with()

    def test_depth_batch_preserves_each_cutoff_and_rechecks_the_source(self):
        # The near copy is ineligible at larger depths. Then correct one
        # token near the old copy while leaving the suffix and width intact.
        original = (3, 4, 5, 6, 11, 12, 15, 16, 3, 4, 5, 6, 23, 3, 4, 5, 6)
        corrected = original[:11] + (77,) + original[12:]
        cases = (original, corrected, (9,) * 1024, tuple(range(256)) * 4, original)
        for tokens in cases:
            for eos in (2, 6):
                want = tuple(oracle(tokens, depth, eos) for depth in range(1, 9))
                self.assertEqual(draft_lookup.lookup_competitors_by_depth(
                    tokens, vocabulary=261, max_depth=8, eos_id=eos), want)
        want = tuple(oracle(corrected, depth, 2) for depth in range(1, 5))
        with patch.object(draft_lookup, "_PACKED_DEPTHS", side_effect=AssertionError("bypassed observer")):
            profile = sys.getprofile()
            try:
                sys.setprofile(lambda *_args: None)
                self.assertEqual(draft_lookup.lookup_competitors_by_depth(corrected, vocabulary=261, max_depth=4), want)
            finally:
                sys.setprofile(profile)

    def test_installed_copy_port_matches_oracle_without_bypassing_observers(self):
        draft_lookup._initialize_packed_copy()
        port = draft_lookup._PACKED_COPY
        if port is None:
            self.skipTest("qualified native copy extension is unavailable")
        for n in (32, 128, 512, 1024):
            pattern = (5, 2, 9, 260, 257)
            periodic = (pattern * n)[:n]
            almost = periodic[:n // 2] + (13,) + periodic[n // 2 + 1:]
            late_copy = (4,) * (n - 13) + (7, 8, 9, 10, 2, 6, 7, 8, 9, 10, 12, 7, 8)
            fixtures = [periodic, almost, late_copy, (6,) * n, tuple(i % 261 for i in range(n))]
            if n >= 512:
                # The decoded tail has one last ID. Exercise both sparse
                # newest-first matches and saturation away from that tail.
                sparse = [3 + i % 247 for i in range(n)]
                suffix = (249, 252, 255, 260)
                sparse[n // 2:n // 2 + 5] = suffix + (2,)
                sparse[-4:] = suffix
                saturated = sparse.copy()
                for i in range(16, 80, 8):
                    saturated[i:i + 4] = suffix
                fixtures.extend((tuple(sparse), tuple(saturated)))
            for data in fixtures:
                for depth in range(1, 9):
                    for eos in (2, 260):
                        expected = oracle(data, depth, eos)
                        self.assertEqual(port(data, depth, eos), expected)
                        self.assertEqual(lookup_competitors(data, vocabulary=261, depth=depth, eos_id=eos), expected)

        profile = sys.getprofile()
        calls = []
        try:
            def record(_frame, event, function):
                if event == "c_call" and function is port:
                    calls.append(function)
            sys.setprofile(record)
            result = lookup_competitors(almost, vocabulary=261, depth=8)
        finally:
            sys.setprofile(profile)
        self.assertEqual(result, oracle(almost, 8, 2))
        self.assertEqual(calls, [])

    def test_text_walk_preserves_native_masks_and_live_boundary(self):
        # Neutral, the restricted UTF-8 lead-byte cases, and a later
        # continuation. Check each possible token against the real mask.
        for feed in ((), (0xC2,), (0xE0,), (0xED,), (0xF0,), (0xF1,), (0xF4,), (0xF0, 0x90)):
            live = Utf8TextBoundary()
            for byte in feed:
                live.accept(byte + 3)
            frontier = text_lookup_frontier(live)
            before = vars(live).copy()
            for budget in (None, 1, 2, 3, 4):
                allowed = live.allowed_token_ids(4 if budget is None else budget)
                for token in range(261):
                    self.assertEqual(_walk_text_lookup(((token,),), frontier, budget),
                        (token,) if token in allowed else (), (feed, budget, token))
            self.assertEqual(vars(live), before)

    def test_text_walk_keeps_priority_and_tries_legal_sibling_before_pruned_path(self):
        boundary = Utf8TextBoundary()
        lead, good, bad = 0xE0 + 3, 0xA0 + 3, 0x80 + 3
        frontier = text_lookup_frontier(boundary)
        self.assertEqual(_walk_text_lookup(((lead, good, bad), (7,)), frontier, None), (lead, good, bad))
        self.assertEqual(_walk_text_lookup(((lead, bad, good), (lead, good, bad)), frontier, None),
                         (lead, good, bad))
        self.assertEqual(_walk_text_lookup(((lead, good, 2),), frontier, None), (lead, good))
        self.assertEqual(_walk_text_lookup(((lead, good, bad), (7, 8)), frontier, 2), (7, 8))
        self.assertEqual(_walk_text_lookup(((7, 8),), frontier, 1), (7,))
        # The old winner starts a four-byte scalar with only two slots.
        choices = lookup_competitors((100, 100, 243, 162, 155, 131, 100, 100, 100), vocabulary=261, depth=3)
        self.assertEqual(choices, ((243, 162, 155), (100,)))
        self.assertEqual(_walk_text_lookup(choices, frontier, 2), (100,))

    def test_separate_code_proposals_share_only_the_equal_native_wire_mask(self):
        boundary = Utf8TextBoundary()
        frontier = text_lookup_frontier(boundary)
        # Different ASCII prefixes have the same true UTF-8 state. A BOS
        # edge is rejected by the target; the legal EOS sibling still wins.
        choices = ((101, 102, 1), (103, 104, 2))
        with patch.object(draft_lookup, "_TEXT_MASK", wraps=Utf8TextBoundary.allowed_token_ids) as mask:
            self.assertEqual(_walk_text_lookup(choices, frontier, 12), choices[-1])
        mask.assert_called_once()
        self.assertEqual(text_lookup_frontier(boundary), frontier)

    def test_only_unchanged_native_output_boundaries_qualify(self):
        class Foreign(Utf8TextBoundary):
            def __getattribute__(self, _name):
                raise AssertionError("foreign boundary was called")

        self.assertIsNone(text_lookup_frontier(object.__new__(Foreign)))
        live = Utf8TextBoundary()
        with patch.object(Utf8TextBoundary, "accept", side_effect=AssertionError("foreign method ran")):
            self.assertIsNone(text_lookup_frontier(live))
        with patch.dict(Utf8TextBoundary.accept.__globals__, {"int": object()}):
            self.assertIsNone(text_lookup_frontier(live))
        profiler = sys.getprofile()
        try:
            sys.setprofile(lambda *_args: None)
            self.assertIsNone(text_lookup_frontier(live))
        finally:
            sys.setprofile(profiler)
        live.accept(2)
        self.assertIsNone(text_lookup_frontier(live))

    def test_wire_descriptors_and_foreign_marker_objects_never_issue_a_frontier(self):
        def called(*_args):
            self.fail("a foreign grammar attribute was observed")

        class ForeignMarker:
            __eq__ = __ne__ = called

        class ForeignDescriptor:
            __get__ = called

        live = Utf8TextBoundary()
        before = vars(live).copy()
        for name in ("remaining", "minimum", "maximum", "ended"):
            with self.subTest(name=name), patch.object(Utf8TextBoundary, name, property(called), create=True):
                self.assertIsNone(text_lookup_frontier(live))
        for name in ("byte_offset", "eos_id"):
            with self.subTest(name=name), patch.object(Utf8TextBoundary, name, ForeignMarker()):
                self.assertIsNone(text_lookup_frontier(live))
        with patch.object(Utf8TextBoundary, "allowed_token_ids", ForeignDescriptor()):
            self.assertIsNone(text_lookup_frontier(live))
        self.assertIsNotNone(text_lookup_frontier(live))
        self.assertEqual(vars(live), before)

    def test_exact_prefixes_ties_overlap_eos_and_unusual_vocabulary(self):
        for width in range(1, 8):
            for data in itertools.product((2, 257, 260), repeat=width):
                for depth in (1, 4, 8):
                    expected = oracle(data, depth, 2)
                    self.assertEqual(lookup_competitors(data, vocabulary=261, depth=depth), expected)
                    self.assertEqual(lookup_competitors(data, vocabulary=2610000, depth=depth), expected)
        for data in ((260,) * 1024, (259, 2, 260, 0) * 256):
            for depth in (2, 6, 8):
                self.assertEqual(lookup_competitors(data, vocabulary=261, depth=depth, eos_id=0), oracle(data, depth, 0))

    def test_declines_opaque_and_over_budget_inputs_without_inspecting_them(self):
        class Opaque:
            def __len__(self): raise AssertionError("unexpected length read")
            def __eq__(self, other): raise AssertionError("unexpected comparison")
            def __int__(self): raise AssertionError("unexpected coercion")

        for value in (Opaque(), (4, Opaque(), 5), (4, True, 5), (4, 261, 5), (4,) * 1025):
            self.assertEqual(lookup_competitors(value, vocabulary=261, depth=4), ())
        for depth in (Opaque(), False, 0, 9):
            self.assertEqual(lookup_competitors((4, 5, 4), vocabulary=261, depth=depth), ())

    def test_short_suffix_proof_uses_separate_copy_deadline_and_truncates_eos(self):
        for length in (31, 32, 128, 1024):
            data = (4,) * (length - 8) + (259, 260, 260, 257, 258, 260, 260, 260)
            with self.subTest(length=length):
                self.assertEqual(lookup_competitors(data, vocabulary=261, depth=4),
                                 ((257, 258, 260, 260), (260,)))
                self.assertEqual(lookup_competitors(data, vocabulary=261, depth=4, eos_id=260),
                                 ((257, 258, 260), (260,)))

                triple = (4,) * (length - 9) + (248, 254, 255, 256, 257, 249, 254, 255, 256)
                for depth in (1, 4, 8):
                    self.assertEqual(lookup_competitors(triple, vocabulary=261, depth=depth),
                                     oracle(triple, depth, 2))
