"""Closed Standard v3 activity inventory; no full model or checkpoint run."""
import importlib
import unittest
from unittest.mock import patch

import torch

from tests.engine import test_standard_regional_generation as fixture
from tests.engine import test_standard_regional_mps as mps_fixture

P = fixture.fixture.PACKAGE
X = importlib.import_module(P + ".ultra_execution_sources")
C = importlib.import_module(P + ".generation_cursor")
T = importlib.import_module(P + ".standard_regional_tensor_read")


class StandardExecutionSourceCases(unittest.TestCase):
    module, keep, close = fixture.StandardGenerationCases.module, fixture.StandardGenerationCases.keep, fixture.StandardGenerationCases.close
    decoder_shell = fixture.StandardGenerationCases.decoder_shell
    close_frames, frame, decoder, step = (fixture.StandardGenerationCases.close_frames, fixture.StandardGenerationCases.frame,
        fixture.StandardGenerationCases.decoder, fixture.StandardGenerationCases.step)
    def setUp(self): fixture.StandardGenerationCases.setUp(self)

    @torch.no_grad()
    def test_live_candidate_and_v3_image_inventory_are_callback_free_and_include_every_factor(self):
        decoder = self.decoder(); frame = self.frame(decoder)
        _logits, _cache, activity, _frontier = self.step(decoder, frame, [1, 3], frontier=2)
        with frame.activate():
            window = torch.tensor([[1, 3, 4]])
            activity.prepare(window, generated_length=3)
            _new_logits, cache = decoder._generation_step_bounded(window, None, None)
            self.caches.append(cache)
        self.assertIsNotNone(activity.pending.candidate)
        expected = {id(part) for root in (activity.history._root, activity.pending.candidate)
            for factor in root.contribution.factors for part in (factor["pre"], factor["post"], factor["scale"])}
        with patch.object(decoder.standard_regional, "source_digest", side_effect=AssertionError("source read before admission")), \
                patch.object(decoder.standard_regional, "reserve", side_effect=AssertionError("quota callback before source inventory")):
            leaves = tuple(X.tensor_leaves(activity))
        self.assertTrue(expected <= {id(value) for _path, value in leaves})
        fingerprint = X.fingerprint(activity)
        self.assertEqual(fingerprint, X.fingerprint(activity))
        with T.standard_source_read_fence(value for _path, value in leaves), self.assertRaisesRegex(RuntimeError, "read-only"):
            activity.pending.candidate.contribution.factors[0]["pre"].data.zero_()
        self.assertEqual(fingerprint, X.fingerprint(activity))
        activity.pending.close(); activity.pending = None
        image = activity.portable()
        try:
            with patch.object(decoder.standard_regional, "source_digest", side_effect=AssertionError("image inventory read before admission")):
                self.assertTrue(tuple(X.tensor_leaves(image)))
            self.assertEqual(X.fingerprint(image), X.fingerprint(image))
        finally: image.close()

    @torch.no_grad()
    def test_real_standard_cursor_field_is_mapped_and_unknown_or_dual_activity_refuses(self):
        decoder = self.decoder(); frame = self.frame(decoder)
        _logits, _cache, activity, _frontier = self.step(decoder, frame, [1, 3], frontier=2)
        cursor = C.NativeGenerationCursor(torch.tensor([[1, 3]]), 1, None, None, [], torch.Generator().get_state(),
            None, 2, 1, None, {}, {})
        cursor.standard_activity = activity.fork()
        try:
            paths = tuple(path for path, _value in X.tensor_leaves(cursor))
            self.assertTrue(any("standard_activity" in path and "factors" in path for path in paths))
            X.fingerprint(cursor)
            cursor.ultra_activity = None
            with self.assertRaisesRegex(ValueError, "conflicting"): tuple(X.tensor_leaves(cursor))
            del cursor.ultra_activity
            activity.foreign_hidden_field = torch.ones(1)
            try:
                with self.assertRaisesRegex(ValueError, "unmapped"): tuple(X.tensor_leaves(activity))
            finally: del activity.foreign_hidden_field
            cursor.foreign_hidden_field = True
            try:
                with self.assertRaisesRegex(ValueError, "unknown or missing"): X.fingerprint(cursor)
            finally: del cursor.foreign_hidden_field
        finally: cursor.close()


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class StandardExecutionMpsSourceCases(unittest.TestCase):
    decoder = mps_fixture.StandardRegionalMpsCases.decoder
    retire = staticmethod(mps_fixture.StandardRegionalMpsCases.retire)
    def setUp(self): mps_fixture.StandardRegionalMpsCases.setUp(self)

    @torch.no_grad()
    def test_original_mps_factor_addresses_precede_callbacks_and_full_digest_reads_actual_bytes(self):
        decoder = self.decoder()
        frame = fixture.I.GenerationInvocation((name, node) for name, node in decoder.named_modules()
            if isinstance(node, fixture.I.GenerationMetadataOwner))
        self.scope.callback(frame.close_ultra_activity)
        with mps_fixture.StandardRegionalMpsCases.forbid_cpu_arithmetic(), frame.activate():
            source = torch.tensor([[1, 3]], device="mps")
            activity = fixture.G.invocation_activity(decoder)
            activity.prepare(source, generated_length=2)
            _logits, cache = decoder._generation_step_bounded(source, None, None)
            try: fixture.G.commit_generation_result(decoder.last_generation_neural_state)
            finally: cache.close()
        with patch.object(self.owner, "source_digest", side_effect=AssertionError("unadmitted exact byte read")), \
                patch.object(self.pager, "admit_compute", side_effect=AssertionError("first inventory used resource callback")):
            leaves = tuple(X.tensor_leaves(activity))
            metadata = X.fingerprint(activity, gpu_metadata_only=True)
        self.assertTrue(leaves); self.assertIsInstance(metadata, str)
        self.assertTrue(all(value.device.type == "mps" for _path, value in leaves))
        before = X.fingerprint(activity, device_read=self.owner._source_reader)
        with T.standard_source_read_fence(value for _path, value in leaves), self.assertRaisesRegex(RuntimeError, "read-only"):
            activity.history._root.contribution.factors[0]["pre"].data.add_(1)
        self.assertEqual(before, X.fingerprint(activity, device_read=self.owner._source_reader))


if __name__ == "__main__": unittest.main()
