"""Actual tiny Standard request owners; no brain or full decoder is run."""
from __future__ import annotations

from hashlib import sha256
import importlib
from pathlib import Path
import tempfile
import threading
import unittest

import torch

from . import test_standard_regional as standard


P = standard.PACKAGE
C = importlib.import_module(P + ".best_work_prefix_cohorts")
F = importlib.import_module(P + ".generation_forward")
G = importlib.import_module(P + ".standard_regional_generation")
I = importlib.import_module(P + ".generation_invocation")
W = importlib.import_module(P + ".working_attention_paging")


def digest(tensor):
    return sha256(tensor.detach().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def ids(value, columns=36):
    return torch.full((1, columns), value, dtype=torch.long)


class BestWorkPrefixCohortCases(unittest.TestCase):
    module = standard.StandardRegionalCases.module
    close = standard.StandardRegionalCases.close

    def setUp(self):
        standard.StandardRegionalCases.setUp(self)
        directory = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="omni-standard-prefix-cohort-")))
        self.pager = W.WorkingAttentionPager(directory, resident_budget_bytes=1 << 20,
            scratch_budget_bytes=1 << 20, device_tile_budget_bytes=1 << 20)
        self.addCleanup(self.pager.close)
        self.decoder = standard.StandardRegionalCases.decoder_shell(self)
        self.decoder.config.max_seq_len = 100
        self.decoder.working_attention_pager = self.pager
        self.decoder.standard_regional = self.module(working_pager=self.pager)
        self.decoder.eval()
        self.stop = threading.Event()

    def request(self, window, *, cue=None, start=0, source_cycle=0, cache=None,
                use_cache=True, coordinates=True, invocation=None):
        if invocation is None:
            invocation = I.GenerationInvocation((name, node) for name, node in self.decoder.named_modules()
                if isinstance(node, I.GenerationMetadataOwner))
            self.addCleanup(invocation.close_ultra_activity)
        with invocation.activate():
            activity = G.invocation_activity(self.decoder)
            activity.cycle = source_cycle
            activity.prepare(window, generated_length=window.shape[1] + start,
                window_start=start, cue=cue)
            return F.NativeForwardRequest(self.decoder, window, cue, cache,
                use_cache=use_cache, prefix_coordinates=(start, 0, None) if coordinates else None)

    def plan(self, *requests, hash_tensor=None, stopped=None):
        return C.ordered_fresh_standard_prefix_cohorts(requests, self.decoder,
            hash_tensor=hash_tensor, stopped=self.stop.is_set if stopped is None else stopped)

    def test_ordered_duplicate_partition_uses_raw_windows_and_keeps_real_requests_ready(self):
        originals = tuple(self.request(ids(value)) for value in (1, 2, 1, 3, 3))
        owners = tuple(source.invocation for source in originals)
        before = dict(self.ledger.held)
        self.assertEqual(self.plan(*originals), ((0, 2), (1,), (3, 4)))
        self.assertEqual(tuple(source.invocation for source in originals), owners)
        self.assertTrue(all(not source.running and not source.done and source.result is None for source in originals))
        self.assertEqual(self.ledger.held, before)

    def test_hash_collision_does_not_group_different_raw_windows(self):
        originals = tuple(self.request(ids(2)) for _ in range(3))
        # Deliberately alter the first live raw bytes behind the version so
        # all prepared declarations and forged SHA evidence still agree.
        version = originals[0].window._version
        originals[0].window.data[0, 0] = 1
        self.assertEqual(originals[0].window._version, version)
        self.assertEqual(self.plan(*originals), ((0,), (1, 2)))
        self.assertEqual(self.plan(*originals, hash_tensor=lambda _: "0" * 64), ((0,), (1, 2)))
        self.assertIsNone(self.plan(*originals[:2], hash_tensor=lambda _: "0" * 64))

    def test_ineligible_positions_cycles_caches_and_strides_are_not_duplicates(self):
        unstrided = self.request(ids(2))
        strided = self.request(torch.full((1, 72), 2, dtype=torch.long)[:, ::2])
        shifted = self.request(ids(2), start=1)
        cycled = self.request(ids(2), source_cycle=1)
        existing_cache = self.request(ids(2), cache=object())
        no_cache = self.request(ids(2), use_cache=False)
        unknown_coords = self.request(ids(2), coordinates=False)
        short = self.request(ids(2, columns=31))
        accepted = self.request(ids(2))
        self.assertEqual(self.plan(unstrided, strided, shifted, cycled, existing_cache, no_cache,
            unknown_coords, short, accepted), ((0, 8), (1,), (2,), (3,), (4,), (5,), (6,), (7,)))

    def test_cue_absence_and_the_original_storage_signature_remain_distinct(self):
        cue = torch.zeros(1, 2, dtype=torch.float32)
        original = self.request(ids(1), cue=cue)
        same = self.request(ids(1), cue=cue)
        other_buffer_same_bytes = self.request(ids(1), cue=cue.clone())
        no_cue = self.request(ids(1))
        self.assertEqual(self.plan(original, other_buffer_same_bytes, no_cue, same), ((0, 3), (1,), (2,)))
        self.assertIsNone(self.plan(original, other_buffer_same_bytes))

    def test_readiness_and_distinct_invocation_checked_before_any_digest(self):
        original = self.request(ids(1))
        with original.invocation.activate():
            same_invocation = F.NativeForwardRequest(self.decoder, original.window, None, None,
                use_cache=True, prefix_coordinates=(0, 0, None))
        foreign = self.request(ids(1)); foreign.done = True
        def unexpected(_): self.fail("unready wave may not call its tensor hasher")
        self.assertIsNone(self.plan(original, original, hash_tensor=unexpected))
        self.assertIsNone(self.plan(original, same_invocation, hash_tensor=unexpected))
        self.assertIsNone(self.plan(original, foreign, hash_tensor=unexpected))

    def test_cancellation_and_stop_from_the_original_verifier_do_not_disappear(self):
        first, second = self.request(ids(2)), self.request(ids(2))
        stop = W.WorkingAttentionCancelled("original verifier Stop")
        def cancelled(_): raise stop
        with self.assertRaises(W.WorkingAttentionCancelled) as caught:
            self.plan(first, second, hash_tensor=cancelled)
        self.assertIs(caught.exception, stop)
        def sets_stop(value):
            self.stop.set()
            return digest(value)
        with self.assertRaises(InterruptedError):
            self.plan(first, second, hash_tensor=sets_stop)

    def test_callback_mutation_after_first_proof_declines_even_at_same_buffer(self):
        shared = ids(1)
        first, second = self.request(shared), self.request(shared)
        def changed(value):
            proof = digest(value)
            value[0, 0] = 4
            return proof
        self.assertIsNone(self.plan(first, second, hash_tensor=changed))

    def test_raw_comparator_keeps_zero_sign_and_nan_payload(self):
        first = torch.tensor([0x00000000, 0x7FC00004], dtype=torch.int32).view(torch.float32)
        neg_zero = first.view(torch.int32).clone()
        neg_zero[0] = -0x80000000
        another_nan = first.view(torch.int32).clone(); another_nan[1] = 0x7FC00005
        self.assertTrue(C._equal_bytes(first, first.clone(), self.stop.is_set))
        self.assertFalse(C._equal_bytes(first, neg_zero.view(torch.float32), self.stop.is_set))
        self.assertFalse(C._equal_bytes(first, another_nan.view(torch.float32), self.stop.is_set))
