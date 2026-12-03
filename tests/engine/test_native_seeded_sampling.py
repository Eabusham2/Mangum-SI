"""Strict target sampler components only: no Brain/Decoder/model constructors."""
from __future__ import annotations

import ast
from pathlib import Path
import pickle
import struct
import sys
import threading
import unittest
from unittest.mock import patch

import torch

from omni_core import native_draft_evaluation as D
from omni_core.native_token_sampling import sample_native_token
from omni_core.utf8_text_boundary import Utf8TextBoundary


def bits(value): return struct.pack("!d", value)


class NativeSeededSamplerCases(unittest.TestCase):
    def test_exact_native_noise_topk_temperature_ties_and_rng_without_qp_draws(self):
        prefix = torch.tensor([[259, 65, 260]], dtype=torch.long)
        for seed in (0, 37):
            for temperature, top_k, noise in ((0., 0, 0.), (.7, 0, .05), (1.5, 3, .1), (.7, 1, 0.)):
                for dtype in (torch.float32, torch.float64):
                    owner, reference = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
                    initial, global_rng = owner.get_state(), torch.get_rng_state()
                    actual_prefix = prefix
                    options = dict(temperature=temperature, top_k=top_k, noise=noise)
                    with D.TargetOnlySeededSampler(prefix, owner, **options) as transaction:
                        for step in range(3):
                            logits = torch.tensor([[-100., -100., -100., 1., 1., 0., -.5, .25]], dtype=dtype)
                            logits[0, 5 + step % 2] += .125
                            expected = sample_native_token(logits, reference, **options,
                                text_boundaries=None, remaining_tokens=4)
                            with patch.object(D, "verify_proposal", side_effect=AssertionError("q/p acceptance is not seeded")), \
                                    patch.object(D, "sample_native_token", wraps=sample_native_token) as sampler:
                                actual = transaction.sample(actual_prefix, logits, int(expected[0].item()))
                            self.assertEqual(sampler.call_count, 1)
                            self.assertTrue(torch.equal(actual.token, expected[0]))
                            self.assertEqual(bits(actual.log_probability), bits(expected[1]))
                            self.assertEqual(bits(actual.entropy), bits(expected[2]))
                            self.assertTrue(actual.accepted); self.assertFalse(actual.correction)
                            self.assertTrue(torch.equal(owner.get_state(), initial))
                            actual_prefix = torch.cat((actual_prefix, actual.token), 1)
                        transaction.commit()
                    self.assertTrue(torch.equal(owner.get_state(), reference.get_state()))
                    self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))

    def test_first_mismatch_returns_target_correction_and_never_samples_draft_tail(self):
        prefix = torch.tensor([[3, 4, 5]], dtype=torch.long)
        owner, reference = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
        logits = torch.tensor([[0., 1., 2., 3., 4.]])
        expected = sample_native_token(logits, reference, temperature=.8, top_k=3, noise=.03,
            text_boundaries=None, remaining_tokens=4)
        wrong = (int(expected[0].item()) + 1) % logits.shape[-1]
        with D.TargetOnlySeededSampler(prefix, owner, temperature=.8, top_k=3, noise=.03) as transaction:
            actual = transaction.sample(prefix, logits, wrong)
            self.assertTrue(actual.correction); self.assertFalse(actual.accepted)
            self.assertTrue(torch.equal(actual.token, expected[0]))
            with self.assertRaisesRegex(RuntimeError, "unconsumed prefix"):
                transaction.sample(torch.cat((prefix, actual.token), 1), logits, wrong)
            transaction.commit()
        self.assertTrue(torch.equal(owner.get_state(), reference.get_state()))

    def test_optional_admission_cannot_adopt_an_advanced_target_frontier(self):
        for change in ("prefix", "boundary", "rng", "stop"):
            with self.subTest(change=change):
                prefix = torch.tensor([[3, 4, 5]], dtype=torch.long)
                owner = torch.Generator().manual_seed(7)
                boundary, stop = Utf8TextBoundary(), threading.Event()
                observed = {}

                def admit(_bytes, _purpose):
                    if change == "prefix": prefix.data[0, 0] = 7  # Same Tensor version, different bytes.
                    if change == "boundary": boundary.accept(0xE2 + 3)
                    if change == "rng": torch.rand(1, generator=owner)
                    if change == "stop": stop.set()
                    observed.update(rng=owner.get_state(), boundary=dict(boundary.__dict__))

                error = {"prefix": ValueError, "boundary": RuntimeError, "rng": RuntimeError,
                    "stop": D.DraftEvaluationInterrupted}[change]
                with self.assertRaises(error):
                    D.TargetOnlySeededSampler(prefix, owner, text_boundaries=[boundary], stop_event=stop, admit=admit)
                self.assertTrue(torch.equal(owner.get_state(), observed["rng"]))
                self.assertEqual(boundary.__dict__, observed["boundary"])

    def test_committed_rng_and_utf8_frontier_resume_excludes_aborted_draft_draw(self):
        wanted = [0xE2 + 3, 0x82 + 3, 0xAC + 3, 71, 2]
        rows = [torch.full((1, 261), -100.) for _ in wanted]
        for row, token in zip(rows, wanted): row[0, token] = 5.
        options = dict(temperature=.8, top_k=1, noise=.05)
        reference, expected_wire = torch.Generator().manual_seed(19), Utf8TextBoundary()
        serial = []
        for row in rows:
            pick = sample_native_token(row, reference, **options, text_boundaries=[expected_wire], remaining_tokens=4)
            expected_wire.accept(int(pick[0].item()))
            serial.append((pick, reference.get_state().clone(), dict(expected_wire.__dict__)))

        for accepted in (1, 2):
            owner, wire = torch.Generator().manual_seed(19), Utf8TextBoundary()
            prefix = torch.tensor([[259, 65, 260]], dtype=torch.long)
            with D.TargetOnlySeededSampler(prefix, owner, **options, text_boundaries=[wire]) as round:
                for i in range(accepted + 1):
                    actual = round.sample(prefix, rows[i], wanted[i] if i < accepted else 0)
                    self.assertEqual(actual.correction, i == accepted)
                    self.assertTrue(torch.equal(actual.token, serial[i][0][0]))
                    prefix = torch.cat((prefix, actual.token), dim=1)
                round.commit()
            self.assertTrue(torch.equal(owner.get_state(), serial[accepted][1]))
            self.assertEqual(wire.__dict__, serial[accepted][2])

            # A resumed caller restores only the accepted byte frontier, not
            # the old transaction or any random draw in its discarded tail.
            resumed = torch.Generator(); resumed.set_state(owner.get_state())
            resumed_wire = Utf8TextBoundary(); resumed_wire.__dict__.update(wire.__dict__)
            with D.TargetOnlySeededSampler(prefix, resumed, **options, text_boundaries=[resumed_wire]) as aborted:
                aborted.sample(prefix, rows[accepted + 1], wanted[accepted + 1])
            self.assertTrue(torch.equal(resumed.get_state(), serial[accepted][1]))
            self.assertEqual(resumed_wire.__dict__, serial[accepted][2])
            for i in range(accepted + 1, len(rows)):
                with D.TargetOnlySeededSampler(prefix, resumed, **options, text_boundaries=[resumed_wire]) as retry:
                    actual = retry.sample(prefix, rows[i], None)
                    self.assertTrue(torch.equal(actual.token, serial[i][0][0]))
                    self.assertEqual(bits(actual.log_probability), bits(serial[i][0][1]))
                    self.assertEqual(bits(actual.entropy), bits(serial[i][0][2]))
                    retry.commit()
                self.assertTrue(torch.equal(resumed.get_state(), serial[i][1]))
                self.assertEqual(resumed_wire.__dict__, serial[i][2])
                prefix = torch.cat((prefix, actual.token), dim=1)

    def test_utf8_masks_partial_scalar_and_unbounded_grammar_four_is_not_an_output_cap(self):
        prefix = torch.tensor([[259, 65, 260]], dtype=torch.long)
        for bounded, tokens in ((3, [0xE2 + 3, 0x82 + 3, 0xAC + 3]),
                (None, [0xF0 + 3, 0x9F + 3, 0x98 + 3, 0x80 + 3, 68, 69, 70, 2])):
            owner, reference = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
            original, expected_boundary = Utf8TextBoundary(), Utf8TextBoundary()
            entry = dict(original.__dict__); actual_prefix = prefix
            with D.TargetOnlySeededSampler(prefix, owner, temperature=.7, top_k=1,
                    text_boundaries=[original], remaining_tokens=bounded) as transaction:
                for step, wanted in enumerate(tokens):
                    logits = torch.full((1, 270), -1000.); logits[0, wanted] = 1.
                    expected = sample_native_token(logits, reference, temperature=.7, top_k=1, noise=0.,
                        text_boundaries=[expected_boundary], remaining_tokens=4 if bounded is None else bounded - step)
                    expected_boundary.accept(int(expected[0].item()))
                    actual = transaction.sample(actual_prefix, logits, wanted)
                    self.assertTrue(torch.equal(actual.token, expected[0])); self.assertTrue(actual.accepted)
                    self.assertEqual(original.__dict__, entry)
                    actual_prefix = torch.cat((actual_prefix, actual.token), 1)
                transaction.commit()
            self.assertEqual(original.__dict__, expected_boundary.__dict__)
            self.assertTrue(torch.equal(owner.get_state(), reference.get_state()))

    def test_bonus_is_an_original_target_draw_and_ends_the_private_round(self):
        prefix = torch.tensor([[4, 5]], dtype=torch.long)
        owner, reference = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
        logits = torch.tensor([[0., 1., 2., 2.]])
        expected = sample_native_token(logits, reference, temperature=.7, top_k=0, noise=0.,
            text_boundaries=None, remaining_tokens=4)
        with D.TargetOnlySeededSampler(prefix, owner) as transaction:
            actual = transaction.sample(prefix, logits, None)
            self.assertFalse(actual.accepted); self.assertFalse(actual.correction); self.assertTrue(transaction.finished)
            self.assertTrue(torch.equal(actual.token, expected[0])); transaction.commit()
        self.assertTrue(torch.equal(owner.get_state(), reference.get_state()))

    def test_sampling_error_and_stop_roll_private_rng_back_without_touching_actual_owners(self):
        prefix = torch.tensor([[259, 65, 260]], dtype=torch.long)
        for failure in ("error", "stop"):
            owner = torch.Generator().manual_seed(13); before = owner.get_state()
            boundary, event = Utf8TextBoundary(), threading.Event(); entry = dict(boundary.__dict__)
            transaction = D.TargetOnlySeededSampler(prefix, owner, noise=.1,
                text_boundaries=[boundary], stop_event=event)
            logits = torch.zeros((1, 270))
            def failing(*args, **kwargs):
                value = sample_native_token(*args, **kwargs)
                if failure == "error": raise RuntimeError("failed after original RNG draw")
                event.set(); return value
            with patch.object(D, "sample_native_token", side_effect=failing):
                with self.assertRaises((RuntimeError, D.DraftEvaluationInterrupted)):
                    transaction.sample(prefix, logits, 4)
            self.assertTrue(transaction.aborted)
            self.assertTrue(torch.equal(transaction._private.get_state(), before))
            self.assertTrue(torch.equal(owner.get_state(), before)); self.assertEqual(boundary.__dict__, entry)

    def test_wrong_actual_prefix_aborts_instead_of_verifying_one_long_forward_rows(self):
        prefix = torch.tensor([[7, 8, 9]], dtype=torch.long)
        owner = torch.Generator().manual_seed(17); before = owner.get_state()
        transaction = D.TargetOnlySeededSampler(prefix, owner)
        changed = prefix.clone(); changed[0, 0] = 10
        with patch.object(D, "sample_native_token", side_effect=AssertionError("wrong prefix cannot sample")):
            with self.assertRaisesRegex(ValueError, "actual target prefix"):
                transaction.sample(changed, torch.zeros((1, 8)), 4)
        self.assertTrue(transaction.aborted); self.assertTrue(torch.equal(owner.get_state(), before))

    def test_abort_rewinds_all_private_sampler_frontier_fields_after_accepted_steps(self):
        prefix = torch.tensor([[7, 8]], dtype=torch.long)
        owner, reference = torch.Generator().manual_seed(29), torch.Generator().manual_seed(29)
        before = owner.get_state(); transaction = D.TargetOnlySeededSampler(prefix, owner)
        initial_digest = transaction._prefix.digest(); current = prefix
        for _ in range(2):
            logits = torch.tensor([[-100., -100., -100., 1., 2.]])
            expected = sample_native_token(logits, reference, temperature=.7, top_k=0, noise=0.,
                text_boundaries=None, remaining_tokens=4)
            pick = transaction.sample(current, logits, int(expected[0].item()))
            current = torch.cat((current, pick.token), 1)
        self.assertEqual(transaction.steps, 2)
        transaction.abort()
        self.assertEqual((transaction.steps, transaction.accepted, transaction._length), (0, 0, prefix.shape[1]))
        self.assertEqual(transaction._prefix.digest(), initial_digest)
        self.assertTrue(torch.equal(transaction._private.get_state(), before))
        self.assertTrue(torch.equal(owner.get_state(), before))

    def test_owner_conflict_does_not_overwrite_legitimate_rng_or_boundary_progress(self):
        prefix = torch.tensor([[7, 8]], dtype=torch.long)
        for conflict in ("rng", "boundary"):
            owner = torch.Generator().manual_seed(19); boundary = Utf8TextBoundary()
            transaction = D.TargetOnlySeededSampler(prefix, owner, text_boundaries=[boundary])
            transaction.sample(prefix, torch.zeros((1, 270)), None)
            if conflict == "rng": torch.rand(1, generator=owner)
            else: boundary.accept(0xE2 + 3)
            state, text = owner.get_state(), dict(boundary.__dict__)
            with self.assertRaisesRegex(RuntimeError, "owner advanced"):
                transaction.commit()
            self.assertTrue(torch.equal(owner.get_state(), state)); self.assertEqual(boundary.__dict__, text)

    def test_private_commit_snapshot_preserves_a_late_stop_and_original_progress(self):
        prefix = torch.tensor([[7, 8]], dtype=torch.long)
        logits = torch.zeros((1, 261))
        for effect in ("stop", "rng", "boundary", "stop and rng", "reenter"):
            with self.subTest(effect=effect):
                owner = torch.Generator().manual_seed(19)
                boundary, event = Utf8TextBoundary(), threading.Event()
                initial, global_rng = owner.get_state(), torch.get_rng_state()
                transaction = D.TargetOnlySeededSampler(prefix, owner, text_boundaries=[boundary], stop_event=event)
                transaction.sample(prefix, logits, None)
                final_private = transaction._private.get_state()
                consumed, nested = [], []
                captured = [initial, dict(boundary.__dict__)]

                def observer(_frame, event_type, arg):
                    if (event_type != "c_return" or consumed or getattr(arg, "__name__", None) != "get_state"
                            or getattr(arg, "__self__", None) is not transaction._private):
                        return
                    consumed.append(True)
                    if "stop" in effect:
                        event.set()
                    if "rng" in effect:
                        torch.rand(17, generator=owner)
                    if effect == "boundary":
                        boundary.accept(0xE2 + 3)
                    if effect == "reenter":
                        for operation in (transaction.commit, transaction.abort,
                                          lambda: transaction.sample(prefix, logits, 4)):
                            try: operation()
                            except RuntimeError as error: nested.append(str(error))
                    captured[:] = owner.get_state(), dict(boundary.__dict__)

                previous = sys.getprofile()
                try:
                    sys.setprofile(observer)
                    if "stop" in effect:
                        with self.assertRaises(D.DraftEvaluationInterrupted): transaction.commit()
                    elif effect != "reenter":
                        with self.assertRaisesRegex(RuntimeError, "owner advanced"): transaction.commit()
                    else:
                        transaction.commit()
                finally:
                    sys.setprofile(previous)
                self.assertEqual(consumed, [True])
                self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))
                if effect == "reenter":
                    self.assertEqual(len(nested), 3)
                    self.assertTrue(all("reenter" in message for message in nested))
                    self.assertTrue(transaction.committed)
                    self.assertTrue(torch.equal(owner.get_state(), final_private))
                else:
                    self.assertTrue(transaction.aborted)
                    self.assertFalse(transaction.committed)
                    self.assertTrue(torch.equal(owner.get_state(), captured[0]))
                    self.assertEqual(boundary.__dict__, captured[1])
                    self.assertTrue(torch.equal(transaction._private.get_state(), initial))

    def test_unsupported_grammar_thread_transfer_and_serialization_do_not_grant_authority(self):
        prefix = torch.tensor([[7, 8]], dtype=torch.long)
        owner = torch.Generator().manual_seed(23); before = owner.get_state()
        class Custom(Utf8TextBoundary): pass
        with self.assertRaisesRegex(ValueError, "unchanged native UTF-8"):
            D.TargetOnlySeededSampler(prefix, owner, text_boundaries=[Custom()])
        transaction = D.TargetOnlySeededSampler(prefix, owner)
        with self.assertRaises(TypeError): pickle.dumps(transaction)
        errors = []
        def other_thread():
            try: transaction.sample(prefix, torch.zeros((1, 8)), 4)
            except RuntimeError as error: errors.append(error)
        worker = threading.Thread(target=other_thread); worker.start(); worker.join(2)
        self.assertEqual(len(errors), 1); self.assertTrue(torch.equal(owner.get_state(), before))
        self.assertFalse(transaction.closed)  # A foreign caller cannot abort the owner's transaction.
        transaction.abort()

    def test_existing_research_probe_uses_only_fixed_logits_not_target_or_training(self):
        path = Path(__file__).parent / "tools" / "benchmark_native_drafting.py"
        node = next(value for value in ast.parse(path.read_text()).body
            if isinstance(value, ast.FunctionDef) and value.name == "seeded_sampler_probe")
        namespace = dict(torch=torch, sample_native_token=sample_native_token, TargetOnlySeededSampler=D.TargetOnlySeededSampler)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "actual fixed-logit research probe", "exec"), namespace)
        result = namespace["seeded_sampler_probe"]()
        self.assertTrue(result["sameToken"] and result["sameRngFrontier"])
        self.assertEqual(result["targetCallsSaved"], 0)
        self.assertFalse(result["runtimeIntegrated"] or result["typedCommitVerified"])


if __name__ == "__main__": unittest.main()
