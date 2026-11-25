"""Stock Standard target rows under a private, constructor-free Jacobi sweep."""
import importlib
import threading
import unittest
from unittest.mock import patch

import torch

from . import test_staged_readout_round as staged


J = importlib.import_module(staged.F.PACKAGE + ".jacobi_draft")
Pause = importlib.import_module(staged.F.PACKAGE + ".offload").NeuralStateResourcePause


class JacobiDraftCases(unittest.TestCase):
    def setUp(self):
        self.fixture = staged.GenuineStandardReadoutRoundCases()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.fixture.setup_lookup_head(preferred=ord("A") + 3)
        native = staged.F.N
        with native.native_packed_initialization(torch.Generator().manual_seed(11)):
            self.fixture.decoder.embedding = native.PackedAdaptiveTernaryEmbedding(261, 2, padding_idx=0)
        self.fixture.decoder.eval()

    @torch.no_grad()
    def test_real_sweep_uses_old_guess_and_does_not_touch_caller(self):
        fixture = self.fixture
        frame = fixture.frame()
        first_guess, predicted = ord("x") + 3, ord("A") + 3
        history = (1, ord("b") + 3, ord("c") + 3)
        request = fixture.request(frame, history)
        boundary = staged.UTF8.Utf8TextBoundary()
        seen = []
        original = J._Sweep.forward

        def capture(sweep, decoder, window, cue, stopped):
            seen.append(tuple(window[0].tolist()))
            return original(sweep, decoder, window, cue, stopped)

        with frame.activate():
            activity = staged.G.invocation_activity(fixture.decoder)
            source = activity.source
            live_rng = torch.get_rng_state().clone()
            held = dict(fixture.ledger.held)
            with patch.object(J._Sweep, "forward", new=capture):
                chosen = J.jacobi_lookup_path(request, (first_guess, first_guess),
                    boundary=boundary, remaining_tokens=4, stopped=threading.Event())
            self.assertEqual(chosen, (predicted, predicted))
            self.assertEqual(seen, [history, (*history, first_guess)])
            self.assertEqual(dict(fixture.ledger.held), held)
            self.assertTrue(torch.equal(torch.get_rng_state(), live_rng))
            self.assertIs(activity.source, source)
            self.assertIsNone(activity.pending)
            self.assertIsNone(activity.history._root)
            self.assertFalse(request.running or request.done or request.closed)
            self.assertTrue(boundary.complete and not boundary.ended)
        request.close()

    @torch.no_grad()
    def test_invalid_seed_declines_and_stop_retires_actual_admission(self):
        fixture = self.fixture
        frame = fixture.frame()
        byte = ord("A") + 3
        request = fixture.request(frame, (1, byte, byte))
        event = threading.Event()
        with frame.activate():
            held = dict(fixture.ledger.held)
            self.assertEqual(J.jacobi_lookup_path(request, (ord("\x00") + 3, byte),
                boundary=None, remaining_tokens=None, stopped=event), ())
            self.assertEqual(dict(fixture.ledger.held), held)

            def stop_on_admission(_size, purpose):
                if purpose == "Standard private Jacobi proposal scratch":
                    event.set()

            fixture.ledger.on_reserve = stop_on_admission
            try:
                with self.assertRaisesRegex(InterruptedError, "Jacobi proposal stopped"):
                    J.jacobi_lookup_path(request, (byte, byte),
                        boundary=None, remaining_tokens=None, stopped=event)
            finally:
                fixture.ledger.on_reserve = None
            self.assertEqual(dict(fixture.ledger.held), held)
            self.assertFalse(request.done or request.closed)
        request.close()

    @torch.no_grad()
    def test_stop_and_resource_refusal_retire_mid_forward(self):
        fixture = self.fixture
        frame = fixture.frame()
        byte = ord("A") + 3
        request = fixture.request(frame, (1, byte, byte))
        with frame.activate():
            held = dict(fixture.ledger.held)
            for stop in (False, True):
                with self.subTest(stop=stop):
                    event = threading.Event()

                    def interrupt_admission(_size, purpose):
                        if purpose == "Standard exact regional source frontier and readout":
                            if stop:
                                event.set()
                            else:
                                raise Pause("private regional work was not admitted", {})

                    def attempt():
                        return J.jacobi_lookup_path(request, (byte, byte),
                            boundary=None, remaining_tokens=4, stopped=event)

                    fixture.ledger.on_reserve = interrupt_admission
                    try:
                        if stop:
                            with self.assertRaisesRegex(InterruptedError, "stopped before delivery"):
                                attempt()
                        else:
                            self.assertEqual(attempt(), ())
                    finally:
                        fixture.ledger.on_reserve = None
                    self.assertEqual(dict(fixture.ledger.held), held)
                    self.assertFalse(request.done or request.closed)
        request.close()

    @torch.no_grad()
    def test_private_utf8_ranking_and_stale_source(self):
        fixture = self.fixture
        frame = fixture.frame()
        byte = ord("A") + 3
        request = fixture.request(frame, (1, byte, byte))
        boundary = staged.UTF8.Utf8TextBoundary()
        boundary.accept(0xE2 + 3)
        seed = (0x82 + 3, 0xAC + 3)
        with frame.activate():
            held = dict(fixture.ledger.held)
            # The biased target prefers A, but the private proposer may only
            # suggest continuations. Ties fall to the lowest valid byte.
            self.assertEqual(J.jacobi_lookup_path(request, seed,
                boundary=boundary, remaining_tokens=2, stopped=threading.Event()), (0x80 + 3,) * 2)
            self.assertEqual(boundary.remaining, 2)
            self.assertEqual(dict(fixture.ledger.held), held)

            original = J._Sweep.forward

            def mutate_after_forward(sweep, decoder, window, cue, stopped):
                logits = original(sweep, decoder, window, cue, stopped)
                request.window[0, 1] = byte + 1  # External invalidation, not a candidate write.
                return logits

            with patch.object(J._Sweep, "forward", new=mutate_after_forward):
                self.assertEqual(J.jacobi_lookup_path(request, seed,
                    boundary=boundary, remaining_tokens=2, stopped=threading.Event()), ())
            self.assertEqual(dict(fixture.ledger.held), held)
            self.assertFalse(request.done or request.closed)
        request.close()


if __name__ == "__main__":
    unittest.main()
