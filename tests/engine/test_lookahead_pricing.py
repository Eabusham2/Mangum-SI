"""Bounded Standard CPU lookahead pricing and custody, without brain constructors."""
import importlib
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import torch

from . import test_staged_readout_round as staged


P = importlib.import_module(staged.F.PACKAGE + ".standard_staged_pricing")
AUTO = importlib.import_module(staged.F.PACKAGE + ".operation_auto_policy")
FENCE = importlib.import_module(staged.F.PACKAGE + ".standard_regional_tensor_read")
PAUSE = importlib.import_module(staged.F.PACKAGE + ".offload").NeuralStateResourcePause
LOOKUP = importlib.import_module(staged.F.PACKAGE + ".native_draft_lookup")
RULES = importlib.import_module(staged.F.PACKAGE + ".heuristic_draft")


class LookaheadPricingCases(unittest.TestCase):
    def test_registered_accelerator_route_requires_its_current_exact_receipt(self):
        placement = importlib.import_module(staged.F.PACKAGE + ".cooperative_projection")
        measured = importlib.import_module(staged.F.PACKAGE + ".standard_measured_projection")
        for backend in ("xpu", "npu", "tpu", "lpu"):
            device = backend + ":0"
            row = {"backend": backend, "executionDevice": device, "memoryGroupId": "verified"}
            policy = SimpleNamespace(_cooperative_projection_auto=True, device_resources=SimpleNamespace(settings={}))
            runner = object.__new__(placement._OptionalRunner)
            runner.row, runner.closed, runner.pending, runner._execution_mode = row, False, [], "torch"
            key = (1, 2, 3, 4, "cpu", 2, 8, 16, "torch.int8", False, "torch.float64")
            state = {"uses": 0, "cadence": 2, "committed": (((device, 0, 2),), "samples"), "binding": ("topology", key[1])}
            search = SimpleNamespace(policy=policy, closed=False, closing=False, search=SimpleNamespace(closed=False, states={key: state}),
                controller=SimpleNamespace(runners={device: runner}, _identity=lambda *_a, **_kw: ("topology", (row,))))
            with self.subTest(backend=backend), patch.object(measured, "_optional_identity", return_value="current SDK"):
                runner.receipt = placement._GpuReceipt((("topology", key[3]), "current SDK"))
                self.assertIs(measured._StandardSearch._fitted_gpu(search, key)[1], runner)
                runner.receipt = placement._GpuReceipt((("topology", key[3]), "stale SDK"))
                self.assertIsNone(measured._StandardSearch._fitted_gpu(search, key))

    def test_two_strict_wins_against_both_references_need_identical_seeded_proof(self):
        counts = {}
        lookup = 2, (3, 4, 5), (-1, -1, 0)
        mixed = 2, (5, 6, 7), (-1, -1, 0)
        jacobi = 2, (7, 8, 9), (-1, -1, 0)

        def run(mode, kind):
            at = counts.get((mode, kind), 0)
            counts[mode, kind] = at + 1
            if mode == "candidate":
                duration, offer = {"lookup": (76, lookup), "mixed": (73, mixed),
                                   "jacobi": (65, jacobi)}[kind]
                return duration, offer, 2, ("wrong",) if kind == "jacobi" and at else ("same",)
            return (100 if mode == "plain" else 80), None, 0, ("same",)

        winning = P._compare_lookahead(run, incumbent=True)
        self.assertEqual(winning, [(mixed, 2, 100, 73, 100)] * 2)
        self.assertEqual(counts["candidate", "lookup"], 1)  # Exactly 5% is not enough.
        self.assertEqual(counts["candidate", "mixed"], 2)
        self.assertEqual(counts["incumbent", "mixed"], 4)
        self.assertIsNone(P._compare_lookahead(
            lambda mode, kind: (80 if mode == "candidate" else 100, kind, 2, ("same",)),
            incumbent=False))  # Tied fastest arms keep stock.

    def test_illegal_rule_cannot_displace_third_lookup_at_utf8_continuation(self):
        boundary = staged.UTF8.Utf8TextBoundary()
        boundary.accept(0xC3 + 3)
        byte_a, byte_b = (ord(ch) + 3 for ch in "ab")
        lookups = tuple((part + 3, byte_a) for part in range(0x80, 0x83))
        window = torch.tensor([[1, byte_a, byte_b]])
        request = SimpleNamespace(window=window, cue=None)
        with patch.object(LOOKUP, "lookup_competitors", return_value=lookups), \
                patch.object(RULES, "mixed_lookup_paths", return_value=(*lookups[:2], (byte_a, byte_b))):
            offer = P._lookahead_offer("mixed", request, boundary, 4, None, None, lambda: None, 2)
        self.assertEqual(offer, P._proposals_at_depth(lookups, boundary, 4, 2)[-1])
        self.assertIn(0x82 + 3, offer[1])
        self.assertEqual(boundary.remaining, 1)

    @torch.no_grad()
    def test_real_paid_trial_retires_before_ordinary_miss_and_optional_refusal(self):
        fixture = staged.GenuineStandardReadoutRoundCases()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        byte_a, byte_x, byte_y = (ord(ch) + 3 for ch in "Axy")
        fixture.setup_lookup_head(preferred=byte_a)
        decoder, native = fixture.decoder, staged.F.N
        decoder.config.d_ff, decoder.config.n_heads, decoder.config.dropout = 4, 1, 0.
        with native.native_packed_initialization(torch.Generator().manual_seed(71)):
            decoder.embedding = native.PackedAdaptiveTernaryEmbedding(261, 2, padding_idx=0)
            decoder.blocks = torch.nn.ModuleList([native.DecoderBlock(decoder.config)])
        decoder.eval()
        frame = fixture.frame()
        request = fixture.request(frame, (1, byte_x, byte_y))
        self.addCleanup(request.close)

        with frame.activate():
            ops = SimpleNamespace(_hash_tensor=fixture.fingerprint, cache_sha=fixture.cache_bytes)
            auto = AUTO.OperationAutoPolicy("fixture", SimpleNamespace(cached_operations=ops))
            auto._review, auto._active = {}, True
            activity = staged.G.invocation_activity(decoder)
            source, owners = activity.source, []
            held = dict(fixture.ledger.held)
            rng = torch.Generator().manual_seed(17).get_state()
            boundary = staged.UTF8.Utf8TextBoundary()
            values = (boundary.remaining, boundary.minimum, boundary.maximum, boundary.ended)
            stopped = P._Stop(threading.Event(), None)

            def make_plan():
                return staged.W._SharedLookupPlan(request, source, auto, auto._review,
                    auto._authority_revision, values, 4, None)

            def compare(run, **_):
                plain = run("plain", "mixed")
                batched = run("candidate", "mixed")
                self.assertIsNotNone(batched)
                self.assertEqual(batched[2], 0)  # Neither guessed root matches A.
                self.assertEqual(batched[3], plain[3])
                self.assertEqual(tuple(row[0] for row in batched[3]), (byte_a,) * 3)
                self.assertEqual(owners, [])
                self.assertEqual(dict(fixture.ledger.held), held)

                def refuse(_size, purpose):
                    if purpose == "Standard private lookahead trial proposal":
                        raise PAUSE("fixture declines optional plan", {})

                fixture.ledger.on_reserve = refuse
                try:
                    self.assertIsNone(run("candidate", "mixed"))
                finally:
                    fixture.ledger.on_reserve = None
                self.assertEqual(owners, [])
                self.assertEqual(dict(fixture.ledger.held), held)
                return None

            offer = 2, (byte_x, byte_y, byte_x, byte_y), (-1, -1, 0, 1)
            with patch.object(P, "_compare_lookahead", side_effect=compare), \
                    patch.object(P, "_lookahead_offer", return_value=offer):
                self.assertIsNone(P._price_lookahead(request, rng, boundary, values, 4,
                    dict(temperature=.9, top_k=1, noise=.01), context=None, depth=2,
                    incumbent=None, incumbent_offer=None, arms=("mixed",), make_plan=make_plan,
                    plan_bytes=131072, locked_source=lambda: FENCE.standard_source_read_fence((request.window,)),
                    require_current=source.validate, stopped=stopped, ops=ops, runtime=activity.runtime, owners=owners))
            self.assertIs(activity.source, source)
            self.assertIsNone(activity.pending)
            self.assertIsNone(activity.history._root)
