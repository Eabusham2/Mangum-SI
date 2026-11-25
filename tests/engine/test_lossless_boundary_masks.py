"""Ordinary sampler/wire/RNG/error/owned-device regression primitives only."""
from __future__ import annotations

import importlib
import gc
from pathlib import Path
import struct
import sys
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2] / "engine" / "omni_core"
PACKAGE = "lossless_mask_components"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
def source(name): return importlib.import_module(PACKAGE + "." + name)
U, S = source("utf8_text_boundary"), source("native_token_sampling")


def reference_sample(logits, generator, *, temperature, top_k, noise, text_boundaries, remaining_tokens):
    """Unchanged pre-optimization sampling body, as the numerical oracle."""
    if noise > 0:
        logits = logits + float(noise) * torch.randn(logits.shape, generator=generator, device=logits.device, dtype=logits.dtype)
    logits = logits / max(float(temperature), 1e-4)
    if text_boundaries is not None:
        mask = torch.zeros_like(logits, dtype=torch.bool)
        for row, boundary in enumerate(text_boundaries):
            mask[row, boundary.allowed_token_ids(remaining_tokens)] = True
        logits = logits.masked_fill(~mask, -float("inf"))
    if top_k > 0 and top_k < logits.shape[-1]:
        values, indices = torch.topk(logits, top_k, dim=-1)
        probabilities = torch.nn.functional.softmax(values.float(), dim=-1)
        selected = torch.multinomial(probabilities, 1, generator=generator)
        token = indices.gather(-1, selected)
        probability = probabilities.gather(-1, selected)
    else:
        probabilities = torch.nn.functional.softmax(logits.float(), dim=-1)
        token = torch.multinomial(probabilities, 1, generator=generator)
        probability = probabilities.gather(-1, token)
    likelihood = float(probability.clamp_min(1e-45).log().mean().item())
    entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(-1)
    return token, likelihood, float(entropy.mean().item())



class BoundaryMaskCases(unittest.TestCase):
    @torch.no_grad()
    def test_master_off_uses_original_mask_sampler_scores_and_rng(self):
        policy = source("acceleration")
        norm = torch.linspace(-3, 3, 261).reshape(1, -1)
        kwargs = dict(temperature=.79, top_k=40, noise=.13,
            text_boundaries=[U.Utf8TextBoundary()], remaining_tokens=2)
        reference = torch.Generator().manual_seed(23)
        candidate = torch.Generator().manual_seed(23)
        expected = reference_sample(norm, reference, **kwargs)
        with policy.acceleration_scope(False), patch.object(S, "_packed_cpu_wire_mask",
                side_effect=AssertionError("Off queried its optimized wire path")):
            observed = S.sample_native_token(norm, candidate, **kwargs)
        self.assertTrue(torch.equal(expected[0], observed[0]))
        self.assertEqual(expected[1:], observed[1:])
        self.assertTrue(torch.equal(reference.get_state(), candidate.get_state()))

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual accelerator readback required")
    def test_one_token_wire_readback_keeps_exact_emit_bytes_and_refuses_custom_state(self):
        if not S._observer.initialize_at_worker_startup():
            self.skipTest("qualified CPython startup witness unavailable")
        boundary = U.Utf8TextBoundary()
        token = torch.tensor([[ord("a") + 3]], dtype=torch.int64, device="mps")
        generated = torch.cat([torch.zeros_like(token), token], dim=1)
        reference = generated[:, 1:].detach().cpu()
        gc.collect()
        actual = S.single_token_host_read(token, [boundary], generated, 1)
        self.assertIsNotNone(actual)
        self.assertTrue(torch.equal(actual, reference))
        self.assertEqual(actual.stride(), reference.stride())
        self.assertEqual(actual.storage_offset(), reference.storage_offset())
        self.assertIsNone(actual._base)
        with patch.object(boundary, "accept", side_effect=AssertionError("custom callback")):
            self.assertIsNone(S.single_token_host_read(token, [boundary], generated, 1))
        self.assertIsNone(S.single_token_host_read(token, [boundary], generated, 0))
        boundary.accept(0xC2 + 3)
        self.assertIsNone(S.single_token_host_read(token, [boundary], generated, 1))

    @torch.no_grad()
    def test_packed_cpu_mask_returns_private_exact_bytes_and_rejects_unknown_boundaries(self):
        if not S._observer.initialize_at_worker_startup():
            self.skipTest("qualified CPython startup witness unavailable")
        logits, boundary = torch.zeros(1, 261), U.Utf8TextBoundary()
        for budget in (-1, 0, 1, 2, 3, 4, 12000):
            ordinary = torch.ones_like(logits, dtype=torch.bool)
            ordinary[0, boundary.allowed_token_ids(budget)] = False
            gc.collect()
            first = S._packed_cpu_wire_mask(logits, [boundary], budget)
            second = S._packed_cpu_wire_mask(logits, (boundary,), budget)
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertTrue(torch.equal(first, ordinary))
            self.assertEqual(first.stride(), ordinary.stride())
            first.fill_(False)
            self.assertTrue(torch.equal(second, ordinary))
        with patch.object(boundary, "allowed_token_ids", return_value=[2, 7]):
            self.assertIsNone(S._packed_cpu_wire_mask(logits, [boundary], 4))
        for byte in (0xC2, 0xE0, 0xED, 0xF0, 0xF4, None):
            boundary = U.Utf8TextBoundary()
            boundary.accept(2 if byte is None else 3 + byte)
            ordinary = torch.ones_like(logits, dtype=torch.bool)
            ordinary[0, boundary.allowed_token_ids(1)] = False
            gc.collect()
            packed = S._packed_cpu_wire_mask(logits, [boundary], 1)
            self.assertIsNotNone(packed)
            self.assertTrue(torch.equal(packed, ordinary))
        boundary = U.Utf8TextBoundary()
        boundary.accept(3 + 0xF0)
        boundary.maximum = 0xBE
        self.assertIsNone(S._packed_cpu_wire_mask(logits, [boundary], 4))

    @torch.no_grad()
    def test_batched_wire_masks_keep_row_order_and_exact_seeded_sampling(self):
        if not S._observer.initialize_at_worker_startup():
            self.skipTest("qualified CPython startup witness unavailable")
        rows = [U.Utf8TextBoundary() for _ in range(4)]
        for boundary, value in zip(rows[1:], (0xE0 + 3, 0xF4 + 3, 2)):
            boundary.accept(value)
        logits = torch.linspace(-1, 1, 4 * 261).reshape(4, 261)
        for top_k in (0, 17):
            options = dict(temperature=.7, top_k=top_k, noise=.1, remaining_tokens=3, text_boundaries=rows)
            expected_mask = torch.ones_like(logits, dtype=torch.bool)
            for index, boundary in enumerate(rows):
                expected_mask[index, boundary.allowed_token_ids(3)] = False
            gc.collect()
            mask = S._packed_cpu_wire_mask(logits, rows, 3)
            self.assertIsNotNone(mask)
            self.assertTrue(torch.equal(mask, expected_mask))
            a, b = torch.Generator().manual_seed(311), torch.Generator().manual_seed(311)
            expected = reference_sample(logits, a, **options)
            actual = S.sample_native_token(logits, b, **options)
            self.assertTrue(torch.equal(actual[0], expected[0]))
            self.assertEqual(actual[1:], expected[1:])
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))
        with patch.object(rows[-1], "allowed_token_ids", return_value=[2]):
            self.assertIsNone(S._packed_cpu_wire_mask(logits, rows, 3))

    @torch.no_grad()
    def test_packed_cpu_mask_preserves_original_profile_stop_and_rng(self):
        logits, boundary = torch.zeros(1, 261), U.Utf8TextBoundary()
        stop = InterruptedError("Stop at the original UTF-8 ID policy")
        rng = torch.Generator().manual_seed(211)
        before = rng.get_state()
        policy_code = U.Utf8TextBoundary.allowed_token_ids.__code__
        def observe(frame, event, _argument):
            if event == "call" and frame.f_code is policy_code:
                raise stop
        prior = sys.getprofile()
        try:
            sys.setprofile(observe)
            with self.assertRaises(InterruptedError) as caught:
                S.sample_native_token(logits, rng, temperature=1, top_k=0, noise=0,
                    text_boundaries=[boundary], remaining_tokens=4)
        finally:
            sys.setprofile(prior)
        self.assertIs(caught.exception, stop)
        self.assertTrue(torch.equal(before, rng.get_state()))

    def test_custom_fast_protocol_is_never_read_and_original_ids_control_the_draw(self):
        class Custom:
            def __init__(self): self.protocol_reads, self.ids_reads = 0, 0
            @property
            def mask_token_ranges(self):
                self.protocol_reads += 1
                raise AssertionError("custom range metadata is not an ID policy")
            def allowed_token_ids(self, _budget):
                self.ids_reads += 1
                return [2, 7]
        left, right = Custom(), Custom()
        a, b = torch.Generator().manual_seed(18), torch.Generator().manual_seed(18)
        logits = torch.arange(261, dtype=torch.float32).reshape(1, -1)
        options = dict(temperature=.7, top_k=0, noise=.1, remaining_tokens=4)
        expected = reference_sample(logits, b, text_boundaries=[left], **options)
        actual = S.sample_native_token(logits, a, text_boundaries=[right], **options)
        self.assertTrue(torch.equal(expected[0], actual[0])); self.assertEqual(expected[1:], actual[1:])
        self.assertTrue(torch.equal(a.get_state(), b.get_state()))
        self.assertEqual((left.protocol_reads, right.protocol_reads, left.ids_reads, right.ids_reads), (0, 0, 1, 1))

    def test_inplace_allowed_policy_code_is_honored_without_other_protocols(self):
        original = U.Utf8TextBoundary.allowed_token_ids; code = original.__code__
        def changed(self, _budget): return [2, 7]
        try:
            original.__code__ = changed.__code__
            rng = torch.Generator().manual_seed(19)
            result = S.sample_native_token(torch.arange(261, dtype=torch.float32).reshape(1, -1), rng,
                temperature=1, top_k=1, noise=0, text_boundaries=[U.Utf8TextBoundary()], remaining_tokens=4)
            self.assertEqual(result[0].item(), 7)
        finally: original.__code__ = code

    def test_small_vocab_error_precedes_rng_draw(self):
        rng = torch.Generator().manual_seed(9); before = rng.get_state()
        with self.assertRaises(IndexError):
            S.sample_native_token(torch.zeros(1, 4), rng, temperature=1, top_k=0,
                noise=0, text_boundaries=[U.Utf8TextBoundary()], remaining_tokens=4)
        self.assertTrue(torch.equal(before, rng.get_state()))

    def test_tokens_metrics_and_random_frontiers_are_identical(self):
        logits = torch.arange(261, dtype=torch.float32).sin().reshape(1, -1)
        for top_k in (0, 1, 40, 261):
            for noise in (0., .2):
                for budget in (1, 2, 4):
                    a, b = torch.Generator().manual_seed(701), torch.Generator().manual_seed(701)
                    left, right = U.Utf8TextBoundary(), U.Utf8TextBoundary()
                    for _ in range(6):
                        options = dict(temperature=.7, top_k=top_k, noise=noise, remaining_tokens=budget)
                        expected = reference_sample(logits, b, text_boundaries=[left], **options)
                        actual = S.sample_native_token(logits, a, text_boundaries=[right], **options)
                        self.assertTrue(torch.equal(expected[0], actual[0]))
                        self.assertEqual(tuple(struct.pack("!d", v) for v in expected[1:]),
                            tuple(struct.pack("!d", v) for v in actual[1:]))
                        self.assertTrue(torch.equal(a.get_state(), b.get_state()))
                        left.accept(expected[0].item()); right.accept(actual[0].item())
                        self.assertEqual(vars(left), vars(right))
                        if left.ended: break

    def test_dispatch_and_function_modes_keep_literal_metric_operators(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.overrides import TorchFunctionMode
        p = torch.tensor([[.125, .375, .5]]); selected = p[:, :1]
        def literal():
            likelihood = float(selected.clamp_min(1e-45).log().mean().item())
            entropy = -(p * p.clamp_min(1e-9).log()).sum(dim=-1)
            return likelihood, float(entropy.mean().item())
        for base, name in ((TorchDispatchMode, "__torch_dispatch__"), (TorchFunctionMode, "__torch_function__")):
            events = []
            def observe(self, function, types, args=(), kwargs=None):
                events.append((str(function), len(args), tuple(sorted((kwargs or {}).keys()))))
                return function(*args, **(kwargs or {}))
            mode = type("SamplingObserver", (base,), {name: observe})
            with mode(): expected = literal()
            before = events[:]; events.clear()
            with mode(): actual = S.sampling_metrics(p, selected)
            self.assertEqual(actual, expected); self.assertEqual(events, before)

    def test_first_metric_read_error_precedes_every_entropy_operator(self):
        events = []
        class Selected:
            def clamp_min(self, _minimum): events.append("clamp"); return self
            def log(self): events.append("log"); return self
            def mean(self): events.append("mean"); return self
            def item(self): events.append("item"); raise ValueError("original first scalar read")
        class Probability:
            def clamp_min(self, _minimum): raise AssertionError("entropy ran before first read")
        with self.assertRaisesRegex(ValueError, "original first scalar read"):
            S.sampling_metrics(Probability(), Selected())
        self.assertEqual(events, ["clamp", "log", "mean", "item"])

    def test_ordinary_sampler_does_not_query_rejected_helpers_or_stack_metrics(self):
        p = torch.arange(261, dtype=torch.float32).reshape(1, -1) / 261
        for boundaries in (None, [U.Utf8TextBoundary()]):
            a, b = torch.Generator().manual_seed(61), torch.Generator().manual_seed(61)
            options = dict(temperature=.7, top_k=0, noise=.1, text_boundaries=boundaries, remaining_tokens=4)
            expected = reference_sample(p, b, **options)
            with patch.object(S, "fill_boundary_mask_ranges", side_effect=AssertionError("rejected range helper"), create=True), \
                    patch.object(torch, "stack", side_effect=AssertionError("rejected metric stack")):
                actual = S.sample_native_token(p, a, **options)
            self.assertTrue(torch.equal(expected[0], actual[0])); self.assertEqual(expected[1:], actual[1:])
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))

    def test_categorical_nonfinite_short_circuit_precedes_negative_check_and_rng(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        device = source("ultra_device_sampling"); draws = []
        owner = types.SimpleNamespace(device=torch.device("cpu"), _draw=lambda *a, **k: draws.append(1))
        class RejectSecond(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                if str(function) == "aten.lt.Scalar": raise AssertionError("second check after failed finite")
                return function(*args, **(kwargs or {}))
        with RejectSecond(), self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            device.UltraDeviceGenerator._categorical(owner, torch.tensor([[float("nan"), 1.]]))
        self.assertEqual(draws, [])


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "recommended_max_memory"),
    "owned MPS requires actual allocator telemetry")
class OwnedUltraBoundaryCases(unittest.TestCase):
    def setUp(self):
        from . import test_ultra_device_resources as fixture
        self.fixture = fixture; self.cleanup = fixture.DeviceStorageCases.cleanup.__get__(self)
        fixture.DeviceStorageCases.setUp(self)
        fixture.DeviceStorageCases.main_grant(self)
        self.activity = importlib.import_module(fixture.PACKAGE + ".ultra_device_activity")
        self.sampling = importlib.import_module(fixture.PACKAGE + ".ultra_device_sampling")
        self.boundary_module = importlib.import_module(fixture.PACKAGE + ".utf8_text_boundary")

    def test_owned_sampler_tokens_metric_bits_rng_and_id_admission_are_literal(self):
        class Legacy(self.boundary_module.Utf8TextBoundary): pass
        acceleration = importlib.import_module(self.fixture.PACKAGE + ".acceleration")
        values = self.controller.from_cpu(torch.arange(261, dtype=torch.float32).cos().reshape(1, -1),
            device="mps", purpose="tiny ordinary sampling logits")
        with self.activity.UltraDeviceActivity(self.controller):
            generator = self.sampling.UltraDeviceGenerator(self.controller, 123)
            admit, labels = generator._admit, []
            def watched(size, purpose): labels.append(purpose); return admit(size, purpose)
            try:
                for top_k, noise in ((0, 0.), (1, 0.), (40, .1)):
                    before = generator.get_state()
                    with acceleration.acceleration_scope(False):
                        expected = self.sampling.sample_ultra_token(values, generator, temperature=.7,
                            top_k=top_k, noise=noise, text_boundaries=[Legacy()], remaining_tokens=4)
                    expected_rng = generator.get_state(); generator.set_state(before); labels.clear()
                    with patch.object(generator, "_admit", watched):
                        actual = self.sampling.sample_ultra_token(values, generator, temperature=.7,
                            top_k=top_k, noise=noise, text_boundaries=[self.boundary_module.Utf8TextBoundary()], remaining_tokens=4)
                    self.assertTrue(torch.equal(expected[0], actual[0]))
                    self.assertEqual(tuple(struct.pack("!d", v) for v in expected[1:]),
                        tuple(struct.pack("!d", v) for v in actual[1:]))
                    self.assertTrue(torch.equal(expected_rng, generator.get_state()))
                    self.assertIn("Ultra bounded UTF8 boundary token-ID metadata", labels)
                    self.assertTrue(self.controller.owns_storage(actual[0]))
            finally: generator.close()

    def test_owned_metric_readbacks_preserve_scalar_bits_without_stack(self):
        native = importlib.import_module(self.fixture.PACKAGE + ".native_token_sampling")
        for values in ([[.0, .125, .375, .5]], [[float("nan"), .25, .25, .5]]):
            p = self.controller.from_cpu(torch.tensor(values), device="mps", purpose="tiny ordinary metric values")
            with self.activity.UltraDeviceActivity(self.controller):
                selected = p[:, 1:2]
                expected_log = float(selected.clamp_min(1e-45).log().mean().item())
                entropy = -(p * p.clamp_min(1e-9).log()).sum(dim=-1)
                expected_entropy = float(entropy.mean().item())
                with patch.object(torch, "stack", side_effect=AssertionError("rejected metric readback")):
                    actual = native.sampling_metrics(p, selected)
                self.assertEqual(tuple(struct.pack("!d", v) for v in actual),
                    (struct.pack("!d", expected_log), struct.pack("!d", expected_entropy)))

    def test_owned_invalid_validation_retains_rng_and_original_error_stages(self):
        for values, message in (([[float("nan"), 1.]], "finite and nonnegative"),
                ([[-.1, 1.]], "finite and nonnegative"), ([[0., 0.]], "finite positive mass")):
            p = self.controller.from_cpu(torch.tensor(values), device="mps", purpose="tiny invalid probabilities")
            with self.activity.UltraDeviceActivity(self.controller):
                generator = self.sampling.UltraDeviceGenerator(self.controller, 89)
                try:
                    before = generator.get_state()
                    with self.assertRaisesRegex(ValueError, message): generator.categorical(p)
                    self.assertTrue(torch.equal(before, generator.get_state()))
                finally: generator.close()

    def test_unknown_dispatch_observer_sees_four_original_validation_reads(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        p = self.controller.from_cpu(torch.tensor([[.1, .2, .7]]), device="mps", purpose="tiny validation surface")
        reads = []
        class Reads(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                if str(function) == "aten._local_scalar_dense.default" and args[0].device.type == "mps":
                    reads.append(tuple(args[0].shape))
                return function(*args, **(kwargs or {}))
        with self.activity.UltraDeviceActivity(self.controller):
            generator = self.sampling.UltraDeviceGenerator(self.controller, 72)
            try:
                with Reads(): generator.categorical(p)
                self.assertEqual(reads, [(), (), (), ()])
            finally: generator.close()


if __name__ == "__main__":
    unittest.main()
