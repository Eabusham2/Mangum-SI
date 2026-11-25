"""Real attention primitive raw-bit/gradient checks; no neural constructors."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import statistics
import sys
import time
import unittest
import weakref
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from . import test_attention_page_read_session as IO

A, raw_equal = IO.A, IO.raw_equal


SOURCE = Path(A.__file__).read_text()


def original_attention():
    """Independent prior mask schedule; all numerical operators unchanged."""
    tree = ast.parse(SOURCE)
    forward = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_attention_forward")
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_ExactTiledCausalAttention")
    forward, cls = copy.deepcopy(forward), copy.deepcopy(cls)
    forward.name, cls.name = "_reference_attention_forward", "_ReferenceAttention"
    class OriginalMask(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id == "_attention_forward": node.id = "_reference_attention_forward"
            return node
        def visit_If(self, node):
            if any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                    and child.func.id == "_ordinary_attention_mask_elision" for child in ast.walk(node.test)):
                # The original body always constructed key positions, then
                # applied its mask only when causal. No new helper/gate is
                # part of the timing or numerical reference.
                return [self.visit(child) for child in node.body]
            return self.generic_visit(node)
    code = ast.fix_missing_locations(OriginalMask().visit(ast.Module(body=[forward, cls], type_ignores=[])))
    scope = dict(vars(A)); exec(compile(code, "prior-attention-mask-schedule", "exec"), scope)
    return scope[forward.name], scope[cls.name]


REFERENCE_FORWARD, REFERENCE_CLASS = original_attention()


class Counter:
    """Observe native operator records, not Python per-call callbacks.

    Python profiling is intentionally an ordinary-path fallback. The native
    profiler emits its record list after the operation and cannot mutate the
    scores at a skipped Python call boundary.
    """
    def __init__(self): self.masks, self.matrix = 0, 0
    def __enter__(self):
        self.trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
        self.trace.__enter__()
        return self
    def __exit__(self, *args):
        self.trace.__exit__(*args)
        self.masks = sum(event.count for event in self.trace.key_averages() if event.key == "aten::masked_fill_")
        self.matrix = sum(event.count for event in self.trace.key_averages() if event.key == "aten::matmul")


class IdentityMaskCases(unittest.TestCase):
    def tensors(self, dtype, device, offset=16, length=8):
        generator = torch.Generator(device="cpu").manual_seed(17)
        return tuple(torch.randn((1, 2, n, 4), dtype=dtype, generator=generator).to(device)
            for n in (length, length + offset, length + offset))

    def test_completed_kv_tiles_are_released_before_the_next_read(self):
        query, key, value = self.tensors(torch.float32, "cpu", offset=4, length=3)
        original_read, refs, retired = A._read, [], []

        def read(source, start, end, device):
            if source is key and refs:
                retired.append(all(ref() is None for ref in refs))
                refs.clear()
            tile = original_read(source, start, end, device).clone()
            refs.append(weakref.ref(tile))
            return tile

        args = (query, key, value, 4, 3, 2, 0., 71, None, True)
        with torch.no_grad():
            expected = REFERENCE_FORWARD(*args)
            with patch.object(A, "_read", read): actual = A._attention_forward(*args)
        self.assertEqual(retired, [True, True, True])
        self.assertTrue(all(raw_equal(a, b) for a, b in zip(actual, expected)))
    def test_all_false_mask_elision_has_identical_cpu_bits_and_operator_order(self):
        for dtype in (torch.float32, torch.float64):
            for offset, length, q_tokens, k_tokens in ((0, 9, 3, 2), (16, 8, 2, 4), (7, 3, 1, 2)):
                tensors = self.tensors(dtype, "cpu", offset, length)
                for causal in (True, False):
                    for dropout in (0., .2):
                        args = (*tensors, offset, q_tokens, k_tokens, dropout, 71, None, causal)
                        reference_counter, current_counter = Counter(), Counter()
                        with reference_counter: reference = REFERENCE_FORWARD(*args)
                        with current_counter: current = A._attention_forward(*args)
                        self.assertTrue(all(raw_equal(a, b) for a, b in zip(reference, current)))
                        self.assertEqual(reference_counter.matrix, current_counter.matrix)
                        if causal: self.assertEqual(current_counter.masks, reference_counter.masks)
                        else: self.assertEqual(current_counter.masks, 0)
    def test_backward_keeps_original_derivative_bits_and_dropout_rng(self):
        for dtype in (torch.float32, torch.float64):
            for dropout in (0., .25):
                originals = self.tensors(dtype, "cpu")
                results = []
                before = torch.get_rng_state().clone()
                for implementation in (REFERENCE_CLASS, A._ExactTiledCausalAttention):
                    values = tuple(value.clone().requires_grad_() for value in originals)
                    output = implementation.apply(*values, 16, 2, 4, dropout, 99, None, True)
                    incoming = torch.arange(output.numel(), dtype=dtype).reshape(output.shape) / 19
                    output.backward(incoming)
                    results.append((output, *(value.grad for value in values)))
                self.assertTrue(all(raw_equal(a, b) for a, b in zip(*results)))
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
    def test_attention_then_actual_sampler_keeps_multistep_tokens_metrics_and_rng(self):
        # A bounded composition of primitives, NOT a Brain/Decoder or an app
        # response-token cap. The fixed readout matrix is synthetic test data.
        from . import test_lossless_boundary_masks as masks
        head = torch.arange(8 * 261, dtype=torch.float32).sin().reshape(8, 261)
        initial = self.tensors(torch.float32, "cpu", 16, 1)
        for seed in (3, 47, 99):
            paths = []
            for attention, sampler in ((REFERENCE_FORWARD, masks.reference_sample),
                    (A._attention_forward, masks.S.sample_native_token)):
                query, key, value = (tensor.clone() for tensor in initial)
                generator, boundary = torch.Generator().manual_seed(seed), masks.U.Utf8TextBoundary()
                rows = []
                for step in range(5):
                    hidden, norm = attention(query, key, value, key.shape[-2] - 1, 1, 4, 0., 0, None, True)
                    logits = hidden.reshape(1, -1) @ head
                    token, likelihood, entropy = sampler(logits, generator, temperature=.8, top_k=23, noise=.1,
                        text_boundaries=[boundary], remaining_tokens=5 - step)
                    chosen = int(token.item()); boundary.accept(chosen)
                    rows.append((chosen, likelihood, entropy, dict(vars(boundary))))
                    if chosen == 2: break
                    query = (query + float(chosen) / 261).sin()
                    key = torch.cat((key, query), dim=-2)
                    value = torch.cat((value, query.cos()), dim=-2)
                paths.append((rows, generator.get_state()))
            self.assertEqual(paths[0][0], paths[1][0])
            self.assertTrue(torch.equal(paths[0][1], paths[1][1]))
    def test_nonfinite_and_signed_zero_payloads_keep_the_same_outputs(self):
        for index in range(3):
            values = list(self.tensors(torch.float32, "cpu"))
            patterns = torch.tensor([0, -2147483648, 0x7fc12345, 0x7f800000], dtype=torch.int32).view(torch.float32)
            values[index][0, 0, 0] = patterns
            args = (*values, 16, 2, 4, 0., 0, None, True)
            self.assertTrue(all(raw_equal(a, b) for a, b in zip(REFERENCE_FORWARD(*args), A._attention_forward(*args))))
    def test_tensor_subclasses_keep_the_original_mask_dispatch_surface(self):
        class CustomTensor(torch.Tensor): pass
        values = tuple(value.as_subclass(CustomTensor) for value in self.tensors(torch.float32, "cpu"))
        args = (*values, 16, 2, 4, 0., 0, None, True)
        before, after = Counter(), Counter()
        with before: reference = REFERENCE_FORWARD(*args)
        with after: current = A._attention_forward(*args)
        self.assertEqual(before.masks, after.masks)
        self.assertTrue(all(raw_equal(a, b) for a, b in zip(reference, current)))
    def test_active_dispatch_and_function_modes_keep_even_all_false_operator_effects(self):
        from torch.overrides import TorchFunctionMode
        class CustomDispatch(TorchDispatchMode):
            def __torch_dispatch__(self, op, types, args=(), kwargs=None):
                result = op(*args, **(kwargs or {}))
                if op is torch.ops.aten.masked_fill_.Scalar: result.mul_(2)
                return result
        class CustomFunction(TorchFunctionMode):
            def __torch_function__(self, function, types, args=(), kwargs=None):
                result = function(*args, **(kwargs or {}))
                if function is torch.Tensor.masked_fill_: result.mul_(2)
                return result
        args = (*self.tensors(torch.float32, "cpu"), 16, 2, 4, 0., 0, None, True)
        for mode in (CustomDispatch, CustomFunction):
            with mode(): reference = REFERENCE_FORWARD(*args)
            with mode(): current = A._attention_forward(*args)
            self.assertTrue(all(raw_equal(a, b) for a, b in zip(reference, current)))
            self.assertFalse(raw_equal(current[0], A._attention_forward(*args)[0]))
    def test_replaced_builtin_and_unknown_sdk_keep_original_mask_dispatch(self):
        args = (*self.tensors(torch.float32, "cpu"), 16, 2, 4, 0., 0, None, True)
        original = torch.Tensor.masked_fill_
        def custom(value, *values, **kwargs):
            return original(value, *values, **kwargs).mul_(2)
        with patch.object(torch.Tensor, "masked_fill_", custom):
            reference, current = REFERENCE_FORWARD(*args), A._attention_forward(*args)
            self.assertTrue(all(raw_equal(a, b) for a, b in zip(reference, current)))
        with patch.object(A, "_get_current_dispatch_mode", None):
            before, after = Counter(), Counter()
            with before: reference = REFERENCE_FORWARD(*args)
            with after: current = A._attention_forward(*args)
            self.assertEqual(before.masks, after.masks)
            self.assertTrue(all(raw_equal(a, b) for a, b in zip(reference, current)))
    @unittest.skipUnless(torch.backends.mps.is_available(), "qualified identity-mask backend unavailable")
    def test_python_profile_keeps_effectful_identity_masks(self):
        args = (*self.tensors(torch.float32, "mps"), 16, 2, 4, 0., 0, None, True)
        results, counts = [], []
        original_profile = sys.getprofile()
        try:
            for function in (REFERENCE_FORWARD, A._attention_forward):
                calls = []
                def observe(_frame, event, callable):
                    if event == "c_call" and getattr(callable, "__name__", None) == "masked_fill_":
                        callable.__self__.fill_(.25)
                        calls.append(1)
                sys.setprofile(observe)
                try: results.append(function(*args))
                finally: sys.setprofile(original_profile)
                counts.append(len(calls))
        finally: sys.setprofile(original_profile)
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[0], counts[1])
        self.assertTrue(all(raw_equal(a, b) for a, b in zip(*results)))
        self.assertFalse(raw_equal(results[0][0], A._attention_forward(*args)[0]))

    @unittest.skipUnless(hasattr(sys, "monitoring") and torch.backends.mps.is_available(), "qualified backend/PEP669 unavailable")
    def test_freed_local_monitor_keeps_original_mask_calls_and_values(self):
        monitoring = sys.monitoring
        reference = REFERENCE_FORWARD
        while hasattr(reference, "__wrapped__"): reference = reference.__wrapped__
        codes = (reference.__code__, A._MASK_FORWARD_CHAIN[-1][1])
        available = [tool for tool in range(6) if monitoring.get_tool(tool) is None
            and monitoring.get_events(tool) == 0
            and all(monitoring.get_local_events(tool, code) == 0 for code in codes)]
        if not available: self.skipTest("no unused monitoring tool for isolated negative")
        tool, calls = available[-1], []
        def observe(_code, _offset, callable, _first):
            if getattr(callable, "__name__", None) == "masked_fill_":
                getattr(callable, "__self__", _first).fill_(.25)
                calls.append(1)
        monitoring.use_tool_id(tool, "attention identity mask negative")
        previous = monitoring.register_callback(tool, monitoring.events.CALL, observe)
        try:
            for code in codes: monitoring.set_local_events(tool, code, monitoring.events.CALL)
            monitoring.free_tool_id(tool)
            args = (*self.tensors(torch.float32, "mps"), 16, 2, 4, 0., 0, None, True)
            before = REFERENCE_FORWARD(*args); expected_count = len(calls); calls.clear()
            after = A._attention_forward(*args)
            self.assertGreater(expected_count, 0)
            self.assertEqual(len(calls), expected_count)
            self.assertTrue(all(raw_equal(a, b) for a, b in zip(before, after)))
        finally:
            if monitoring.get_tool(tool) is None: monitoring.use_tool_id(tool, "attention negative cleanup")
            for code in codes: monitoring.set_local_events(tool, code, 0)
            monitoring.register_callback(tool, monitoring.events.CALL, previous)
            monitoring.free_tool_id(tool)

    def test_replaced_arange_or_index_comparison_keep_original_calls(self):
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        args = (*self.tensors(torch.float32, device), 16, 2, 4, 0., 0, None, True)
        for owner, name in ((torch, "arange"), (torch.Tensor, "__gt__"), (torch.Tensor, "__getitem__")):
            original, calls = getattr(owner, name), []
            def observe(*values, **keywords):
                calls.append(1)
                return original(*values, **keywords)
            with patch.object(owner, name, observe):
                reference = REFERENCE_FORWARD(*args); expected_count = len(calls); calls.clear()
                current = A._attention_forward(*args)
                self.assertEqual(len(calls), expected_count)
                self.assertTrue(all(raw_equal(a, b) for a, b in zip(reference, current)))

    def test_changed_caller_code_or_callback_query_keeps_ordinary(self):
        caller = A._MASK_FORWARD_CHAIN[-1][0]
        original = caller.__code__
        try:
            caller.__code__ = original.replace(co_name="unknown attention source")
            self.assertFalse(A._mask_callers_current())
        finally: caller.__code__ = original
        with patch.object(A, "python_callbacks_clear", lambda *_args: True):
            self.assertIsNot(A.python_callbacks_clear, A._MASK_CALLBACK_QUERY)
    @unittest.skipUnless(torch.backends.mps.is_available(), "real MPS device unavailable")
    def test_real_mps_unobserved_operator_count_still_omits_only_identity_masks(self):
        args = (*self.tensors(torch.float32, "mps"), 16, 2, 4, 0., 0, None, True)
        before, after = Counter(), Counter()
        with before: reference = REFERENCE_FORWARD(*args)
        with after: current = A._attention_forward(*args)
        self.assertLess(after.masks, before.masks)
        self.assertEqual(after.matrix, before.matrix)
        self.assertTrue(all(raw_equal(a, b) for a, b in zip(reference, current)))
    @unittest.skipUnless(torch.backends.mps.is_available(), "real MPS device unavailable")
    def test_real_mps_output_log_normalizer_and_derivatives_are_bit_identical(self):
        originals = self.tensors(torch.float32, "mps")
        for dropout in (0., .2):
            args = (*originals, 16, 2, 4, dropout, 119, None, True)
            self.assertTrue(all(raw_equal(a, b) for a, b in zip(REFERENCE_FORWARD(*args), A._attention_forward(*args))))
            results = []
            for implementation in (REFERENCE_CLASS, A._ExactTiledCausalAttention):
                values = tuple(value.clone().requires_grad_() for value in originals)
                output = implementation.apply(*values, 16, 2, 4, dropout, 119, None, True)
                output.sum().backward()
                results.append((output, *(value.grad for value in values)))
            self.assertTrue(all(raw_equal(a, b) for a, b in zip(*results)))


class PagedIdentityMaskCases(unittest.TestCase):
    # Import only the lifecycle helpers, not the unrelated inherited controls.
    setUp = IO.AttentionPageIOCases.setUp
    def test_cold_page_reads_admission_and_state_are_not_skipped_with_mask(self):
        originals = IdentityMaskCases().tensors(torch.float32, "cpu", 12, 4)
        key, value = self.pager.sequence(originals[1]), self.pager.sequence(originals[2])
        self.addCleanup(key.close); self.addCleanup(value.close)
        args = (originals[0], key, value, 12, 2, 2, .1, 117, self.pager, True)
        calls = []
        original_read = A._read
        def read(source, start, end, device):
            calls.append((id(source), start, end, str(device)))
            return original_read(source, start, end, device)
        with patch.object(A, "_read", read), patch.dict(REFERENCE_FORWARD.__wrapped__.__globals__, {"_read": read}):
            reference = REFERENCE_FORWARD(*args); old_calls = list(calls); calls.clear()
            current = A._attention_forward(*args)
        self.assertEqual(calls, old_calls)
        self.assertTrue(all(raw_equal(a, b) for a, b in zip(reference, current)))


def benchmark():
    """Opt-in complete attention primitives, not model/brain throughput."""
    report = []
    for device in ("cpu", "mps"):
        if device == "mps" and not torch.backends.mps.is_available(): continue
        for offset, length, q_tokens, k_tokens in ((0, 128, 16, 16), (1024, 1, 1, 32)):
            generator = torch.Generator().manual_seed(72)
            values = tuple(torch.randn(1, 2, count, 32, generator=generator).to(device)
                for count in (length, offset + length, offset + length))
            args = (*values, offset, q_tokens, k_tokens, 0., 0, None, True)
            sync = torch.mps.synchronize if device == "mps" else lambda: None
            for function in (REFERENCE_FORWARD, A._attention_forward): function(*args)
            sync(); rounds = []
            for _ in range(5):
                row = []
                for function in (REFERENCE_FORWARD, A._attention_forward, REFERENCE_FORWARD):
                    sync(); start = time.perf_counter_ns(); function(*args); sync()
                    row.append(time.perf_counter_ns() - start)
                rounds.append(row)
            report.append({"device": device, "qShape": list(values[0].shape), "offset": offset,
                "queryTile": q_tokens, "keyTile": k_tokens,
                "currentMedianMs": statistics.median(row[1] for row in rounds) / 1e6,
                "medianPairedSpeedup": statistics.median((row[0] + row[2]) / (2 * row[1]) for row in rounds),
                "minimumPairedSpeedup": min((row[0] + row[2]) / (2 * row[1]) for row in rounds),
                "exactBits": all(raw_equal(a, b) for a, b in zip(REFERENCE_FORWARD(*args), A._attention_forward(*args)))})
    print(json.dumps({"scope": "attention primitives only", "torch": str(torch.__version__), "results": report}))


if __name__ == "__main__":
    if "--benchmark" in sys.argv: benchmark()
    else: unittest.main()
