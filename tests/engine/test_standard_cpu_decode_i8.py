"""Single-token Standard projection with actual CPU packed owners, no Brain."""
import ctypes
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core import jsonl_span_runtime as J, model as M, offload as O, packed_native_kernel as K, standard_cpu_tiled_i8 as T
from .test_standard_cpu_swiglu import inputs as swiglu_inputs, owned as owned_swiglu, snapshot as swiglu_state
from .test_standard_cpu_tiled_i8 import bits, owned


class StandardCPUDecodeI8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if T._decode_runtime() is None:
            raise unittest.SkipTest("qualified Standard CPU decode bundle unavailable")

    def setUp(self):
        grouped = patch.object(M, "_CPU_GROUPED_DECODE_GEOMETRIES", frozenset())
        grouped.start()
        self.addCleanup(grouped.stop)

    @torch.no_grad()
    def test_exact_layer_with_contacts_and_no_extra_admission(self):
        for width, rows in ((2048, 1024), (2688, 1536)):
            with self.subTest(width=width, rows=rows), owned(1, width, rows, configured=True) as (layer, x, policy):
                layer.add_parallel_connection_(1, 15, sign=1, strength=15)
                layer.add_parallel_connection_(131, width - 1, sign=-1, strength=9)
                # Give both arms the same already-sorted contact evidence;
                # the first literal call pays the existing cold sort.
                with patch.object(K, "_STANDARD_DECODE_WIDTHS", frozenset()):
                    layer(x)
                rng = torch.get_rng_state().clone()
                packed = (bits(layer.packed_forward_weight()), bits(layer._connection_state))
                with patch.object(K, "_STANDARD_DECODE_WIDTHS", frozenset()), patch.object(policy, "reserve_ram",
                        wraps=policy.reserve_ram) as reference_admission:
                    reference = bits(layer(x))
                calls, function = [], T.decode_i8_into

                def watch(*args):
                    used = function(*args)
                    calls.append(used)
                    return used

                with patch.object(T, "decode_i8_into", watch), patch.object(policy, "reserve_ram",
                        wraps=policy.reserve_ram) as actual_admission:
                    self.assertEqual(bits(layer(x)), reference)
                self.assertEqual(calls, [True] * (rows // 64))
                self.assertEqual(actual_admission.call_args_list, reference_admission.call_args_list)
                self.assertEqual((bits(layer.packed_forward_weight()), bits(layer._connection_state)), packed)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    @torch.no_grad()
    def test_profile_and_unqualified_width_keep_literal_cpu(self):
        with owned(1, 2048, 1024) as (layer, x, _):
            with patch.object(K, "_STANDARD_DECODE_WIDTHS", frozenset()):
                reference = bits(layer(x))
            calls, function = [], T.decode_i8_into

            def watch(*args):
                calls.append(function(*args))
                return calls[-1]

            prior = sys.getprofile()
            try:
                sys.setprofile(lambda *_args: None)
                with patch.object(T, "decode_i8_into", watch):
                    self.assertEqual(bits(layer(x)), reference)
            finally:
                sys.setprofile(prior)
            self.assertEqual(calls, [False] * 16)
        with owned(1, 4096, 256) as (layer, x, _), patch.object(T, "decode_i8_into",
                side_effect=AssertionError("unqualified decoder consulted the sidecar")):
            layer(x)
        with owned(1, 2688, 512) as (layer, x, _), patch.object(T, "_decode_runtime",
                side_effect=AssertionError("small owner consulted the native runtime")):
            layer(x)

    @torch.no_grad()
    def test_reserved_sign_preserves_the_original_error(self):
        with owned(1, 2048, 64) as (layer, x, _):
            with layer._packed_residency_scope(torch.device("cpu")):
                layer.packed_forward_weight()[-1, -1].bitwise_or_(0xC0)
            with patch.object(K, "_STANDARD_DECODE_WIDTHS", frozenset()), self.assertRaises(ValueError) as reference:
                layer(x)
            with self.assertRaises(ValueError) as candidate:
                layer(x)
            self.assertEqual(str(candidate.exception), str(reference.exception))
            self.assertIn("reserved code", str(candidate.exception))


class StandardCPUGroupedDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if T._decode_runtime() is None or not J.initialize_at_worker_startup() or not T._stock_grouped_decode_dispatch():
            raise unittest.SkipTest("qualified Standard grouped CPU decode bundle unavailable")

    @torch.no_grad()
    def test_single_token_swiglu_groups_only_up_and_preserves_original_activations(self):
        self._check_swiglu_owners((320, 384, 512, 640), group_down=False)

    @torch.no_grad()
    def test_width_672_swiglu_preserves_both_half_group_owners_and_activations(self):
        self._check_swiglu_owners((672,), group_down=True)

    @torch.no_grad()
    def test_width_1024_swiglu_preserves_both_owners_and_activations(self):
        self._check_swiglu_owners((1024,), group_down=True)

    @torch.no_grad()
    def test_additional_single_token_swiglu_owners_keep_literal_activations(self):
        self._check_swiglu_owners((448, 576), group_down=False)
        self._check_swiglu_owners((896, 960, 1152), group_down=True, hot_bytes=32 * O.MIB)

    @torch.no_grad()
    def test_new_swiglu_panel_keeps_original_stop_before_down(self):
        with owned_swiglu(1152, 3456, configured=True, hot_bytes=32 * O.MIB) as (unit, pager, policy):
            self._check_original_swiglu_up_stop(unit, swiglu_inputs(1, 1152), pager, policy)

    @torch.no_grad()
    def test_width_2048_swiglu_down_preserves_activations_and_original_stop(self):
        width = 2048
        self._check_swiglu_owners((width,), group_down=True, hot_bytes=80 * O.MIB)
        with owned_swiglu(width, width * 3, configured=True, hot_bytes=80 * O.MIB) as (unit, pager, policy):
            stop = InterruptedError("original SwiGLU down observer Stop")
            original, observe = T.grouped_decode_i8, pager.observe_output
            hits, observations = [], []

            def witness(activity, signs, states, owner, columns, rows):
                result = original(activity, signs, states, owner, columns, rows)
                hits.append((owner, result is not None))
                return result

            def on_observe(owner, *args):
                observations.append(owner)
                if owner is unit.down:
                    raise stop
                return observe(owner, *args)

            with (patch.object(T, "grouped_decode_i8", witness),
                  patch.object(pager, "observe_output", on_observe),
                  self.assertRaises(InterruptedError) as caught):
                unit(swiglu_inputs(1, width))
            self.assertIs(caught.exception, stop)
            self.assertEqual(hits, [(unit.up, True), (unit.down, True)])
            self.assertEqual(observations, [unit.up, unit.down])
            self.assertTrue(all(pager._owners[owner].pins == 0 for owner in observations))

            # A learned parallel contact keeps the down projection literal.
            unit.down.add_parallel_connection_(1, 15, sign=1, strength=15)
            x = swiglu_inputs(1, width)
            quiet = M._CPU_GROUPED_DECODE_QUIET_GEOMETRIES
            with patch.object(M, "_CPU_GROUPED_DECODE_QUIET_GEOMETRIES", quiet - {(width * 3, width)}):
                reference = bits(unit(x))
            hits.clear()
            with patch.object(T, "grouped_decode_i8", witness):
                self.assertEqual(bits(unit(x)), reference)
            self.assertEqual(hits, [(unit.up, True), (unit.down, False)])
            with policy.shared_ledger._transaction() as db:
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    def _check_swiglu_owners(self, widths, *, group_down, hot_bytes=16 * O.MIB):
        for width in widths:
            with self.subTest(width=width), owned_swiglu(width, width * 3,
                    configured=True, hot_bytes=hot_bytes) as (unit, pager, policy):
                x = swiglu_inputs(1, width)
                prefill = swiglu_inputs(2, width)
                activation, observations, hits = [], [], []
                original = T.grouped_decode_i8
                observe = pager.observe_output
                state, rng, source = swiglu_state(unit), torch.get_rng_state().clone(), bits(x)

                def read_activation(_module, args):
                    value = args[0]
                    activation.append((bits(value), value._version, value.stride(), value.dtype))

                def observe_layer(owner, activity, output):
                    observations.append((owner, bits(output)))
                    return observe(owner, activity, output)

                def count(activity, signs, states, owner, columns, rows):
                    result = original(activity, signs, states, owner, columns, rows)
                    hits.append((owner, None if result is None else tuple(result.shape)))
                    return result

                hook = unit.down.register_forward_pre_hook(read_activation)
                try:
                    with patch.object(pager, "observe_output", observe_layer):
                        with patch.object(M, "_CPU_GROUPED_DECODE_GEOMETRIES", frozenset()), \
                                patch.object(M, "_CPU_GROUPED_DECODE_QUIET_GEOMETRIES", frozenset()):
                            reference = bits(unit(x))
                        with patch.object(T, "grouped_decode_i8", count):
                            self.assertEqual(bits(unit(x)), reference)
                    self.assertEqual([owner for owner, _ in observations], [unit.up, unit.down] * 2)
                    self.assertEqual(observations[:2], observations[2:])
                    self.assertEqual(activation, [activation[0]] * 2)
                    expected = [(unit.up, (1, width * 6))]
                    if group_down:
                        expected.append((unit.down, (1, width)))
                    self.assertEqual(hits, expected)
                    with patch.object(M, "_CPU_GROUPED_DECODE_GEOMETRIES", frozenset()):
                        expected_prefill = bits(unit(prefill))
                    with patch.object(T, "grouped_decode_i8",
                            side_effect=AssertionError("multi-token SwiGLU entered grouped decode")):
                        self.assertEqual(bits(unit(prefill)), expected_prefill)
                finally:
                    hook.remove()

                self.assertEqual((swiglu_state(unit), bits(x)), (state, source))
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertTrue(all(pager._owners[owner].pins == 0 for owner in (unit.up, unit.down)))
                with policy.shared_ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_original_swiglu_up_stop_precedes_down_after_grouped_result(self):
        for width in (384, 672):
            with self.subTest(width=width), owned_swiglu(width, width * 3,
                    configured=True, hot_bytes=16 * O.MIB) as (unit, pager, policy):
                self._check_original_swiglu_up_stop(unit, swiglu_inputs(1, width), pager, policy)

    def _check_original_swiglu_up_stop(self, unit, x, pager, policy):
        # Stop is still emitted at the first original owner, before the
        # activation and second owner, regardless of the native tail.
        stop = InterruptedError("original SwiGLU up observer Stop")
        calls, grouped = [], []
        original = T.grouped_decode_i8

        def on_observe(owner, *args):
            calls.append(owner)
            raise stop

        def witness(activity, signs, states, owner, columns, rows):
            result = original(activity, signs, states, owner, columns, rows)
            grouped.append((owner, result is not None))
            return result

        with (patch.object(pager, "observe_output", on_observe),
              patch.object(T, "grouped_decode_i8", witness),
              self.assertRaises(InterruptedError) as caught):
            unit(x)
        self.assertIs(caught.exception, stop)
        self.assertEqual(grouped, [(unit.up, True)])
        self.assertEqual(calls, [unit.up])
        self.assertTrue(all(pager._owners[owner].pins == 0 for owner in (unit.up, unit.down)))
        with policy.shared_ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_cached_qkv_projection_uses_one_whole_stock_result(self):
        native_profiles = (416, 448, 480, 544, 576, 608, 704, 896, 960, 1792, 2304, 2688, 3072)
        for width in (384, 512, 640, 672, 768, 1024, 1280, 1536, 2048, 4096, *native_profiles):
            with self.subTest(width=width), owned(1, width, width * 3,
                    configured=True, hot_bytes=(128 if width >= 2048 else 16) * O.MIB,
                    bias=False) as (layer, inputs, _policy):
                # Use the real QKV split/RoPE call, not an entire decoder.
                attention = object.__new__(M.CausalSelfAttention)
                torch.nn.Module.__init__(attention)
                if width in native_profiles:
                    attention.n_heads = 16 if width >= 1024 else 8
                    attention.head_dim = width // attention.n_heads
                else:
                    attention.head_dim = 84 if width == 672 else 64
                    attention.n_heads = width // attention.head_dim
                attention.qkv = layer
                attention.rotary = M.RotaryEmbedding(attention.head_dim, 128)
                attention.eval()
                def observable(values):
                    return tuple((bits(value), value.stride(), value._version) for value in values)

                with patch.object(M, "_CPU_GROUPED_DECODE_GEOMETRIES", frozenset()), \
                        patch.object(M, "_CPU_GROUPED_DECODE_QUIET_GEOMETRIES", frozenset()):
                    reference = observable(attention._project(inputs, 17))
                original, seen = T.grouped_decode_i8, []
                state = tuple(bits(value) for value in (inputs, layer._packed_forward_weight, layer._connection_state))
                rng = torch.get_rng_state().clone()

                def count(*args):
                    result = original(*args)
                    seen.append(None if result is None else (tuple(result.shape), result.dtype))
                    return result

                with patch.object(T, "grouped_decode_i8", count):
                    self.assertEqual(observable(attention._project(inputs, 17)), reference)
                self.assertEqual(seen, [((1, width * 3), torch.int64)])
                self.assertEqual(state, tuple(bits(value) for value in (inputs, layer._packed_forward_weight, layer._connection_state)))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    @torch.no_grad()
    def test_new_single_token_owners_keep_exact_output_without_code_audits(self):
        original = T.grouped_decode_i8
        target, operator = M._ORDINARY_PACKED_PROJECTION, M.packed_forward_i8
        active = False

        def audit(event, args):
            if (active and event == "object.__getattr__" and len(args) == 2 and args[1] == "__code__"
                    and (args[0] is target or args[0] is operator)):
                raise AssertionError("B1 native projection added an observable code read")

        sys.addaudithook(audit)
        for width, rows in ((1280, 3840), (1280, 1280), (1536, 1536), (2304, 768),
                (3072, 1024), (2048, 4096), (2688, 2688), (3200, 3200), (3840, 1280),
                (1024, 6144), (1536, 9216), (2048, 6144), (2048, 12288), (4096, 12288),
                (384, 1152), (640, 1920), (1536, 4608)):
            with self.subTest(width=width, rows=rows), owned(1, width, rows, configured=True,
                    hot_bytes=(128 if rows > 4096 else 64) * O.MIB) as (layer, inputs, policy):
                with patch.object(M, "_CPU_GROUPED_DECODE_QUIET_GEOMETRIES", frozenset()):
                    expected = bits(layer(inputs))
                calls = []
                def record(*args):
                    output = original(*args)
                    calls.append(None if output is None else tuple(output.shape))
                    return output
                rng = torch.get_rng_state().clone()
                try:
                    active = True
                    with patch.object(T, "grouped_decode_i8", record):
                        self.assertEqual(bits(layer(inputs)), expected)
                finally:
                    active = False
                self.assertEqual(calls, [(1, rows)])
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertEqual(layer._native_core_pager._owners[layer].pins, 0)
                with policy.shared_ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())
        for width, rows in ((256, 768), (320, 960), (384, 384), (640, 640), (768, 768), (1024, 1024)):
            with self.subTest(width=width, rows=rows), owned(1, width, rows, configured=True) as (layer, inputs, _), \
                    patch.object(T, "grouped_decode_i8", side_effect=AssertionError("unqualified decode grouped")):
                self.assertEqual(tuple(layer(inputs).shape), (1, 1, rows))

    @torch.no_grad()
    def test_later_native_panel_refusal_discards_all_private_output(self):
        width, rows = 1024, 6144
        with owned(1, width, rows, configured=True, hot_bytes=32 * O.MIB) as (layer, inputs, policy):
            with patch.object(M, "_CPU_GROUPED_DECODE_QUIET_GEOMETRIES", frozenset()):
                ordinary = bits(layer(inputs))
            _, kernel, signature = T._decode_runtime()
            packed = layer._packed_forward_weight
            seen, calls = [], []
            grouped = T.grouped_decode_i8

            def refuse_second(*args):
                if not calls:
                    result = kernel(*args)
                else:
                    self.assertEqual(args[1], calls[0][0][1] + 4096 * (width // 4))
                    self.assertEqual(args[2], calls[0][0][2] + 4096 * width)
                    self.assertEqual(args[6], calls[0][0][6] + 4096 * 8)
                    # Let the real ABI refuse an actual reserved code in its own
                    # panel. Restore that exact fixture byte before fallback.
                    before = packed[4096, 0].item()
                    try:
                        packed[4096, 0] = 255
                        result = kernel(*args)
                    finally:
                        packed[4096, 0] = before
                calls.append((args, result))
                return result

            def record(*args):
                result = grouped(*args)
                seen.append(result)
                return result

            refuse_second.argtypes, refuse_second.restype, refuse_second.errcheck = signature, ctypes.c_int, None
            lib = SimpleNamespace(omni_standard_cpu_decode_i8=refuse_second)
            pager = layer._native_core_pager
            with patch.object(T, "_decode_runtime", return_value=(lib, refuse_second, signature)), \
                    patch.object(T, "grouped_decode_i8", record), \
                    patch.object(pager, "observe_output", wraps=pager.observe_output) as observed:
                self.assertEqual(bits(layer(inputs)), ordinary)
            self.assertEqual([(args[5], code) for args, code in calls], [(4096, 0), (2048, 10)])
            self.assertEqual(seen, [None])
            observed.assert_called_once()
            self.assertEqual(pager._owners[layer].pins, 0)
            with policy.shared_ledger._transaction() as db:
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_wide_decode_declines_inference_weight_buffers_before_native_setup(self):
        with owned(1, 1024, 6144, configured=True, hot_bytes=32 * O.MIB) as (layer, inputs, _policy):
            with patch.object(M, "_CPU_GROUPED_DECODE_QUIET_GEOMETRIES", frozenset()):
                ordinary = bits(layer(inputs))
            grouped = T.grouped_decode_i8
            for name in ("_packed_forward_weight", "_connection_state"):
                with self.subTest(buffer=name):
                    original = layer._buffers[name]
                    with torch.inference_mode():
                        inferred = original.clone()
                    self.assertTrue(inferred.is_inference())

                    def supply_unversioned(activity, signs, states, owner, width, rows):
                        owner._buffers[name] = inferred
                        try:
                            result = grouped(activity, owner._packed_forward_weight, owner._connection_state,
                                owner, width, rows)
                            self.assertIsNone(result)
                            return result
                        finally:
                            owner._buffers[name] = original

                    with patch.object(T, "grouped_decode_i8", side_effect=supply_unversioned) as candidate, \
                            patch.object(T, "_direct", side_effect=AssertionError("inference buffer reached native setup")):
                        self.assertEqual(bits(layer(inputs)), ordinary)
                    candidate.assert_called_once()

    @torch.no_grad()
    def test_wide_decode_does_not_call_native_binding_with_errcheck(self):
        with owned(1, 1024, 6144, configured=True, hot_bytes=32 * O.MIB) as (layer, inputs, _policy):
            with patch.object(M, "_CPU_GROUPED_DECODE_QUIET_GEOMETRIES", frozenset()):
                ordinary = bits(layer(inputs))
            _, kernel, _ = T._decode_runtime()
            self.assertIsNone(kernel.errcheck)

            def errcheck(*_args):
                raise AssertionError("foreign native result callback ran")

            kernel.errcheck = errcheck
            try:
                with patch.object(T, "grouped_decode_i8", wraps=T.grouped_decode_i8) as candidate:
                    self.assertEqual(bits(layer(inputs)), ordinary)
                candidate.assert_called_once()
            finally:
                del kernel.errcheck

    @torch.no_grad()
    def test_half_group_native_tail_preserves_full_range_and_refuses_unsafe_reads(self):
        _image, call, _signature = T._decode_runtime()
        for width, rows in ((672, 4), (2016, 2)):
            with self.subTest(width=width):
                activity = torch.full((1, width), -128, dtype=torch.int8)
                activity[0, -32:] = 127
                signs = torch.full((rows, width // 4), 0xAA, dtype=torch.uint8)
                signs[-1, -1] = 0x12
                states = torch.full((rows, width), 255, dtype=torch.uint8)
                for state in (None, states):
                    out = torch.zeros((1, rows), dtype=torch.int64)
                    reference = K.packed_forward_i8(activity, signs, state, width, rows)
                    result = call(activity.data_ptr(), signs.data_ptr(),
                        None if state is None else state.data_ptr(), 1, width, rows, out.data_ptr())
                    self.assertEqual(result, 0)
                    self.assertEqual(bits(out), bits(reference))
                before = bits(out)
                self.assertEqual(call(activity.data_ptr(), signs.data_ptr(), states.data_ptr(),
                    1, width, rows - 1, out.data_ptr()), 10)
                signs[-1, -1] |= 0xC0
                self.assertEqual(call(activity.data_ptr(), signs.data_ptr(), states.data_ptr(),
                    1, width, rows, out.data_ptr()), 10)
                self.assertEqual(bits(out), before)

    @torch.no_grad()
    def test_cpu_only_auto_retains_original_plan_at_width_672(self):
        from omni_core.cooperative_projection import close_cooperative_projection
        with owned(1, 672, 2016, configured=True, bias=False) as (layer, inputs, policy):
            policy.device_resources.settings["allocations"].append({"deviceId": "mps:0", "enabled": False,
                "mode": "auto", "percent": 100, "autoIncrease": False})
            policy._cooperative_projection_auto = True
            actual = T.grouped_decode_i8
            calls = []

            def witness(*args):
                result = actual(*args)
                calls.append(result is None)
                return result

            try:
                with patch.object(M, "_CPU_GROUPED_DECODE_GEOMETRIES", frozenset()):
                    reference = bits(layer(inputs))
                with patch.object(T, "grouped_decode_i8", witness):
                    self.assertEqual(bits(layer(inputs)), reference)
                self.assertEqual(calls, [True])
                self.assertEqual(policy._standard_measured_projection.last["selectedDevices"], ["cpu"])
                self.assertEqual(policy._standard_measured_projection.last["selectionScope"],
                    "incumbent-only-no-compatible-alternative")
                self.assertIs(layer._cooperative_cpu_projection["pager"], layer._native_core_pager)
            finally:
                close_cooperative_projection(policy)

    @staticmethod
    def _only_cpu_auto(policy):
        policy.device_resources.settings["allocations"].append({"deviceId": "mps:0", "enabled": False,
            "mode": "auto", "percent": 100, "autoIncrease": False})
        policy._cooperative_projection_auto = True

    @torch.no_grad()
    def test_warm_cpu_only_auto_uses_exact_leaf_in_each_original_row(self):
        from omni_core.cooperative_projection import close_cooperative_projection
        for width, rows in ((1280, 3840), (1536, 1536), (3072, 1024), (3200, 3200), (3840, 1280)):
            with self.subTest(width=width, rows=rows), owned(1, width, rows, configured=True, hot_bytes=32 * O.MIB,
                    bias=False) as (layer, inputs, policy):
                self._only_cpu_auto(policy)
                try:
                    with patch.object(K, "_STANDARD_CPU_ONLY_AUTO_LEAF_OUTPUTS", {}):
                        reference = bits(layer(inputs))
                    adapter = policy._standard_measured_projection
                    self.assertEqual(adapter.last["selectedDevices"], ["cpu"])
                    self.assertEqual(adapter.last["selectionScope"], "incumbent-only-no-compatible-alternative")
                    hint = layer._cooperative_cpu_projection
                    self.assertIs(hint["cpu_only_leaf"], True)
                    calls, native = [], T.decode_i8_into

                    def record(*args, **kwargs):
                        result = native(*args, **kwargs)
                        calls.append((kwargs, result))
                        return result

                    rng, weights = bits(torch.get_rng_state()), bits(layer.packed_forward_weight())
                    with patch.object(T, "decode_i8_into", record):
                        self.assertEqual(bits(layer(inputs)), reference)
                    self.assertEqual(calls, [({"reject_errcheck": True}, True)] * (rows // 64))
                    self.assertEqual((bits(torch.get_rng_state()), bits(layer.packed_forward_weight())), (rng, weights))
                    self.assertIs(layer._cooperative_cpu_projection, hint)
                    hint.pop("cpu_only_leaf")
                    with patch.object(T, "decode_i8_into", side_effect=AssertionError("unproven CPU hint used leaf")):
                        self.assertEqual(bits(layer(inputs)), reference)
                finally:
                    close_cooperative_projection(policy)
                    self.assertEqual(layer._native_core_pager._owners[layer].pins, 0)

    @torch.no_grad()
    def test_warm_cpu_only_auto_leaf_retains_real_ordered_audit_and_cold_stop(self):
        from omni_core.cooperative_projection import close_cooperative_projection
        with owned(1, 1280, 3840, configured=True, hot_bytes=32 * O.MIB, bias=False) as (layer, inputs, policy):
            self._only_cpu_auto(policy)
            audit, seen = None, 0
            stop = InterruptedError("original interleaved CPU Auto audit Stop")
            signs = layer.packed_forward_weight()
            saved = signs.clone()

            def observe(event, args):
                nonlocal seen
                if (audit is not None and event == "object.__getattr__" and len(args) == 2
                        and args[0] is K.packed_forward_i8 and args[1] == "__code__"):
                    seen += 1
                    if seen == 5:
                        if audit == "stop":
                            raise stop
                        signs[0].fill_(0x55)  # This row was already computed.
                        signs[128].fill_(0x55)  # The original next block must see this row.

            sys.addaudithook(observe)
            try:
                with patch.object(K, "_STANDARD_CPU_ONLY_AUTO_LEAF_OUTPUTS", {}):
                    baseline = layer(inputs)
                self.assertNotEqual(float(baseline[0, 0, 0]), 0.0)
                self.assertNotEqual(float(baseline[0, 0, 128]), 0.0)
                audit = "mutate"
                try:
                    actual = layer(inputs)
                finally:
                    audit = None
                self.assertEqual(seen, 120)
                self.assertEqual(bits(actual[..., :128]), bits(baseline[..., :128]))
                self.assertEqual(float(actual[0, 0, 128]), 0.0)
                self.assertEqual(bits(actual[..., 129:]), bits(baseline[..., 129:]))
                self.assertEqual(float(layer(inputs)[0, 0, 0]), 0.0)
                signs.copy_(saved)
                seen, audit = 0, "stop"
                try:
                    with self.assertRaises(InterruptedError) as interrupted:
                        layer(inputs)
                finally:
                    audit = None
                self.assertIs(interrupted.exception, stop)
                self.assertEqual(seen, 5)
                close_cooperative_projection(policy)  # Next call re-enters the original cold controller.
                policy._learning_cancel_check = lambda: True
                with patch.object(T, "decode_i8_into", side_effect=AssertionError("cold Stop entered leaf")), \
                        self.assertRaisesRegex(InterruptedError, "cooperative projection cancelled"):
                    layer(inputs)
            finally:
                audit, signs = None, None
                close_cooperative_projection(policy)
                self.assertEqual(layer._native_core_pager._owners[layer].pins, 0)

    @torch.no_grad()
    def test_original_qkv_output_observer_stop_releases_its_pin(self):
        for width in (384, 640, 1536, 2048, 2688):
            with self.subTest(width=width), owned(1, width, width * 3, configured=True, hot_bytes=64 * O.MIB,
                    bias=False) as (layer, inputs, policy):
                pager = layer._native_core_pager
                stop = InterruptedError("original QKV output observer Stop")
                with patch.object(pager, "observe_output", side_effect=stop) as observer, \
                        self.assertRaises(InterruptedError) as caught:
                    layer(inputs)
                self.assertIs(caught.exception, stop)
                observer.assert_called_once()
                self.assertEqual(pager._owners[layer].pins, 0)
                with policy.shared_ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    @torch.no_grad()
    def test_grouped_owner_matches_existing_tiled_decode(self):
        with owned(1, 2048, 1024, configured=True) as (layer, x, policy):
            with patch.object(M, "_CPU_GROUPED_DECODE_GEOMETRIES", frozenset()):
                ordinary = bits(layer(x))
            original, calls = T.grouped_decode_i8, []
            def record(*args):
                output = original(*args)
                calls.append(None if output is None else output.shape)
                return output
            with patch.object(T, "grouped_decode_i8", record), patch.object(T, "decode_i8_into",
                    side_effect=AssertionError("an admitted grouped owner ran a second tile")):
                self.assertEqual(bits(layer(x)), ordinary)
            self.assertEqual(calls, [torch.Size((1, 1024))])

    @torch.no_grad()
    def test_grouped_fallback_preserves_contacts_and_registered_source(self):
        with owned(1, 768, 2304, configured=True) as (layer, x, policy):
            original, calls = T.grouped_decode_i8, []
            def record(*args):
                output = original(*args)
                calls.append(output is None)
                return output
            with patch.object(M, "_CPU_GROUPED_DECODE_GEOMETRIES", frozenset()):
                expected = bits(layer(x))
            with patch.object(T, "_stock_grouped_decode_dispatch", return_value=False), patch.object(T, "grouped_decode_i8", record):
                self.assertEqual(bits(layer(x)), expected)
            layer.add_parallel_connection_(75, 7, sign=-1, strength=11)
            with patch.object(M, "_CPU_GROUPED_DECODE_GEOMETRIES", frozenset()):
                expected = bits(layer(x))
            with patch.object(T, "grouped_decode_i8", record):
                self.assertEqual(bits(layer(x)), expected)
            self.assertEqual(calls, [True, True])
