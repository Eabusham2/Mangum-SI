"""Differentials for the real two-stage Standard CPU SwiGLU owner."""
import ctypes
import gc
from contextlib import ExitStack, contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import model as M, native_core_paging as P, offload as O
from omni_core import packed_native_kernel as K, standard_cpu_swiglu as S
from omni_core.shared_resource_ledger import SharedResourceLedger


SHAPES = ((1, 256, 768), (16, 256, 768))


@contextmanager
def owned(left, width, *, configured=False, hot_bytes=4 * O.MIB):
    with tempfile.TemporaryDirectory(prefix="swiglu-owner-") as path:
        root = Path(path)
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        settings = {"version": 1, "allocations": [{"deviceId": "ram:system", "enabled": True,
            "mode": "auto", "percent": 100, "autoIncrease": False}], "allowStorageSpill": False,
            "autoIncreaseStorage": False, "storageDirectories": []} if configured else None
        policy = O.ResourcePolicy(root, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="owned-swiglu-probe", shared_ledger=ledger,
            shared_storage_pool_bytes=8 * O.MIB, execution_device="cpu", device_resource_settings=settings)
        pager = P.NativeCorePager(root / "weights", cpu_hot_bytes=hot_bytes,
            resource_policy=policy, chunk_bytes=65536)
        # Local deterministic construction only. No decoder or Brain.
        with M.native_packed_initialization(torch.Generator(device="cpu").manual_seed(1717)), pager.construction():
            unit = M.SwiGLU(left, width)
        pager.bind_names((("feed_forward.", unit),))
        unit.eval()
        try:
            yield unit, pager, policy
        finally:
            pager.close()
            with ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0


def bits(value):
    return value.detach().contiguous().view(torch.uint8).numpy().tobytes()


def snapshot(module):
    return {name: bits(data.reshape(-1)) for name, data in module.named_buffers()
        if isinstance(data, torch.Tensor)}


def inputs(batch, width):
    return ((torch.arange(batch * width).view(1, batch, width) % 37).float() - 21) / 13.0


def literal(module, x):
    with patch.object(S, "SUPPORTED", False):
        return module(x)


@unittest.skipUnless(S.TARGET_RUNTIME, "requires the supported Apple Silicon CPU runtime")
class StandardCPUSwiGLUBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.descriptor = K.standard_cpu_swiglu_descriptor()
        if cls.descriptor is None:
            raise unittest.SkipTest("the optional native epilogue or qualified Torch CPU runtime is unavailable")

    @torch.no_grad()
    def test_real_shapes_and_all_output_boundaries(self):
        for batch, d, width in SHAPES:
            with self.subTest(shape=(batch, d, width)), owned(d, width) as (unit, pager, policy):
                value = inputs(batch, d)
                for perturb in (False, True):
                    if perturb:
                        value[0, 0, 0] = float("nan")
                    reference, expected_raw = literal(unit, value), unit.up(value)
                    gate, rows = expected_raw.chunk(2, -1)
                    expected_act = torch.nn.functional.silu(gate) * rows
                    state, rng, raw_input = snapshot(unit), bits(torch.get_rng_state()), bits(value)
                    raw, _, multiply = self.descriptor
                    receipt, seen_inputs = [], []
                    # Both delegates are the actual auth-checked machine entries.
                    def observe_raw(*args):
                        status = raw(*args)
                        self.assertEqual(status, 0)
                        kept = args[6]
                        receipt.append(("up", ctypes.string_at(kept, expected_raw.numel() * 4)))
                        return status
                    def observe_activation(*args):
                        status = multiply(*args)
                        self.assertEqual(status, 4 if perturb else 0)
                        if not status:
                            receipt.append(("act", ctypes.string_at(args[2], expected_act.numel() * 4)))
                        return status
                    def inspect_down(_module, args):
                        seen_inputs.append((args[0]._version, args[0].stride(), bits(args[0])))
                    hook = unit.down.register_forward_pre_hook(inspect_down)
                    try:
                        with patch.object(K, "standard_cpu_swiglu_descriptor",
                                return_value=(observe_raw, None, observe_activation)):
                            gc.collect()
                            actual = unit(value)
                    finally:
                        hook.remove()
                    self.assertEqual(bits(actual), bits(reference))
                    self.assertEqual(receipt, [("up", bits(expected_raw))]
                        + ([] if perturb else [("act", bits(expected_act))]))
                    self.assertEqual(seen_inputs, [(expected_act._version, expected_act.stride(), bits(expected_act))])
                    self.assertEqual((snapshot(unit), bits(torch.get_rng_state()), bits(value)), (state, rng, raw_input))
                    self.assertIsNone(S._CURRENT.get())

    @torch.no_grad()
    def test_late_viewport_reads_full_width_after_exact_machine_up(self):
        with owned(256, 768) as (unit, pager, policy):
            value = inputs(16, 256)
            expected = literal(unit, value)
            up = unit.up(value)
            raw, _, multiply = self.descriptor
            alive = []
            visits = []
            def after_native(*args):
                self.assertIsNotNone(S._CURRENT.get())
                status = raw(*args)
                visits.append("raw")
                alive.append(pager.observation("feed_forward.up", enabled=True, start=800, count=3))
                return status
            def after_observer(*args):
                self.assertIsNone(S._CURRENT.get())
                self.assertIn("feed_forward.up", pager._observations)
                self.assertEqual(pager._owners[unit.up].pins, 0)
                visits.append("activate")
                return multiply(*args)
            try:
                with patch.object(K, "standard_cpu_swiglu_descriptor", return_value=(after_native, None, after_observer)):
                    gc.collect()
                    actual = unit(value)
                self.assertEqual(bits(actual), bits(expected))
                self.assertEqual(visits, ["raw", "activate"])
                self.assertEqual(pager._observations["feed_forward.up"]["values"], up[0, -1, 800:803].tolist())
            finally:
                pager.observation("feed_forward.up", enabled=False)

    @torch.no_grad()
    def test_late_stop_preserves_original_identity_and_does_not_replay(self):
        with owned(256, 768) as (unit, pager, policy):
            value = inputs(16, 256)
            original = pager.refresh_budget
            stop = InterruptedError("Stop from the original up owner admission")
            calls = []
            def raise_while_open(*args, **kwargs):
                if S._CURRENT.get() is not None:
                    calls.append("up")
                    raise stop
                return original(*args, **kwargs)
            def must_not_run(*args):
                self.fail("operation ran after original admission Stop")
            with patch.object(pager, "refresh_budget", side_effect=raise_while_open), patch.object(K,
                    "standard_cpu_swiglu_descriptor", return_value=(must_not_run, None, must_not_run)):
                gc.collect()
                with self.assertRaises(InterruptedError) as result:
                    unit(value)
            self.assertIs(result.exception, stop)
            self.assertEqual(calls, ["up"])
            self.assertIsNone(S._CURRENT.get())
            self.assertEqual(pager._owners[unit.up].pins, 0)

    @torch.no_grad()
    def test_stop_at_original_raw_observer_never_activates_or_replays(self):
        with owned(256, 768) as (unit, pager, policy):
            value = inputs(16, 256)
            expected = bits(unit.up(value))
            saved = pager.observe_output
            epilogue, _, _ = self.descriptor
            stop = InterruptedError("Stop at the original full-width viewport")
            calls = []
            def stop_at_observer(owner, activity, result):
                self.assertIs(owner, unit.up)
                self.assertIs(activity, value)
                self.assertEqual(bits(result), expected)
                calls.append("observer")
                raise stop
            def observe_after_native(*args):
                outcome = epilogue(*args)
                self.assertEqual(outcome, 0)
                calls.append("raw")
                pager.observe_output = stop_at_observer
                return outcome
            def forbidden(*args):
                self.fail("activation ran after the original observer Stop")
            try:
                with patch.object(K, "standard_cpu_swiglu_descriptor",
                        return_value=(observe_after_native, None, forbidden)):
                    gc.collect()
                    with self.assertRaises(InterruptedError) as result:
                        unit(value)
                self.assertIs(result.exception, stop)
                self.assertEqual(calls, ["raw", "observer"])
                self.assertIsNone(S._CURRENT.get())
                self.assertEqual(pager._owners[unit.up].pins, 0)
            finally:
                del pager.observe_output
                self.assertEqual(pager.observe_output, saved)

    @torch.no_grad()
    def test_late_torch_mode_retains_original_ops_without_reopening_up(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        with owned(256, 768) as (unit, pager, policy), ExitStack() as stack:
            value = inputs(16, 256)
            expected = bits(literal(unit, value))
            original = pager.refresh_budget
            seen, admissions = [], []
            class Watch(TorchDispatchMode):
                def __torch_dispatch__(self, op, types, args=(), kwargs=None):
                    seen.append(op)
                    return op(*args, **(kwargs or {}))
            def open_mode(*args, **kwargs):
                if S._CURRENT.get() is not None:
                    admissions.append("up")
                    stack.enter_context(Watch())
                return original(*args, **kwargs)
            def forbidden(*args):
                self.fail("native epilogue ran despite a late Torch observer")
            with patch.object(pager, "refresh_budget", side_effect=open_mode), patch.object(K,
                    "standard_cpu_swiglu_descriptor", return_value=(forbidden, None, forbidden)):
                gc.collect()
                result = unit(value)
            self.assertEqual(admissions, ["up"])
            self.assertIn(torch.ops.aten.cat.default, seen)
            self.assertIn(torch.ops.aten.silu.default, seen)
            self.assertEqual(bits(result), expected)
            self.assertIsNone(S._CURRENT.get())

    @torch.no_grad()
    def test_grad_enabled_after_owner_admission_keeps_original_autograd(self):
        with owned(256, 768) as (unit, pager, _policy), ExitStack() as stack:
            value = inputs(16, 256).requires_grad_(True)
            original = pager.refresh_budget
            admissions = []
            def enable_grad_after_prepare(*args, **kwargs):
                if S._CURRENT.get() is not None:
                    self.assertFalse(admissions)
                    admissions.append("up")
                    stack.enter_context(torch.enable_grad())
                return original(*args, **kwargs)
            with patch.object(pager, "refresh_budget", side_effect=enable_grad_after_prepare), patch.object(
                    S, "maybe_raw", side_effect=AssertionError("sidecar selected inside autograd")):
                gc.collect()
                out = unit(value)
            self.assertEqual(admissions, ["up"])
            self.assertTrue(out.requires_grad)
            out.sum().backward()  # Local eval-mode input adjoint; no learning.
            self.assertEqual(value.grad.shape, value.shape)

    @torch.no_grad()
    def test_four_rows_stay_literal_before_optional_setup(self):
        with owned(256, 768) as (unit, _pager, _policy):
            value = inputs(4, 256)
            expected = bits(literal(unit, value))
            with patch.object(K, "standard_cpu_swiglu_descriptor",
                    side_effect=AssertionError("unqualified shape attempted the optional load")):
                self.assertEqual(bits(unit(value)), expected)
            self.assertIsNone(S._CURRENT.get())


if __name__ == "__main__":
    unittest.main(verbosity=2)
