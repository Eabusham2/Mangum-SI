"""Real tiny Metal kernels, exact request Events and temporary quota; no brain."""
from contextlib import contextmanager, ExitStack
import hashlib
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2] / "engine" / "omni_core"
PACKAGE = "owned_metal_delivery_fixture"
package = ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package


def runtime(name):
    return importlib.import_module(PACKAGE + "." + name)


@contextmanager
def real_reply_event():
    scheduler, reply = runtime("whole_path_scheduler"), runtime("reply_execution_planner")
    owner = NS(brain_id="inert-owner")
    session = NS(brain_id=owner.brain_id, stream_id="turn", requested=threading.Event(),
                 suspension_requested=threading.Event())
    key = (owner.brain_id, session.stream_id)
    path = NS(operation="chat", request_id="request", closed=False, scheduler=NS(ops=NS(brain=owner)))
    stop = threading.Event()
    outer = scheduler._CURRENT.set(path)
    flags = reply.bind_reply_controls(owner, path.request_id, session.stream_id,
        sessions={key: session}, key=key, session=session, cancellation=stop)
    active = reply._REPLY.set(NS(flags=flags))
    try:
        assert type(flags) is reply.ReplyControlFlags and flags.current()
        yield stop
    finally:
        reply._REPLY.reset(active)
        reply.retire_reply_controls(owner, flags)
        scheduler._CURRENT.reset(outer)


@unittest.skipUnless(torch.backends.mps.is_available() and callable(getattr(torch.mps, "compile_shader", None)),
    "actual Metal compile and dispatch required")
class MetalCalibrationDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mode = runtime("metal_compile_mode")
        mode.install_owned_metal_compile_recorder(torch)
        source = (ROOT / "kernels" / "ultra_weighted_ternary.metal").read_text()
        cls.library = torch.mps.compile_shader(source)
        cls.source_sha = hashlib.sha256(source.encode()).hexdigest()
        if not mode.witnessed_safe_metal_compile(torch):
            raise unittest.SkipTest("actual grouped Safe compiler witness unavailable")

    def test_real_ram_release_cannot_deliver_stale_output_or_publish_preference(self):
        matrix, floating = runtime("metal_packed_i8_matrix"), runtime("ultra_float_projection_kernel")
        for int_path in (True, False):
            for late_change in (None, "source", "output", "stop", "expired-stop"):
                with self.subTest(int_path=int_path, late_change=late_change), TemporaryDirectory() as directory, real_reply_event() as stop:
                    chooser = matrix if int_path else floating
                    ledger = runtime("shared_resource_ledger").SharedResourceLedger(Path(directory) / "quota.sqlite")
                    policy = runtime("offload").ResourcePolicy(directory, shared_ledger=ledger, execution_device="mps",
                        shared_resource_owner_id="actual-delivery-fixture", shared_storage_pool_bytes=0)
                    status = policy.status(fresh_memory_sample=True)
                    if not status["ramAdmissionVerified"] or status["memoryPressure"]:
                        self.skipTest("actual RAM headroom unavailable for the tiny readback proof")
                    samples, rows, columns = 8, 16, 32
                    activity = torch.ones((samples, columns), dtype=torch.int8 if int_path else torch.float32, device="mps")
                    signs = torch.full((rows, columns // 4), 170, dtype=torch.uint8, device="mps")
                    strengths = torch.zeros((rows, columns if int_path else columns * 5 // 8), dtype=torch.uint8, device="mps")
                    shape = torch.tensor([columns, rows, samples], dtype=torch.int32, device="mps")
                    outputs, tokens, released, launches = [], [], [], []
                    change = None if late_change == "expired-stop" else late_change
                    original_release = ledger.release
                    original_trial = chooser._calibrate_variant
                    original_dispatch = matrix.dispatch_matrix_i8

                    def reserve(count, purpose):
                        self.assertEqual(purpose, "Metal calibration exact-output host buffers")
                        lease = policy.reserve_ram(count, purpose)
                        tokens.append(lease._lease.token)
                        return lease

                    def release(token):
                        value = original_release(token)
                        if tokens and tokens[-1] == token:
                            self.assertFalse(chooser._PREFERENCES, "cannot publish before proof retires")
                            if change == "source": activity.fill_(2)
                            elif change == "output": outputs[-1].fill_(31337)
                            elif change == "stop": stop.set()
                            released.append(token)
                        return value

                    def trial(ordinary, alternative, unchanged, allowed, **kwargs):
                        now = [0]
                        def measured(function, ticks):
                            def run():
                                function()
                                launches.append(ticks)
                                now[0] += ticks
                            return run
                        # Deterministic preference; actual kernels, sync and byte proof.
                        return original_trial(measured(ordinary, 100), measured(alternative, 40),
                            unchanged, allowed, **dict(kwargs, clock=lambda: now[0]))

                    def track_output(output, *args, **kwargs):
                        outputs.append(output)
                        return original_dispatch(output, *args, **kwargs)

                    def execute():
                        if int_path:
                            owner = NS(_native_core_pager=NS(shared_resource_policy=NS(reserve_ram=reserve)))
                            with runtime("packed_collective_hooks").packed_row_owner(owner):
                                return runtime("packed_native_kernel").packed_forward_i8(
                                    activity, signs, strengths, columns, rows, validate_reserved=False)
                        out = torch.empty((samples, rows), dtype=torch.float32, device="mps")
                        outputs.append(out)
                        self.assertTrue(chooser.maybe_grouped_float_forward(out, activity, signs, strengths, shape,
                            columns=columns, rows=rows, samples=samples, library=self.library,
                            library_source_sha=self.source_sha, grouped_source_known=True, reserve_calibration_ram=reserve))
                        return out

                    with ExitStack() as stack:
                        stack.enter_context(patch.object(ledger, "release", release))
                        stack.enter_context(patch.object(chooser, "_PREFERENCES", chooser.OrderedDict()))
                        stack.enter_context(patch.object(chooser, "_calibrate_variant", side_effect=trial))
                        budget = "_CALIBRATION_BUDGET_NS" if int_path else "_BUDGET_NS"
                        stack.enter_context(patch.object(chooser, budget, 5_000_000_000))
                        if int_path: stack.enter_context(patch.object(matrix, "dispatch_matrix_i8", side_effect=track_output))
                        if late_change == "expired-stop":
                            self.assertTrue(torch.all(execute().cpu() == columns))
                            (key, (preference, _expiry)), = chooser._PREFERENCES.items()
                            self.assertTrue(preference)
                            chooser._PREFERENCES[key] = (preference, 0)
                            change = "stop"
                        if change == "stop":
                            with self.assertRaisesRegex(InterruptedError, "stopped before output delivery"):
                                execute()
                        elif late_change is not None:
                            with self.assertRaisesRegex(RuntimeError, "source or output changed before delivery"):
                                execute()
                        else:
                            self.assertTrue(torch.all(execute().cpu() == columns))
                            self.assertTrue(torch.all(execute().cpu() == columns))  # Warm path must not recalibrate.
                        runtime("generation_history").retry_generation_history_cleanup()
                        self.assertEqual(len(chooser._PREFERENCES), int(late_change is None))
                    cold = 2 if late_change == "expired-stop" else 1
                    self.assertEqual(launches, [100, 40, 100, 40, 100, 100, 40, 100] * cold)
                    self.assertEqual(len(tokens), cold)
                    self.assertEqual(released, tokens)
                    self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
