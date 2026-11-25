"""NEW real pager/policy CPU residency receipts, not neural source grants.

Only small registered byte tensors are created. No Brain/Decoder constructor,
generation, training, GPU or model/checkpoint acceptance is exercised.
"""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch
from omni_core import brain as B, model as M
from omni_core.native_core_paging import NativeCorePager, NativePackedModuleMixin
from omni_core.offload import MIB, ResourcePolicy


class ByteOwner(NativePackedModuleMixin, torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._init_native_paging()
        self.register_buffer("data", self._native_buffer("data", (1024,), fill=1))
        self.register_buffer("aux", self._native_buffer("aux", (8,), fill=2))
        self._finish_native_paging()


class NativeCpuSourcePinCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for owner in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("no full constructor")))
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-native-cpu-pin-")))
        self.policy = ResourcePolicy(self.root, ram_reserve_bytes=MIB,
            shared_resource_owner_id="native-cpu-pin", shared_storage_pool_bytes=2 * MIB)
        self.assertIsNone(self.policy.reading_provider)
        self.pager = NativeCorePager(self.root / "pages", resource_policy=self.policy, cpu_hot_bytes=64 * 1024)
        self.stack.callback(self.pager.close)
        with self.pager.construction():
            self.owner = ByteOwner()
        self.pager.bind_names((("matrix", self.owner),))

    def pin(self):
        value = self.pager.pin_cpu_source(self.owner, expected_name="matrix", expected_policy=self.policy)
        self.stack.callback(value.close)
        return value

    def test_pin_exists_before_refresh_and_blocks_actual_retirement_callback_without_any_new_admission(self):
        with patch.object(self.pager, "refresh_budget", side_effect=AssertionError("pin must precede refresh")), \
                patch.object(self.policy, "reserve_ram", side_effect=AssertionError("pin grants no new RAM")):
            pin = self.pin()
            self.assertIs(pin.require(), pin)
            self.assertEqual(pin.owner_name, "matrix")
            self.assertEqual(tuple(name for name, _value in pin.buffers), ("aux", "data"))
        actual = self.pager._owners[self.owner]
        self.assertEqual(actual.pins, 1)
        self.assertIn(pin, actual.cpu_source_pins)
        self.pager.budget_provider = lambda _status: self.pager.retire(self.owner)
        with self.assertRaisesRegex(RuntimeError, "pinned"):
            with self.pager.use(self.owner, torch.device("cpu")):
                self.fail("refresh callback must not retire the original source")
        self.pager.budget_provider = None
        self.assertIs(pin.require(), pin)
        with self.assertRaisesRegex(RuntimeError, "pinned"):
            self.pager.flush()
        with self.assertRaisesRegex(RuntimeError, "finish"):
            self.pager.close()
        self.assertFalse(self.pager._closed)
        pin.close()
        self.assertEqual(actual.pins, 0)

    def test_independent_receipts_and_lost_close_return_do_not_unpin_peer_or_double_decrement(self):
        first, second = self.pin(), self.pin()
        actual = self.pager._owners[self.owner]
        self.assertEqual(actual.pins, 2)
        close = first.close
        def lose_ack():
            close()
            raise OSError("controlled acknowledgement loss after exact pin close")
        with patch.object(first, "close", side_effect=lose_ack), self.assertRaisesRegex(OSError, "acknowledgement"):
            first.close()
        self.assertEqual(actual.pins, 1)
        self.assertIs(second.require(), second)
        first.close()
        self.assertEqual(actual.pins, 1)
        with self.assertRaisesRegex(RuntimeError, "receipt"):
            first.require()
        second.close()
        self.assertEqual(actual.pins, 0)
        self.assertEqual(actual.cpu_source_pins, set())

    def test_version_or_replacement_drift_refuses_read_but_exact_residency_cleanup_still_settles(self):
        pin = self.pin()
        self.owner.data.add_(1)
        with self.assertRaisesRegex(RuntimeError, "buffers"):
            pin.require()
        pin.close()  # Not a raw-byte preservation acknowledgement.
        self.assertEqual(self.pager._owners[self.owner].pins, 0)
        pin = self.pin()
        original = self.owner.data
        self.owner._buffers["data"] = original.clone()
        with self.assertRaisesRegex(RuntimeError, "original contiguous CPU"):
            pin.require()
        pin.close()
        self.owner._buffers["data"] = original
        self.assertEqual(self.pager._owners[self.owner].pins, 0)

    def test_foreign_policy_unbound_unloaded_or_cross_thread_cannot_use_a_receipt(self):
        with self.assertRaises(ValueError):
            self.pager.pin_cpu_source(self.owner, expected_name="matrix", expected_policy=object())
        with self.assertRaises(RuntimeError):
            self.pager.pin_cpu_source(self.owner, expected_name="another", expected_policy=self.policy)
        with self.pager.construction(from_checkpoint=True):
            unloaded = ByteOwner()
        self.pager.bind_names((("deferred", unloaded),))
        with self.assertRaisesRegex(RuntimeError, "loaded"):
            self.pager.pin_cpu_source(unloaded, expected_name="deferred", expected_policy=self.policy)
        pin, errors = self.pin(), []
        def foreign():
            for operation in (pin.require, pin.close):
                try: operation()
                except RuntimeError as error: errors.append(error)
        thread = threading.Thread(target=foreign)
        thread.start(); thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 2)
        self.assertIs(pin.require(), pin)
        self.assertEqual(self.pager._owners[self.owner].pins, 1)
        pin.close()


if __name__ == "__main__":
    unittest.main()
