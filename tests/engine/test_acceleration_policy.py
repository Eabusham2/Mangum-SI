"""Transport isolation tests: no saved state or brain constructor."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine.worker import RpcFault, Worker
from omni_core.acceleration import acceleration_enabled, acceleration_scope


class AccelerationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.worker = SimpleNamespace(
            worker_role="neural", brains={}, _cleanup_expired_inline_generations=lambda: None,
            _brain_id=Worker._brain_id,
            methods={"fixture": lambda params, _id: (acceleration_enabled(), params)},
        )

    def dispatch(self, **fields):
        return Worker.dispatch(self.worker, {"jsonrpc": "2.0", "id": "test", "method": "fixture", **fields})["result"]

    def test_rpc_preference_is_not_a_brain_argument_and_does_not_leak(self):
        self.assertEqual(self.dispatch(accelerationEnabled=False, params={"brainId": "fixture"}),
                         (False, {"brainId": "fixture"}))
        self.assertEqual(self.dispatch(params={"accelerationEnabled": False}),
                         (True, {"accelerationEnabled": False}))
        self.assertEqual(self.dispatch(), (True, {}))

    def test_invalid_value_and_handler_error_cannot_change_next_operation(self):
        with self.assertRaises(RpcFault):
            self.dispatch(accelerationEnabled=0)

        def fail(_params, _id):
            self.assertFalse(acceleration_enabled())
            raise LookupError("fixture")

        self.worker.methods["fixture"] = fail
        with self.assertRaises(LookupError):
            self.dispatch(accelerationEnabled=False)
        self.assertTrue(acceleration_enabled())
        with acceleration_scope(False):
            with acceleration_scope(True):
                self.assertFalse(acceleration_enabled())
            self.assertFalse(acceleration_enabled())
        self.assertTrue(acceleration_enabled())

    def test_new_acceleration_trials_cannot_be_armed_while_off(self):
        method = "decoder_execution_calibrate"
        self.worker.methods[method] = lambda _params, _id: self.fail("Off must not start a calibration")
        with self.assertRaisesRegex(RpcFault, "Acceleration is off"):
            self.dispatch(method=method, accelerationEnabled=False)

    def test_discrete_gpu_off_declines_optional_native_and_vulkan_before_device_work(self):
        from omni_core import cuda_packed_integer, native_device_residency, vulkan_packed_integer

        activity = SimpleNamespace(device=SimpleNamespace(type="cuda"), shape=(1, 32))
        calls = (
            cuda_packed_integer.maybe_cuda_packed_i8,
            vulkan_packed_integer.maybe_vulkan_packed_i8,
            vulkan_packed_integer.maybe_linux_vulkan_packed_i8,
        )
        # Inert device authority seam. No driver or GPU is opened by this test.
        with patch.object(native_device_residency, "require_native_module_scope",
                side_effect=LookupError("eligible device authority boundary")) as enter:
            for candidate in calls:
                with self.subTest(candidate=candidate.__name__):
                    args = (activity, None, None, 32, 16)
                    options = {"cancelled": lambda: False, "module_owner": object()}
                    with acceleration_scope(False):
                        self.assertIsNone(candidate(*args, **options))
                        enter.assert_not_called()
                    with acceleration_scope(True), self.assertRaisesRegex(LookupError, "authority boundary"):
                        candidate(*args, **options)
                    enter.assert_called_once()
                    enter.reset_mock()
