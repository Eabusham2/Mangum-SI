"""Constructor-free Basic coprocessor admission/cleanup metadata components.

All optional devices and quotas here are inert simulations. The only tensor
math tests are in test_basic_optional_kernels.py on tiny CPU tensors.
"""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_omni_basic_optional_execution_component"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "engine/omni_core")]
    sys.modules[PACKAGE] = package
E = importlib.import_module(PACKAGE + ".basic_optional_execution")
L = importlib.import_module(PACKAGE + ".basic_ternary_layout")
K = importlib.import_module(PACKAGE + ".optional_packed_kernels")
N = importlib.import_module(PACKAGE + ".native_auto_placement")


class InertReadSource:
    def __init__(self, policy):
        self._optional_projection = None
        self.owner = types.SimpleNamespace(_policy=policy)
        self.require = Mock()

    def _identity(self):
        return self.owner


class BasicOptionalExecutionContracts(unittest.TestCase):
    def source(self):
        policy = types.SimpleNamespace(_basic_projection_device="npu:0")
        source = InertReadSource(policy)
        module = types.ModuleType(PACKAGE + ".basic_packed_owner")
        module.BasicReadSource = InertReadSource
        fixture = patch.dict(sys.modules, {module.__name__: module})
        fixture.start()
        self.addCleanup(fixture.stop)
        return source

    def test_cpu_owners_have_no_added_projection_reservation_or_implicit_target(self):
        policy = types.SimpleNamespace()
        self.assertEqual(E.basic_projection_device(policy), "cpu")
        self.assertEqual(E.basic_projection_control_bytes(policy), 0)
        self.assertEqual(policy.__dict__, {})
        policy._basic_projection_device = "mps"
        with self.assertRaisesRegex(RuntimeError, "exact optional"):
            E.basic_projection_device(policy)

    def test_device_peak_counts_encoded_group_scales_activity_output_bias_and_bounded_scratch(self):
        layout = L.BasicOwnerLayout(3, 73, True)
        no_bias = L.BasicOwnerLayout(3, 73, False)
        forward = E.projection_working_set(layout, 2, "forward")
        adjoint = E.projection_working_set(layout, 2, "input-adjoint")
        self.assertEqual(forward - adjoint, layout.bias_stream.payload_bytes + 4 * 2 * (layout.rows + 1))
        self.assertEqual(forward - E.projection_working_set(no_bias, 2, "forward"),
            layout.payload_bytes - no_bias.payload_bytes + 4 * 2 * (layout.rows + 1))
        with self.assertRaises(ValueError):
            E.projection_working_set(layout, True, "forward")

    def test_raw_backend_label_or_other_architecture_receipt_cannot_admit_basic(self):
        manager = types.SimpleNamespace(topology=Mock(return_value={"devices": [{"executionDevice": "npu:0"}]}))
        policy = types.SimpleNamespace(device_resources=manager)
        with patch.object(K, "qualify_native_packed_backend") as qualifier, patch.object(K, "native_packed_capability", return_value=None) as receipt:
            with self.assertRaisesRegex(NotImplementedError, "Basic radix3"):
                E.require_basic_native_target(policy, "npu:0")
            qualifier.assert_called_once_with(policy, "npu:0", cancelled=None, architecture="basic3")
            self.assertEqual(receipt.call_args.kwargs["architecture"], "basic3")

    def test_dedicated_pool_and_fallback_disabled_receipt_are_both_required(self):
        row = {"executionDevice": "npu:0", "unifiedMemory": False, "memoryGroupId": "npu:physical"}
        policy = types.SimpleNamespace(device_resources=types.SimpleNamespace(topology=lambda **kw: {"devices": [row]}))
        capability = types.SimpleNamespace(cpu_fallback_disabled=True,
            operations=frozenset({"basic_f32", "basic_input_gradient_f32"}))
        with patch.object(K, "qualify_native_packed_backend"), patch.object(K, "native_packed_capability", return_value=capability):
            self.assertIs(E.require_basic_native_target(policy, "npu:0"), capability)
            capability.operations = frozenset({"basic_f32"})
            with self.assertRaisesRegex(NotImplementedError, "adjoint"):
                E.require_basic_native_target(policy, "npu:0")
            capability.operations = frozenset({"basic_f32", "basic_input_gradient_f32"})
            row["unifiedMemory"] = True
            with self.assertRaisesRegex(NotImplementedError, "dedicated"):
                E.require_basic_native_target(policy, "npu:0")

    def test_failed_release_keeps_the_exact_source_workspace_and_lease_for_retry(self):
        source = self.source()
        workspace = E.BasicProjectionWorkspace(source)
        lease = types.SimpleNamespace(release=Mock(side_effect=[RuntimeError("lost release ACK"), None]))
        workspace.lease = lease
        with self.assertRaisesRegex(RuntimeError, "lost release"):
            workspace.close()
        self.assertIs(source._optional_projection, workspace)
        self.assertIs(workspace.lease, lease)
        self.assertFalse(workspace.closed)
        workspace.close()
        self.assertTrue(workspace.closed)
        self.assertIsNone(source._optional_projection)
        self.assertIsNone(workspace.lease)
        workspace.close()
        self.assertEqual(lease.release.call_count, 2)

    def test_source_target_change_and_unknown_admission_do_not_release_a_guessed_lease(self):
        source = self.source()
        workspace = E.BasicProjectionWorkspace(source)
        source.owner._policy._basic_projection_device = "tpu:0"
        with self.assertRaisesRegex(RuntimeError, "source/target"):
            workspace.require()
        workspace.admission_unknown = True
        with self.assertRaisesRegex(RuntimeError, "return fate"):
            workspace.close()
        self.assertIs(source._optional_projection, workspace)
        workspace.admission_unknown = False
        workspace.close()

    def test_basic_auto_does_not_treat_a_numeric_npu_receipt_as_a_speed_measurement(self):
        rate = lambda value, scope: {"bytesPerSecond": value, "scope": scope}
        cpu = {"id": "ram:system", "kind": "ram", "backend": "cpu", "executionDevice": "cpu",
            "nativeComputeSupported": True, "measurement": rate(1, "memory-copy")}
        npu = {"id": "npu:physical", "kind": "npu", "backend": "npu", "executionDevice": "npu:0",
            "nativeComputeSupported": True, "nativeComputeArchitectures": ["standard16"], "measurement": rate(30, "memory-copy")}
        topo = {"devices": [cpu, npu], "links": [
            {"from": "ram:system", "to": "npu:physical", "measurement": rate(30, "device-transfer")},
            {"from": "npu:physical", "to": "ram:system", "measurement": rate(30, "device-transfer")}]}
        self.assertEqual(N.choose_measured_native_placement(topo, ("cpu", "npu:0"), basic=True)["targetDevice"], "cpu")
        npu["nativeComputeArchitectures"].append("basic3")
        result = N.choose_measured_native_placement(topo, ("cpu", "npu:0"), basic=True)
        self.assertEqual(result["targetDevice"], "cpu")
        self.assertFalse(result["neuralThroughputMeasured"])

    def auto_fixture(self):
        row = {"id": "npu:physical", "kind": "npu", "backend": "npu", "executionDevice": "npu:0",
            "memoryGroupId": "npu:physical", "unifiedMemory": False, "totalBytes": 32 * 1024 ** 2,
            "availableBytes": 24 * 1024 ** 2, "nativeComputeSupported": False}
        topology = {"devices": [row], "links": []}
        manager = types.SimpleNamespace(topology=Mock(return_value=topology), _topology_revision=1)
        grant = {"device_id": row["id"], "memory_group_id": row["memoryGroupId"],
            "ceiling": 16 * 1024 ** 2, "epoch": 1, "selection_sha256": "a" * 64}
        policy = types.SimpleNamespace(device_resources=manager, shared_resource_owner_id="inert-basic-owner",
            shared_ledger=types.SimpleNamespace(device_grant=Mock(return_value=grant)))
        config = types.SimpleNamespace(native_architecture={"constructorPlan": {"counts": {"maximumOwnerPayloadBytes": 128}}})
        return row, manager, grant, policy, config

    def test_auto_qualification_ignores_free_byte_revisions_but_retries_new_main_grant(self):
        row, manager, grant, policy, config = self.auto_fixture()
        with patch.object(N, "_admitted", return_value=(["npu:0"], {})), \
                patch.object(N, "measure_selected_memory_tiers", side_effect=lambda *a, **kw: manager.topology()), \
                patch.object(E, "require_basic_native_target", side_effect=NotImplementedError("unsupported SDK")) as qualify:
            E.select_basic_projection_placement(config, policy)
            manager._topology_revision += 1
            row["availableBytes"] -= 1024
            E.select_basic_projection_placement(config, policy)
            self.assertEqual(qualify.call_count, 1)
            grant["epoch"] += 1
            E.select_basic_projection_placement(config, policy)
            self.assertEqual(qualify.call_count, 2)
            self.assertEqual(len(policy._optional_basic3_native_qualification_identities), 1)

    def test_auto_cancellation_and_retained_cleanup_failures_are_not_cached(self):
        for failure in (InterruptedError("stop"), RuntimeError("retained cleanup")):
            with self.subTest(failure=type(failure).__name__):
                if isinstance(failure, RuntimeError):
                    failure.retirement_owner = object()
                _row, manager, _grant, policy, config = self.auto_fixture()
                with patch.object(N, "_admitted", return_value=(["npu:0"], {})), \
                        patch.object(N, "measure_selected_memory_tiers", side_effect=lambda *a, **kw: manager.topology()), \
                        patch.object(E, "require_basic_native_target", side_effect=[failure, NotImplementedError("unsupported")]) as qualify:
                    with self.assertRaises(type(failure)):
                        E.select_basic_projection_placement(config, policy)
                    E.select_basic_projection_placement(config, policy)
                    self.assertEqual(qualify.call_count, 2)


if __name__ == "__main__":
    unittest.main()
