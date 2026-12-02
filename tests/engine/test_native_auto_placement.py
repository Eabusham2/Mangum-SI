"""DATA-only ranking/orchestration checks; no Torch, hardware or model runs.

No real policy, Main grant, Source or device-allocation owner is forged. The
small accounting/cancellation objects below exercise only optional metadata
collection and its early-return/error contracts, not native placement proof.
"""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_omni_native_auto_placement_data"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine" / "omni_core")]
sys.modules[PACKAGE] = package
spec = importlib.util.spec_from_file_location(PACKAGE + ".native_auto_placement",
    ROOT / "engine" / "omni_core" / "native_auto_placement.py")
DATA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DATA)
ACC = importlib.import_module(PACKAGE + ".acceleration")


def measurement(rate, scope="memory-copy"):
    return {"bytesPerSecond": rate, "sampleBytes": 65536, "runs": 3,
        "medianNanoseconds": 100, "measuredAt": "2026-11-07T00:00:00Z", "scope": scope}


def topology(cpu=10_000_000_000, gpu=100_000_000_000, transfer=100_000_000_000):
    return {"devices": [
        {"id": "ram:system", "executionDevice": "cpu", "kind": "ram", "backend": "cpu",
            "memoryGroupId": "ram:system", "nativeComputeSupported": True, "measurement": measurement(cpu)},
        {"id": "mps:0", "executionDevice": "mps", "kind": "gpu", "backend": "mps",
            "memoryGroupId": "ram:system", "nativeComputeSupported": True, "measurement": measurement(gpu)}],
        "links": [{"from": "ram:system", "to": "mps:0", "measurement": measurement(transfer, "device-transfer")},
            {"from": "mps:0", "to": "ram:system", "measurement": measurement(transfer, "device-transfer")}]}


class NativeAutoPlacementDataTests(unittest.TestCase):
    def test_fastest_compatible_proxy_has_a_real_choice_without_neural_speed_claim(self):
        value = topology()
        original = copy.deepcopy(value)
        result = DATA.choose_measured_native_placement(value, ("cpu", "mps"))
        self.assertEqual(result["targetDevice"], "mps")
        self.assertFalse(result["neuralThroughputMeasured"])
        self.assertFalse(result["weightOrContextShapeChanged"])
        self.assertFalse(result["alternateModelLoaded"])
        self.assertEqual(value, original)

    def test_both_transfer_directions_can_make_faster_raw_vram_the_slower_path(self):
        result = DATA.choose_measured_native_placement(topology(gpu=100_000_000_000, transfer=1_000_000_000), ("cpu", "mps"))
        self.assertEqual(result["targetDevice"], "cpu")
        value = topology()
        value["links"][1]["measurement"] = measurement(10_000, "device-transfer")
        self.assertEqual(DATA.choose_measured_native_placement(value, ("cpu", "mps"))["targetDevice"], "cpu")

    def test_unmeasured_or_unadmitted_targets_do_not_invent_a_fast_path(self):
        for change in ("missing-return", "nan-local", "wrong-scope", "unknown-incumbent"):
            value = topology()
            if change == "missing-return": value["links"].pop()
            if change == "nan-local": value["devices"][1]["measurement"] = measurement(float("nan"))
            if change == "wrong-scope": value["devices"][1]["measurement"] = measurement(100_000_000_000, "durable-file-write")
            if change == "unknown-incumbent": value["devices"][0]["measurement"] = None
            self.assertEqual(DATA.choose_measured_native_placement(value, ("cpu", "mps"))["targetDevice"], "cpu")
        self.assertEqual(DATA.choose_measured_native_placement(topology(), ("cpu",))["targetDevice"], "cpu")
        self.assertEqual(DATA.choose_measured_native_placement(None, ("mps",), current_device="mps")["targetDevice"], "mps")

    def test_unsupported_backends_never_become_automatic_native_targets(self):
        value = topology()
        value["devices"].append({"id": "cuda:0", "executionDevice": "cuda:0", "kind": "gpu", "backend": "cuda",
            "nativeComputeSupported": True, "measurement": measurement(100_000_000_000_000)})
        value["devices"].append({"id": "npu:0", "executionDevice": "npu:0", "kind": "npu", "backend": "npu",
            "nativeComputeSupported": True, "measurement": measurement(100_000_000_000_000)})
        result = DATA.choose_measured_native_placement(value, ("cpu", "mps", "cuda:0", "npu:0"))
        self.assertEqual({row["executionDevice"] for row in result["rankings"]}, {"cpu", "mps"})

    def test_basic_explicit_choices_and_manual_regions_are_preserved(self):
        self.assertEqual(DATA.choose_measured_native_placement(topology(), ("cpu", "mps"), basic=True)["targetDevice"], "cpu")
        explicit = DATA.choose_measured_native_placement(topology(), ("cpu", "mps"), requested_device="mps:0", basic=True)
        self.assertEqual(explicit["targetDevice"], "mps")  # The actual Basic constructor still rejects it.
        manual = DATA.choose_measured_native_placement(topology(), ("cpu", "mps"), manual_regional=True)
        self.assertEqual(manual["targetDevice"], "cpu")
        self.assertEqual(manual["reason"], "manual-regional-selection-preserved")

    def test_equal_measured_paths_keep_the_current_target(self):
        value = topology(cpu=1, gpu=3, transfer=3)
        self.assertEqual(DATA.choose_measured_native_placement(value, ("cpu", "mps"), current_device="mps")["targetDevice"], "mps")

    def test_skipped_auto_paths_do_not_probe_or_create_allocation_authority(self):
        class NoProbe:
            def topology(self, **_options): raise AssertionError("This DATA path must not probe")
        for config, basic, manual in (("cpu", False, False), ("auto", True, False), ("auto", False, True)):
            result = DATA.select_native_auto_placement(types.SimpleNamespace(device=config),
                types.SimpleNamespace(device_resources=NoProbe()), basic=basic, manual_regional=manual)
            self.assertEqual(result["targetDevice"], "cpu")
        self.assertEqual(DATA.select_native_auto_placement(types.SimpleNamespace(device="auto"),
            types.SimpleNamespace(device_resources=None))["targetDevice"], "cpu")

    def test_acceleration_off_keeps_current_auto_and_explicit_devices_without_repricing(self):
        value = topology()
        policy = types.SimpleNamespace(device_resources=types.SimpleNamespace(topology=lambda: value))
        config = types.SimpleNamespace(device="auto", native_architecture={"formatVersion": 5,
            "inventory": {"maximumProjectionBytes": 1048576, "staticNonweightTensorBytes": 1024}})
        with patch.object(DATA, "measure_selected_memory_tiers", return_value=value) as measure, \
                patch.object(DATA, "_admitted", return_value=(["cpu", "mps"], {})):
            with ACC.acceleration_scope(False):
                self.assertEqual(DATA.select_native_auto_placement(config, policy)["targetDevice"], "cpu")
                self.assertEqual(DATA.select_native_auto_placement(config, policy, current_device="mps")["targetDevice"], "mps")
                explicit = types.SimpleNamespace(device="cuda:2")
                self.assertEqual(DATA.select_native_auto_placement(explicit, policy)["targetDevice"], "cuda:2")
                measure.assert_not_called()
            self.assertEqual(DATA.select_native_auto_placement(config, policy)["targetDevice"], "mps")
        basic = types.ModuleType(PACKAGE + ".basic_optional_execution")
        def denied(*_args, **_kwargs): self.fail("Off dispatched optional Basic coprocessor trials")
        basic.select_basic_projection_placement = denied
        with ACC.acceleration_scope(False), patch.dict(sys.modules, {basic.__name__: basic}):
            self.assertEqual(DATA.select_native_auto_placement(config, policy, current_device="xpu:0", basic=True)["targetDevice"], "xpu:0")

    def test_acceleration_off_context_topology_is_read_only_and_retires_existing_probe(self):
        value, released = topology(), []
        manager = types.SimpleNamespace(topology=lambda: value, record_performance_measurements=lambda _: None)
        policy = types.SimpleNamespace(device_resources=manager)
        policy.__dict__[DATA._RETIRING] = [types.SimpleNamespace(release=lambda: released.append("old lease"))]
        with patch.object(DATA, "_admitted", return_value=(["cpu", "mps"], {})), \
                patch.object(DATA, "_probe", return_value=value) as probe:
            with ACC.acceleration_scope(False):
                self.assertIs(DATA.measured_context_topology(policy, torch_module=object()), value)
                self.assertEqual(released, ["old lease"])
                probe.assert_not_called()
            self.assertIs(DATA.measured_context_topology(policy, torch_module=object()), value)
        probe.assert_called_once()

    def test_optional_failure_is_once_per_policy_but_cancellation_is_not_swallowed(self):
        class MetadataProbe:
            def __init__(self, error): self.calls, self.error = 0, error
            def topology(self, **_options): self.calls += 1; raise self.error
            def budgets(self, _status, **_options): return []
        config = types.SimpleNamespace(device="auto", native_architecture={"formatVersion": 5,
            "inventory": {"maximumProjectionBytes": 1048576, "staticNonweightTensorBytes": 1024}}, hardware_tier="personal")
        probe = MetadataProbe(RuntimeError("optional measurement missing"))
        policy = types.SimpleNamespace(device_resources=probe, status=lambda **_options: {})
        self.assertEqual(DATA.select_native_auto_placement(config, policy)["targetDevice"], "cpu")
        self.assertEqual(DATA.select_native_auto_placement(config, policy)["targetDevice"], "cpu")
        self.assertEqual(probe.calls, 1)
        cancelled = types.SimpleNamespace(device_resources=MetadataProbe(InterruptedError("user stopped the probe")))
        with self.assertRaises(InterruptedError): DATA.select_native_auto_placement(config, cancelled)

    def test_retained_cuda_probe_selection_requires_existing_matching_grant_but_not_native_math(self):
        value = topology()
        value["devices"][1].update(id="cuda:physical", executionDevice="cuda:0", backend="cuda",
            memoryGroupId="gpu:physical", nativeComputeSupported=False, unifiedMemory=False)
        manager = types.SimpleNamespace(budgets=lambda _status, **_options: [
            {"deviceId": row["id"], "enabled": True} for row in value["devices"]],
            device_budget=lambda *_args, **_options: {"enabled": True, "capacityMeasured": True,
                "nativeComputeSupported": False, "remainingBytes": DATA.PROBE_RAM_BYTES})
        grant = {"device_id": "cuda:physical", "memory_group_id": "gpu:physical", "ceiling": DATA.PROBE_RAM_BYTES}
        policy = types.SimpleNamespace(device_resources=manager,
            status=lambda **_options: {"ramAdmissionVerified": True, "memoryPressure": False},
            shared_resource_owner_id="inert-owner",
            shared_ledger=types.SimpleNamespace(device_grant=lambda *_args: dict(grant)))
        admitted, _status = DATA._admitted(policy, value, DATA.PROBE_RAM_BYTES * 2)
        self.assertEqual(admitted, ["cpu", "cuda:0"])
        # CUDA capacity can store exact context, without becoming a native
        # whole-brain computation target or borrowing another GPU's authority.
        self.assertEqual(DATA.choose_measured_native_placement(value, admitted)["targetDevice"], "cpu")
        grant["device_id"] = "cuda:another-physical-device"
        self.assertEqual(DATA._admitted(policy, value, DATA.PROBE_RAM_BYTES)[0], ["cpu"])

    def test_explicit_device_context_calibration_is_once_and_retains_observed_rates(self):
        value = topology()
        manager = types.SimpleNamespace(topology=lambda **_options: value)
        recorded = []
        manager.record_performance_measurements = lambda result: recorded.append(result)
        policy = types.SimpleNamespace(device_resources=manager)
        with patch.object(DATA, "_admitted", return_value=(["cpu", "mps"], {})), patch.object(DATA, "_probe", return_value=value) as probe:
            self.assertIs(DATA.measured_context_topology(policy, torch_module=object()), value)
            self.assertIs(DATA.measured_context_topology(policy, torch_module=object()), value)
        self.assertEqual(probe.call_count, 1)
        self.assertEqual(recorded, [value])

    def test_optional_context_probe_failure_preserves_discovery_without_repeating_or_hiding_Stop(self):
        value = topology()
        manager = types.SimpleNamespace(topology=lambda **_options: value)
        policy = types.SimpleNamespace(device_resources=manager)
        with patch.object(DATA, "_admitted", side_effect=RuntimeError("optional copy measurement unavailable")) as probe:
            self.assertIs(DATA.measured_context_topology(policy), value)
            self.assertIs(DATA.measured_context_topology(policy), value)
        self.assertEqual(probe.call_count, 1)
        policy = types.SimpleNamespace(device_resources=manager)
        with patch.object(DATA, "_admitted", side_effect=InterruptedError("Stop")), self.assertRaises(InterruptedError):
            DATA.measured_context_topology(policy)

    def test_newly_admitted_or_changed_memory_tier_recalibrates_without_token_retry_loop(self):
        value, active = topology(), ["cpu"]
        recorded = []
        manager = types.SimpleNamespace(topology=lambda **_options: value,
            record_performance_measurements=lambda result: recorded.append(result))
        policy = types.SimpleNamespace(device_resources=manager)
        with patch.object(DATA, "_admitted", side_effect=lambda *_args: (list(active), {})), patch.object(DATA, "_probe", return_value=value) as probe:
            DATA.measured_context_topology(policy, torch_module=object())
            self.assertEqual(probe.call_count, 0)
            active.append("mps")
            DATA.measured_context_topology(policy, torch_module=object())
            DATA.measured_context_topology(policy, torch_module=object())
            self.assertEqual(probe.call_count, 1)
            active[:] = ["cpu"]  # Temporary pressure is not a new device.
            DATA.measured_context_topology(policy, torch_module=object())
            active.append("mps")
            DATA.measured_context_topology(policy, torch_module=object())
            self.assertEqual(probe.call_count, 1)
            value["devices"][1]["availableBytes"] = 1
            DATA.measured_context_topology(policy, torch_module=object())
            self.assertEqual(probe.call_count, 1)
            value["devices"][1]["memoryGroupId"] = "new-physical-group"
            DATA.measured_context_topology(policy, torch_module=object())
            self.assertEqual(probe.call_count, 2)
        self.assertEqual(len(recorded), 2)

    def test_quiescent_auto_selection_revalidates_identity_not_stale_cached_gpu_index(self):
        value = topology()
        manager = types.SimpleNamespace(topology=lambda **_options: value,
            record_performance_measurements=lambda _result: None)
        policy = types.SimpleNamespace(device_resources=manager)
        config = types.SimpleNamespace(device="auto")
        def observe(_policy, observed, _minimum):
            # The toy gate records the exact topology passed for selection;
            # it is not a substitute for a real Main allocation grant.
            if observed["devices"][1]["memoryGroupId"] == "changed-physical-group":
                return ["cpu"], {}
            return ["cpu", "mps"], {}
        with patch.object(DATA, "_minimum_device_bytes", return_value=DATA.PROBE_RAM_BYTES), patch.object(DATA, "_admitted", side_effect=observe), patch.object(DATA, "_probe", return_value=value):
            self.assertEqual(DATA.select_native_auto_placement(config, policy, torch_module=object())["targetDevice"], "mps")
            value["devices"][1]["memoryGroupId"] = "changed-physical-group"
            self.assertEqual(DATA.select_native_auto_placement(config, policy, torch_module=object())["targetDevice"], "cpu")

    def test_context_maintenance_reuses_existing_discovery_revision_not_per_token_sensors(self):
        value = topology()
        manager = types.SimpleNamespace(topology=lambda **_options: value, _topology_revision=1,
            record_performance_measurements=lambda _result: None)
        policy = types.SimpleNamespace(device_resources=manager)
        with patch.object(DATA, "_admitted", return_value=(["cpu", "mps"], {})) as admission, patch.object(DATA, "_probe", return_value=value) as probe:
            for _ in range(20): DATA.measured_context_topology(policy, torch_module=object())
            self.assertEqual(admission.call_count, 1)
            self.assertEqual(probe.call_count, 1)
            manager._topology_revision = 2
            DATA.measured_context_topology(policy, torch_module=object())
            self.assertEqual(admission.call_count, 2)
            self.assertEqual(probe.call_count, 1)

    def test_copy_promises_keep_their_actual_cleanup_object_until_release_succeeds(self):
        class AccountingData:
            def __init__(self): self.fail = True
            def release(self):
                if self.fail: raise OSError("temporary metadata release failure")
        original = AccountingData()
        policy = types.SimpleNamespace()
        policy.__dict__[DATA._RETIRING] = [original]
        with self.assertRaises(DATA.NativeAutoProbeCleanupPending) as raised:
            DATA.retire_native_auto_placement_probe(policy)
        self.assertIs(raised.exception.retirement_owner, policy)
        self.assertIs(policy.__dict__[DATA._RETIRING][0], original)
        original.fail = False
        DATA.retire_native_auto_placement_probe(policy)
        self.assertEqual(policy.__dict__[DATA._RETIRING], [])

    def test_actual_source_joins_use_real_grants_and_preserve_typed_ultra_routes(self):
        helper = (ROOT / "engine/omni_core/native_auto_placement.py").read_text()
        self.assertIn("policy.shared_ledger.device_grant", helper)
        self.assertIn("policy.shared_ledger.reserve_device", helper)
        self.assertIn("_measure(selected,", helper)
        self.assertEqual(DATA.PROBE_PAYLOAD_BYTES, 65536)
        self.assertEqual(DATA.PROBE_RAM_BYTES, 524288)
        self.assertEqual(DATA.PROBE_DEVICE_GROWTH_BYTES, 4194304)
        self.assertIn('policy.reserve_ram(PROBE_DEVICE_GROWTH_BYTES', helper)
        self.assertIn('reserve_device_allocation', helper)
        self.assertIn('pending.insert(0, lease)', helper)
        tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
        brain = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        methods = {node.name: node for node in brain.body if isinstance(node, ast.FunctionDef)}
        constructor = ast.unparse(methods["__init__"])
        self.assertIn("select_native_auto_placement", constructor)
        self.assertIn("restore_target_plan.canonical_constructor_device", constructor)
        self.assertIn("begin_fresh_device_source", constructor)
        self.assertNotIn("config.device =", constructor)
        prepare = ast.unparse(methods["prepare_native_execution"])
        self.assertLess(prepare.index("typed-native-target-change-requires-unload-reload"), prepare.index("root.to(target)"))
        self.assertIn("self._update_runtime_config(", ast.unparse(methods["update_config"]))
        update = ast.unparse(methods["_update_runtime_config"])
        retire = update.index("retire_native_auto_placement_probe")
        self.assertLess(retire, update.index("def assign("))
        self.assertIn("retire_native_auto_placement_probe", ast.unparse(methods["close"]))

    def test_known_descriptor_minima_use_the_actual_standard_and_ultra_fields(self):
        standard = types.SimpleNamespace(hardware_tier="personal", native_architecture={"formatVersion": 5,
            "inventory": {"maximumProjectionBytes": 1_000_000, "staticNonweightTensorBytes": 50_000}})
        self.assertEqual(DATA._minimum_device_bytes(standard), 1_050_000)
        ultra = types.SimpleNamespace(hardware_tier="ultra-workstation", native_architecture={"formatVersion": 3,
            "inventory": {"minimumPackedTileBytes": 100_000, "minimumPackedTileScratchBytes": 400_000,
                "minimumCorticalCursorBytes": 50_000, "learnedCellControlBytes": 20_000, "freshRouterActivityBytes": 10_000}})
        self.assertEqual(DATA._minimum_device_bytes(ultra), 580_000)
        connected = types.SimpleNamespace(hardware_tier="ultra-workstation", native_architecture={"formatVersion": 4,
            "inventory": {"minimumPackedTileBytes": 100_000, "minimumPackedTileScratchBytes": 400_000,
                "parentActualInventory": {"fixedActivityBytes": 20_000, "recurrentControlAndTraceBytes": 30_000,
                    "learnedCellControlBytes": 40_000}}})
        self.assertEqual(DATA._minimum_device_bytes(connected), 590_000)
        for inventory in (None, {}, {"maximumPackedOwnerBytes": 1_000_000},
                {"maximumProjectionBytes": 1_000_000, "staticNonweightTensorBytes": None},
                {"maximumProjectionBytes": 0, "staticNonweightTensorBytes": 0},
                {"maximumProjectionBytes": (1 << 53) - 1, "staticNonweightTensorBytes": 1}):
            unknown = types.SimpleNamespace(hardware_tier="personal", native_architecture={"inventory": inventory}, device="auto")
            self.assertIsNone(DATA._minimum_device_bytes(unknown))
            result = DATA.select_native_auto_placement(unknown, types.SimpleNamespace(device_resources=object()))
            self.assertEqual(result["targetDevice"], "cpu")
            self.assertEqual(result["reason"], "native-device-working-set-unknown")


if __name__ == "__main__": unittest.main()
