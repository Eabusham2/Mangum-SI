"""CPU/numeric SDK contracts for Ultra native lifetime and exact Source bytes.

Device labels below are deliberately simulated. No brain, vendor runtime,
physical accelerator or full-model integration is exercised by these tests.
"""
import gc
import hashlib
import importlib
import sys
import types
import unittest
from unittest.mock import Mock, patch

import test_optional_tensor_source_family as S


F, CPU, D, READ = S.F, S.CPU, S.D, S.READ
A = importlib.import_module(F.PACKAGE + ".ultra_device_activity")
JOIN = importlib.import_module(F.PACKAGE + ".optional_native_execution")
RNG = importlib.import_module(F.PACKAGE + ".execution_rng")
SEAL = importlib.import_module(F.PACKAGE + ".execution_compatibility")
SAMPLING = importlib.import_module(F.PACKAGE + ".ultra_device_sampling")


class UltraNativeSourceCases(unittest.TestCase):
    fixture = F.OptionalOwnershipCases.fixture
    aliases = S.OptionalSourceFamilyCases.aliases

    def test_logical_raw_byte_runs_preserve_offsets_aliases_and_float_bits(self):
        raw = CPU.tensor([0x7fc00001, 0xffc01234, 0x80000000, 0x3f800000] * 12,
            dtype=CPU.int64).to(CPU.int32)
        for source in (raw.view(CPU.float32).view(6, 8).t(), raw[3:29], raw.view(6, 8)[::2, 1::2], raw[:0]):
            width = source.element_size()
            base = source.as_strided((source.untyped_storage().nbytes() // width,), (1,), 0).view(CPU.uint8)
            chunks = []
            for start in range(0, source.numel(), 7):
                count = min(7, source.numel() - start)
                outgoing = CPU.empty((count * width,), dtype=CPU.uint8)
                READ._copy_logical_bytes(source, base, outgoing, start, count, width)
                chunks.append(outgoing.numpy().tobytes())
            self.assertEqual(b"".join(chunks), source.contiguous().view(CPU.uint8).numpy().tobytes())

    def test_native_owner_can_freeze_and_stream_transposed_state_without_byte_owner(self):
        for backend in ("npu", "tpu", "lpu"):
            with self.subTest(backend=backend):
                temporary, manager, policy, _ledger, fake, _observed, _allocated = self.fixture(backend, "ultra-workstation")
                target_name = backend + ":0"
                policy.execution_device = target_name
                getattr(fake, backend).set_per_process_memory_fraction = lambda *_args: None
                with self.aliases(fake), patch.object(policy, "reserve_ram", side_effect=lambda *_args: S.RamLease()), \
                        patch.object(policy, "reserve_spill", return_value=S.SpillLease()), \
                        patch.object(JOIN, "native_compute_architectures", return_value=("ultra26",)), \
                        patch.object(D.UltraDeviceResources, "native_target", side_effect=lambda device=None: F.Device(target_name)):
                    host = S.H.UltraHostResources(policy)
                    allocator, resources = host.device_allocator(), host.hooks()
                    value = S.ByteTensor(CPU.arange(24, dtype=CPU.int32))
                    original = allocator.from_cpu(value, device=target_name, purpose="test-only numeric native upload")
                    view = S.ByteTensor(original.value.view(4, 6).t(), target_name)
                    self.assertTrue(allocator.owns_storage(view))
                    self.assertIsNone(manager._optional_storage_owner)
                    scope = types.SimpleNamespace(allocator=allocator)
                    token = A._ACTIVE.set(scope)
                    records = ((("native", "transposed"), view),)
                    try:
                        with READ.UltraDeviceTensorFamily(resources, records, chunk_bytes=64) as family:
                            with family.validation_window():
                                self.assertTrue(allocator._busy)
                                self.assertTrue(allocator.storage_frozen(view))
                                with patch.object(allocator, "_reserve", side_effect=AssertionError("allocation inside final CAS")), \
                                        patch.object(S.ByteTensor, "to", side_effect=AssertionError("whole CPU restoration")):
                                    chunks = tuple(family.chunks(view))
                                    expected = view.value.contiguous().numpy().tobytes()
                                    self.assertEqual(b"".join(chunks), expected)
                                    self.assertEqual(family.digest(view), hashlib.sha256(expected).hexdigest())
                                    self.assertTrue(all(len(chunk) <= 64 for chunk in chunks))
                                self.assertIsNone(manager._optional_storage_owner)
                            self.assertFalse(allocator._busy)
                            output = S.Path(temporary.name) / "native-strided-wire"
                            output.mkdir()
                            writer = S.WRITER.UltraExecutionStateWriter(output, policy=policy, resources=resources, family=family)
                            encoded = writer.tensor(view)
                            restored = S.IO.BoundedTensorFile(output / encoded["file"]).tensor("activity")
                            self.assertTrue(CPU.equal(restored, view.value))
                    finally:
                        A._ACTIVE.reset(token)
                    del view, original, records, family, writer, restored
                    gc.collect(); host.close()
                temporary.cleanup()

    def test_native_target_without_ultra_receipt_never_allocates(self):
        temporary, _manager, policy, _ledger, fake, _observed, _allocated = self.fixture("npu", "ultra-workstation")
        policy.execution_device = "npu:0"
        with self.aliases(fake):
            host = S.H.UltraHostResources(policy)
            allocator = host.device_allocator()
            with patch.object(JOIN, "ultra_native_target", side_effect=NotImplementedError("no Ultra26 receipt")), \
                    patch.object(allocator, "_reserve", side_effect=AssertionError("unqualified admission reached")):
                with self.assertRaisesRegex(NotImplementedError, "no Ultra26 receipt"):
                    allocator.from_cpu(S.ByteTensor(CPU.ones(4, dtype=CPU.uint8)), device="npu:0", purpose="denied native upload")
            self.assertEqual(allocator.status()["retainedStorageLifetimes"], 0)
            host.close()
        temporary.cleanup()

    def test_constructor_requires_architecture_specific_receipt_and_fresh_identity(self):
        kernels = types.ModuleType(F.PACKAGE + ".optional_packed_kernels")
        kernels.qualify_native_packed_backend = Mock()
        proof = types.SimpleNamespace(cpu_fallback_disabled=True)
        kernels.native_packed_capability = Mock(return_value=proof)
        row = {"executionDevice": "npu:0"}
        policy = types.SimpleNamespace(device_resources=types.SimpleNamespace(topology=lambda **_options: {"devices": [row]}))
        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(device=F.Device), kernels.__name__: kernels}):
            self.assertEqual(str(JOIN.require_ultra_native_target(policy, "npu:0")), "npu:0")
            kernels.qualify_native_packed_backend.assert_called_once_with(policy, "npu:0", cancelled=None, architecture="ultra26")
            self.assertTrue(all(call.kwargs["architecture"] == "ultra26" for call in kernels.native_packed_capability.call_args_list))
            self.assertIs(kernels.native_packed_capability.call_args.kwargs["device_snapshot"], row)
            kernels.native_packed_capability.side_effect = [proof, None]
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                JOIN.require_ultra_native_target(policy, "npu:0")
            kernels.native_packed_capability.side_effect = None
            kernels.native_packed_capability.return_value = None
            with self.assertRaisesRegex(NotImplementedError, "Ultra packed"):
                JOIN.require_ultra_native_target(policy, "npu:0")

    def test_connected_sampling_uses_real_coordinator_class_not_a_single_region_adapter(self):
        ownership = importlib.import_module(F.PACKAGE + ".ultra_connected_ownership")
        connected = importlib.import_module(F.PACKAGE + ".ultra_connected_device")
        domain = object.__new__(ownership.UltraCompositeDomain)
        coordinator = object.__new__(connected.UltraConnectedDeviceCoordinator)
        root = types.SimpleNamespace(_ultra_native_registry_domain=domain)
        coordinator.result = types.SimpleNamespace(domain=domain, module=types.SimpleNamespace(modules=lambda: (root,)))
        coordinator.allocator = types.SimpleNamespace(native_target=Mock())
        domain._device_coordinator = coordinator
        with patch.object(connected.UltraConnectedDeviceCoordinator, "require", return_value=coordinator) as require, \
                patch.object(SAMPLING, "UltraDeviceGenerator", return_value="numeric-sampler") as generator:
            self.assertEqual(SAMPLING.private_generator_for_module(root, "npu:0", 23), "numeric-sampler")
            require.assert_called_once_with()
            generator.assert_called_once_with(coordinator.allocator, 23, cancelled=None)
            coordinator.allocator.native_target.assert_called_once_with("npu:0")
            domain._device_coordinator = types.SimpleNamespace(result=coordinator.result)
            with self.assertRaisesRegex(Exception, "same-domain device coordinator"):
                SAMPLING.private_generator_for_module(root, "npu:0", 23)

    def test_exact_rng_and_hardware_seal_bind_native_receipt_not_device_label(self):
        state = CPU.tensor([4, 7, 9, 2], dtype=CPU.uint8)
        raw_cpu = CPU.get_rng_state().clone()
        read, write, set_cpu = Mock(return_value=state), Mock(), Mock()
        sdk = types.SimpleNamespace(is_available=lambda: True, get_rng_state=read, set_rng_state=write)
        fake = types.SimpleNamespace(device=F.Device, Tensor=CPU.Tensor, uint8=CPU.uint8,
            get_rng_state=lambda: raw_cpu, set_rng_state=set_cpu, npu=sdk)
        kernels = types.ModuleType(F.PACKAGE + ".optional_packed_kernels")
        proof = types.SimpleNamespace(identity=("npu:0", "test-torch", "test-sdk", "1", "physical-device"),
            architectures=("ultra26",), operations=frozenset({"forward", "input-gradient"}), cpu_fallback_disabled=True)
        kernels.native_packed_capability = Mock(return_value=proof)
        with patch.dict(sys.modules, {kernels.__name__: kernels}), patch.object(RNG, "torch", fake):
            captured = RNG.capture_execution_rng("npu:0")
            self.assertTrue(CPU.equal(captured["accelerator"], state))
            RNG.restore_execution_rng(captured, "npu:0")
            write.assert_called_once()
            self.assertTrue(CPU.equal(write.call_args.args[0], state))
            self.assertEqual(write.call_args.args[1], 0)
            with patch.object(F.A, "optional_device_snapshot", return_value={"executionDevice": "npu:0"}), \
                    patch.object(SEAL, "sys", types.SimpleNamespace(platform="fixture")):
                identity = SEAL._hardware(F.Device("npu:0"))["accelerator"]
                self.assertEqual(identity["identity"], list(proof.identity))
                kernels.native_packed_capability.return_value = None
                with self.assertRaisesRegex(ValueError, "qualified packed-runtime identity"):
                    SEAL._hardware(F.Device("npu:0"))
            with self.assertRaisesRegex(ValueError, "qualified native backend"):
                RNG.capture_execution_rng("npu:0")


if __name__ == "__main__": unittest.main()
