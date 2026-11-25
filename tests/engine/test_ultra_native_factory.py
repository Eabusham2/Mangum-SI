"""Actual tiny native packed leaves copied into actual Ultra Torch owners.

No decoder, AdaptiveBrain, saved instance, GPU, package or provider is created.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import gc
import importlib
from pathlib import Path
import random
import shutil
import subprocess
import sys
import types
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as functional


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_native_factory_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
F = importlib.import_module(PACKAGE + ".ultra_native_factory")
M = importlib.import_module(PACKAGE + ".model")
U = importlib.import_module(PACKAGE + ".ultra_torch")
O = importlib.import_module(PACKAGE + ".ultra_torch_ops")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
LEGACY_KERNEL = importlib.import_module(PACKAGE + ".packed_native_kernel")


class Ledger:
    def __init__(self):
        self.held, self.calls = {}, []
        self.number, self.owner_calls = 0, 0
        self.fail_owner = None
        self.callback = None

    def reserve(self, amount, label):
        self.calls.append((amount, label))
        if self.callback is not None:
            self.callback(label)
        if label == "Ultra Torch packed authority and integer eligibility":
            self.owner_calls += 1
            if self.owner_calls == self.fail_owner:
                raise MemoryError("injected owner allocation denial")
        self.number += 1
        self.held[self.number] = amount
        return self.number

    def release(self, token):
        if token not in self.held:
            raise AssertionError("factory released an allocation twice")
        del self.held[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


def captured(source):
    values = {name: (str(tensor.dtype), tuple(tensor.shape),
                    bytes(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
              for name, tensor in source.state_dict().items()}
    policies = tuple((name, module._packed_stability_strength, module._pending_stability_events)
                     for name, module in source.named_modules() if type(module) in F._MATRIX_TYPES)
    return values, policies


def install(source, signs, strengths=None, resistance=None, *, bias_signs=None):
    rows, columns = F._shape(source)
    with torch.no_grad():
        source._packed_forward_weight.copy_(M.pack_ternary_weight(torch.tensor(signs, dtype=torch.int8).reshape(rows, columns)))
        strengths = [1] * (rows * columns) if strengths is None else strengths
        resistance = [0] * (rows * columns) if resistance is None else resistance
        source._connection_state.copy_(M.encode_connection_state(torch.tensor(strengths, dtype=torch.int16).reshape(rows, columns),
                                                                 torch.tensor(resistance, dtype=torch.int16).reshape(rows, columns)))
        if bias_signs is not None:
            source._packed_forward_bias.copy_(M.pack_ternary_weight(torch.tensor([bias_signs], dtype=torch.int8)))


class UltraNativeFactoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if not LEGACY_KERNEL.native_packed_kernel_available():
            compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
            if compiler is None or sys.platform == "win32":
                raise RuntimeError("actual source parity needs a POSIX compiler or the real bundled ABI1 kernel")
            scratch = tempfile.TemporaryDirectory(prefix="omni-ultra-factory-abi1-")
            cls.addClassCleanup(scratch.cleanup)
            target = Path(scratch.name) / ("source.dylib" if sys.platform == "darwin" else "source.so")
            subprocess.run([compiler, "-std=c++17", "-O2", "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(ROOT / "engine/omni_core/kernels/weighted_ternary.cpp"), "-o", str(target)],
                check=True, capture_output=True, timeout=30)
            library = ctypes.CDLL(str(target))
            library.omni_packed_kernel_abi.restype = ctypes.c_int
            if library.omni_packed_kernel_abi() != 1:
                raise AssertionError("source fixture built an unexpected ABI")
            for name in ("omni_weighted_ternary_forward_i8", "omni_weighted_ternary_input_gradient_f32",
                         "omni_weighted_ternary_forward_f32", "omni_weighted_ternary_forward_f64"):
                function = getattr(library, name)
                function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
                function.restype = ctypes.c_int
            loader = patch.object(LEGACY_KERNEL, "_library", return_value=library)
            loader.start()
            cls.addClassCleanup(loader.stop)

    def test_linear_copies_exact_strength_resistance_scale_and_separate_bias(self):
        source = M.PackedAdaptiveBitLinear(3, 2, bias=True, scale=0.25, online_learning_rate=0.75).eval()
        install(source, [1, -1, 0, -1, 1, 1], [16, 2, 9, 5, 14, 8], [15, 1, 2, 3, 4, 5], bias_signs=[1, -1])
        with torch.no_grad():
            source._bias_connection_state.copy_(torch.tensor([[0x94, 0xE8]], dtype=torch.uint8))
        before = captured(source)
        ledger = Ledger()
        built = F.build_ultra_native_tree(source, owner_id="factory:linear", resources=ledger.hooks())
        try:
            self.assertIsInstance(built.module, U.UltraPackedLinear)
            owner = built.module.owner
            self.assertEqual(owner.matrix.shape, (2, 3))
            self.assertEqual(owner.bias_matrix.shape, (1, 2))
            self.assertEqual((owner.matrix.contact(0, 0).weight, owner.matrix.contact(0, 0).resistance), (16, 15))
            self.assertEqual((owner.bias_matrix.contact(0, 0).weight, owner.bias_matrix.contact(0, 0).resistance), (5, 9))
            self.assertEqual((owner.scale, owner.learning_rate), (0.25, 0.75))
            expected_weights = torch.tensor([[16.0, -2.0, 0.0], [-5.0, 14.0, 8.0]])
            expected_bias = torch.tensor([5.0, -9.0])
            self.assertEqual([[owner.matrix.contact(row, column).weight for column in range(3)]
                              for row in range(2)], expected_weights.int().tolist())
            inputs = torch.tensor([[1.0, -0.5, 0.25], [-0.5, 0.75, 1.0]])
            with torch.no_grad():
                expected = (inputs @ expected_weights.T + expected_bias) * 0.25
                self.assertTrue(torch.equal(built.module(inputs), expected))
                # The old ABI1 path rounds each activity row to int8. Ultra
                # deliberately preserves supplied activity: contacts copy
                # exactly, but fractional forward parity is not promised.
                self.assertFalse(torch.equal(source(inputs), expected))
                representable = torch.tensor([[-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
                torch.testing.assert_close(source(representable), built.module(representable), rtol=1e-6, atol=1e-6)
            self.assertEqual(captured(source), before)
            self.assertFalse(built.receipt()["fullFloatLearnedMatrixCreated"])
            self.assertFalse(built.inventory()["legacyRuntimeIntegrationComplete"])
        finally:
            built.close()
        gc.collect()
        self.assertFalse(ledger.held)

    def test_embedding_preserves_touched_rows_and_padding_and_can_learn_beyond_16(self):
        source = M.PackedAdaptiveTernaryEmbedding(3, 2, padding_idx=0, scale=0.5, initial_level=0).eval()
        install(source, [0, 0, 1, -1, -1, 1], [1, 1, 16, 15, 4, 8])
        before = captured(source)
        built = F.build_ultra_native_tree(source, owner_id="factory:embedding")
        try:
            indices = torch.tensor([[0, 1], [2, 1]], dtype=torch.long)
            with torch.no_grad():
                self.assertTrue(torch.equal(source(indices), built.module(indices)))
            self.assertEqual(built.module.padding_idx, 0)
            self.assertEqual(captured(source), before)
        finally:
            built.close()
        source = M.PackedAdaptiveBitLinear(1, 1, scale=1.0, online_learning_rate=1.0)
        install(source, [1], [16])
        built = F.build_ultra_native_tree(source, owner_id="factory:plastic")
        try:
            for _ in range(3):
                built.module.owner.learn_from_gradient(torch.ones((1, 1)), -torch.ones((1, 1)))
            self.assertEqual(built.module.owner.matrix.contact(0, 0).strength, 19)
            self.assertEqual(int(source._connection_state[0, 0]) & 15, 15)
        finally:
            built.close()

    def test_parallel_ids_tombstones_bias_and_non_identity_iteration_order_are_preserved(self):
        source = M.PackedAdaptiveBitLinear(2, 34, bias=True, scale=0.25).eval()
        install(source, [0] * 68, bias_signs=[0] * 34)
        removed = source.add_parallel_connection_(33, 1, sign=1, strength=3)
        source.add_parallel_connection_(0, 0, sign=-1, strength=5, bias=True)
        source.add_parallel_connection_(0, 1, sign=1, strength=7)
        source.add_parallel_connection_(33, 1, sign=-1, strength=2)
        kept = [record for record in source.iter_parallel_connection_records() if record[0] != removed]
        source.restore_parallel_connections_(kept)
        before = captured(source)
        expected = {False: {}, True: {}}
        for bias in (False, True):
            for key, row, column, sign, state in source.iter_parallel_connection_records(bias=bias):
                identity = source.parallel_connections.parse_key(key)[3]
                expected[bias][identity] = (row, column, (sign & 3) - 1, (state & 15) + 1, state >> 4)
        with patch.object(F, "CONTACT_SORT_CHUNK", 1):
            built = F.build_ultra_native_tree(source, owner_id="factory:parallel")
        try:
            owner = built.module.owner
            for bias, matrix in ((False, owner.matrix), (True, owner.bias_matrix)):
                observed = {item.contact_id: (item.row, item.column, item.sign, item.strength, item.resistance)
                            for item in matrix.parallel.iter_contacts()}
                self.assertEqual(observed, expected[bias])
                self.assertEqual(matrix.parallel.next_id, source.parallel_connections._counter() * F.CONTACT_PAGE_CAPACITY)
            self.assertEqual(captured(source), before)
        finally:
            built.close()

    def test_module_aliases_metadata_references_and_auxiliary_buffer_aliases_are_detached(self):
        shared = M.PackedAdaptiveBitLinear(2, 2).eval()
        source = nn.Module()
        source.left, source.right = shared, shared
        source.lookup = {"same": shared}
        source.register_buffer("counter", torch.tensor([3, 4], dtype=torch.int64))
        source.register_buffer("counter_alias", source.counter.view_as(source.counter))
        before = captured(source)
        built = F.build_ultra_native_tree(source, owner_id="factory:aliases")
        try:
            self.assertIs(built.module.left, built.module.right)
            self.assertIs(built.module.lookup["same"], built.module.left)
            self.assertIs(built.module.counter, built.module.counter_alias)
            self.assertIsNot(built.module.counter, source.counter)
            built.module.counter.add_(10)
            self.assertEqual(captured(source), before)
            self.assertEqual(built.inventory()["ownerCount"], 1)
        finally:
            built.close()

    def test_complete_shared_packed_owners_keep_one_authority_across_distinct_views(self):
        left = M.PackedAdaptiveBitLinear(2, 3, scale=0.25, online_learning_rate=1.0)
        right = M.PackedAdaptiveTernaryEmbedding(3, 2).eval()
        for name in F._SOURCE_FIELDS:
            right._buffers[name] = getattr(left, name, None)
        right.parallel_connections = left.parallel_connections
        source = nn.Module()
        source.projection, source.embedding = left, right
        built = F.build_ultra_native_tree(source, owner_id="factory:shared")
        try:
            self.assertIs(built.module.projection.owner, built.module.embedding.owner)
            self.assertEqual(built.inventory()["ownerCount"], 1)
            self.assertTrue(built.module.projection.training)
            self.assertFalse(built.module.embedding.training)
            self.assertTrue(built.module.projection.owner.training)
            self.assertTrue(built.module.projection(torch.ones((1, 2))).requires_grad)
            self.assertFalse(built.module.embedding(torch.tensor([1])).requires_grad)
        finally:
            built.close()

    def test_every_copied_subtree_registers_only_its_actual_deduplicated_descendant_owners(self):
        source = nn.Module()
        source.workspace = nn.Module()
        source.workspace.first = M.PackedAdaptiveBitLinear(2, 2)
        source.workspace.alias = source.workspace.first
        source.outside = M.PackedAdaptiveBitLinear(2, 1)
        source.empty = nn.Identity()
        # These non-persistent operational refs are not source authority and
        # must never be cloned as a registry for the newly constructed owners.
        for module in (source, source.workspace, source.empty):
            module.__dict__[F.OWNER_REGISTRY] = ("stale", source.outside)
        before = captured(source)
        ledger = Ledger()
        built = F.build_ultra_native_tree(source, owner_id="factory:registries", resources=ledger.hooks())
        try:
            root, workspace = built.module, built.module.workspace
            self.assertEqual(getattr(root, F.OWNER_REGISTRY), (workspace.first.owner, root.outside.owner))
            self.assertEqual(getattr(workspace, F.OWNER_REGISTRY), (workspace.first.owner,))
            self.assertEqual(getattr(workspace.first, F.OWNER_REGISTRY), (workspace.first.owner,))
            self.assertIs(workspace.first, workspace.alias)
            self.assertNotIn(F.OWNER_REGISTRY, root.empty.__dict__)
            self.assertNotIn(F.OWNER_REGISTRY, root._modules)
            self.assertEqual(captured(source), before)
            self.assertEqual(getattr(source.workspace, F.OWNER_REGISTRY), ("stale", source.outside))
            inventory = built.inventory()
            self.assertEqual(inventory["factoryMetadataReserveBytes"],
                next(amount for amount, label in ledger.calls if label == "Ultra fresh module tree metadata"))
            self.assertGreater(built.receipt()["ownerRegistryMetadataReserveBytes"], 0)
        finally:
            built.close()
        self.assertFalse(ledger.held)

    def test_metaplasticity_history_policy_and_pending_counter_are_copied_without_rescaling(self):
        source = M.PackedAdaptiveBitLinear(2, 2, bias=True).eval()
        with torch.no_grad():
            source._row_stability.copy_(torch.tensor([11, 7], dtype=torch.uint8))
            source._bias_row_stability.fill_(4)
        source.configure_packed_stability(enabled=True, strength=0.025)
        source._pending_stability_events = 27
        before = captured(source)
        built = F.build_ultra_native_tree(source, owner_id="factory:history")
        try:
            state = built.module.owner.get_extra_state()
            self.assertEqual(state["row_stability"], bytes((11, 7)))
            self.assertEqual(state["bias_row_stability"], bytes((4,)))
            self.assertEqual(state["stability_strength"], source._packed_stability_strength)
            self.assertEqual(state["pending_stability_events"], 27)
            self.assertEqual(captured(source), before)
        finally:
            built.close()

    def test_all_six_actual_convolution_layouts_map_to_verified_separate_bias_views(self):
        for original_type, target_type in F._CONV_TYPES.items():
            with self.subTest(kind=original_type.__name__):
                dimensions = original_type.dimensions
                kwargs = {"groups": 2, "bias": True, "scale": 0.25, "padding": 1}
                if original_type.transposed:
                    kwargs.update(stride=2, output_padding=1)
                source = original_type(2, 2, 2, **kwargs).eval()
                rows, columns = F._shape(source)
                install(source, [1] * (rows * columns), [2] * (rows * columns), bias_signs=[1, -1])
                inputs = torch.arange(2 * 3 ** dimensions, dtype=torch.float32).reshape(1, 2, *([3] * dimensions)) / 8
                built = F.build_ultra_native_tree(source, owner_id="factory:" + original_type.__name__)
                try:
                    self.assertIsInstance(built.module, target_type)
                    self.assertEqual(built.module.owner.matrix.shape, (rows, columns))
                    self.assertEqual(built.module.owner.bias_matrix.shape, (1, 2))
                    operation = getattr(functional, "conv_transpose" + str(dimensions) + "d"
                                        if original_type.transposed else "conv" + str(dimensions) + "d")
                    operation_kwargs = {"stride": source.stride, "padding": source.padding,
                                        "dilation": source.dilation, "groups": source.groups}
                    if original_type.transposed:
                        operation_kwargs["output_padding"] = source.output_padding
                    with torch.no_grad():
                        expected = operation(inputs, torch.full(source._weight_shape, 2.0),
                                             torch.tensor([1.0, -1.0]), **operation_kwargs) * 0.25
                        torch.testing.assert_close(built.module(inputs), expected, rtol=1e-6, atol=1e-6)
                        representable = torch.ones_like(inputs)
                        torch.testing.assert_close(source(representable), built.module(representable),
                                                   rtol=1e-6, atol=1e-6)
                finally:
                    built.close()

    def test_rms_scalar_and_external_embedding_aliases_keep_actual_source_behavior(self):
        source = nn.Module()
        source.norm = M.RMSNorm(3).eval()
        source.scalar = M.PackedAdaptiveTernaryScalar(0.12, digits=4).eval()
        source.alias = source.norm.scale_delta
        install(source.norm.scale_delta, [1, -1, 0], [2, 3, 1])
        install(source.scalar.levels, [1, 0, -1, 1], [1, 2, 3, 4])
        before = captured(source)
        built = F.build_ultra_native_tree(source, owner_id="factory:gains")
        try:
            self.assertIsInstance(built.module.norm, O.UltraRMSNorm)
            self.assertIsInstance(built.module.scalar, O.UltraPackedScalar)
            self.assertIs(built.module.norm.gain.offset, built.module.alias)
            inputs = torch.tensor([[1.0, 0.5, -0.25]])
            with torch.no_grad():
                self.assertTrue(torch.equal(source.norm(inputs), built.module.norm(inputs)))
                self.assertTrue(torch.equal(source.scalar(), built.module.scalar()))
            self.assertEqual(captured(source), before)
        finally:
            built.close()

    def test_unsupported_eligible_and_float_parameters_are_rejected_before_any_allocation(self):
        class Unknown(nn.Module):
            ternary_eligible = True
        for bad in (Unknown(), nn.Linear(2, 2)):
            source = nn.Sequential(M.PackedAdaptiveBitLinear(2, 2), bad)
            ledger = Ledger()
            before = captured(source)
            with self.assertRaises(F.UltraNativeFactoryError):
                F.build_ultra_native_tree(source, owner_id="factory:reject", resources=ledger.hooks())
            self.assertFalse(ledger.calls)
            self.assertEqual(captured(source), before)

    def test_partial_aliases_hooks_and_active_online_transactions_are_rejected_before_staging(self):
        first, second = M.PackedAdaptiveBitLinear(2, 2), M.PackedAdaptiveBitLinear(2, 2)
        second._packed_forward_weight = first._packed_forward_weight
        source = nn.ModuleList((first, second))
        ledger = Ledger()
        with self.assertRaisesRegex(F.UltraNativeFactoryError, "partial"):
            F.build_ultra_native_tree(source, owner_id="factory:partial", resources=ledger.hooks())
        self.assertFalse(ledger.calls)
        source = M.PackedAdaptiveBitLinear(2, 2)
        hook = source.register_forward_hook(lambda _module, _args, output: output)
        with self.assertRaisesRegex(F.UltraNativeFactoryError, "hooks"):
            F.build_ultra_native_tree(source, owner_id="factory:hook", resources=ledger.hooks())
        hook.remove()
        source.begin_online_step()
        try:
            with self.assertRaisesRegex(F.UltraNativeFactoryError, "online"):
                F.build_ultra_native_tree(source, owner_id="factory:pending", resources=ledger.hooks())
        finally:
            source.discard_online_step()

    def test_unexpected_bias_and_composite_fields_are_rejected_before_staging(self):
        source = M.PackedAdaptiveBitLinear(2, 2, bias=False)
        source._packed_forward_bias = torch.tensor([[0x55]], dtype=torch.uint8)
        ledger = Ledger()
        with self.assertRaisesRegex(F.UltraNativeFactoryError, "unexpected bias"):
            F.build_ultra_native_tree(source, owner_id="factory:extra-bias", resources=ledger.hooks())
        self.assertFalse(ledger.calls)
        source = M.RMSNorm(2)
        source.register_buffer("extra", torch.ones(1))
        with self.assertRaisesRegex(F.UltraNativeFactoryError, "auxiliary fields"):
            F.build_ultra_native_tree(source, owner_id="factory:extra-gain", resources=ledger.hooks())
        self.assertFalse(ledger.calls)
        source = M.RMSNorm(2)
        source._gain_index.fill_(1)
        with self.assertRaisesRegex(F.UltraNativeFactoryError, "zero index"):
            F.build_ultra_native_tree(source, owner_id="factory:bad-gain-index", resources=ledger.hooks())
        self.assertFalse(ledger.held)

    def test_late_owner_allocation_denial_rolls_back_all_destinations_not_source(self):
        source = nn.Sequential(M.PackedAdaptiveBitLinear(2, 2), M.PackedAdaptiveBitLinear(2, 2))
        before = captured(source)
        ledger = Ledger()
        ledger.fail_owner = 2
        with self.assertRaisesRegex(MemoryError, "owner allocation"):
            F.build_ultra_native_tree(source, owner_id="factory:denied", resources=ledger.hooks())
        self.assertEqual(captured(source), before)
        self.assertFalse(ledger.held)

    def test_source_mutation_during_read_is_detected_and_new_source_work_is_not_rolled_back(self):
        source = M.PackedAdaptiveBitLinear(2, 2)
        ledger, changed = Ledger(), False
        def mutate(label):
            nonlocal changed
            if not changed and label == "Ultra native packed26 conversion candidates":
                changed = True
                source._connection_state[0, 0] = 7
        ledger.callback = mutate
        with self.assertRaisesRegex(F.UltraNativeFactoryError, "changed"):
            F.build_ultra_native_tree(source, owner_id="factory:stale", resources=ledger.hooks())
        self.assertEqual(int(source._connection_state[0, 0]), 7)
        self.assertFalse(ledger.held)

    def test_cancellation_and_malformed_source_bytes_never_publish_partial_trees(self):
        source = M.PackedAdaptiveBitLinear(2, 2)
        before, ledger = captured(source), Ledger()
        with self.assertRaises(InterruptedError):
            F.build_ultra_native_tree(source, owner_id="factory:cancel", resources=ledger.hooks(), cancelled=lambda: True)
        self.assertEqual(captured(source), before)
        self.assertFalse(ledger.calls)
        source._packed_forward_weight[0, 0] = 0xFF
        malformed = captured(source)
        with self.assertRaisesRegex(F.UltraNativeFactoryError, "reserved"):
            F.build_ultra_native_tree(source, owner_id="factory:bad", resources=ledger.hooks())
        self.assertEqual(captured(source), malformed)
        self.assertFalse(ledger.held)

    def test_bounded_raw_reads_use_residency_scope_and_never_materialize_effective_weights(self):
        source = M.PackedAdaptiveBitLinear(13, 3)
        ledger, scopes = Ledger(), []
        original = source._packed_residency_scope
        @contextmanager
        def scope(device):
            scopes.append(str(device))
            with original(device):
                yield
        with patch.object(source, "_packed_residency_scope", side_effect=scope), \
             patch.object(source, "effective_weight", side_effect=AssertionError("full unpack forbidden")), \
             patch.object(source, "connection_strengths", side_effect=AssertionError("full state decode forbidden")), \
             patch.object(F, "RAW_COPY_BYTES", 8):
            built = F.build_ultra_native_tree(source, owner_id="factory:bounded", resources=ledger.hooks())
        try:
            self.assertTrue(scopes)
            reads = [amount for amount, label in ledger.calls if label == "Ultra native bounded byte read"]
            self.assertGreater(len(reads), 4)
            self.assertTrue(all(amount <= 4096 + 8 * 48 for amount in reads))
        finally:
            built.close()
        self.assertFalse(ledger.held)

    def test_factory_does_not_consume_rng_or_claim_legacy_runtime_integration(self):
        source = M.PackedAdaptiveBitLinear(2, 2)
        python_rng, torch_rng = random.getstate(), torch.get_rng_state().clone()
        built = F.build_ultra_native_tree(source, owner_id="factory:scope")
        try:
            self.assertEqual(random.getstate(), python_rng)
            self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
            self.assertFalse(built.receipt()["nativeRuntimeIntegrationComplete"])
            self.assertTrue(built.receipt()["remainingCompatibilityGaps"])
            self.assertFalse(built.receipt()["activationArithmetic"]["fractionalLegacyForwardParity"])
            receipt = built.receipt()
            receipt["owner"] = "not-canonical"
            self.assertEqual(built.receipt()["owner"], "factory:scope")
        finally:
            built.close()
        built.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            built.inventory()


if __name__ == "__main__":
    unittest.main()
