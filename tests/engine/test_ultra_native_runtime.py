"""Actual decoder cache-signature bridge, without constructing a decoder/brain."""
from __future__ import annotations

import ast
import copy
from contextlib import contextmanager
import importlib
import sys
import types
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn


PACKAGE = "_omni_ultra_native_runtime_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
native = importlib.import_module(PACKAGE + ".model")
operators = importlib.import_module(PACKAGE + ".ultra_torch")
connections = importlib.import_module(PACKAGE + ".ultra_connections")
runtime = importlib.import_module(PACKAGE + ".ultra_native_runtime")


def brain_method(name):
    """Execute the exact current method, without importing/constructing a brain."""
    path = Path(__file__).resolve().parents[2] / "engine/omni_core/brain.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
    method = copy.deepcopy(next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name))
    method.decorator_list = []
    source = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), method], type_ignores=[]))
    namespace = {"__name__": PACKAGE + ".brain_method_fixture", "__package__": PACKAGE,
                 "TERNARY_PROJECTION_TYPES": native.TERNARY_PROJECTION_TYPES, "nn": nn, "torch": torch}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace[name]


class DecoderBoundary(nn.Module):
    """Only real method dependencies; not OmniDecoder.__init__ or a model."""

    _generation_signature = native.OmniDecoder._generation_signature

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.experts = nn.ModuleList()
        self.expert_prototypes = nn.ModuleList()
        self.native_core_pager = None
        self.config = SimpleNamespace(max_seq_len=8)
        self.global_workspace = SimpleNamespace(slots=8, query_chunk_slots=4)

    def _working_pager(self):
        return None


def make_owner(identifier="brain/output"):
    return operators.UltraTorchMatrixOwner(identifier,
        connections.UltraConnectionMatrix.from_values(1, 1, [1], [3]), learning_rate=1)


class RegistryDomain:
    """Metadata-only fixture; actual factory-domain adoption has its own suite."""

    def __init__(self):
        self._lock = threading.RLock()
        self.mutation_revision = 0

    @contextmanager
    def registry_read(self):
        with self._lock:
            yield


class UltraNativeRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.policy = patch.object(native, "decoder_layer_loop_policy", return_value=None)
        self.policy.start()
        self.addCleanup(self.policy.stop)

    def boundary(self):
        root = DecoderBoundary()
        canonical = make_owner()
        self.addCleanup(canonical.close)
        root.projection = operators.UltraPackedLinear(canonical)
        root._ultra_native_owner_registry = (canonical,)
        return root, canonical

    def test_unregistered_ordinary_boundary_retains_exact_signature_tuple(self):
        root = DecoderBoundary()
        expected = (native.EXPERT_ACTIVATION_POLICY, (), (), (), (), None,
                    (), None, 8, 8, 4, None)
        self.assertEqual(root._generation_signature(None), expected)
        with patch.object(runtime, "ultra_generation_signature", side_effect=AssertionError("ordinary Ultra scan")):
            self.assertEqual(root._generation_signature(None), expected)
        self.assertEqual(runtime.ultra_native_owners(root), ())

    def test_native_signature_changes_when_actual_packed_bytes_learn(self):
        root, canonical = self.boundary()
        before = root._generation_signature(None)
        old_tensor_versions = tuple((name, int(tensor._version)) for name, tensor in root.named_buffers())
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 2)
        self.assertEqual(tuple((name, int(tensor._version)) for name, tensor in root.named_buffers()), old_tensor_versions)
        after = root._generation_signature(None)
        self.assertNotEqual(before, after)
        # The surrounding legacy native identity stays unchanged: only the
        # real byte-authority generation detects this update.
        self.assertEqual(before[-1], after[-1])

    def test_equal_saved_revision_restore_cannot_reuse_an_old_cache_identity(self):
        root, canonical = self.boundary()
        state = canonical.get_extra_state()
        before = root._generation_signature(None)
        canonical.set_extra_state(state)
        self.assertEqual(canonical.get_extra_state(), state)
        self.assertNotEqual(root._generation_signature(None), before)

    def test_inference_reads_do_not_invalidate_generation(self):
        root, canonical = self.boundary()
        root.eval()
        before = root._generation_signature(None)
        with torch.no_grad():
            self.assertEqual(float(root.projection(torch.ones((1, 1)))), 3)
        self.assertEqual(root._generation_signature(None), before)
        self.assertEqual(runtime.ultra_native_owners(root), (canonical,))

    def test_shared_projection_and_embedding_use_one_authority(self):
        root, canonical = self.boundary()
        root.table = operators.UltraPackedEmbedding(canonical)
        self.assertEqual(runtime.ultra_native_owners(root), (canonical,))
        self.assertEqual(len(runtime.ultra_generation_signature(root)), 1)

    def test_stale_missing_duplicate_and_foreign_registries_fail_closed(self):
        root, canonical = self.boundary()
        foreign = make_owner("brain/foreign")
        self.addCleanup(foreign.close)
        for value in (None, (), [], (canonical, canonical), (foreign,), (object(),)):
            with self.subTest(value=type(value).__name__):
                root._ultra_native_owner_registry = value
                with self.assertRaises(ValueError):
                    root._generation_signature(None)
        root._ultra_native_owner_registry = (canonical,)
        root.extra = operators.UltraPackedLinear(foreign)
        with self.assertRaises(ValueError):
            root._generation_signature(None)

    def test_distinct_authorities_cannot_claim_the_same_stable_identity(self):
        root, canonical = self.boundary()
        other = make_owner(canonical.owner_id)
        self.addCleanup(other.close)
        root.extra = operators.UltraPackedLinear(other)
        root._ultra_native_owner_registry = (canonical, other)
        with self.assertRaises(ValueError):
            root._generation_signature(None)

    def test_closed_owner_is_not_mistaken_for_unchanged_weights(self):
        root, canonical = self.boundary()
        canonical.close()
        with self.assertRaises(RuntimeError):
            root._generation_signature(None)

    def test_inference_relevant_controls_are_included_without_mutating_weights(self):
        root, canonical = self.boundary()
        original = canonical.matrix
        before = root._generation_signature(None)
        canonical.configure_packed_stability(enabled=True, strength=.025)
        self.assertNotEqual(root._generation_signature(None), before)
        self.assertIs(canonical.matrix, original)
        before = root._generation_signature(None)
        root.eval()
        self.assertNotEqual(root._generation_signature(None), before)

    def test_actual_brain_counter_counts_parallel_bias_and_shared_owners_once(self):
        packed = connections.UltraConnectionMatrix.from_values(2, 3, [1] * 6)
        packed = packed.with_parallel_contact(0, 0, sign=1, strength=26)
        bias = connections.UltraConnectionMatrix.from_values(1, 2, [1, -1])
        bias = bias.with_parallel_contact(0, 1, sign=-1, strength=24)
        canonical = operators.UltraTorchMatrixOwner("brain/count", packed, bias=bias)
        self.addCleanup(canonical.close)
        root = nn.Module()
        root.projection = operators.UltraPackedLinear(canonical)
        root.table = operators.UltraPackedEmbedding(canonical)
        root._ultra_native_owner_registry = (canonical,)
        count = brain_method("_packed_logical_parameter_count")
        self.assertEqual(count((root, root.table, root.projection)), 10)
        self.assertEqual(canonical.logical_ternary_parameter_count, 10)

    def test_actual_brain_stability_control_reaches_registered_ultra_authority(self):
        root, canonical = self.boundary()
        root.table = operators.UltraPackedEmbedding(canonical)
        brain = SimpleNamespace(_trainable_modules=lambda: (root,),
            config=SimpleNamespace(metaplasticity=True, slow_stability_strength=.025))
        configure = brain_method("_configure_packed_stability")
        with patch.object(canonical, "configure_packed_stability", wraps=canonical.configure_packed_stability) as setter:
            configure(brain)
        self.assertEqual(setter.call_count, 1)
        self.assertEqual(canonical.packed_stability_status()["effectiveStabilityStrength"], .1)
        brain.config.metaplasticity = False
        configure(brain)
        self.assertEqual(canonical.packed_stability_status()["effectiveStabilityStrength"], 0)

    def test_actual_brain_stability_control_keeps_the_ordinary_native_path(self):
        layer = native.PackedAdaptiveBitLinear(1, 1)
        root = nn.Sequential(layer)
        brain = SimpleNamespace(_trainable_modules=lambda: (root,),
            config=SimpleNamespace(metaplasticity=True, slow_stability_strength=.025))
        with patch.object(runtime, "ultra_native_owners", side_effect=AssertionError("ordinary Ultra scan")):
            brain_method("_configure_packed_stability")(brain)
        self.assertEqual(layer._packed_stability_strength, .1)

    def test_actual_brain_accounting_reports_ultra_byte_authorities_without_tensor_aliases(self):
        packed = connections.UltraConnectionMatrix.from_values(2, 3, [1] * 6, [26] * 6)
        packed = packed.with_parallel_contact(0, 0, sign=-1, strength=20)
        bias = connections.UltraConnectionMatrix.from_values(1, 2, [-1, 1], [17, 25])
        canonical = operators.UltraTorchMatrixOwner("brain/accounting", packed, bias=bias)
        self.addCleanup(canonical.close)
        root = nn.Module()
        root.projection = operators.UltraPackedLinear(canonical)
        root.table = operators.UltraPackedEmbedding(canonical)
        root._ultra_native_owner_registry = (canonical,)
        brain = SimpleNamespace(_trainable_modules=lambda: (root, root.table),
            memory=SimpleNamespace(synapses={}, neuron_vectors={}),
            _packed_logical_parameter_count=brain_method("_packed_logical_parameter_count"))
        result = brain_method("parameter_accounting")(brain)
        streams = tuple(getattr(matrix, name) for matrix in (packed, bias)
                        for name in ("signs", "strengths", "resistance"))
        streams += (packed.parallel.signs, packed.parallel.strengths, packed.parallel.resistance)
        self.assertEqual(result["totalNeuralParameters"], 9)
        self.assertEqual(result["floatingTrainableParameters"], 0)
        self.assertEqual(result["nativeRepeatedConnections"], 1)
        self.assertEqual(result["corePackedLearnedStateBytes"], sum(map(len, streams)))
        self.assertEqual(result["corePackedStructuralStateBytes"], 24)
        self.assertEqual(result["connectionStateBytes"], sum(len(getattr(matrix, name))
            for matrix in (packed, bias, packed.parallel) for name in ("strengths", "resistance")))
        self.assertEqual(result["ultraProjectionOwnerCount"], 1)
        self.assertEqual(result["ultraProjectionStrengthLevels"], 26)

    def test_actual_brain_accounting_keeps_ordinary_report_shape(self):
        root = nn.Identity()
        brain = SimpleNamespace(_trainable_modules=lambda: (root,),
            memory=SimpleNamespace(synapses={}, neuron_vectors={}),
            _packed_logical_parameter_count=brain_method("_packed_logical_parameter_count"))
        with patch.object(runtime, "ultra_native_owners", side_effect=AssertionError("ordinary Ultra scan")):
            result = brain_method("parameter_accounting")(brain)
        self.assertFalse(any("ultra" in key.lower() for key in result))
        self.assertEqual(result["totalNeuralParameters"], 0)
        self.assertEqual(result["packedByteAccountingScope"],
            "core-native-buffers-and-substrate-vector-payloads-excluding-graph-database-and-host-overhead")

    def test_tensor_projection_uses_explicit_tile_hook_even_for_the_whole_shape(self):
        calls = []
        resident = connections.UltraConnectionMatrix.from_values(1, 1, [1], [26])

        class TileAuthority(connections.UltraConnectionMatrix):
            def resident_tile(self, row, rows, column, columns):
                calls.append((row, rows, column, columns))
                return resident

        authority = TileAuthority.from_values(1, 1, [1], [26])
        canonical = operators.UltraTorchMatrixOwner("brain/tile-hook", authority)
        self.addCleanup(canonical.close)
        layer = operators.UltraPackedLinear(canonical).eval()
        with torch.no_grad():
            self.assertEqual(float(layer(torch.ones((1, 1)))), 26)
        self.assertEqual(calls, [(0, 1, 0, 1)])

    def test_tile_hook_cannot_return_a_paged_or_wrong_shape_native_argument(self):
        returned = []

        class InvalidTile(connections.UltraConnectionMatrix):
            def resident_tile(self, *_args):
                return returned[0]

        authority = InvalidTile.from_values(1, 1, [1])
        for tile in (authority, object(), connections.UltraConnectionMatrix.from_values(1, 2, [1, 1])):
            returned[:] = [tile]
            with self.assertRaises(ValueError):
                operators._matrix_tile(authority, 0, 1, 0, 1)

    def test_resident_codec_keeps_its_existing_whole_shape_fast_path(self):
        resident = connections.UltraConnectionMatrix.from_values(1, 1, [1])
        self.assertIs(operators._matrix_tile(resident, 0, 1, 0, 1), resident)

    def test_registry_domain_topology_revision_invalidates_native_signature(self):
        root, _canonical = self.boundary()
        domain = root._ultra_native_registry_domain = RegistryDomain()
        before = root._generation_signature(None)
        domain.mutation_revision += 1
        self.assertNotEqual(root._generation_signature(None), before)
        self.assertEqual(len(runtime.ultra_native_owners(root)), 1)

    def cortical_boundary(self):
        cortex = importlib.import_module(PACKAGE + ".ultra_torch_cortex")
        root, canonical = self.boundary()
        root.controls = cortex.UltraCorticalControlOwner("brain/cortex-controls", 1)
        self.addCleanup(root.controls.close)
        root.__dict__[runtime.CORTICAL_ATTRIBUTE] = (root.controls,)
        return root, canonical, root.controls

    def test_cortical_restore_invalidates_actual_decoder_cache_without_projection_update(self):
        root, canonical, control = self.cortical_boundary()
        before = root._generation_signature(None)
        projection_before = canonical.generation_signature()
        state = control.get_extra_state()
        control.set_extra_state(state)
        self.assertNotEqual(root._generation_signature(None), before)
        self.assertEqual(canonical.generation_signature(), projection_before)

    def test_cortical_signature_is_readable_during_frozen_control_phase(self):
        root, _canonical, control = self.cortical_boundary()
        before = root._generation_signature(None)
        with control._learned_phase():
            self.assertEqual(root._generation_signature(None), before)

    def test_cortical_missing_duplicate_foreign_or_empty_registry_cannot_hide_controls(self):
        root, _canonical, control = self.cortical_boundary()
        for value in (None, (), (object(),), (control, control)):
            root.__dict__[runtime.CORTICAL_ATTRIBUTE] = value
            with self.assertRaisesRegex(ValueError, "registry"):
                root._generation_signature(None)
        del root.__dict__[runtime.CORTICAL_ATTRIBUTE]
        with self.assertRaisesRegex(ValueError, "registry"):
            root._generation_signature(None)
        root.__dict__[runtime.CORTICAL_ATTRIBUTE] = (control,)

    def test_exact_recurrent_learned_update_invalidates_actual_decoder_cache(self):
        recurrence = importlib.import_module(PACKAGE + ".ultra_spiking")
        root, canonical = self.boundary()
        root.recurrence = recurrence.UltraSTDPSynapses(1, 1, owner_id="brain/recurrence", learning_rate=1)
        self.addCleanup(root.recurrence.close)
        root.__dict__[runtime.RECURRENCE_ATTRIBUTE] = (root.recurrence,)
        before = root._generation_signature(None)
        root.recurrence.step(torch.ones(1), torch.zeros(1))
        root.recurrence.step(torch.zeros(1), torch.ones(1))
        self.assertNotEqual(root._generation_signature(None), before)
        self.assertEqual(canonical.revision, 0)

    def test_different_learned_families_cannot_reuse_one_stable_identity(self):
        root, canonical, control = self.cortical_boundary()
        control.owner_id = canonical.owner_id
        with self.assertRaisesRegex(ValueError, "stable owner identity"):
            root._generation_signature(None)

    def test_plain_substrate_registry_is_not_silently_omitted_from_generation(self):
        root, _canonical = self.boundary()
        root._ultra_native_substrate_registry = (object(),)
        with self.assertRaisesRegex(ValueError, "substrate"):
            root._generation_signature(None)
        del root._ultra_native_substrate_registry
        root.memory = SimpleNamespace(_ultra_native_substrate=True)
        with self.assertRaisesRegex(ValueError, "substrate"):
            root._generation_signature(None)

    def test_closed_cortical_and_recurrent_owners_cannot_become_valid_cache_identity(self):
        root, _canonical, controls = self.cortical_boundary()
        controls.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            root._generation_signature(None)
        recurrence = importlib.import_module(PACKAGE + ".ultra_spiking")
        root, _canonical = self.boundary()
        root.recurrence = recurrence.UltraSTDPSynapses(1, 1, owner_id="brain/closed-recurrence")
        root.__dict__[runtime.RECURRENCE_ATTRIBUTE] = (root.recurrence,)
        root.recurrence.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            root._generation_signature(None)

    def test_runtime_audit_counts_compact_cortical_controls_without_float_master_false_positive(self):
        root, canonical, control = self.cortical_boundary()
        status = native.packed_runtime_status(root)
        self.assertTrue(status["complete"])
        self.assertEqual(status["canonicalPackedProjectionOwners"], 1)
        self.assertEqual(status["canonicalCorticalControlOwners"], 1)
        self.assertEqual(status["canonicalPackedOwners"], 2)
        self.assertEqual(status["packedCorticalControlBytes"], 84)
        self.assertEqual(status["corticalRemainderBytes"], 168)
        self.assertEqual(status["packedLearnedBytes"], canonical.matrix.packed_authoritative_bytes + 84)
        self.assertFalse(status["wholePayloadScanned"])
        self.assertFalse(status["fullBrainArchitectureVerified"])
        self.assertEqual(status["residentFloatMasterBlockers"], [])

    def test_runtime_audit_keeps_cortical_shadows_and_malformed_layout_visible(self):
        root, _canonical, control = self.cortical_boundary()
        control.float_shadow = torch.ones(2)
        self.assertFalse(native.packed_runtime_status(root)["complete"])
        del control.float_shadow
        control.codes["I"]["threshold"] = torch.ones(1)
        status = native.packed_runtime_status(root)
        self.assertFalse(status["complete"])
        self.assertTrue(any("compact-layout" in value for value in status["unsupportedPackedOwners"]))
        # Restore owned shape for deterministic lifetime cleanup.
        from array import array
        control.codes["I"]["threshold"] = array("b", [0])

    def test_runtime_audit_counts_real_recurrent_packed_layers_and_separate_activity(self):
        recurrence = importlib.import_module(PACKAGE + ".ultra_spiking")
        root, canonical = self.boundary()
        root.recurrence = recurrence.UltraSTDPSynapses(1, 1, owner_id="brain/recurrence", learning_rate=1)
        self.addCleanup(root.recurrence.close)
        root.__dict__[runtime.RECURRENCE_ATTRIBUTE] = (root.recurrence,)
        root.recurrence.step(torch.ones(1), torch.zeros(1))
        root.recurrence.step(torch.zeros(1), torch.ones(1))
        status = native.packed_runtime_status(root)
        self.assertTrue(status["complete"])
        expected = sum(block.matrix.packed_authoritative_bytes for block in root.recurrence._blocks.values())
        self.assertEqual(status["packedRecurrentLearnedBytes"], expected)
        self.assertEqual(status["packedLearnedBytes"], canonical.matrix.packed_authoritative_bytes + expected)
        self.assertEqual(status["canonicalRecurrentOwners"], 1)
        self.assertGreater(status["recurrentActivityControlBytes"], 0)
        root.recurrence.extra_weight = torch.ones(2)
        self.assertFalse(native.packed_runtime_status(root)["complete"])

    def test_actual_brain_accounting_deduplicates_cortical_codes_and_keeps_them_distinct_from_synapses(self):
        root, canonical, control = self.cortical_boundary()
        brain = SimpleNamespace(_trainable_modules=lambda: (root, root),
            memory=SimpleNamespace(synapses={}, neuron_vectors={}),
            _packed_logical_parameter_count=brain_method("_packed_logical_parameter_count"))
        result = brain_method("parameter_accounting")(brain)
        self.assertEqual(result["totalNeuralParameters"], canonical.logical_ternary_parameter_count)
        self.assertEqual(result["floatingTrainableParameters"], 0)
        self.assertEqual(result["ultraCorticalControlOwnerCount"], 1)
        self.assertEqual(result["ultraCorticalControlCodeCount"], 84)
        self.assertEqual(result["ultraCorticalControlCodeBytes"], 84)
        self.assertEqual(result["ultraCorticalControlRemainderBytes"], 168)
        self.assertEqual(result["ultraLearnedStateBytesIncludingNeuronControls"], result["packedLearnedStateBytes"] + 84)

    def test_actual_brain_accounting_reads_recurrent_bytes_without_legacy_tensor_adapter(self):
        recurrence = importlib.import_module(PACKAGE + ".ultra_spiking")
        root, canonical = self.boundary()
        root.recurrence = recurrence.UltraSTDPSynapses(1, 1, owner_id="brain/recurrence", learning_rate=1)
        self.addCleanup(root.recurrence.close)
        root.__dict__[runtime.RECURRENCE_ATTRIBUTE] = (root.recurrence,)
        root.recurrence.step(torch.ones(1), torch.zeros(1))
        root.recurrence.step(torch.zeros(1), torch.ones(1))
        brain = SimpleNamespace(_trainable_modules=lambda: (root, root.recurrence),
            memory=SimpleNamespace(synapses={}, neuron_vectors={}),
            _packed_logical_parameter_count=brain_method("_packed_logical_parameter_count"))
        root.recurrence.__dict__[runtime.RECURRENCE_ATTRIBUTE] = (root.recurrence,)
        with patch.object(root.recurrence, "authoritative_packed_tensors", side_effect=AssertionError("legacy getter forbidden")):
            result = brain_method("parameter_accounting")(brain)
        packed = sum(block.matrix.packed_authoritative_bytes for block in root.recurrence._blocks.values())
        self.assertEqual(result["corePackedLearnedStateBytes"], canonical.matrix.packed_authoritative_bytes + packed)
        self.assertEqual(result["totalNeuralParameters"], canonical.logical_ternary_parameter_count + root.recurrence.logical_ternary_parameter_count)
        self.assertEqual(result["ultraRecurrentOwnerCount"], 1)
        self.assertEqual(result["ultraRecurrentAllocatedLayers"], len(root.recurrence._blocks))
        self.assertEqual(result["ultraRecurrentActivityControlBytes"], sum(value.nbytes
            for block in root.recurrence._blocks.values() for value in block.controls.values()))

    def test_generation_revalidates_closure_after_a_growth_publication_race(self):
        root, canonical = self.boundary()
        domain = root._ultra_native_registry_domain = RegistryDomain()
        added = make_owner("brain/grown")
        self.addCleanup(added.close)
        original = runtime.ultra_native_owners
        calls = []

        def race_boundary(value):
            result = original(value)
            calls.append(len(result))
            if len(calls) == 1:
                root.extra = operators.UltraPackedLinear(added)
                root._ultra_native_owner_registry = (canonical, added)
                domain.mutation_revision += 1
            return result

        with patch.object(runtime, "ultra_native_owners", side_effect=race_boundary):
            signature = runtime.ultra_generation_signature(root)
        self.assertEqual(calls, [1, 2])
        self.assertEqual(len(signature[1]), 2)
        self.assertEqual(signature[0][-1], 1)

    def test_installed_domain_must_have_a_real_read_scope_and_valid_revision(self):
        root, _canonical = self.boundary()
        for domain in (None, object(), SimpleNamespace(registry_read=lambda: None)):
            root._ultra_native_registry_domain = domain
            with self.assertRaises((TypeError, ValueError)):
                root._generation_signature(None)
        domain = root._ultra_native_registry_domain = RegistryDomain()
        for revision in (-1, True, "0"):
            domain.mutation_revision = revision
            with self.assertRaises(ValueError):
                root._generation_signature(None)

    def test_actual_runtime_audit_counts_shared_byte_authority_and_views(self):
        root, canonical = self.boundary()
        root.table = operators.UltraPackedEmbedding(canonical)
        status = native.packed_runtime_status(root)
        self.assertTrue(status["complete"])
        self.assertEqual(status["formatVersion"], 2)
        self.assertEqual(status["canonicalPackedOwners"], 1)
        self.assertEqual(status["packedAuthoritativeLinearModules"], 1)
        self.assertEqual(status["packedAuthoritativeEmbeddingModules"], 1)
        self.assertEqual(status["connectionStrengthLevels"], 26)
        self.assertEqual(status["packedLearnedBytes"], canonical.matrix.packed_authoritative_bytes)
        self.assertFalse(status["fullBrainArchitectureVerified"])
        self.assertFalse(status["wholePayloadScanned"])

    def test_runtime_audit_does_not_hide_a_float_master_or_integer_unpacked_copy(self):
        root, canonical = self.boundary()
        canonical.accidental_master = torch.ones((2, 2))
        status = native.packed_runtime_status(root)
        self.assertFalse(status["complete"])
        self.assertTrue(any("accidental_master" in value for value in status["residentFloatMasterBlockers"]))
        del canonical.accidental_master
        canonical.accidental_levels = torch.ones((2, 2), dtype=torch.int8)
        status = native.packed_runtime_status(root)
        self.assertFalse(status["complete"])
        self.assertTrue(any("accidental_levels" in value for value in status["unsupportedPackedOwners"]))

    def test_runtime_audit_rejects_mixed_legacy_and_dense_learned_paths(self):
        root, _canonical = self.boundary()
        root.legacy = native.PackedAdaptiveBitLinear(1, 1)
        status = native.packed_runtime_status(root)
        self.assertFalse(status["complete"])
        self.assertTrue(any("legacy" in value for value in status["unsupportedPackedOwners"]))
        with self.assertRaisesRegex(RuntimeError, "legacy"):
            native.require_packed_runtime_complete(root)
        del root.legacy
        root.dense = nn.Linear(1, 1)
        root.dense.requires_grad_(False)
        status = native.packed_runtime_status(root)
        self.assertFalse(status["complete"])
        self.assertEqual(status["denseLinearBlockers"], ["dense"])
        self.assertTrue(status["floatingLearnedParameterBlockers"])

    def test_runtime_audit_rejects_unknown_ultra_projection_view_subclasses(self):
        root, canonical = self.boundary()

        class UnknownProjection(operators.UltraPackedLinear):
            pass

        root.projection = UnknownProjection(canonical)
        status = native.packed_runtime_status(root)
        self.assertFalse(status["complete"])
        self.assertTrue(any("unsupported-view-subclass" in item for item in status["unsupportedPackedOwners"]))

    def test_runtime_audit_does_not_exempt_unregistered_floating_gradient_buffers(self):
        root, _canonical = self.boundary()
        root.accidental_trainable = torch.ones((2, 2), requires_grad=True)
        status = native.packed_runtime_status(root)
        self.assertFalse(status["complete"])
        self.assertTrue(any("accidental_trainable" in value for value in status["residentFloatMasterBlockers"]))

    def test_unregistered_byte_authority_cannot_pass_as_zero_legacy_owners(self):
        canonical = make_owner()
        self.addCleanup(canonical.close)
        root = nn.Sequential(operators.UltraPackedLinear(canonical))
        with self.assertRaisesRegex(ValueError, "explicit complete owner registry"):
            native.packed_runtime_status(root)

    def test_runtime_audit_keeps_ordinary_native_report_shape_and_encoding(self):
        root = nn.Sequential(native.PackedAdaptiveBitLinear(1, 1))
        with patch.object(runtime, "ultra_native_runtime_audit", side_effect=AssertionError("ordinary Ultra audit")):
            status = native.packed_runtime_status(root)
        self.assertTrue(status["complete"])
        self.assertEqual(status["formatVersion"], 1)
        self.assertEqual(status["activationFormat"], "signed-int8-dynamic-scale")
        self.assertEqual(status["packedAuthoritativeLinearModules"], 1)
        self.assertNotIn("canonicalPackedOwners", status)


if __name__ == "__main__":
    unittest.main()
