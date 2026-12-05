"""Tiny real learned authorities and exact brain methods; no brain constructor."""
from __future__ import annotations

import ast
import copy
import importlib
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn

from test_ultra_native_checkpoint import Ledger, U, K, T, PACKAGE

F = importlib.import_module(PACKAGE + ".ultra_native_fingerprint")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
S = importlib.import_module(PACKAGE + ".sparse_router_state")
N = importlib.import_module(PACKAGE + ".persistence")
X = importlib.import_module(PACKAGE + ".ultra_torch_cortex")
M = importlib.import_module(PACKAGE + ".ultra_substrate")


def method(name):
    path = Path(__file__).resolve().parents[2] / "engine/omni_core/brain.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
    node = copy.deepcopy(next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name))
    node.decorator_list = []
    source = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), node], type_ignores=[]))
    namespace = {"__name__": PACKAGE + ".fingerprint_brain_method", "__package__": PACKAGE,
        "torch": torch, "tensor_checksum": N.tensor_checksum, "canonical_module_walk": S.canonical_module_walk}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace[name]


class BrainBoundary:
    _learned_parameter_tensors = staticmethod(method("_learned_parameter_tensors"))
    _module_parameter_checksum = method("_module_parameter_checksum")
    parameter_checksum = method("parameter_checksum")
    _slow_parameter_checksum = method("_slow_parameter_checksum")
    _cortical_parameter_checksum = method("_cortical_parameter_checksum")
    _modality_parameter_checksum = method("_modality_parameter_checksum")
    _imagination_selector_checksum = method("_imagination_selector_checksum")

    def __init__(self, root): self.root = self.modalities = root
    def _trainable_modules(self): return (self.root,)
    def _slow_transaction_modules(self): return {"root": self.root}
    def _reserve_core_diagnostic_state(self, _bytes): pass


class FingerprintCases(unittest.TestCase):
    def test_origin_receipt_reads_packed26_core_without_legacy_tensor_adapter(self):
        brain_module = importlib.import_module(PACKAGE + ".brain")
        brain = object.__new__(brain_module.AdaptiveBrain)
        brain._reserve_core_diagnostic_state = lambda _size: None
        names = ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")
        for name in names:
            root, _owner = self.fixture(name="projection:" + name)
            setattr(brain, name, root)
        router, _owner, recurrent = self.recurrent_fixture()
        brain.router = router
        with patch.object(type(recurrent), "authoritative_packed_tensors",
                          side_effect=AssertionError("legacy16 tensor adapter forbidden")):
            before = brain._native_core_parameter_checksums()
            self.assertEqual(set(before), {name + ".native_learned_state" for name in names})
            with patch.object(brain, "_module_parameter_checksum", side_effect=AssertionError("inventory must not rehash")):
                self.assertEqual(brain._native_core_parameter_names(), set(before))
            recurrent.step(torch.tensor([1.0, 0]), torch.zeros(2))
            recurrent.step(torch.zeros(2), torch.tensor([0.0, 1]))
            after = brain._native_core_parameter_checksums()
        self.assertNotEqual(before["router.native_learned_state"], after["router.native_learned_state"])
        self.assertEqual({name for name in before if before[name] != after[name]},
                         {"router.native_learned_state"})

    def test_origin_receipt_preserves_existing_basic_standard_and_mini_checksums(self):
        brain_module = importlib.import_module(PACKAGE + ".brain")
        brain = object.__new__(brain_module.AdaptiveBrain)
        parameter = torch.tensor([1, 2, 3], dtype=torch.uint8)
        brain._named_native_core_tensors = lambda: {"decoder.packed_synapses": parameter}
        for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"):
            setattr(brain, name, nn.Module())
        for tier in ("basic", "personal"):
            brain.config = types.SimpleNamespace(hardware_tier=tier)
            self.assertEqual(brain._native_core_parameter_checksums(),
                             {"decoder.packed_synapses": N.tensor_checksum([parameter])})
            with patch.object(brain_module, "tensor_checksum", side_effect=AssertionError("inventory must not rehash")):
                self.assertEqual(brain._native_core_parameter_names(), {"decoder.packed_synapses"})
        brain._mini_native_host = object()
        checkpoint = importlib.import_module(PACKAGE + ".mini_application_checkpoint")
        with patch.object(checkpoint, "mini_core_stream_checksums", return_value={"decoder.native": "stream-digest"}):
            self.assertEqual(brain._native_core_parameter_checksums(), {"decoder.native": "stream-digest"})

    def test_origin_sparse_recurrent_count_includes_ultra_and_standard_allocations_once(self):
        brain_module = importlib.import_module(PACKAGE + ".brain")
        spiking = importlib.import_module(PACKAGE + ".spiking")
        root, _owner, ultra = self.recurrent_fixture()
        standard = spiking.STDPSynapses(2, 2, learning_rate=1)
        root.standard = standard
        brain = object.__new__(brain_module.AdaptiveBrain)
        brain._trainable_modules = lambda: (root, root)
        self.assertEqual(brain._origin_sparse_recurrent_parameter_count(), 0)
        for recurrence in (ultra, standard):
            recurrence.step(torch.tensor([1.0, 0]), torch.zeros(2))
            recurrence.step(torch.zeros(2), torch.tensor([0.0, 1]))
        self.assertEqual(brain._origin_sparse_recurrent_parameter_count(), 8)

    def test_actual_whole_brain_aggregate_includes_plain_memory_only_for_ultra(self):
        brain_module = importlib.import_module(PACKAGE + ".brain")
        root, _owner = self.fixture()
        memory = self.memory_fixture()
        brain = object.__new__(brain_module.AdaptiveBrain)
        brain.config = types.SimpleNamespace(hardware_tier="ultra-workstation")
        brain.memory = memory
        brain._trainable_modules = lambda: (root,)
        brain._reserve_core_diagnostic_state = lambda _size: None
        expected = F.ultra_native_checksum((root, memory))
        self.assertEqual(brain.parameter_checksum(), expected)
        identifier = next(iter(memory.neuron_vectors))
        memory.neuron_vectors[identifier] = -memory.neuron_vectors[identifier]
        self.assertNotEqual(brain.parameter_checksum(), expected)
        brain.config.hardware_tier = "workstation"
        self.assertEqual(brain.parameter_checksum(), F.ultra_native_checksum((root,)))

    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-learned-checksum-")
        self.addCleanup(self.temp.cleanup)
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(Path(self.temp.name).resolve() / "pages", "brain:fingerprint",
            page_bytes=32, cache_bytes=96, resources=self.ledger.hooks())
        self.owners, self.recurrences, self.regions, self.controls, self.memories = [], [], [], [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.reserve_callback = self.ledger.release_callback = None
        self.ledger.fail_label = None; self.ledger.fail_releases.clear()
        for memory in self.memories: memory.retry_cleanup(); memory.close()
        for region in self.regions: region.close()
        for control in self.controls: control.close()
        for recurrence in self.recurrences: recurrence.close()
        for owner in self.owners: owner.close()
        self.pool.retry_cleanup(); self.pool.close()
        self.assertEqual(self.ledger.held, {})

    def fixture(self, *, paged=False, name="projection:a"):
        matrix = K.UltraConnectionMatrix.from_values(2, 3, [1, -1, 0, 1, 1, -1], [2, 3, 4, 5, 6, 7])
        matrix = matrix.with_parallel_contacts((K.UltraContact(1, 1, 1, 13, 2), K.UltraContact(1, 1, -1, 7)))
        matrix = matrix.without_parallel_contact(0)
        bias = K.UltraConnectionMatrix.from_values(1, 2, [1, -1], [3, 4])
        if paged:
            matrix = P.UltraPagedConnectionMatrix.from_resident(self.pool, matrix)
            bias = P.UltraPagedConnectionMatrix.from_resident(self.pool, bias)
        owner = U.UltraTorchMatrixOwner(name, matrix, bias=bias, learning_rate=1,
            resources=self.ledger.hooks(), paged_state_pool=self.pool if paged else None)
        self.owners.append(owner)
        if paged: matrix.close(); bias.close()
        root = nn.Module()
        root.linear = U.UltraPackedLinear(owner)
        root.alias = root.linear
        root.imagination_selector = root.linear
        root.__dict__[F.REGISTRY_ATTRIBUTE] = (owner,)
        root.linear.__dict__[F.REGISTRY_ATTRIBUTE] = (owner,)
        return root, owner

    def recurrent_fixture(self, *, paged=False):
        module = importlib.import_module(PACKAGE + ".ultra_spiking")
        root, owner = self.fixture(paged=paged, name="projection:" + str(len(self.owners)))
        recurrent = module.UltraSTDPSynapses(2, 2, owner_id="recurrent:" + str(len(self.recurrences)),
            resources=self.ledger.hooks(), pool=self.pool if paged else None, learning_rate=1,
            tile_bytes=8192)
        self.recurrences.append(recurrent)
        root.recurrence = recurrent
        root.recurrence_alias = recurrent
        root.__dict__[F.RECURRENCE_REGISTRY] = (recurrent,)
        return root, owner, recurrent

    def cortical_fixture(self, *, paged=False, name="cortex:fixture"):
        projections = {}
        for source in X.CORTICAL_ROLES:
            for target in X.CORTICAL_ROLES:
                matrix = K.UltraConnectionMatrix.from_values(1, 1, [1], [5])
                if paged: matrix = P.UltraPagedConnectionMatrix.from_resident(self.pool, matrix)
                owner = U.UltraTorchMatrixOwner(name + ":" + source + ">" + target,
                    matrix, scale=.15, learning_rate=1, resources=self.ledger.hooks(),
                    paged_state_pool=self.pool if paged else None)
                self.owners.append(owner)
                if paged: matrix.close()
                projections[source, target] = owner
        region = X.UltraTorchCorticalRegion(name, projections, seed=7,
            resources=self.ledger.hooks(), control_learning_rate=1)
        self.regions.append(region)
        return region

    def memory_fixture(self, name="memory:fixture"):
        memory = M.UltraNeuralSubstrate(16, 19, owner_id=name, resources=self.ledger.hooks())
        self.memories.append(memory)
        memory.learn("small circuit connects the blue signal")
        return memory

    def test_substrate_parameter_digest_changes_for_learning_not_transient_activity(self):
        memory = self.memory_fixture()
        original = F.ultra_native_checksum((memory,), chunk_bytes=17)
        with patch.object(memory, "iter_learned_chunks", side_effect=AssertionError("full-state stream forbidden")):
            for record in memory.synapses.values():
                record.update(uses=record["uses"] + 3, eligibility=.4, stability=.8, plasticity=.7, last_updated_at=99.)
            for record in memory.neurons.values(): record.update(activation=.9, uncertainty=.1, last_activated_at=99.)
            for record in memory.assemblies: record.update(source="different", rehearsals=99, created_at=123)
            self.assertEqual(F.ultra_native_checksum((memory,), chunk_bytes=3), original)
        memory.learn("small circuit connects the blue signal")
        self.assertNotEqual(F.ultra_native_checksum((memory,)), original)
        with self.assertRaises(F.UltraFingerprintError): F.ultra_projection_checksum((memory,))

    def test_substrate_aliases_and_standalone_scope_join_one_real_registered_closure(self):
        root, _owner = self.fixture()
        root.memory = self.memory_fixture()
        root.memory_alias = root.memory
        root.__dict__[F.SUBSTRATE_REGISTRY] = (root.memory,)
        value = F.ultra_native_checksum((root,))
        self.assertEqual(F.ultra_native_checksum((root, root.memory, root)), value)
        self.assertEqual(BrainBoundary(root).parameter_checksum(), value)
        del root.__dict__[F.SUBSTRATE_REGISTRY]
        with self.assertRaisesRegex(F.UltraFingerprintError, "registry"):
            F.ultra_native_checksum((root,))
        root.__dict__[F.SUBSTRATE_REGISTRY] = (root.memory,)

    def test_every_substrate_is_fenced_before_collective_checksum_admission(self):
        first = self.memory_fixture("memory:first")
        second = self.memory_fixture("memory:second")
        attempts = []
        def callback(_amount, label):
            if "learned checksum" not in label: return
            for memory in (first, second):
                try: memory.learn("must not enter canonical memory inside admission")
                except RuntimeError: attempts.append(memory.owner_id)
                else: self.fail("collective admission reentered a different substrate")
        self.ledger.reserve_callback = callback
        F.ultra_native_checksum((first, second), chunk_bytes=7)
        self.ledger.reserve_callback = None
        self.assertEqual(attempts, [first.owner_id, second.owner_id])
        self.assertFalse(first._busy or second._busy)

    def test_substrate_raw_topology_change_during_observation_is_detected(self):
        memory = self.memory_fixture()
        record = memory.assemblies[0]
        original = record["neuron_ids"]
        changed = []
        def callback(_size):
            if not changed:
                changed.append(True)
                dict.__setitem__(record, "neuron_ids", ("raw unsupported replacement",))
        try:
            with self.assertRaises((RuntimeError, F.UltraFingerprintError)):
                F.ultra_native_checksum((memory,), on_chunk=callback)
        finally:
            dict.__setitem__(record, "neuron_ids", original)
        self.assertFalse(memory._busy)

    def test_substrate_failed_scratch_retirement_retains_read_only_retry_receipt(self):
        memory = self.memory_fixture()
        original = F.ultra_native_checksum((memory,))
        def fail(token):
            if "learned checksum" in self.ledger.held[token][1]:
                self.ledger.fail_releases.add(token)
                self.ledger.release_callback = None
        self.ledger.release_callback = fail
        with self.assertRaises(M.UltraSubstrateCleanupError) as raised:
            F.ultra_native_checksum((memory,))
        self.assertTrue(raised.exception.checksum_ready)
        self.assertEqual(raised.exception.checksum, original)
        self.assertIs(raised.exception.retirement_owner, memory)
        self.assertFalse(raised.exception.committed)
        self.ledger.fail_releases.clear()
        memory.retry_cleanup()
        self.assertEqual(F.ultra_native_checksum((memory,)), original)

    def test_missing_foreign_duplicate_or_empty_substrate_registry_is_not_ignored(self):
        root, _owner = self.fixture()
        root.memory = self.memory_fixture()
        for value in (None, (), (object(),), (root.memory, root.memory)):
            root.__dict__[F.SUBSTRATE_REGISTRY] = value
            with self.assertRaisesRegex(F.UltraFingerprintError, "registry"):
                F.ultra_native_checksum((root,))
        root.__dict__[F.SUBSTRATE_REGISTRY] = (root.memory,)

    def test_complete_mixed_cortical_recurrent_substrate_digest_reads_all_families(self):
        root, _owner, _recurrence = self.recurrent_fixture()
        root.region = self.cortical_fixture()
        root.__dict__[F.REGISTRY_ATTRIBUTE] = (*root.__dict__[F.REGISTRY_ATTRIBUTE], *root.region.projection_owners)
        root.__dict__[F.CORTICAL_REGISTRY] = (root.region.control_owner,)
        root.memory = self.memory_fixture()
        root.__dict__[F.SUBSTRATE_REGISTRY] = (root.memory,)
        calls = []
        value = F.ultra_native_checksum((root,), chunk_bytes=5, on_chunk=calls.append)
        self.assertEqual(BrainBoundary(root).parameter_checksum(), value)
        self.assertLessEqual(max(calls), 5)
        root.memory.learn("small circuit connects the blue signal")
        self.assertNotEqual(F.ultra_native_checksum((root,)), value)

    def test_cortical_codes_are_learned_bytes_not_zero_tensor_checksum(self):
        region = self.cortical_fixture()
        controls = region.control_owner
        original = F.ultra_native_checksum((region,))
        self.assertEqual(BrainBoundary(region).parameter_checksum(), original)
        controls.remainders["I"]["threshold"][0] = 12
        controls.revision += 1
        controls.learning_rate = .3
        self.assertEqual(F.ultra_native_checksum((region,)), original)
        value = controls.get_extra_state()
        code = controls.codes["I"]["threshold"][0]
        value["codes"]["I"]["threshold"] = bytes([0 if code else 1])
        controls.set_extra_state(value)
        self.assertNotEqual(F.ultra_native_checksum((region,)), original)
        with self.assertRaises(F.UltraFingerprintError): F.ultra_projection_checksum((region,))

    def test_actual_cortical_learning_changes_digest_but_readonly_activity_does_not(self):
        region = self.cortical_fixture()
        original = F.ultra_native_checksum((region,))
        with torch.no_grad():
            trajectory = region.sequence(torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64))
        trajectory.close()
        self.assertEqual(F.ultra_native_checksum((region,)), original)
        with region.learning_wave() as wave:
            trajectory = region.sequence(torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64), learning=wave)
            (trajectory.output.sum() * 10000).backward()
        trajectory.close()
        self.assertNotEqual(F.ultra_native_checksum((region,)), original)

    def test_cortical_resident_paged_and_shared_aliases_keep_exact_learned_identity(self):
        resident = self.cortical_fixture(name="cortex:first")
        paged = self.cortical_fixture(name="cortex:other", paged=True)
        original = F.ultra_native_checksum((resident,))
        self.assertEqual(F.ultra_native_checksum((paged,)), original)
        self.assertEqual(F.ultra_native_checksum((resident, resident)), original)

    def test_cortical_only_module_owns_and_retries_its_checksum_scratch(self):
        control = X.UltraCorticalControlOwner("control:standalone", 1, seed=7, resources=self.ledger.hooks())
        self.controls.append(control)
        control.__dict__[F.CORTICAL_REGISTRY] = (control,)
        original = F.ultra_native_checksum((control,), chunk_bytes=1)
        self.assertEqual(BrainBoundary(control).parameter_checksum(), original)
        def fail(token):
            if "learned checksum" in self.ledger.held[token][1]:
                self.ledger.fail_releases.add(token)
                self.ledger.release_callback = None
        self.ledger.release_callback = fail
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            F.ultra_native_checksum((control,))
        self.assertTrue(raised.exception.checksum_ready)
        self.assertEqual(raised.exception.checksum, original)
        self.assertIs(raised.exception.retirement_owner, control)
        self.assertFalse(raised.exception.committed)
        self.ledger.fail_releases.clear()
        control.retry_cleanup()
        self.assertEqual(control.pending_retirements, 0)

    def test_recurrent_only_registered_tree_hashes_and_does_not_need_dummy_projection(self):
        root, _owner, recurrent = self.recurrent_fixture()
        recurrent.__dict__[F.RECURRENCE_REGISTRY] = (recurrent,)
        value = F.ultra_native_checksum((recurrent,))
        self.assertEqual(len(value), 64)
        self.assertEqual(BrainBoundary(recurrent).parameter_checksum(), value)

    def test_cortical_collective_fences_callbacks_and_detects_raw_code_and_remainder_writes(self):
        region = self.cortical_fixture()
        control = region.control_owner
        attempted = []
        def callback(_size):
            if attempted: return
            try: control.set_extra_state(control.get_extra_state())
            except RuntimeError: attempted.append(True)
            else: self.fail("checksum callback reentered compact cortical restore")
        F.ultra_native_checksum((region,), chunk_bytes=3, on_chunk=callback)
        self.assertTrue(attempted)
        for field in ("codes", "remainders"):
            changed = []
            def raw(_size):
                if not changed:
                    changed.append(True)
                    vector = getattr(control, field)["I"]["threshold"]
                    vector[0] = 0 if vector[0] else 1
            with self.assertRaisesRegex(F.UltraFingerprintError, "changed"):
                F.ultra_native_checksum((region,), on_chunk=raw)

    def test_cortical_admission_callback_is_fenced_before_any_resource_calls(self):
        region = self.cortical_fixture()
        attempted = []
        def reserve(_size, label):
            if "learned checksum" not in label: return
            try: region.control_owner.close()
            except RuntimeError: attempted.append(True)
            else: self.fail("checksum admission closed canonical controls")
        self.ledger.reserve_callback = reserve
        F.ultra_native_checksum((region,))
        self.assertTrue(attempted)
        self.ledger.reserve_callback = None
        def raw_reserve(_size, label):
            if "learned checksum" in label:
                values = region.control_owner.codes["I"]["threshold"]
                values[0] = 0 if values[0] else 1
        self.ledger.reserve_callback = raw_reserve
        with self.assertRaisesRegex(F.UltraFingerprintError, "changed during admission"):
            F.ultra_native_checksum((region,))
        self.ledger.reserve_callback = None

    def test_cortical_missing_foreign_or_malformed_registry_never_omits_codes(self):
        region = self.cortical_fixture()
        for value in (None, (), (object(),), (region.control_owner, region.control_owner)):
            region.__dict__[F.CORTICAL_REGISTRY] = value
            with self.assertRaisesRegex(F.UltraFingerprintError, "registry"):
                F.ultra_native_checksum((region,))
        del region.__dict__[F.CORTICAL_REGISTRY]
        with self.assertRaisesRegex(F.UltraFingerprintError, "registry"):
            F.ultra_native_checksum((region,))
        region.__dict__[F.CORTICAL_REGISTRY] = (region.control_owner,)

    def test_cortical_checksum_never_materializes_snapshot_or_exceeds_callback_chunk(self):
        region = self.cortical_fixture(paged=True)
        calls = []
        with patch.object(X.UltraCorticalControlOwner, "get_extra_state", side_effect=AssertionError("state copy forbidden")), \
                patch.object(P.UltraPagedConnectionMatrix, "resident_tile", side_effect=AssertionError("decode forbidden")):
            F.ultra_native_checksum((region,), chunk_bytes=3, on_chunk=calls.append)
        self.assertTrue(calls)
        self.assertLessEqual(max(calls), 3)

    def test_actual_recurrent_learning_is_hashed_but_transient_traces_are_not(self):
        root, _owner, recurrent = self.recurrent_fixture()
        before = F.ultra_native_checksum((root,))
        with self.assertRaises(F.UltraFingerprintError): F.ultra_projection_checksum((root,))
        recurrent.step(torch.tensor([1.0, 0]), torch.zeros(2))
        self.assertEqual(F.ultra_native_checksum((root,)), before)
        recurrent.step(torch.zeros(2), torch.tensor([0.0, 1]))
        learned = F.ultra_native_checksum((root,))
        self.assertNotEqual(learned, before)
        recurrent.pre_trace.add_(0.25)
        self.assertEqual(F.ultra_native_checksum((root,)), learned)
        self.assertEqual(BrainBoundary(root).parameter_checksum(), learned)

    def test_same_actual_learned_recurrence_has_equal_resident_and_paged_digest(self):
        resident, _owner, recurrence = self.recurrent_fixture()
        paged, _paged_owner, paged_recurrence = self.recurrent_fixture(paged=True)
        for current in (recurrence, paged_recurrence):
            current.step(torch.tensor([1.0, 0]), torch.zeros(2))
            current.step(torch.zeros(2), torch.tensor([0.0, 1]))
        self.assertEqual(F.ultra_native_checksum((resident,)), F.ultra_native_checksum((paged,)))

    def test_collective_recurrent_read_blocks_callbacks_and_detects_raw_activity_writes(self):
        root, _owner, recurrent = self.recurrent_fixture()
        attempted = []
        def callback(_size):
            if attempted: return
            try: recurrent.step(torch.zeros(2), torch.zeros(2))
            except RuntimeError: attempted.append(True)
            else: self.fail("checksum callback reentered recurrent learning")
        F.ultra_native_checksum((root,), on_chunk=callback)
        self.assertTrue(attempted)
        changed = False
        def raw(_size):
            nonlocal changed
            if not changed:
                changed = True
                recurrent.pre_trace.add_(0.25)
        with self.assertRaisesRegex(F.UltraFingerprintError, "changed"):
            F.ultra_native_checksum((root,), on_chunk=raw)

    def test_missing_or_foreign_recurrent_registry_cannot_omit_learned_connections(self):
        root, _owner, recurrent = self.recurrent_fixture()
        del root.__dict__[F.RECURRENCE_REGISTRY]
        with self.assertRaisesRegex(F.UltraFingerprintError, "registry"):
            F.ultra_native_checksum((root,))
        root.__dict__[F.RECURRENCE_REGISTRY] = (object(),)
        with self.assertRaisesRegex(F.UltraFingerprintError, "registry"):
            F.ultra_native_checksum((root,))

    def test_resident_paged_aliases_and_private_names_have_identical_learned_digest(self):
        resident, _ = self.fixture()
        paged, _ = self.fixture(paged=True, name="unrelated-private-namespace")
        value = F.ultra_projection_checksum((resident,))
        self.assertEqual(len(value), 64)
        self.assertEqual(value, F.ultra_projection_checksum((paged,)))
        self.assertEqual(value, F.ultra_projection_checksum((resident, resident)))

    def test_actual_parameter_change_changes_checksum_but_activity_and_revision_do_not(self):
        root, owner = self.fixture()
        before = F.ultra_projection_checksum((root,))
        owner._eligibility[0] = 12
        owner._pending_stability_events += 1
        owner.revision += 1
        self.assertEqual(F.ultra_projection_checksum((root,)), before)
        owner.learn_from_gradient(torch.tensor([[1.0, -1.0, 0.5]]), torch.tensor([[-2.0, 2.0]]), use_bias=True)
        self.assertNotEqual(F.ultra_projection_checksum((root,)), before)

    def test_actual_brain_checksum_helpers_dispatch_real_bytes_not_empty_tensor_list(self):
        root, owner = self.fixture()
        brain = BrainBoundary(root)
        expected = F.ultra_native_checksum((root,))
        with patch.object(brain, "_learned_parameter_tensors", side_effect=AssertionError("empty legacy route forbidden")):
            self.assertEqual(brain.parameter_checksum(), expected)
            self.assertEqual(brain._slow_parameter_checksum(), expected)
            self.assertEqual(brain._cortical_parameter_checksum(), expected)
            self.assertEqual(brain._modality_parameter_checksum(), expected)
            self.assertEqual(brain._imagination_selector_checksum(), expected)
            owner.learn_from_gradient(torch.tensor([[1.0, -1.0, 0.5]]), torch.tensor([[-2.0, 2.0]]))
            self.assertNotEqual(brain.parameter_checksum(), expected)

    def test_ordinary_method_keeps_exact_existing_tensor_digest(self):
        root = nn.Module()
        root.linear = nn.Linear(2, 1)
        root.imagination_selector = root.linear
        brain = BrainBoundary(root)
        expected = N.tensor_checksum(brain._learned_parameter_tensors((root,)))
        with patch.object(F, "ultra_projection_checksum", side_effect=AssertionError("ordinary path imported Ultra")):
            self.assertEqual(brain.parameter_checksum(), expected)
            self.assertEqual(brain._slow_parameter_checksum(), expected)
            self.assertEqual(brain._cortical_parameter_checksum(), expected)
            self.assertEqual(brain._modality_parameter_checksum(), expected)
            self.assertEqual(brain._imagination_selector_checksum(), expected)

    def test_unregistered_byte_tree_cannot_fall_back_to_empty_tensor_digest(self):
        root, _owner = self.fixture()
        del root.__dict__[F.REGISTRY_ATTRIBUTE]
        with self.assertRaisesRegex(ValueError, "byte"):
            BrainBoundary(root).parameter_checksum()

    def test_paged_hash_streams_bounded_bytes_without_matrix_snapshot_or_materialization(self):
        root, owner = self.fixture(paged=True)
        calls = []
        rng = torch.get_rng_state().clone()
        with patch.object(P.UltraPagedConnectionMatrix, "snapshot", side_effect=AssertionError("snapshot copy forbidden")), \
                patch.object(P.UltraPagedConnectionMatrix, "resident_tile", side_effect=AssertionError("weight decode forbidden")):
            F.ultra_projection_checksum((root,), chunk_bytes=3, on_chunk=calls.append)
        self.assertTrue(calls)
        self.assertLessEqual(max(calls), 3)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_callbacks_cannot_reenter_neural_mutation_and_raw_module_change_is_detected(self):
        root, owner = self.fixture()
        attempted = []
        def callback(_size):
            if attempted: return
            try: owner.configure_packed_stability(enabled=True, strength=1)
            except RuntimeError: attempted.append(True)
            else: self.fail("diagnostic callback mutated the canonical owner")
        F.ultra_projection_checksum((root,), on_chunk=callback)
        self.assertTrue(attempted)
        changed = False
        def raw_change(_size):
            nonlocal changed
            if not changed:
                changed = True
                root.extra = nn.Identity()
        with self.assertRaisesRegex(F.UltraFingerprintError, "changed"):
            F.ultra_projection_checksum((root,), on_chunk=raw_change)

    def test_foreign_incomplete_mixed_and_other_learned_closures_never_hash_empty(self):
        for mutate in (lambda root: root.__dict__.update(_ultra_native_owner_registry=None),
                lambda root: setattr(root, "dense", nn.Linear(1, 1)),
                lambda root: root.__dict__.update(_ultra_native_recurrence_registry=(object(),)),
                lambda root: setattr(root.linear.owner, "float_shadow", torch.ones(1)),
                lambda root: setattr(root, "raw_master", torch.ones(1, requires_grad=True))):
            root, _ = self.fixture(name="projection:" + str(len(self.owners)))
            mutate(root)
            with self.assertRaises(F.UltraFingerprintError): F.ultra_projection_checksum((root,))

    def test_admission_and_postread_release_failure_retain_retry_owner(self):
        root, owner = self.fixture()
        self.ledger.fail_label = "learned checksum"
        with self.assertRaises(MemoryError): F.ultra_projection_checksum((root,))
        self.ledger.fail_label = None
        def fail(token):
            if "learned checksum" in self.ledger.held[token][1]:
                self.ledger.fail_releases.add(token)
                self.ledger.release_callback = None
        self.ledger.release_callback = fail
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            F.ultra_projection_checksum((root,))
        self.assertTrue(raised.exception.checksum_ready)
        self.assertEqual(len(raised.exception.checksum), 64)
        self.assertFalse(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, owner)
        self.ledger.fail_releases.clear()
        owner.retry_retired_leases()
        self.assertEqual(owner.pending_retirements, 0)


if __name__ == "__main__": unittest.main()
