"""Tiny actual router/projection/STDP checkpoints, never a complete brain."""
from __future__ import annotations

from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
import struct
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_joint_neural_fixture"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
N = importlib.import_module(PACKAGE + ".ultra_native_neural_state")
B = importlib.import_module(PACKAGE + ".ultra_native_construction")
S = importlib.import_module(PACKAGE + ".spiking")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
STORE = importlib.import_module(PACKAGE + ".ultra_state_store")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
O = importlib.import_module(PACKAGE + ".optimizers")
G = importlib.import_module(PACKAGE + ".ultra_native_cortical_learning")
M = importlib.import_module(PACKAGE + ".model")


class Ledger:
    def __init__(self):
        self.held, self.number, self.callback, self.deny, self.fail_release = {}, 0, None, None, None
    def reserve(self, size, label):
        if self.callback is not None: self.callback(size, label)
        if self.deny is not None and self.deny in label: raise MemoryError("fixture refused joint admission")
        self.number += 1; self.held[self.number] = size, label; return self.number
    def release(self, token):
        if token not in self.held: raise AssertionError("joint charge released twice")
        if self.fail_release is not None and self.fail_release in self.held[token][1]:
            self.fail_release = None; raise RuntimeError("fixture failure-atomic release refusal")
        del self.held[token]
    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


def plain(value):
    if type(value) is STORE.VerifiedBlob: return b"".join(value.iter_chunks())
    if type(value) is dict: return {key: plain(item) for key, item in value.items()}
    if type(value) is tuple: return tuple(plain(item) for item in value)
    if type(value) is list: return [plain(item) for item in value]
    return value


class JointNeuralCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ultra-joint-components-")
        self.directory = Path(self.temp.name).resolve()
        self.ledger, self.backends, self.results, self.pools, self.adapters, self.stores = Ledger(), [], [], [], [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.callback = self.ledger.deny = self.ledger.fail_release = None
        for adapter in reversed(self.adapters): adapter.retry_cleanup(); adapter.close()
        for result in reversed(self.results): result.close()
        for backend in reversed(self.backends): backend.retry_cleanup(); backend.close()
        for store in reversed(self.stores): store.close()
        for pool in reversed(self.pools): pool.retry_cleanup(); pool.close()
        self.assertEqual(self.ledger.held, {})
        self.temp.cleanup()

    def fixture(self, *, paged=False, aliases=False, cortical=False, tools=False):
        pool = None
        if paged:
            pool = P.UltraPagePool(self.directory / ("pool-" + str(len(self.pools))), "brain:pool", page_bytes=33,
                cache_bytes=99, max_metadata_bytes=1024 * 1024, resources=self.ledger.hooks())
            self.pools.append(pool)
        backend = B.UltraNativeConstruction("brain:joint:" + str(len(self.backends)), seed=17,
            resources=self.ledger.hooks(), page_pool=pool, auxiliary_budget_bytes=16384 if tools else 4096)
        self.backends.append(backend)
        def source():
            root = nn.Module(); root.router = S.AssociativeSpikingRouter(2, 3)
            if cortical: root.cortex = backend.construct_cortical_region(1)
            if tools:
                root.tools, root.arguments = M.ToolRouteHead(2), M.ActionArgumentHead(2)
                root.block = M.DecoderBlock(M.OmniConfig(d_model=4, n_heads=2, d_ff=8, max_seq_len=8))
            if aliases: root.same_router = root.router
            return root
        result = backend.build(source); self.results.append(result)
        store = STORE.UltraStateStore(self.directory / ("store-" + str(len(self.stores))), "brain:pool" if paged else "brain:joint-store",
            chunk_bytes=4096 if tools else 8, metadata_budget_bytes=1048576 if cortical or tools else 131072)
        self.stores.append(store)
        adapter = N.UltraNativeNeuralState(result.module, store, resources=self.ledger.hooks()); self.adapters.append(adapter)
        self.alter(result)
        return result, adapter, store

    @staticmethod
    def alter(result):
        router = result.module.router
        with torch.no_grad(): router.route(torch.tensor([.25, .75]), steps=3, learn=True)
        router.apply_feedback(torch.tensor([.25, .75]), 1)
        owner = result.owners[0]
        owner.learn_from_gradient(torch.ones(1, owner.matrix.columns), torch.full((1, owner.matrix.rows), -100.), use_bias=True)

    @staticmethod
    def live(result):
        projections = []
        for owner in result.owners:
            state = owner.get_extra_state()
            try: projections.append(plain(state))
            finally: P.release_snapshot_readers(state)
        recurrent = result.module.router.synapses.capture()
        try: recurrence = plain(recurrent)
        finally: result.module.router.synapses.release_capture(recurrent)
        router = result.module.router
        return (tuple(projections), recurrence,
            tuple((id(module), name, N._tensor_state(value)) for module in result.module.modules()
                  if type(module) in (S.AssociativeSpikingRouter, S.LIFPopulation, *N.auxiliary.TYPES)
                  for name, value in module._buffers.items()),
            tuple(owner.get_extra_state() for owner in result.cortical_owners))

    @staticmethod
    def learn_cortex(result):
        region = result.module.cortex
        sequence = None
        try:
            with M.packed_online_step((region,), max_scratch_synapses=100):
                sequence = region.sequence(torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64),
                    learning=G.current_cortical_learning(region))
                sequence.output.sum().backward()
        finally:
            if sequence is not None:
                sequence.close(); sequence.cursor.close()

    def test_actual_cortical_learning_joint_safe_restore_includes_codes_credit_controls_and_aliases(self):
        result, adapter, store = self.fixture(cortical=True, aliases=True)
        before = self.live(result)
        control = result.cortical_owners[0]
        identity, signature = id(control), control.generation_signature()
        receipt = adapter.save(0)
        self.learn_cortex(result)
        self.assertGreater(control.revision, 0); self.assertNotEqual(self.live(result), before)
        self.alter(result); restored = adapter.restore(receipt["pointer"])
        self.assertEqual(restored["corticalControlOwnerCount"], 1)
        self.assertFalse(restored["corticalCursorsIncluded"])
        self.assertEqual(self.live(result), before); self.assertEqual(id(result.cortical_owners[0]), identity)
        self.assertNotEqual(control.generation_signature(), signature)
        self.assertEqual(store.load(lazy=False)["version"], N.VERSION)

    def test_late_cortical_candidate_failure_does_not_publish_any_prior_neural_family(self):
        result, adapter, _store = self.fixture(cortical=True)
        adapter.save(0); self.learn_cortex(result); self.alter(result)
        before, held = self.live(result), dict(self.ledger.held)
        self.ledger.deny = "cortical staged compact state restore"
        try:
            with self.assertRaises(MemoryError): adapter.restore()
        finally: self.ledger.deny = None
        self.assertEqual(self.live(result), before); self.assertEqual(self.ledger.held, held)

    def test_cortical_native_batch_dispatch_streams_after_ram_denial_and_restores_actual_learning(self):
        result, _adapter, _store = self.fixture(cortical=True)
        region = result.module.cortex
        before = region.control_owner.get_extra_state()
        denied = []
        def reserve(_size):
            if not denied: denied.append(True); raise MemoryError("choose streamed complete family snapshot")
            return None
        snapshot = O.PackedMutationSnapshot.capture((region,), reserve=reserve, disk_directory=self.directory,
            disk_reserve=lambda _size, _label: None, disk_chunk_bytes=8)
        self.adapters.append(snapshot)
        self.assertIsInstance(snapshot, N.UltraNativeNeuralMutationSnapshot)
        self.assertEqual(snapshot.storage_mode, "private-disk-packed-snapshot")
        self.learn_cortex(result); self.assertNotEqual(region.control_owner.get_extra_state(), before)
        snapshot.restore(); self.assertEqual(region.control_owner.get_extra_state(), before)

    def test_cortical_inflight_wave_and_malformed_registry_refuse_before_snapshot_admission(self):
        result, adapter, _store = self.fixture(cortical=True)
        region = result.module.cortex; held = dict(self.ledger.held)
        with M.packed_online_step((region,), max_scratch_synapses=100):
            with self.assertRaises(RuntimeError): adapter.save(0)
        self.assertEqual(self.ledger.held, held)
        key = N.CORTICAL_REGISTRY
        original = result.module.__dict__[key]
        for malformed in (None, (), []):
            result.module.__dict__[key] = malformed
            try:
                with self.assertRaises(ValueError): adapter.save(0)
            finally: result.module.__dict__[key] = original

    def test_actual_tool_heads_dynamic_registries_and_counters_restore_with_native_block_rope(self):
        result, adapter, store = self.fixture(tools=True)
        root = result.module
        root.tools.register_route("mail", "read"); root.arguments.register_route("mail", "read")
        root.tools.training_steps.add_(1); root.arguments.grounded_route_updates[0].add_(2)
        before = self.live(result); identities = id(root.tools), id(root.arguments)
        adapter.save(0)
        root.tools.register_route("calendar", "create"); root.arguments.register_route("calendar", "create")
        root.tools.experience_updates.add_(2); root.arguments.grounded_route_updates[1].add_(7)
        with torch.no_grad(): root.block(torch.ones(1, 3, 4))
        self.assertEqual(root.tools.route_keys.shape[0], 2)
        restored = adapter.restore()
        self.assertEqual(self.live(result), before); self.assertEqual((id(root.tools), id(root.arguments)), identities)
        self.assertEqual(root.tools.route_keys.shape[0], 1); self.assertEqual(root.arguments.grounded_route_updates.tolist(), [2])
        state = store.load(lazy=False)
        self.assertIn("RotaryEmbedding", {entry["type"] for entry in state["views"]})
        self.assertEqual({entry["configuration"]["type"] for entry in state["activity"]},
            {"AssociativeSpikingRouter", "LIFPopulation", "ToolRouteHead", "ActionArgumentHead"})
        self.assertFalse(restored["wholeBrainCheckpoint"])

    @unittest.skipUnless(N._INTEGER_RUNTIME, "reviewed CPU integer byte-copy runtime is unavailable")
    def test_bulk_integer_capture_keeps_original_storage_resizable(self):
        result, _adapter, _store = self.fixture(tools=True)
        value = (torch.arange(8192, dtype=torch.int64) * 1779033703).to(torch.uint8).reshape(256, 32)
        result.module.tools.experience_event_keys = value
        # Do not use a NumPy view to compute expected bytes here: in Torch it
        # can permanently seal the original storage before the test starts.
        expected = bytes(value.flatten().tolist())
        with_original_storage = value.untyped_storage()
        self.assertTrue(with_original_storage.resizable())
        self.assertEqual(N._integer_state_bytes(value, value.reshape(-1), "B"), expected)
        snapshot = N.UltraNativeNeuralMutationSnapshot.capture((result.module,), reserve=lambda _size: None)
        self.adapters.append(snapshot)
        self.assertTrue(with_original_storage.resizable())
        value.zero_()
        snapshot.restore()
        self.assertEqual(bytes(result.module.tools.experience_event_keys.flatten().tolist()), expected)

    @unittest.skipUnless(N._INTEGER_RUNTIME, "reviewed CPU integer byte-copy runtime is unavailable")
    def test_integer_serializer_preserves_edge_values_and_literal_noncanonical_inputs(self):
        signed = torch.tensor([-(1 << 63), -1, 0, 1, (1 << 63) - 1], dtype=torch.int64).repeat(3000)
        value = signed[2:]
        expected = b"".join(struct.pack("<q", number) for number in value.tolist())
        self.assertTrue(signed.untyped_storage().resizable())
        self.assertEqual(N._tensor_state(value)["data"], expected)
        stream = N._stream_tensor_state(value, 65536)["data"]
        self.assertEqual(tuple(map(len, stream.iter_chunks())), (65536, len(expected) - 65536))
        self.assertEqual(b"".join(stream.iter_chunks()), expected)
        self.assertTrue(signed.untyped_storage().resizable())
        strided = signed[::2]
        self.assertIsNone(N._integer_state_bytes(strided, strided, "q"))
        self.assertEqual(N._tensor_state(strided)["data"], b"".join(struct.pack("<q", number) for number in strided.tolist()))
        zero = torch._efficientzerotensor((4096,), dtype=torch.int64, device="cpu")
        self.assertIsNone(N._integer_state_bytes(zero, zero, "q"))
        self.assertEqual(N._tensor_state(zero)["data"], bytes(4096 * 8))

    @unittest.skipUnless(N._INTEGER_RUNTIME, "reviewed CPU integer byte-copy runtime is unavailable")
    def test_late_profiler_in_actual_store_admission_keeps_literal_integer_bytes(self):
        result, adapter, store = self.fixture(tools=True)
        value = torch.arange(8192, dtype=torch.int32).to(torch.uint8).reshape(256, 32)
        result.module.tools.experience_event_keys = value
        expected = bytes(value.flatten().tolist())
        old_profile = sys.getprofile()
        iter_code, seen = torch.Tensor.__iter__.__code__, []
        getters = sys.gettrace, sys.getprofile

        def profile(frame, event, function):
            if event == "c_call" and frame.f_globals is vars(N) and function in getters:
                raise InterruptedError("introduced Python observer query in a held CPU serialization")
            if event == "call" and frame.f_code is iter_code:
                part = frame.f_locals.get("self")
                if type(part) is torch.Tensor and part.dtype is torch.uint8 and part.numel() >= 4096:
                    seen.append(part.numel())

        def after_admission(_size, purpose):
            if purpose == "Ultra snapshot metadata encoding": sys.setprofile(profile)

        @contextmanager
        def reserve(size, purpose):
            token = self.ledger.reserve(size, purpose)
            try: yield None
            finally: self.ledger.release(token)

        self.ledger.callback = after_admission
        try:
            with patch.object(store, "reserve", reserve): adapter.save(0)
        finally:
            sys.setprofile(old_profile)
            self.ledger.callback = None
        self.assertIn(4096, seen)
        payload = store.load(lazy=False)
        route_entry = next(entry for entry in payload["activity"] if entry["configuration"]["type"] == "ToolRouteHead")
        self.assertEqual(route_entry["buffers"]["experience_event_keys"]["data"], expected)

    def test_tool_registration_and_legacy_load_refuse_during_joint_snapshot_admission(self):
        result, adapter, _store = self.fixture(tools=True)
        root, blocked = result.module, []
        def callback(_size, purpose):
            if "complete joint neural snapshot" not in purpose: return
            for operation in (lambda: root.tools.register_route("mail", "read"),
                              lambda: root.arguments.register_route("mail", "read"),
                              lambda: root.tools.load_state_dict({}), lambda: root.arguments.load_state_dict({})):
                with self.assertRaises(RuntimeError): operation()
                blocked.append(True)
        self.ledger.callback = callback
        try: adapter.save(0)
        finally: self.ledger.callback = None
        self.assertEqual(blocked, [True] * 4)
        self.assertEqual(root.tools.route_keys.shape[0], 0); self.assertEqual(root.arguments.route_keys.shape[0], 0)

    def test_new_tool_counter_work_in_resource_callback_is_cas_detected_not_overwritten(self):
        result, adapter, _store = self.fixture(tools=True)
        adapter.save(0); changed = []
        def callback(_size, purpose):
            if "all-owner restore candidates" in purpose and not changed:
                changed.append(True); result.module.tools.training_steps.add_(1)
        self.ledger.callback = callback
        try:
            with self.assertRaisesRegex(ValueError, "source changed"): adapter.restore()
        finally: self.ledger.callback = None
        self.assertEqual(int(result.module.tools.training_steps), 1)

    def test_joint_safe_restore_returns_all_projections_recurrence_and_retained_activity_atomically(self):
        result, adapter, store = self.fixture(aliases=True)
        before = self.live(result)
        identities = tuple(id(owner) for owner in (*result.owners, result.module.router.synapses))
        signatures = tuple(owner.generation_signature() for owner in (*result.owners, result.module.router.synapses))
        with patch.object(torch, "save", side_effect=AssertionError("Torch save forbidden")), \
             patch.object(torch, "load", side_effect=AssertionError("Torch load forbidden")), \
             patch.object(result.module, "state_dict", side_effect=AssertionError("legacy archives forbidden")):
            saved = adapter.save(0)
            self.alter(result)
            result.module.router.population.membrane.add_(.125)
            self.assertNotEqual(self.live(result), before)
            restored = adapter.restore(saved["pointer"])
        self.assertTrue(restored["committed"])
        self.assertFalse(restored["wholeBrainCheckpoint"])
        self.assertFalse(restored["growthRngIncluded"])
        self.assertEqual(self.live(result), before)
        self.assertEqual(tuple(id(owner) for owner in (*result.owners, result.module.router.synapses)), identities)
        self.assertNotEqual(tuple(owner.generation_signature() for owner in (*result.owners, result.module.router.synapses)), signatures)
        self.assertIs(result.module.router, result.module.same_router)
        state = store.load(lazy=False)
        self.assertEqual(state["recurrences"][0]["paths"], ("router.synapses", "same_router.synapses"))
        self.assertEqual({entry["configuration"]["type"] for entry in state["activity"]},
            {"LIFPopulation", "AssociativeSpikingRouter"})

    def test_repeated_joint_restore_and_forked_aliases_preserve_timing_masks_and_all_contact_paths(self):
        result, adapter, _store = self.fixture()
        before = self.live(result); adapter.save(0)
        for _ in range(2):
            self.alter(result); adapter.restore()
            self.assertEqual(self.live(result), before)

    def test_late_recurrent_candidate_admission_failure_does_not_publish_any_projection_or_activity(self):
        result, adapter, _store = self.fixture()
        adapter.save(0); self.alter(result)
        before, held = self.live(result), dict(self.ledger.held)
        self.ledger.deny = "STDP vectors and owner metadata"
        try:
            with self.assertRaises(MemoryError): adapter.restore()
        finally: self.ledger.deny = None
        self.assertEqual(self.live(result), before)
        self.assertEqual(self.ledger.held, held)

    def test_all_normal_activity_and_learning_entrypoints_refuse_resource_callback_reentry(self):
        result, adapter, _store = self.fixture()
        router = result.module.router
        lif_state = {name: value.clone() for name, value in router.population._buffers.items()}
        rejected = []
        def callback(_size, label):
            if "complete joint neural snapshot" not in label: return
            operations = (lambda: router.route(torch.ones(2)), router.reset_activity,
                lambda: router.apply_feedback(torch.ones(2), 1), router.population.reset,
                lambda: router.population.step(torch.ones(3)), lambda: router.population.load_state_dict(lif_state),
                lambda: router.load_state_dict({}), router.synapses.reset_activity,
                lambda: result.owners[0].configure_packed_stability(enabled=True, strength=.2))
            for operation in operations:
                with self.assertRaises(RuntimeError): operation()
                rejected.append(True)
        self.ledger.callback = callback
        try: adapter.save(0)
        finally: self.ledger.callback = None
        self.assertEqual(len(rejected), 9)

    def test_raw_tensor_callback_change_is_cas_detected_and_new_source_work_is_not_undone(self):
        result, adapter, _store = self.fixture()
        adapter.save(0); self.alter(result)
        before = self.live(result)
        changed = []
        def callback(_size, label):
            if "all-owner restore candidates" in label and not changed:
                changed.append(True); result.module.router.population.membrane.add_(.25)
        self.ledger.callback = callback
        try:
            with self.assertRaisesRegex(N.UltraNativeNeuralStateError, "changed"):
                adapter.restore()
        finally: self.ledger.callback = None
        after = self.live(result)
        self.assertEqual(after[:2], before[:2])
        self.assertNotEqual(after[2], before[2])

    def test_missing_extra_foreign_or_wrong_activity_and_alias_metadata_refuse_before_publication(self):
        result, adapter, store = self.fixture(aliases=True)
        saved = adapter.save(0); before = self.live(result)
        changes = (
            lambda state: state.__setitem__("recurrences", ()),
            lambda state: state["recurrences"][0].__setitem__("ownerId", "foreign"),
            lambda state: state["recurrences"][0].__setitem__("paths", ("wrong.synapses",)),
            lambda state: state.__setitem__("activity", state["activity"][:-1]),
            lambda state: state["activity"][0].__setitem__("configuration", {"type": "fake"}),
            lambda state: state["activity"][0]["buffers"].__setitem__("unexpected", {}),
            lambda state: state["recurrences"][0]["state"].__setitem__("traceEndianness", "native"),
        )
        for revision, change in enumerate(changes, 1):
            state = store.load(STORE.StatePointer.from_record(saved["pointer"]), lazy=False)
            change(state); state["revision"] = revision
            pointer = store.save(state, revision)
            with self.assertRaises(ValueError): adapter.restore(pointer)
            self.assertEqual(self.live(result), before)

    def test_unmapped_persistent_or_hidden_tensor_and_auxiliary_aliases_refuse_before_admission(self):
        for kind in ("buffer", "parameter", "hidden", "alias"):
            result, adapter, _store = self.fixture()
            if kind == "buffer": result.module.register_buffer("unknown", torch.ones(3, dtype=torch.uint8))
            elif kind == "parameter": result.module.extra = nn.Parameter(torch.ones(2))
            elif kind == "hidden": result.module.hidden = {"tensor": torch.ones(2)}
            else: result.module.router.population._buffers["spike_count"] = result.module.router.population.membrane
            number = self.ledger.number
            with self.assertRaises(N.UltraNativeNeuralStateError): adapter.save(0)
            self.assertEqual(self.ledger.number, number)

    def test_concurrent_actual_route_and_capture_obey_one_lock_order_and_snapshot_is_coherent(self):
        result, adapter, _store = self.fixture()
        before = self.live(result)
        entered, release, route_started = threading.Event(), threading.Event(), threading.Event()
        errors = []
        def callback(_size, label):
            if "complete joint neural snapshot" in label:
                entered.set()
                if not release.wait(5): raise RuntimeError("fixture snapshot was not released")
        def capture():
            try: adapter.save(0)
            except BaseException as error: errors.append(error)
        def route():
            route_started.set()
            try:
                with torch.no_grad(): result.module.router.route(torch.tensor([.75, .25]), steps=3, learn=True)
            except BaseException as error: errors.append(error)
        self.ledger.callback = callback
        first = threading.Thread(target=capture); first.start()
        self.assertTrue(entered.wait(5))
        second = threading.Thread(target=route); second.start(); self.assertTrue(route_started.wait(5))
        release.set(); first.join(5); second.join(5); self.ledger.callback = None
        self.assertFalse(first.is_alive()); self.assertFalse(second.is_alive()); self.assertEqual(errors, [])
        adapter.restore(); self.assertEqual(self.live(result), before)

    def test_post_publication_retirement_fault_keeps_committed_neural_state_and_explicit_retry(self):
        result, adapter, _store = self.fixture()
        before = self.live(result); adapter.save(0); self.alter(result)
        self.ledger.fail_release = "private block candidates"
        with self.assertRaises(N.UltraNativeNeuralCleanupError) as raised: adapter.restore()
        self.assertTrue(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, adapter)
        self.assertEqual(self.live(result), before)
        adapter.retry_cleanup(); self.assertEqual(self.live(result), before)

    def test_paged_joint_independent_file_store_rebinds_verified_bytes_with_same_scope_and_keeps_pages_lazy(self):
        result, adapter, _store = self.fixture(paged=True)
        before = self.live(result)
        adapter.save(0); self.alter(result)
        materializations, original = [], STORE.VerifiedBlob.materialize
        def admitted(blob, **options):
            self.assertLessEqual(blob.size, self.pools[0].page_bytes)  # Bounded page/trace leaves, never a whole matrix.
            self.assertTrue(any("all-owner restore candidates" in label for _size, label in self.ledger.held.values()))
            materializations.append(blob.size); return original(blob, **options)
        with patch.object(STORE.VerifiedBlob, "materialize", admitted): adapter.restore()
        self.assertTrue(materializations)
        self.assertEqual(self.live(result), before)
        self.assertTrue(all(owner.paged_state_pool is self.pools[0] for owner in result.owners))
        self.assertIs(result.module.router.synapses.pool, self.pools[0])

    def test_paged_joint_checkpoint_refuses_foreign_allocation_scope_before_admission(self):
        result, _adapter, _store = self.fixture(paged=True)
        foreign = STORE.UltraStateStore(self.directory / "foreign-scope", "another:brain", chunk_bytes=8)
        self.stores.append(foreign)
        adapter = N.UltraNativeNeuralState(result.module, foreign, resources=self.ledger.hooks()); self.adapters.append(adapter)
        number = self.ledger.number
        with self.assertRaisesRegex(N.UltraNativeNeuralStateError, "allocation owner scope"):
            adapter.save(0)
        self.assertEqual(self.ledger.number, number)

    def test_actual_joint_logical_batch_ram_rollback_repeats_for_resident_and_paged_owners(self):
        for paged in (False, True):
            result, _adapter, _store = self.fixture(paged=paged, aliases=True)
            before = self.live(result)
            snapshot = N.UltraNativeNeuralMutationSnapshot.capture((result.module,), reserve=lambda _size: None)
            self.adapters.append(snapshot)
            self.assertEqual(snapshot.snapshot_backend, "ultra-native-joint-neural-memory")
            self.assertIsNone(snapshot._disk_snapshot)
            for _ in range(2):
                self.alter(result); result.module.router.population.membrane.add_(.5)
                snapshot.restore(); self.assertEqual(self.live(result), before)

    def test_actual_joint_disk_rollback_streams_after_ram_denial_and_removes_only_its_private_store(self):
        for paged in (False, True):
            result, _adapter, _store = self.fixture(paged=paged)
            before, calls = self.live(result), []
            def reserve(size):
                calls.append(size)
                if len(calls) == 1: raise MemoryError("fixture denied full RAM copy")
                return None
            owner_type = type(result.owners[0])
            with patch.object(owner_type, "get_extra_state", side_effect=AssertionError("whole owner snapshot after RAM denial")), \
                 patch.object(type(result.module.router.synapses), "_snapshot", side_effect=AssertionError("whole recurrent snapshot after RAM denial")):
                snapshot = N.UltraNativeNeuralMutationSnapshot.capture((result.module,), reserve=reserve,
                    disk_directory=self.directory, disk_reserve=lambda _size, _purpose: None, disk_chunk_bytes=8)
            self.adapters.append(snapshot)
            private_root = snapshot.state_store.root
            self.assertTrue(private_root.exists())
            self.assertEqual(snapshot.storage_mode, "private-disk-packed-snapshot")
            for _ in range(2):
                self.alter(result); snapshot.restore(); self.assertEqual(self.live(result), before)
            snapshot.close(); self.assertFalse(private_root.exists())

    def test_logical_batch_refuses_unrecognized_auxiliary_before_any_ram_or_disk_callback(self):
        result, _adapter, _store = self.fixture()
        result.module.register_buffer("not_in_protocol", torch.ones(2, dtype=torch.uint8))
        called = []
        with self.assertRaises(N.UltraNativeNeuralStateError):
            N.UltraNativeNeuralMutationSnapshot.capture((result.module,),
                reserve=lambda size: called.append(size), disk_reserve=lambda size, label: called.append(size))
        self.assertEqual(called, [])

    def test_actual_packed_snapshot_dispatch_tracks_joint_batch_lifetime_and_does_not_take_projection_only_path(self):
        result, _adapter, _store = self.fixture()
        before, snapshots = self.live(result), []
        token = O._BATCH_SNAPSHOTS.set(snapshots)
        try:
            snapshot = O.PackedMutationSnapshot.capture((result.module,), reserve=lambda _size: None)
            self.adapters.append(snapshot)
            self.assertIs(type(snapshot), N.UltraNativeNeuralMutationSnapshot)
            self.assertEqual(snapshots, [snapshot])
            self.assertGreater(snapshot.byte_count, 0)
            self.alter(result); snapshot.restore(); self.assertEqual(self.live(result), before)
        finally: O._BATCH_SNAPSHOTS.reset(token)

    def test_malformed_recurrence_and_plain_cortical_or_substrate_closures_never_dispatch_as_empty_state(self):
        for kind in ("recurrence", "cortical", "substrate", "plain"):
            result, adapter, _store = self.fixture()
            if kind == "recurrence": result.module.__dict__["_ultra_native_recurrence_registry"] = ()
            elif kind == "plain":
                value = types.SimpleNamespace(_ultra_native_substrate=True)
                result.module.plain_state = value
            else: result.module.__dict__["_ultra_native_" + kind + "_registry"] = ()
            callbacks = []
            with self.assertRaises(N.UltraNativeNeuralStateError):
                O.PackedMutationSnapshot.capture((result.module,), reserve=lambda size: callbacks.append(size))
            self.assertEqual(callbacks, [])
            with self.assertRaises(N.UltraNativeNeuralStateError): adapter.save(0)


if __name__ == "__main__": unittest.main()
