"""Actual tiny STDP/router components, not a brain or corpus-training run."""
from __future__ import annotations

import copy
import gc
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_spiking_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
U = importlib.import_module(PACKAGE + ".ultra_spiking")
S = importlib.import_module(PACKAGE + ".spiking")
F = importlib.import_module(PACKAGE + ".ultra_native_factory")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
V = importlib.import_module(PACKAGE + ".ultra_recurrent_controls")
STORE = importlib.import_module(PACKAGE + ".ultra_state_store")
B = importlib.import_module(PACKAGE + ".ultra_native_construction")


class Ledger:
    def __init__(self):
        self.number, self.held, self.deny, self.callback = 0, {}, None, None
        self.fail_release = None
    def reserve(self, size, label):
        if self.callback is not None: self.callback(size, label)
        if self.deny is not None and self.deny in label: raise MemoryError("injected recurrent admission refusal")
        self.number += 1; self.held[self.number] = (size, label); return self.number
    def release(self, token):
        if token not in self.held: raise AssertionError("recurrent charge released twice")
        if self.fail_release is not None and self.fail_release in self.held[token][1]:
            self.fail_release = None
            raise RuntimeError("injected failure-atomic release refusal")
        del self.held[token]
    def hooks(self): return T.ResourceHooks(self.reserve, self.release)


class UltraSpikingCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self): self.ledger = Ledger()

    def owner(self, pre=2, post=2, **kwargs):
        value = U.UltraSTDPSynapses(pre, post, owner_id="router:test", resources=self.ledger.hooks(), **kwargs)
        self.addCleanup(value.close)
        return value

    def causal(self, owner):
        owner.step(torch.tensor([1.0, 0.0]), torch.zeros(2))
        return owner.step(torch.zeros(2), torch.tensor([0.0, 1.0]))

    def test_initial_state_is_allocated_only_and_actual_causal_stdp_matches_native_below_old_boundary(self):
        actual, native = self.owner(), S.STDPSynapses(2, 2)
        self.assertEqual(actual.inventory()["allocatedSlots"], 0)
        for pre, post in (([1, 0], [0, 0]), ([0, 0], [0, 1]), ([1, 0], [0, 0]), ([0, 0], [0, 1])):
            left = actual.step(torch.tensor(pre, dtype=torch.float32), torch.tensor(post, dtype=torch.float32))
            right = native.step(torch.tensor(pre, dtype=torch.float32), torch.tensor(post, dtype=torch.float32))
            self.assertEqual(left, right)
        self.assertTrue(torch.equal(actual.pre_trace, native.pre_trace))
        self.assertTrue(torch.equal(actual.post_trace, native.post_trace))
        converted = U.UltraSTDPSynapses.from_native(native, owner_id="router:converted", resources=self.ledger.hooks())
        self.addCleanup(converted.close)
        for key, block in actual._blocks.items():
            self.assertEqual(block.matrix.snapshot(), converted._blocks[key].matrix.snapshot())
            for name, value in block.controls.items():
                self.assertEqual(value.snapshot(), converted._blocks[key].controls[name].snapshot())

    def test_strength_updates_pass_16_and_saturation_creates_independent_stable_layer(self):
        value = self.owner()
        self.causal(value)
        snapshot = value.capture()
        block = value._blocks["r0_c0"]
        matrix = block.matrix.apply_local_updates([U.UltraConnectionUpdate(1, 0, 1, 26, 0)])
        snapshot["layers"][0]["matrix"] = matrix.snapshot()
        for control in snapshot["layers"][0]["controls"].values():
            control["state"] = b"\x00" * len(control["state"])
        snapshot["policy"]["pre_decay"] = snapshot["policy"]["post_decay"] = 0.0
        value.restore(snapshot)
        value.reset_activity()
        self.causal(value)
        self.assertIn("r0_c0_p1", value._blocks)
        self.assertEqual(value._blocks["r0_c0"].matrix.contact(1, 0).weight, 26)
        self.assertEqual(value._blocks["r0_c0_p1"].matrix.contact(1, 0).weight, 1)
        self.assertEqual(value._next_layer[(0, 0)], 2)
        self.assertEqual(value.recurrent(torch.tensor([1.0, 0.0])).tolist(), [0.0, 27.0])
        state = value.capture()
        value.restore(state)
        self.assertEqual(tuple(value._blocks), ("r0_c0", "r0_c0_p1"))

    def test_actual_causal_update_moves_sixteen_to_seventeen_without_requantizing(self):
        value = self.owner()
        self.causal(value)
        snapshot = value.capture()
        snapshot["layers"][0]["matrix"] = value._blocks["r0_c0"].matrix.apply_local_updates(
            [U.UltraConnectionUpdate(1, 0, 1, 16, 0)]).snapshot()
        for control in snapshot["layers"][0]["controls"].values(): control["state"] = b"\x00" * len(control["state"])
        value.restore(snapshot); value.reset_activity()
        summary = self.causal(value)
        self.assertEqual(value._blocks["r0_c0"].matrix.contact(1, 0).weight, 17)
        self.assertEqual(summary.changed_signed_sum, 1)
        self.assertEqual(tuple(value._blocks), ("r0_c0",))

    def test_small_tiles_repeated_resident_replacements_do_not_retire_nonresource_matrices(self):
        value, native = self.owner(17, 19, tile_bytes=8192), S.STDPSynapses(17, 19)
        before = tuple(value.pre_trace.shape)
        for pre, post in ((torch.ones(17), torch.zeros(19)), (torch.zeros(17), torch.ones(19))):
            self.assertEqual(value.step(pre, post), native.step(pre, post))
        self.assertEqual(value.inventory()["liveContacts"], 17 * 19)
        self.assertEqual(tuple(value.pre_trace.shape), before)
        self.assertEqual(value.recurrent(torch.ones(17)).tolist(), [17.0] * 19)

    def test_zero_sign_history_reserves_contact_path_and_next_layer_epoch_is_not_reused(self):
        value = self.owner()
        self.causal(value)
        state = value.capture(); first = state["layers"][0]
        first["matrix"] = value._blocks["r0_c0"].matrix.apply_local_updates([U.UltraConnectionUpdate(1, 0, 1, 26, 0)]).snapshot()
        for control in first["controls"].values(): control["state"] = b"\x00" * len(control["state"])
        historical = copy.deepcopy(first); historical["key"] = "r0_c0_p3"
        historical["matrix"] = value._blocks["r0_c0"].matrix.apply_local_updates([U.UltraConnectionUpdate(1, 0, 0, 1, 0)]).snapshot()
        historical["controls"]["uses"]["state"] = b"\x00" * 8 + b"\x00\x00\x80\x3f" + b"\x00" * 4
        state["layers"], state["nextLayers"] = (first, historical), ((0, 0, 7),)
        # A removed layer's path cannot be recycled by the append cursor.
        value.restore(state); value.reset_activity()
        self.assertEqual(value._blocks["r0_c0_p3"].matrix.contact(1, 0).weight, 0)
        self.causal(value)
        self.assertNotIn("r0_c0_p1", value._blocks)
        # Historical repeated contacts receive timing as before; they become
        # active themselves rather than being treated as an unclaimed slot.
        self.assertEqual(value._blocks["r0_c0_p3"].matrix.contact(1, 0).weight, 1)
        self.assertEqual(value._next_layer[(0, 0)], 7)

    def test_opposing_repeated_layers_remain_independent_not_coalesced(self):
        value = self.owner()
        self.causal(value)
        state = value.capture()
        first = state["layers"][0]
        first["matrix"] = value._blocks["r0_c0"].matrix.apply_local_updates([U.UltraConnectionUpdate(1, 0, 1, 21, 0)]).snapshot()
        second = copy.deepcopy(first)
        second["key"] = "r0_c0_p7"
        second["matrix"] = value._blocks["r0_c0"].matrix.apply_local_updates([U.UltraConnectionUpdate(1, 0, -1, 19, 0)]).snapshot()
        state["layers"] = (first, second)
        state["nextLayers"] = ((0, 0, 8),)
        value.restore(state)
        self.assertEqual(value.recurrent(torch.tensor([1.0, 0.0])).tolist(), [0.0, 2.0])
        self.assertEqual(value.active_synapse_count(), 2)
        self.assertEqual(value.inventory()["allocatedSlots"], 8)
        self.assertEqual(value._blocks["r0_c0_p7"].matrix.contact(1, 0).weight, -19)

    def test_partial_edge_mask_allocates_only_valid_slots(self):
        value = self.owner(65, 66)
        pre, post = torch.zeros(65), torch.zeros(66)
        pre[64], post[65] = 1, 1
        value.step(pre, torch.zeros(66))
        value.step(torch.zeros(65), post)
        self.assertEqual(tuple(value._blocks), ("r1_c1",))
        self.assertEqual(value._blocks["r1_c1"].matrix.shape, (2, 1))
        self.assertEqual(value.inventory()["allocatedSlots"], 2)
        self.assertEqual(value.inventory()["liveContacts"], 1)

    def test_actual_native_router_route_feedback_and_population_still_execute_in_one_component(self):
        router = S.AssociativeSpikingRouter(2, 3)
        source = nn.Module()
        source.incoming, source.outgoing = router.input_projection, router.output_projection
        built = F.build_ultra_native_tree(source, owner_id="router:projections", resources=self.ledger.hooks())
        self.addCleanup(built.close)
        synapses = U.UltraSTDPSynapses.from_native(router.synapses, owner_id="router:recurrence", resources=self.ledger.hooks())
        self.addCleanup(synapses.close)
        router.input_projection, router.output_projection = built.module.incoming, built.module.outgoing
        router.synapses = synapses
        routed, metrics = router.route(torch.tensor([0.25, 0.75]), steps=3, learn=True)
        self.assertEqual(tuple(routed.shape), (1, 2))
        self.assertTrue(bool(torch.isfinite(routed).all()))
        self.assertIn("spikes", metrics)
        self.assertTrue(bool(router.population.spike_count.sum() > 0))
        result = router.apply_feedback(torch.tensor([0.25, 0.75]), 1)
        self.assertIn("timing_signal", result)
        self.assertGreaterEqual(result["plasticity_events"], 0)

    def test_native_copy_preserves_zero_sign_history_resistance_parallel_paths_and_source_bytes(self):
        source = S.STDPSynapses(3, 4)
        base = source._sparse_state.ensure(0, 0)
        parallel = source._sparse_state.ensure(0, 0, layer=4)
        levels = torch.zeros(4, 3, dtype=torch.int8); levels[2, 1] = -1
        base._packed_weights.copy_(S.pack_tile(levels))
        base._connection_state[2, 1] = (7 << 4) | 15
        base.eligibility_accumulator[2, 1], base.stability[2, 1], base.uses[2, 1] = -311, 4.5, 17
        # A zero-sign repeated contact with history is not an absent/free slot.
        parallel._connection_state[1, 2] = (3 << 4) | 8
        parallel.eligibility_accumulator[1, 2], parallel.stability[1, 2], parallel.uses[1, 2] = 177, 1.25, 9
        source.pre_trace.copy_(torch.tensor([.25, .5, .75]))
        source.post_trace.copy_(torch.tensor([.1, .2, .3, .4]))
        source.plasticity_events.fill_(27)
        before = {name: tensor.clone() for name, tensor in source.named_buffers()}
        target = U.UltraSTDPSynapses.from_native(source, owner_id="copied:history", resources=self.ledger.hooks())
        self.addCleanup(target.close)
        self.assertEqual(tuple(target._blocks), ("r0_c0", "r0_c0_p4"))
        self.assertEqual(target._next_layer[(0, 0)], 5)
        contact = target._blocks["r0_c0"].matrix.contact(2, 1)
        self.assertEqual((contact.sign, contact.strength, contact.resistance), (-1, 16, 7))
        contact = target._blocks["r0_c0_p4"].matrix.contact(1, 2)
        self.assertEqual((contact.sign, contact.strength, contact.resistance), (0, 9, 3))
        self.assertEqual(target._blocks["r0_c0_p4"].controls["eligibility"][5], 177)
        self.assertEqual(target._blocks["r0_c0_p4"].controls["stability"][5], 1.25)
        self.assertEqual(target._blocks["r0_c0_p4"].controls["uses"][5], 9.0)
        self.assertTrue(torch.equal(target.pre_trace, source.pre_trace))
        for name, tensor in source.named_buffers(): self.assertTrue(torch.equal(tensor, before[name]), name)

    def test_automatic_unused_decay_is_explicit_no_change_and_timing_activity_can_reset(self):
        value = self.owner()
        self.causal(value)
        before = value.capture()
        result = value.decay_unused(1.0)
        self.assertFalse(result["changed"])
        self.assertEqual(result["reason"], "retained-evidence-required")
        self.assertEqual(value.capture(), before)
        value.reset_activity()
        self.assertEqual(value._blocks["r0_c0"].matrix.snapshot(), before["layers"][0]["matrix"])
        self.assertFalse(bool(value.pre_trace.any()))

    def test_whole_step_admission_failure_and_callback_reentry_leave_old_authority(self):
        value = self.owner()
        self.causal(value)
        before, held = value.capture(), dict(self.ledger.held)
        self.ledger.deny = "private block candidates"
        try:
            with self.assertRaises(MemoryError): self.causal(value)
        finally: self.ledger.deny = None
        # First timing-only step can commit before the second logical step.
        self.assertEqual(value._blocks["r0_c0"].matrix.snapshot(), before["layers"][0]["matrix"])
        self.assertEqual(self.ledger.held, held)
        attempted = []
        def reenter(_size, label):
            if not attempted and "whole STDP step" in label:
                attempted.append(True)
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    value.step(torch.ones(2), torch.ones(2))
        self.ledger.callback = reenter
        try: value.step(torch.zeros(2), torch.ones(2))
        finally: self.ledger.callback = None
        self.assertTrue(attempted)

    def test_safe_component_snapshot_rejects_foreign_bad_layers_and_invalid_float_bits_before_publish(self):
        value = self.owner()
        self.causal(value)
        before = value.capture()
        for mutate in (
            lambda state: state.__setitem__("ownerId", "foreign"),
            lambda state: state.__setitem__("nextLayers", ((0, 0, 0),)),
            lambda state: state["layers"][0]["controls"]["stability"].__setitem__("state", b"\x00\x00\xc0\x7f" * 4),
            lambda state: state["layers"][0]["controls"]["eligibility"].__setitem__("state", b"\xff\x0f" * 4),
            lambda state: state["layers"][0].__setitem__("key", "r2_c0"),
        ):
            state = copy.deepcopy(before); mutate(state)
            with self.assertRaises(ValueError): value.restore(state)
            self.assertEqual(value.capture(), before)

    def test_legacy_archive_and_router_resize_refuse_instead_of_losing_packed26_authority(self):
        value = self.owner()
        self.causal(value)
        with self.assertRaisesRegex(RuntimeError, "explicit safe packed26"):
            value.state_dict()
        router = S.AssociativeSpikingRouter(2, 2)
        router.synapses = value
        before = value.generation_signature()
        with self.assertRaisesRegex(RuntimeError, "resize adapter"):
            router.grow_neurons(1)
        self.assertEqual(value.generation_signature(), before)
        self.assertEqual(router.neurons, 2)

    def test_direct_native_router_skips_old_recurrence_initializer_and_adopts_exact_lifetime(self):
        backend = B.UltraNativeConstruction("router:fresh", seed=17, resources=self.ledger.hooks(), auxiliary_budget_bytes=4096)
        try:
            with patch.object(S.STDPSynapses, "__init__", side_effect=AssertionError("legacy recurrence allocated")):
                built = backend.build(lambda: S.AssociativeSpikingRouter(2, 3))
            try:
                router = built.module
                self.assertIs(type(router.synapses), U.UltraSTDPSynapses)
                self.assertEqual(built.recurrence_owners, (router.synapses,))
                self.assertEqual(router.__dict__[F.RECURRENCE_REGISTRY], (router.synapses,))
                self.assertTrue(built.receipt()["projectionOnlyCheckpointOmitsRecurrence"])
                with torch.no_grad():
                    routed, _metrics = router.route(torch.tensor([0.25, .75]), steps=3, learn=True)
                self.assertTrue(bool(torch.isfinite(routed).all()))
                router.apply_feedback(torch.tensor([0.25, .75]), 1)
            finally: built.close()
        finally: backend.close()
        self.assertEqual(self.ledger.held, {})

    def test_direct_recurrence_failed_policy_and_admission_leave_no_partial_learned_owner(self):
        backend = B.UltraNativeConstruction("router:failed", seed=17, resources=self.ledger.hooks(), auxiliary_budget_bytes=4096)
        held = dict(self.ledger.held)
        try:
            with self.assertRaises(ValueError):
                backend.build(lambda: S.AssociativeSpikingRouter(2, 3, learning_rate=-1))
            self.assertEqual(self.ledger.held, held)
            self.ledger.deny = "STDP vectors and owner metadata"
            with self.assertRaises(MemoryError):
                backend.build(lambda: S.AssociativeSpikingRouter(2, 3))
            self.ledger.deny = None
            self.assertEqual(self.ledger.held, held)
        finally:
            self.ledger.deny = None; backend.close()

    def test_direct_paged_router_uses_one_authorized_pool_for_projection_and_recurrent_authority(self):
        with tempfile.TemporaryDirectory(prefix="ultra-router-direct-pages-") as directory:
            pool = P.UltraPagePool(Path(directory).resolve() / "pages", "router:pool", page_bytes=33,
                cache_bytes=99, max_metadata_bytes=1024 * 1024, resources=self.ledger.hooks())
            backend = B.UltraNativeConstruction("router:paged", seed=17, resources=self.ledger.hooks(),
                page_pool=pool, auxiliary_budget_bytes=4096)
            try:
                with patch.object(S.STDPSynapses, "__init__", side_effect=AssertionError("legacy recurrence allocated")):
                    built = backend.build(lambda: S.AssociativeSpikingRouter(2, 3))
                try:
                    router = built.module
                    self.assertIs(router.synapses.pool, pool)
                    for owner in built.owners:
                        self.assertIs(owner.matrix.pool, pool)
                        self.assertEqual(owner.activity_state_format, "paged-integer-v3")
                    with torch.no_grad():
                        output, metrics = router.route(torch.tensor([.25, .75]), steps=3, learn=True)
                    self.assertTrue(bool(torch.isfinite(output).all()))
                    self.assertGreater(metrics["spikes"], 0)
                    self.assertTrue(router.synapses._blocks)
                    self.assertTrue(all(block.matrix.pool is pool for block in router.synapses._blocks.values()))
                finally: built.close()
            finally:
                backend.close(); pool.close()
            self.assertEqual(self.ledger.held, {})

    def test_full_recurrent_block_uses_warm_sign_count_and_keeps_a_late_endpoint_stop(self):
        self._check_recurrent_block_count_and_stop(64, 64)

    def test_edge_recurrent_blocks_use_warm_sign_count_without_padding_lanes(self):
        for rows, columns in ((32, 47), (47, 33), (33, 64), (64, 33), (63, 63)):
            with self.subTest(rows=rows, columns=columns):
                self._check_recurrent_block_count_and_stop(rows, columns)

    def test_skinny_recurrent_blocks_are_qualified_by_contact_count(self):
        for rows, columns in ((1, 64), (64, 1), (8, 8), (3, 22), (5, 13), (1, 63), (9, 7)):
            with self.subTest(rows=rows, columns=columns):
                self._check_recurrent_block_count_and_stop(rows, columns, qualified=rows * columns >= 64)

    def test_single_column_census_preserves_the_lru_of_aliased_fields(self):
        runtime = importlib.import_module(PACKAGE + ".jsonl_span_runtime")
        if not runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified Darwin arm64 observer witness")
        with tempfile.TemporaryDirectory(prefix="recurrent-sign-alias-") as directory:
            pool = P.UltraPagePool(Path(directory).resolve() / "pages", "router:column", page_bytes=65536,
                cache_bytes=65536, max_metadata_bytes=1024 * 1024, resources=self.ledger.hooks())
            owner = U.UltraSTDPSynapses(1, 64, owner_id="router:column", resources=self.ledger.hooks(), pool=pool)
            try:
                block = owner._zero_block(0, 0)
                owner._blocks[U.block_key(0, 0)] = block
                matrix = block.matrix
                signs = matrix._streams["signs"].pages[0].digest
                strengths = matrix._streams["strengths"].pages[0].digest
                self.assertEqual(strengths, matrix._streams["resistance"].pages[0].digest)
                self.assertNotEqual(signs, strengths)
                self.assertEqual(matrix.contact(0, 0).sign, 0)
                pool._cache.move_to_end(signs)
                gc.collect()
                self.assertEqual(P.maybe_warm_recurrent_active_count(matrix, 0), 0)
                self.assertEqual(tuple(pool._cache)[-2:], (signs, strengths))
                self.assertEqual(owner.active_synapse_count(), 0)
                self.assertEqual(tuple(pool._cache)[-2:], (signs, strengths))
            finally:
                owner.close(); pool.close()
        self.assertEqual(self.ledger.held, {})

    def _check_recurrent_block_count_and_stop(self, rows, columns, *, qualified=True):
        runtime = importlib.import_module(PACKAGE + ".jsonl_span_runtime")
        if not runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified Darwin arm64 observer witness")
        with tempfile.TemporaryDirectory(prefix="recurrent-sign-count-") as directory:
            pool = P.UltraPagePool(Path(directory).resolve() / "pages", "router:count", page_bytes=65536,
                cache_bytes=65536, max_metadata_bytes=1024 * 1024, resources=self.ledger.hooks())
            owner = U.UltraSTDPSynapses(columns, rows, owner_id="router:count", resources=self.ledger.hooks(), pool=pool)
            try:
                block = owner._zero_block(0, 0)
                owner._blocks[U.block_key(0, 0)] = block
                next_endpoint = (0, 1) if columns > 1 else (1, 0)
                changed = block.matrix.apply_local_updates((U.UltraConnectionUpdate(0, 0, -1, 26, 15),
                    U.UltraConnectionUpdate(rows // 2, columns // 2, 1, 2, 3),
                    U.UltraConnectionUpdate(rows - 1, columns - 1, 1, 26, 0),
                    U.UltraConnectionUpdate(*next_endpoint, 0, 26, 8)))
                block.matrix.close(); block.matrix = changed
                repeated = changed.with_parallel_contact(max(0, rows - 2), max(0, columns - 2), sign=-1, strength=26)
                changed.close(); block.matrix = repeated
                before = owner.generation_signature()
                gc.collect()  # A positive fixture needs the stock guard's headroom.
                self.assertEqual(owner.active_synapse_count(), 3)
                self.assertEqual(P.maybe_warm_recurrent_active_count(repeated, 1), 3 if qualified else None)
                self.assertEqual(owner.generation_signature(), before)
                full = [repeated._streams[role].pages[0].digest for role in ("signs", "strengths", "resistance")]
                self.assertEqual(tuple(pool._cache)[-3:], tuple(full))

                # An actual cold admission may install a Python observer
                # after the first endpoint call. It must still be reached.
                pool.trim_cache(0)
                interruption = InterruptedError("original endpoint Stop")
                endpoints = []
                def endpoint(matrix, row, column):
                    endpoints.append((matrix, row, column))
                    raise interruption
                def resource_callback(_amount, purpose):
                    if purpose == "Ultra bounded packed page read":
                        P.UltraPagedConnectionMatrix._endpoint = endpoint
                gc.collect()
                self.ledger.callback = resource_callback
                try:
                    with self.assertRaises(InterruptedError) as caught:
                        owner.active_synapse_count()
                    self.assertIs(caught.exception, interruption)
                    self.assertEqual(endpoints, [(repeated, *next_endpoint)])
                finally:
                    self.ledger.callback = None
                    if "_endpoint" in P.UltraPagedConnectionMatrix.__dict__:
                        del P.UltraPagedConnectionMatrix._endpoint
                self.assertEqual(owner.generation_signature(), before)
            finally:
                owner.close(); pool.close()
        self.assertEqual(self.ledger.held, {})

    def test_paged_candidate_release_fault_is_not_reported_as_neural_publication(self):
        with tempfile.TemporaryDirectory(prefix="ultra-spiking-fault-") as directory:
            pool = P.UltraPagePool(Path(directory).resolve() / "pages", "router:pool", page_bytes=33,
                cache_bytes=99, max_metadata_bytes=1024 * 1024, resources=self.ledger.hooks())
            value = self.owner(pool=pool)
            try:
                self.causal(value)
                before = value.generation_signature()
                self.ledger.fail_release = "activity candidate metadata"
                with self.assertRaises(T.UltraTemporalCleanupError) as raised:
                    value.step(torch.ones(2), torch.ones(2))
                self.assertFalse(raised.exception.committed)
                self.assertEqual(value.generation_signature(), before)
                value.retry_cleanup()
                self.assertFalse(any("activity candidate metadata" in label for _size, label in self.ledger.held.values()))
                value.step(torch.ones(2), torch.ones(2))
                self.assertEqual(value.mutation_revision, before[4] + 1)
            finally:
                value.close(); pool.close()
            self.assertEqual(self.ledger.held, {})

    def test_post_publish_retirement_fault_keeps_new_state_and_retry_flag(self):
        value = self.owner()
        self.causal(value)
        before, events = value.generation_signature(), int(value.plasticity_events)
        self.ledger.fail_release = "private block candidates"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            value.step(torch.ones(2), torch.ones(2))
        self.assertTrue(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, value)
        self.assertEqual(value.mutation_revision, before[4] + 1)
        after, after_events = value.generation_signature(), int(value.plasticity_events)
        self.assertGreater(after_events, events)
        value.retry_cleanup()
        self.assertEqual(value.generation_signature(), after)
        self.assertEqual(int(value.plasticity_events), after_events)

    def test_invalid_large_or_nonfinite_snapshot_is_rejected_before_materialization(self):
        value = self.owner(); self.causal(value)
        before = value.capture()
        for mutate in (
            lambda state: state["layers"][0]["matrix"].__setitem__("signs", b"x" * (64 * 64 * 20)),
            lambda state: state.__setitem__("nextLayers", ((-1, 0, 1),)),
            lambda state: state.__setitem__("nextLayers", ((0.0, 0, 1),)),
            lambda state: state.__setitem__("traceEndianness", "native"),
            lambda state: state.__setitem__("preTrace", b"\x00\x00\x80\x7f" * 2),
        ):
            state = copy.deepcopy(before); mutate(state)
            with self.assertRaises(ValueError): value.restore(state)
            self.assertEqual(value.capture(), before)

    def test_framed_learned_subset_excludes_temporary_activity_but_includes_long_lived_controls(self):
        value = self.owner(); self.causal(value)
        def fingerprint():
            chunks = tuple(value.iter_learned_chunks(chunk_bytes=64))
            self.assertTrue(chunks); self.assertTrue(all(type(chunk) is bytes and 0 < len(chunk) <= 64 for chunk in chunks))
            return hashlib.sha256(b"".join(chunks)).hexdigest()
        initial = fingerprint()
        state = value.capture()
        state["plasticityEvents"] += 9
        state["preTrace"] = b"\x00\x00\x00\x3f" * 2
        state["policy"]["learning_rate"] = .07
        state["layers"][0]["controls"]["eligibility"]["state"] = b"\x01\x00" * 4
        state["layers"][0]["controls"]["uses"]["state"] = b"\x00" * 8 + b"\x00\x00\x00\x40" + b"\x00" * 4
        value.restore(state)
        self.assertEqual(fingerprint(), initial)
        state = value.capture()
        state["layers"][0]["controls"]["stability"]["state"] = b"\x00\x00\x80\x3f" * 4
        value.restore(state)
        self.assertNotEqual(fingerprint(), initial)
        with self.assertRaises(RuntimeError): next(value._iter_learned_chunks(capability=object(), chunk_bytes=64))

    def test_paged_and_resident_learned_streams_have_identical_framed_values(self):
        with tempfile.TemporaryDirectory(prefix="ultra-stable-recurrent-reads-") as directory:
            pool = P.UltraPagePool(Path(directory).resolve() / "pages", "router:pool", page_bytes=33,
                cache_bytes=99, max_metadata_bytes=1024 * 1024, resources=self.ledger.hooks())
            resident, paged = self.owner(), self.owner(pool=pool)
            try:
                self.causal(resident); self.causal(paged)
                self.assertEqual(b"".join(resident.iter_learned_chunks(chunk_bytes=64)),
                                 b"".join(paged.iter_learned_chunks(chunk_bytes=64)))
            finally: paged.close(); pool.close()

    def test_paged_controls_and_recurrence_share_pool_and_round_trip_without_float_weight_tensor(self):
        with tempfile.TemporaryDirectory(prefix="ultra-spiking-pages-") as directory:
            pool = P.UltraPagePool(Path(directory).resolve() / "pages", "router:pool", page_bytes=64,
                cache_bytes=128, max_metadata_bytes=1024 * 1024, resources=self.ledger.hooks())
            value = self.owner(pool=pool)
            try:
                self.causal(value)
                block = value._blocks["r0_c0"]
                self.assertIs(type(block.matrix), P.UltraPagedConnectionMatrix)
                self.assertTrue(all(control.pool is pool for control in block.controls.values()))
                self.assertEqual(block.controls["stability"].dtype, "float32")
                with STORE.UltraStateStore(Path(directory).resolve() / "saved", "router:pool", chunk_bytes=64) as store:
                    pins = pool.pinned_readers
                    value.save(store, 0)
                    self.assertEqual(pool.pinned_readers, pins)
                    state = store.load(lazy=True)
                    value.restore(state)
                    self.assertEqual(value.recurrent(torch.tensor([1.0, 0.0])).tolist(), [0.0, 1.0])
                self.assertEqual(tuple(value.parameters()), ())
                self.assertTrue(all(tensor.numel() <= 2 for tensor in value.buffers()))
            finally:
                value.close()
                pool.close()


if __name__ == "__main__": unittest.main()
