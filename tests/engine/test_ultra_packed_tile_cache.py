"""Actual tiny MPS packed-tile custody/reuse, no brain/model/provider."""
from contextlib import closing
import gc
import importlib
import sys
import unittest
from unittest.mock import patch

import torch

import test_ultra_device_projection as FIXTURE


T, C, D, O = FIXTURE.T, FIXTURE.C, FIXTURE.D, FIXTURE.O
CACHE = importlib.import_module(FIXTURE.PACKAGE + ".ultra_packed_tile_cache")
GROUPED = importlib.import_module(FIXTURE.PACKAGE + ".ultra_float_projection_kernel")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS hardware required")
class PackedTileResidencyCases(unittest.TestCase):
    setUp = FIXTURE.Cases.setUp
    cleanup = FIXTURE.Cases.cleanup
    owner = FIXTURE.Cases.owner
    device = FIXTURE.Cases.device

    def fixture(self, rows=35, columns=259):
        return C.UltraConnectionMatrix.from_values(rows, columns,
            (index % 3 - 1 for index in range(rows * columns)),
            ((index * 13) % 26 + 1 for index in range(rows * columns)),
            (index % 16 for index in range(rows * columns)))

    def run_projection(self, owner, incoming, *, transpose=False, ordinary=False):
        with closing(owner.capture_projection()) as snapshot, \
                patch.object(GROUPED, "maybe_grouped_float_forward", return_value=False):
            if ordinary:
                with patch.object(CACHE, "_binding", return_value=None):
                    return owner.project(incoming, snapshot, transpose=transpose)
            return owner.project(incoming, snapshot, transpose=transpose)

    def assert_bits(self, actual, expected):
        self.assertTrue(torch.equal(actual.cpu().view(torch.int32), expected.cpu().view(torch.int32)))

    def paged_expert_owners(self):
        paging = importlib.import_module(FIXTURE.PACKAGE + ".ultra_paged_connections")
        pool = paging.UltraPagePool(self.root / "clock-experts", "fixture:packed-expert-clock",
            page_bytes=65536, cache_bytes=2 * 1024 * 1024, resources=self.binding.hooks())
        owners = []
        def close_pool():
            for owner in owners:
                owner.retry_retired_leases(); owner.close()
            pool.retry_cleanup(); pool.close()
        self.addCleanup(close_pool)
        for salt in range(3):
            matrix = C.UltraConnectionMatrix.from_values(2, 17,
                ((index + salt) % 3 - 1 for index in range(34)),
                ((index * 13 + salt) % 26 + 1 for index in range(34)),
                ((index + salt) % 16 for index in range(34)))
            with closing(paging.UltraPagedConnectionMatrix.from_resident(pool, matrix)) as source:
                owners.append(self.owner(source, scale=.25))
        return tuple(owners)

    def assert_device_tokens(self, leases, *, present):
        with self.ledger._transaction() as db:
            for lease in leases:
                row = db.execute("SELECT token FROM ultra_device_leases WHERE token=?", (lease.native.token,)).fetchone()
                self.assertEqual(row is not None, present)

    def test_paged_expert_clock_retains_reused_owner_and_evicts_cold_tile(self):
        a, b, c = self.paged_expert_owners()
        incoming = self.device([[(index - 8) / 8 for index in range(17)]])
        expected = {owner: self.run_projection(owner, incoming, ordinary=True) for owner in (a, b, c)}
        key = (0, 2, 0, 17)
        with patch.object(CACHE, "_ALLOCATOR_TILES", 2):
            self.assert_bits(self.run_projection(a, incoming), expected[a])
            self.assert_bits(self.run_projection(b, incoming), expected[b])
            a_cache, b_cache = a.__dict__[CACHE._SLOT], b.__dict__[CACHE._SLOT]
            a_frontier = a_cache.entries[key].frontiers
            b_tokens = b_cache.entries[key].leases
            self.assert_device_tokens(b_tokens, present=True)
            self.assert_bits(self.run_projection(a, incoming), expected[a])
            self.assertIs(a.__dict__[CACHE._SLOT], a_cache)
            self.assertEqual(a_cache.entries[key].frontiers, a_frontier)
            self.assertGreater(a_cache.entries[key].uses, b_cache.entries[key].uses)

            self.assert_bits(self.run_projection(c, incoming), expected[c])
            c_cache = c.__dict__[CACHE._SLOT]
            self.assertEqual(set(self.allocator._packed_tile_clock), {(a_cache.clock_ref, key), (c_cache.clock_ref, key)})
            self.assertTrue(b_cache.closed)
            self.assertEqual(tuple(b_cache.entries), ())
            self.assertEqual(a_cache.entries[key].frontiers, a_frontier)
            self.assertTrue(a_cache.entries[key].valid(self.allocator))
            self.assertTrue(c_cache.entries[key].valid(self.allocator))
            gc.collect(); torch.mps.synchronize(); self.allocator.retry_cleanup()
            self.assertTrue(all(lease.closed for lease in b_tokens))
            self.assert_device_tokens(b_tokens, present=False)

            # An original learned edit invalidates only its own exact key;
            # another expert's live bytes must not follow the stale generation.
            c_frontier = c_cache.entries[key].frontiers
            a.apply_weight_space_updates((C.UltraConnectionUpdate(0, 0, sign=1, strength=26),))
            self.assertTrue(a_cache.closed)
            self.assertEqual(set(self.allocator._packed_tile_clock), {(c_cache.clock_ref, key)})
            self.assertEqual(c_cache.entries[key].frontiers, c_frontier)
            changed = self.run_projection(a, incoming, ordinary=True)
            self.assert_bits(self.run_projection(a, incoming), changed)
            self.assertIsNot(a.__dict__[CACHE._SLOT], a_cache)
            self.assertEqual(c_cache.entries[key].frontiers, c_frontier)

    def test_paged_expert_clock_cannot_evict_a_borrowed_tile_even_if_it_is_cold(self):
        a, b, c = self.paged_expert_owners()
        incoming = self.device([[(index - 8) / 8 for index in range(17)]])
        expected = {owner: self.run_projection(owner, incoming, ordinary=True) for owner in (a, b, c)}
        key = (0, 2, 0, 17)
        with patch.object(CACHE, "_ALLOCATOR_TILES", 2):
            self.assert_bits(self.run_projection(a, incoming), expected[a])
            self.assert_bits(self.run_projection(b, incoming), expected[b])
            a_cache, b_cache = a.__dict__[CACHE._SLOT], b.__dict__[CACHE._SLOT]
            a_tokens = a_cache.entries[key].leases
            with closing(b.capture_projection()) as snapshot, b._mutation("immutable-projection") as capability:
                with CACHE.projection_packed_tile(b, snapshot, self.allocator, torch.device("mps"), *key,
                        base=D._base, transfer=D._bytes, original=D._PACKED_CACHE_METHODS, capability=capability) as borrowed:
                    b_tokens = b_cache.entries[key].leases
                    self.assertTrue(all(self.allocator.storage_frozen(value) for value in borrowed))
                    self.assertEqual(b_cache.entries[key].borrowers, 1)
                    self.assert_bits(self.run_projection(a, incoming), expected[a])
                    self.assert_bits(self.run_projection(a, incoming), expected[a])
                    self.assertGreater(a_cache.entries[key].uses, b_cache.entries[key].uses)
                    self.assert_bits(self.run_projection(c, incoming), expected[c])
                    c_cache = c.__dict__[CACHE._SLOT]
                    self.assertEqual(set(self.allocator._packed_tile_clock), {(b_cache.clock_ref, key), (c_cache.clock_ref, key)})
                    self.assertTrue(a_cache.closed)
                    self.assertIs(b_cache.entries[key].values, borrowed)
                    self.assert_device_tokens(b_tokens, present=True)
                    self.assertTrue(all(self.allocator.storage_frozen(value) for value in borrowed))
                self.assertEqual(b_cache.entries[key].borrowers, 0)
                del borrowed
            gc.collect(); torch.mps.synchronize(); self.allocator.retry_cleanup()
            self.assert_device_tokens(a_tokens, present=False)
            self.assert_device_tokens(b_tokens, present=True)
            self.assert_bits(self.run_projection(b, incoming), expected[b])
            self.assertTrue(self.allocator._reclaim_packed_tiles("mps"))
            self.assertEqual(len(self.allocator._packed_tile_clock), 0)
            gc.collect(); torch.mps.synchronize(); self.allocator.retry_cleanup()
            self.assert_device_tokens(b_tokens, present=False)

    def test_tile_metadata_owner_allocation_failure_does_not_issue_a_ram_lease(self):
        owner = self.owner(self.fixture(2, 17))
        refusal = MemoryError("tile metadata owner allocation refused")
        def pending():
            with self.ledger._transaction() as db:
                return tuple(db.execute("SELECT token, bytes FROM leases WHERE kind='ram' AND state='pending' ORDER BY token"))
        with closing(owner.capture_projection()) as snapshot:
            before = pending()
            try:
                # The allocation fault is before publication. Exercise the
                # existing metadata constructor against the real policy/SQL
                # authority, without another shader or layer operation.
                with patch.object(CACHE, "_PackedTiles", side_effect=refusal):
                    with self.assertRaises(MemoryError) as caught:
                        CACHE._make_cache(owner, snapshot, self.allocator, ())
                self.assertIs(caught.exception, refusal)
                self.assertEqual(pending(), before)
                self.assertNotIn(CACHE._SLOT, vars(owner))
                self.assertEqual(len(self.allocator._packed_tile_caches), 0)
            finally:
                refusal.__traceback__ = None

    def test_tile_registration_failure_retires_lease_while_traceback_keeps_cache_alive(self):
        owner = self.owner(self.fixture(2, 17))
        before = len(self.allocator._retired_ram)
        refusal = MemoryError("tile cache registration refused")
        held_error = None
        with closing(owner.capture_projection()) as snapshot:
            try:
                with patch.object(self.allocator._packed_tile_caches, "add", side_effect=refusal):
                    try: CACHE._make_cache(owner, snapshot, self.allocator, ())
                    except MemoryError as error: held_error = error
                self.assertIs(held_error, refusal)
                self.assertIsNotNone(held_error.__traceback__)
                self.assertNotIn(CACHE._SLOT, vars(owner))
                self.assertEqual(len(self.allocator._retired_ram), before + 1)
                original = self.allocator._retired_ram[-1]
                with self.ledger._transaction() as db:
                    row = db.execute("SELECT bytes, state FROM leases WHERE token=?", (original._lease.token,)).fetchone()
                    self.assertEqual(tuple(row), (2816, "pending"))
                self.allocator.retry_cleanup()
                with self.ledger._transaction() as db:
                    self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (original._lease.token,)).fetchone())
            finally:
                refusal.__traceback__ = None

    def test_real_projection_reuses_exact_packed_bytes_across_fresh_paged_snapshots(self):
        paging = importlib.import_module(FIXTURE.PACKAGE + ".ultra_paged_connections")
        matrix = self.fixture().with_parallel_contact(34, 258, sign=-1, strength=26, resistance=15)
        pool = paging.UltraPagePool(self.root / "resident-cache-pages", "fixture:packed-residency",
            page_bytes=256, cache_bytes=65536, resources=self.binding.hooks())
        source = paging.UltraPagedConnectionMatrix.from_resident(pool, matrix)
        owner = self.owner(source, scale=.25); source.close()
        def close_pool(): owner.close(); pool.retry_cleanup(); pool.close()
        self.addCleanup(close_pool)
        incoming = self.device([[(index % 17 - 8) / 8 for index in range(matrix.columns)] for _ in range(3)])
        expected = self.run_projection(owner, incoming, ordinary=True)
        first = self.run_projection(owner, incoming)
        cache = owner.__dict__[CACHE._SLOT]
        self.assertIs(cache.source, owner._matrix)
        self.assertEqual(len(cache.entries), 4)
        for (row, rows, column, columns), entry in cache.entries.items():
            raw = D._base(matrix, row, rows, column, columns)
            self.assertEqual(bytes(entry.values[0].cpu().tolist()), raw.signs)
            self.assertEqual(bytes(entry.values[1].cpu().tolist()), raw.strengths)
            self.assertTrue(entry.valid(self.allocator))
            self.assertTrue(all(value.dtype == torch.uint8 for value in entry.values))
        held = dict(cache.entries)
        second = self.run_projection(owner, incoming)
        self.assertIs(owner.__dict__[CACHE._SLOT], cache)
        self.assertEqual(set(cache.entries), set(held))
        for key, entry in held.items():
            self.assertIs(cache.entries[key], entry)
            self.assertTrue(entry.valid(self.allocator))
            self.assertEqual(entry.borrowers, 0)
        del held, entry
        self.assert_bits(first, expected); self.assert_bits(second, expected)

        # A global profiler is itself an observer. It must see the
        # original staging calls instead of suppressing them via reuse.
        calls = []
        codes = {D._base.__code__, D._bytes.__code__}
        def profile(frame, event, _argument):
            if event == "call" and frame.f_code in codes and (frame.f_code is D._base.__code__
                    or frame.f_locals.get("purpose", "").startswith("Ultra device projection packed ")):
                calls.append(frame.f_code)
        previous = sys.getprofile(); sys.setprofile(profile)
        try: observed = self.run_projection(owner, incoming)
        finally: sys.setprofile(previous)
        self.assertIn(D._base.__code__, calls)
        self.assertTrue(cache.closed)
        self.assert_bits(observed, expected)
        reverse = self.device([[.125] * matrix.rows])
        self.assert_bits(self.run_projection(owner, reverse, transpose=True),
            self.run_projection(owner, reverse, transpose=True, ordinary=True))
        self.assertNotIn(CACHE._SLOT, owner.get_extra_state())

    def test_weight_edit_restore_rebind_and_close_immediately_retire_derived_state(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        self.run_projection(owner, incoming)
        cache = owner.__dict__[CACHE._SLOT]
        owner.apply_weight_space_updates((C.UltraConnectionUpdate(0, 0, sign=1, strength=26),))
        self.assertTrue(cache.closed); self.assertEqual(len(cache.entries), 0); self.assertIsNone(cache.source)
        self.assert_bits(self.run_projection(owner, incoming), self.run_projection(owner, incoming, ordinary=True))
        self.run_projection(owner, incoming); cache = owner.__dict__[CACHE._SLOT]
        state = owner.get_extra_state(); epoch = owner._epoch
        owner.set_extra_state(state)
        self.assertGreater(owner._epoch, epoch); self.assertTrue(cache.closed); self.assertIsNone(cache.source)
        self.run_projection(owner, incoming); cache = owner.__dict__[CACHE._SLOT]
        owner.resources = self.binding.hooks()
        self.assertTrue(cache.closed); self.assertEqual(len(cache.entries), 0)
        self.run_projection(owner, incoming); cache = owner.__dict__[CACHE._SLOT]
        owner.close()
        self.assertTrue(cache.closed); self.assertIsNone(cache.source)

    def test_old_graph_after_learning_does_not_reuse_current_generation_tiles(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        with closing(owner.capture_projection()) as old:
            original = owner.project(incoming, old)
            owner.apply_weight_space_updates((C.UltraConnectionUpdate(0, 0, sign=1, strength=26),))
            self.assertTrue(owner.__dict__[CACHE._SLOT].closed)
            self.assert_bits(owner.project(incoming, old), original)
            self.assertTrue(owner.__dict__[CACHE._SLOT].closed)

    def test_repeated_production_projection_consumes_cache_inside_actual_device_activity(self):
        activity = importlib.import_module(FIXTURE.PACKAGE + ".ultra_device_activity")
        self.policy.execution_device = torch.device("cpu")
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        expected = self.run_projection(owner, incoming, ordinary=True)
        with activity.UltraDeviceActivity(self.allocator):
            first = self.run_projection(owner, incoming)
            cache = owner.__dict__[CACHE._SLOT]
            values = next(iter(cache.entries.values())).values
            second = self.run_projection(owner, incoming)
            self.assertIs(next(iter(cache.entries.values())).values, values)
        self.assert_bits(first, expected); self.assert_bits(second, expected)

    def test_changed_derived_tensor_frontier_reloads_the_same_canonical_parameters(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        expected = self.run_projection(owner, incoming)
        cache = owner.__dict__[CACHE._SLOT]
        previous = next(iter(cache.entries.values()))
        previous.values[0].zero_()
        self.assertFalse(previous.valid(self.allocator))
        actual = self.run_projection(owner, incoming)
        self.assertIsNot(next(iter(cache.entries.values())), previous)
        self.assert_bits(actual, expected)
        self.assertEqual(owner.revision, 0)

    def test_borrowed_read_fence_and_real_storage_charge_survive_retirement(self):
        owner = self.owner(self.fixture(2, 17))
        self.device([[.125] * 17])  # Establish the genuine current Main grant.
        with closing(owner.capture_projection()) as snapshot, owner._mutation("immutable-projection") as capability:
            with CACHE.projection_packed_tile(owner, snapshot, self.allocator, torch.device("mps"), 0, 2, 0, 17,
                    base=D._base, transfer=D._bytes, original=D._PACKED_CACHE_METHODS, capability=capability) as values:
                cache = owner.__dict__[CACHE._SLOT]
                leases = tuple(lease for entry in cache.entries.values() for lease in entry.leases)
                self.assertTrue(all(self.allocator.storage_frozen(value) for value in values))
                self.assertFalse(self.allocator._reclaim_packed_tiles())
                CACHE.retire_owner_packed_tiles(owner)
                self.assertTrue(cache.closed); self.assertIsNone(cache.source)
                self.assertTrue(all(self.allocator.owns_storage(value) for value in values))
                self.assertTrue(all(not lease.expired() for lease in leases))
                self.assertGreaterEqual(self.allocator.status()["retainedLogicalBytes"], sum(lease.size for lease in leases))
            self.assertIsNone(cache.metadata)
            self.assertTrue(all(not lease.expired() for lease in leases))  # caller still holds values
            del values
        gc.collect(); torch.mps.synchronize(); self.allocator.retry_cleanup()
        self.assertTrue(all(lease.closed for lease in leases))

    def test_optional_cache_pressure_retries_original_admission_before_factory_once(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        self.run_projection(owner, incoming)
        cache = owner.__dict__[CACHE._SLOT]
        original = self.allocator._reserve_once
        attempts = []
        def reserve(*arguments, **options):
            attempts.append(True)
            if not cache.closed:
                raise O.NeuralStateResourcePause("fixture original admission needs optional bytes retired", {})
            return original(*arguments, **options)
        factory = []
        def allocate(target): factory.append(True); return torch.empty((1,), dtype=torch.uint8, device=target)
        with patch.object(self.allocator, "_reserve_once", side_effect=reserve):
            result = self.allocator._allocate(1, "mps", "ordinary required allocation", allocate)
        self.assertEqual(len(attempts), 2); self.assertEqual(factory, [True])
        self.assertTrue(cache.closed); self.assertEqual(result.device.type, "mps")

    def test_genuine_allocation_refusal_and_retirement_errors_are_not_hidden(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        self.run_projection(owner, incoming)
        with patch.object(self.allocator, "_reserve_once", side_effect=O.NeuralStateResourcePause("real remaining refusal", {})) as reserve:
            with self.assertRaisesRegex(O.NeuralStateResourcePause, "real remaining refusal"):
                self.allocator.empty((1,), dtype=torch.uint8, device="mps", purpose="original still refused")
        self.assertEqual(reserve.call_count, 2)
        self.run_projection(owner, incoming)
        with patch.object(torch.mps, "synchronize", side_effect=RuntimeError("real retirement failure")):
            with self.assertRaisesRegex(RuntimeError, "real retirement failure"):
                self.allocator._reclaim_packed_tiles()

    def test_refused_optional_metadata_uses_original_projection_without_pause(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        original = self.policy.reserve_ram
        def reserve(amount, purpose):
            if purpose == "Ultra optional packed tile metadata":
                raise O.NeuralStateResourcePause("optional metadata not admitted", {})
            return original(amount, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=reserve):
            first = self.run_projection(owner, incoming)
            second = self.run_projection(owner, incoming)
        self.assert_bits(first, second)
        self.assertNotIn(CACHE._SLOT, owner.__dict__)

    def test_existing_ram_pressure_hook_retires_optional_bytes_before_one_fresh_admission(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        self.run_projection(owner, incoming); cache = owner.__dict__[CACHE._SLOT]
        original = self.policy.status
        readings = []
        def status(*arguments, **options):
            value = original(*arguments, **options)
            readings.append(cache.closed)
            return {**value, "memoryPressure": not cache.closed}
        with patch.object(self.policy, "status", side_effect=status):
            lease = self.policy.reserve_ram(16, "ordinary required host allocation")
        self.addCleanup(lease.release)
        self.assertTrue(cache.closed)
        self.assertFalse(readings[0]); self.assertTrue(readings[-1])
        self.assertEqual(lease.operation, "ordinary required host allocation")

    def test_invalidated_neural_tiles_still_release_pending_driver_custody_under_ram_pressure(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        self.run_projection(owner, incoming)
        CACHE.retire_owner_packed_tiles(owner)
        self.assertTrue(self.allocator._packed_tile_retirement_pending)
        original = self.policy.status
        def status(*arguments, **options):
            value = original(*arguments, **options)
            return {**value, "memoryPressure": bool(self.allocator._packed_tile_retirement_pending)}
        with patch.object(self.policy, "status", side_effect=status):
            lease = self.policy.reserve_ram(16, "required host allocation after neural tile invalidation")
        self.addCleanup(lease.release)
        self.assertFalse(self.allocator._packed_tile_retirement_pending)

    def test_reclaim_reentry_does_not_repeat_retirement_or_disturb_other_policy(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        self.run_projection(owner, incoming); cache = owner.__dict__[CACHE._SLOT]
        self.assertFalse(CACHE.reclaim_optional_packed_tiles(object()))
        self.assertFalse(cache.closed)
        original = self.allocator._refresh_cache
        observations = []
        def refresh(device):
            observations.append(self.allocator._reclaim_packed_tiles(device))
            return original(device)
        with patch.object(self.allocator, "_refresh_cache", side_effect=refresh):
            self.assertTrue(CACHE.reclaim_optional_packed_tiles(self.policy))
        self.assertEqual(observations, [False])
        self.assertFalse(self.allocator._reclaiming_packed_tiles)

    def test_host_pressure_flushes_only_the_accelerator_with_retired_tiles(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        self.run_projection(owner, incoming)
        cache = owner.__dict__[CACHE._SLOT]
        self.assertFalse(cache.closed)
        # A grant for another target is not evidence that it retired any
        # tiles. Do real MPS retirement without attempting to access CUDA.
        with patch.dict(self.allocator._known_grants, {"cuda:0": {}}), \
                patch.object(torch.cuda, "synchronize", side_effect=AssertionError("unrelated device was flushed")):
            self.assertTrue(CACHE.reclaim_optional_packed_tiles(self.policy))
        self.assertTrue(cache.closed)
        self.assertFalse(self.allocator._packed_tile_retirement_pending)

    def test_unknown_codec_override_retires_cache_and_keeps_original_behavior(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        self.run_projection(owner, incoming); cache = owner.__dict__[CACHE._SLOT]
        original = C.UltraConnectionMatrix.contact
        def contact(value, row, column):
            item = original(value, row, column)
            return C.UltraContact(row, column, -item.sign, item.strength, item.resistance)
        with patch.object(C.UltraConnectionMatrix, "contact", contact):
            self.assert_bits(self.run_projection(owner, incoming), self.run_projection(owner, incoming, ordinary=True))
        self.assertTrue(cache.closed); self.assertIsNone(cache.source)

    def test_main_selection_change_retires_old_storage_before_new_projection(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        expected = self.run_projection(owner, incoming); cache = owner.__dict__[CACHE._SLOT]
        with self.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_devices SET selection_sha256=? WHERE owner=?", ("c" * 64, "device-projection"))
        actual = self.run_projection(owner, incoming)
        self.assertTrue(cache.closed); self.assertIsNone(cache.source)
        self.assert_bits(actual, expected)

    def test_foreign_owner_slot_never_reads_or_retires_another_owners_cached_storage(self):
        matrix = self.fixture(2, 17)
        owner, other = self.owner(matrix), self.owner(matrix)
        incoming = self.device([[.125] * 17])
        expected = self.run_projection(owner, incoming)
        original = owner.__dict__[CACHE._SLOT]
        other.__dict__[CACHE._SLOT] = original
        self.assertFalse(CACHE.retire_owner_packed_tiles(other))
        self.assertFalse(original.closed)
        self.assert_bits(self.run_projection(other, incoming), expected)
        self.assertFalse(original.closed)
        different = other.__dict__[CACHE._SLOT]
        self.assertIsNot(original, different)
        self.assertIs(original.owner(), owner); self.assertIs(different.owner(), other)
        first = next(iter(original.entries.values())).frontiers[0][2]
        second = next(iter(different.entries.values())).frontiers[0][2]
        self.assertNotEqual(first, second)

    def test_bounded_residency_keeps_warm_subset_without_skipping_other_tiles_or_parameters(self):
        owner = self.owner(self.fixture()); incoming = self.device([[.125] * 259])
        expected = self.run_projection(owner, incoming, ordinary=True)
        with patch.object(CACHE, "_MAX_TILES", 1):
            self.assert_bits(self.run_projection(owner, incoming), expected)
            cache = owner.__dict__[CACHE._SLOT]
            first = next(iter(cache.entries.values()))
            self.assert_bits(self.run_projection(owner, incoming), expected)
        cache = owner.__dict__[CACHE._SLOT]
        self.assertEqual(cache.capacity, 1); self.assertEqual(len(cache.entries), 1)
        self.assertEqual(tuple(cache.entries), ((0, 32, 0, 256),))
        self.assertIs(next(iter(cache.entries.values())), first)
        self.assertEqual(owner.revision, 0)


if __name__ == "__main__": unittest.main()
