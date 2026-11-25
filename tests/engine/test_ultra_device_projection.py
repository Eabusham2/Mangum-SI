"""Tiny actual MPS packed operators, real shared device/RAM admission only."""
from __future__ import annotations

import gc
import importlib
from contextlib import closing
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "actual_ultra_device_projection_fixture"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
H = importlib.import_module(PACKAGE + ".ultra_host_resources")
O = importlib.import_module(PACKAGE + ".offload")
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")
T = importlib.import_module(PACKAGE + ".ultra_torch")
C = importlib.import_module(PACKAGE + ".ultra_connections")
D = importlib.import_module(PACKAGE + ".ultra_device_projection")
ACCELERATION = importlib.import_module(PACKAGE + ".acceleration")
MATH = importlib.import_module(PACKAGE + ".metal_compile_mode")
MATH.install_owned_metal_compile_recorder(torch)


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS hardware is unavailable")
class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ultra-device-projection-")
        self.root = Path(self.temp.name).resolve()
        self.environment = patch.dict(os.environ, {}, clear=True); self.environment.start()
        self.ledger = L.SharedResourceLedger(self.root / "ledger.sqlite")
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation",
            shared_resource_owner_id="device-projection", shared_ledger=self.ledger,
            device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": False,
                "autoIncreaseStorage": False, "storageDirectories": []})
        self.binding = H.UltraHostResources(self.policy)
        self.allocator = self.binding.device_allocator()
        self.owners = []
        self.addCleanup(self.cleanup)
        status = self.policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            self.skipTest("actual RAM admission cannot currently prove room for the tiny operator")
        budget = status["systemRamBudgetBytes"]
        self.ledger.register_owner("device-projection", 0, budget)
        with self.ledger._transaction() as db:
            db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER NOT NULL,maximum INTEGER NOT NULL,minimum INTEGER NOT NULL,demand INTEGER NOT NULL,mode TEXT NOT NULL,epoch INTEGER NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL)")
            db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)",
                ("device-projection", budget, budget, 0, 1, "manual", 1, os.getpid(), "projection-fixture"))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("device-projection", "mps:0", "mps", "ram:system", 128 * O.MIB, 1, 1,
                    os.getpid(), "projection-fixture", "b" * 64))
    def cleanup(self):
        for owner in self.owners: owner.retry_retired_leases(); owner.close()
        gc.collect(); torch.mps.synchronize()
        self.allocator.retry_cleanup(); self.allocator.close()
        self.environment.stop(); self.temp.cleanup()
    def owner(self, matrix, *, bias=None, scale=1., learning_rate=0.):
        owner = T.UltraTorchMatrixOwner("fixture-device-%d" % len(self.owners), matrix, bias=bias,
            scale=scale, learning_rate=learning_rate, resources=self.binding.hooks())
        self.owners.append(owner); return owner
    def device(self, values, dtype=torch.float32):
        return self.allocator.from_cpu(torch.tensor(values, dtype=dtype), device="mps", purpose="caller-owned tiny device input")

    def test_calibration_uses_wrapped_native_ram_hook_only_when_it_is_real(self):
        native = importlib.import_module(PACKAGE + ".ultra_native_construction")
        empty = importlib.import_module(PACKAGE + ".ultra_temporal").ResourceHooks()
        self.assertIsNone(D._calibration_reserve(empty))
        self.assertIsNone(D._calibration_reserve(native._Resources(None, empty)))
        backend = native.UltraNativeConstruction("device-projection:calibration", seed=17, resources=self.binding.hooks())
        self.addCleanup(backend.close)
        reserve = D._calibration_reserve(backend.resources)
        self.assertIs(reserve.__self__, backend.resources)
        before = self.ledger.status()["ramEscrowBytes"]
        lease = reserve(4096, "tiny actual wrapped calibration reservation")
        try: self.assertEqual(self.ledger.status()["ramEscrowBytes"], before + 4096)
        finally: lease.release()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], before)

    def test_actual_projection_and_adjoint_read_all26levels_and_independent_contacts_on_mps(self):
        matrix = C.UltraConnectionMatrix.from_values(3, 26,
            ((index % 3) - 1 for index in range(78)), (index % 26 + 1 for index in range(78)),
            (index % 16 for index in range(78)))
        matrix = matrix.with_parallel_contact(1, 4, sign=1, strength=26, resistance=15)
        matrix = matrix.with_parallel_contact(1, 4, sign=-1, strength=25, resistance=7)
        owner = self.owner(matrix, scale=.5)
        values = [[float(index % 7 - 3) for index in range(26)], [float(index % 5) for index in range(26)]]
        incoming, gradient = self.device(values), self.device([[1., -2., 3.], [-4., 5., 6.]])
        with closing(owner.capture_projection()) as snapshot:
            with patch.object(owner.executor, "forward", side_effect=AssertionError("CPU forward must not run")), patch.object(
                    owner.executor, "input_gradient", side_effect=AssertionError("CPU adjoint must not run")):
                output = owner.project(incoming, snapshot)
                adjoint = owner.project(gradient, snapshot, transpose=True)
            self.assertEqual(output.device.type, "mps"); self.assertEqual(adjoint.device.type, "mps")
            torch.testing.assert_close(output.cpu(), torch.tensor(matrix.forward(values)) * .5, rtol=0, atol=0)
            torch.testing.assert_close(adjoint.cpu(), torch.tensor(matrix.input_gradient(gradient.cpu().tolist())) * .5, rtol=0, atol=0)
        self.assertEqual(owner.matrix, matrix)

    def test_acceleration_off_keeps_ultra_resident_projection_and_learning_exact(self):
        slices = importlib.import_module(PACKAGE + ".ultra_packed_slices")
        rows, columns = 3, 5
        matrix = C.UltraConnectionMatrix.from_values(rows, columns,
            (index % 3 - 1 for index in range(rows * columns)),
            (index % 26 + 1 for index in range(rows * columns)),
            (index % 16 for index in range(rows * columns)))
        matrix = matrix.with_parallel_contact(1, 4, sign=1, strength=26, resistance=15)
        bias = C.UltraConnectionMatrix.from_values(1, rows, [1, 0, -1], [26, 1, 7])
        off = self.owner(matrix, bias=bias, scale=.5, learning_rate=.5)
        on = self.owner(matrix, bias=bias, scale=.5, learning_rate=.5)
        values = self.device([[2., -3., 1., 0., 4.], [-4., 1., 0., 5., -2.]])
        gradient = self.device([[1., 3., -5.], [-2., 4., 6.]])
        with closing(on.capture_projection()) as snapshot:
            expected = on.project(values, snapshot, use_bias=True)
        with ACCELERATION.acceleration_scope(False), closing(off.capture_projection()) as snapshot, patch.object(
                slices, "resident_base_tile", side_effect=AssertionError("packed tile staging while Off")):
            actual = off.project(values, snapshot, use_bias=True)
        self.assertEqual(actual.device.type, "mps")
        self.assertTrue(torch.equal(actual.cpu().view(torch.int32), expected.cpu().view(torch.int32)))

        library = D._library(self.allocator, values.device)
        binding = D._LIBRARY_SOURCE_BINDING
        calls = []
        class ObservedLibrary:
            def __getattr__(self, name):
                kernel = getattr(library, name)
                def dispatch(*args, **kwargs):
                    calls.append(name)
                    return kernel(*args, **kwargs)
                return dispatch
        observed = ObservedLibrary()
        prior_revision = off.revision
        with patch.object(D, "_LIBRARY", observed), patch.object(D, "_LIBRARY_SOURCE_BINDING",
                (id(observed), binding[1], binding[2])):
            on.learn_from_gradient(values, gradient, use_bias=True)
            self.assertEqual(calls.count("ultra_device_gather_pair_f32"), 1)
            calls.clear()
            with ACCELERATION.acceleration_scope(False):
                off.learn_from_gradient(values, gradient, use_bias=True)
            self.assertNotIn("ultra_device_gather_pair_f32", calls)
            self.assertEqual(calls.count("ultra_device_gather_f32"), 3)  # Input, gradient, then bias.
        self.assertGreater(off.revision, prior_revision)
        actual, expected = off.get_extra_state(), on.get_extra_state()
        actual.pop("owner_id"); expected.pop("owner_id")
        self.assertEqual(actual, expected)

    def test_projection_row_bits_survive_mps_batch_and_tile_boundaries(self):
        self.policy.execution_device = torch.device("cpu")
        rows, width, count = D.ROW_TILE, D.COLUMN_TILE, D.BATCH_TILE + 1
        matrix = C.UltraConnectionMatrix.from_values(rows, width,
            (index % 3 - 1 for index in range(rows * width)),
            (index % 26 + 1 for index in range(rows * width)))
        matrix = matrix.with_parallel_contact(rows - 1, width - 1, sign=1, strength=26)
        matrix = matrix.with_parallel_contact(rows - 1, width - 1, sign=-1, strength=25)
        owner = self.owner(matrix, scale=.17)
        activity = torch.arange(count * width, dtype=torch.float32).reshape(count, width)
        activity = activity.remainder(61).sub(30).mul(.013)
        device = importlib.import_module(PACKAGE + ".ultra_device_activity")
        incoming = self.allocator.from_cpu(activity, device="mps", purpose="owned row-invariance proof")
        sizes = (1, 2, 4, 8, count)
        views = [incoming[-size:] for size in sizes]
        with closing(owner.capture_projection()) as snapshot, device.UltraDeviceActivity(self.allocator):
            projected = [owner.project(view, snapshot) for view in views]
        solo = projected[0].cpu().view(torch.int32)
        for size, output in zip(sizes[1:], projected[1:]):
            with self.subTest(size=size):
                self.assertTrue(torch.equal(output[-1:].cpu().view(torch.int32), solo))

    def test_grouped_float_kernel_is_consumed_by_real_owned_projection_and_preserves_epilogue_bits(self):
        rows, columns, samples = 32, 256, 128
        # Explicit CPU-home component policy with the real MPS Main grant
        # prepared by setUp; native_target supports this owned boundary.
        self.policy.execution_device = torch.device("cpu")
        matrix = C.UltraConnectionMatrix.from_values(rows, columns,
            (index % 3 - 1 for index in range(rows * columns)),
            (index % 26 + 1 for index in range(rows * columns)), (index % 16 for index in range(rows * columns)))
        matrix = matrix.with_parallel_contact(0, 0, sign=1, strength=26, resistance=15)
        matrix = matrix.with_parallel_contact(0, 0, sign=-1, strength=25, resistance=7)
        bias = C.UltraConnectionMatrix.from_values(1, rows, (index % 3 - 1 for index in range(rows)),
            (index % 26 + 1 for index in range(rows)))
        owner = self.owner(matrix, bias=bias, scale=.25)
        cpu = (torch.arange(samples * columns).remainder(19).sub(9).float() / 8).reshape(samples, columns)
        incoming = self.allocator.from_cpu(cpu, device="mps", purpose="caller-owned grouped float activity")
        grouped = importlib.import_module(PACKAGE + ".ultra_float_projection_kernel")
        activity = importlib.import_module(PACKAGE + ".ultra_device_activity")
        direct = importlib.import_module(PACKAGE + ".ultra_direct_activity")
        with closing(owner.capture_projection()) as snapshot:
            with patch.object(grouped, "maybe_grouped_float_forward", return_value=False):
                expected = owner.project(incoming, snapshot, use_bias=True)
            if not MATH.witnessed_safe_metal_compile(torch): self.skipTest("actual owned Safe compiler witness unavailable")
            calibrate = grouped._calibrate_variant
            grouped_forward = grouped.maybe_grouped_float_forward
            grants = []

            def observe_proof_admission(*args, **kwargs):
                reserve = kwargs["reserve_calibration_ram"]
                self.assertIs(reserve.__self__, owner.resources)

                def track(byte_count, purpose):
                    lease = reserve(byte_count, purpose)
                    grants.append((lease, byte_count))
                    return lease

                return grouped_forward(*args, **dict(kwargs, reserve_calibration_ram=track))

            def qualification(ordinary, candidate, unchanged, allowed, **kwargs):
                self.assertIsNotNone(kwargs.get("verify_output"))
                elapsed = [0]

                def timed(function, ticks):
                    def run():
                        function()
                        elapsed[0] += ticks
                    return run

                # Keep real shader execution, parity readback and ownership;
                # set only the clock so this is not a performance claim.
                return calibrate(timed(ordinary, 100), timed(candidate, 40), unchanged, allowed,
                    **dict(kwargs, clock=lambda: elapsed[0], budget_ns=10000))

            with patch.object(grouped, "_PREFERENCES", grouped.OrderedDict()), \
                    patch.object(grouped, "_safe_to_calibrate", return_value=True), \
                    patch.object(grouped, "_BUDGET_NS", 5_000_000_000), \
                    patch.object(grouped, "_calibrate_variant", side_effect=qualification) as calibration, \
                    patch.object(grouped, "maybe_grouped_float_forward", side_effect=observe_proof_admission), \
                    patch.object(direct, "witnessed_safe_metal_compile", return_value=False):
                with activity.UltraDeviceActivity(self.allocator):
                    first = owner.project(incoming, snapshot, use_bias=True)
                    second = owner.project(incoming, snapshot, use_bias=True)
                self.assertEqual(calibration.call_count, 1)
                self.assertEqual(len(grouped._PREFERENCES), 1)
                self.assertTrue(next(iter(grouped._PREFERENCES.values()))[0])
                self.assertTrue(torch.equal(expected.cpu().view(torch.int32), first.cpu().view(torch.int32)))
                self.assertTrue(torch.equal(expected.cpu().view(torch.int32), second.cpu().view(torch.int32)))
            self.assertEqual(len(grants), 1)
            lease, amount = grants[0]
            self.assertGreaterEqual(amount, samples * rows * 4 * 2)
            importlib.import_module(PACKAGE + ".generation_history").retry_generation_history_cleanup()
            self.assertTrue(lease.released)
            with self.ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (lease.token._lease.token,)).fetchone())
        self.assertEqual(owner.matrix, matrix)

    def test_real_paged_projection_uses_verified_packed_slices_across_all_tile_boundaries(self):
        paging = importlib.import_module(PACKAGE + ".ultra_paged_connections")
        slices = importlib.import_module(PACKAGE + ".ultra_packed_slices")
        grouped = importlib.import_module(PACKAGE + ".ultra_float_projection_kernel")
        rows, columns, samples = 35, 259, 129
        matrix = C.UltraConnectionMatrix.from_values(rows, columns,
            (index % 3 - 1 for index in range(rows * columns)),
            (index % 26 + 1 for index in range(rows * columns)), (index % 16 for index in range(rows * columns)))
        matrix = matrix.with_parallel_contact(34, 258, sign=1, strength=26, resistance=15)
        matrix = matrix.with_parallel_contact(34, 258, sign=-1, strength=25, resistance=7)
        pool = paging.UltraPagePool(self.root / "packed-projection-pages", "fixture:actual-projection",
            page_bytes=8192, cache_bytes=65536, resources=self.binding.hooks())
        source = paging.UltraPagedConnectionMatrix.from_resident(pool, matrix)
        owner = self.owner(source, scale=.25)
        source.close()
        def close_pool():
            owner.retry_retired_leases(); owner.close()
            pool.retry_cleanup(); pool.close()
        self.addCleanup(close_pool)
        cpu = (torch.arange(samples * columns).remainder(17).sub(8).float() / 8).reshape(samples, columns)
        incoming = self.allocator.from_cpu(cpu, device="mps", purpose="caller-owned paged projection activity")
        def old_base(value, row, count, column, width):
            def contacts(): return (value.contact(r, c) for r in range(row, row + count) for c in range(column, column + width))
            return C.UltraConnectionMatrix.from_values(count, width, (item.sign for item in contacts()),
                (item.strength for item in contacts()), (item.resistance for item in contacts()))
        contact_code = paging.UltraPagedConnectionMatrix.contact.__code__
        value_code = paging.UltraPagedConnectionMatrix._code.__code__
        calls = 0
        def profile(frame, event, _argument):
            nonlocal calls
            if event == "call" and (frame.f_code is contact_code
                    or frame.f_code is value_code and frame.f_locals.get("role") in {"signs", "strengths", "resistance"}):
                calls += 1
        with closing(owner.capture_projection()) as snapshot, patch.object(grouped, "maybe_grouped_float_forward", return_value=False):
            # The literal reference warms one verified page per stream. Spy
            # on the already-selected slice, not on the guarded read itself.
            with patch.object(D, "_base", side_effect=old_base): expected = owner.project(incoming, snapshot)
            with patch.object(slices, "packed_base_tile", wraps=slices.packed_base_tile) as packed:
                actual = owner.project(incoming, snapshot)
            self.assertEqual({call.args[-4:] for call in packed.call_args_list},
                {(0, 32, 0, 256), (0, 32, 256, 3), (32, 3, 0, 256), (32, 3, 256, 3)})
            self.assertTrue(torch.equal(actual.cpu().view(torch.int32), expected.cpu().view(torch.int32)))

            with ACCELERATION.acceleration_scope(False), patch.object(slices, "packed_base_tile",
                    side_effect=AssertionError("paged packed staging while Off")):
                ordinary = owner.project(incoming, snapshot)
            self.assertEqual(ordinary.device.type, "mps")
            self.assertTrue(torch.equal(ordinary.cpu().view(torch.int32), expected.cpu().view(torch.int32)))

            # With an observer, literal per-contact reads are part of the
            # contract and cannot be optimized away.
            previous_profile = sys.getprofile()
            sys.setprofile(profile)
            try: observed = owner.project(incoming, snapshot)
            finally: sys.setprofile(previous_profile)
            self.assertGreater(calls, 0)
            self.assertTrue(torch.equal(observed.cpu().view(torch.int32), expected.cpu().view(torch.int32)))
        self.assertEqual(len(owner.matrix.parallel), 2)

    def test_strided_projection_crosses_packed_byte_row_and_column_tile_boundaries(self):
        rows, width = 35, 259
        matrix = C.UltraConnectionMatrix.from_values(rows, width,
            (index % 3 - 1 for index in range(rows * width)), (index % 26 + 1 for index in range(rows * width)),
            (index % 16 for index in range(rows * width)))
        matrix = matrix.with_parallel_contact(34, 258, sign=1, strength=26, resistance=15)
        bias = C.UltraConnectionMatrix.from_values(1, rows, (1 for _ in range(rows)), (index % 26 + 1 for index in range(rows)))
        bias = bias.with_parallel_contact(0, 34, sign=-1, strength=25, resistance=9)
        owner = self.owner(matrix, bias=bias, scale=.25)
        cpu = torch.tensor([float(index % 5 - 2) for index in range(2 * 3 * width * 2)]).reshape(2, 3, width * 2)
        actual = self.allocator.from_cpu(cpu, device="mps", purpose="strided caller activity")[:, :, 1::2]
        with closing(owner.capture_projection()) as snapshot:
            expected = owner.project(cpu[:, :, 1::2], snapshot, use_bias=True)
            output = owner.project(actual, snapshot, use_bias=True)
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)

    def test_embedding_uses_packed_gpu_codes_for_strided_repeated_indices_and_supported_dtypes(self):
        matrix = C.UltraConnectionMatrix.from_values(4, 29,
            (index % 3 - 1 for index in range(116)), (index % 26 + 1 for index in range(116)),
            (index % 16 for index in range(116)))
        matrix = matrix.with_parallel_contact(2, 28, sign=1, strength=26, resistance=15)
        matrix = matrix.with_parallel_contact(2, 28, sign=-1, strength=25, resistance=7)
        owner = self.owner(matrix, scale=.25)
        cpu = torch.tensor([[2, 0, 2], [1, 3, 0]], dtype=torch.int64)
        indices = self.allocator.from_cpu(cpu, device="mps", purpose="caller embedding indices").t()
        with closing(owner.capture_projection()) as snapshot:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    expected = owner.embedding(cpu.t(), snapshot, dtype=dtype)
                    with patch.object(T, "_index_values", side_effect=AssertionError("CPU index gather must not run")):
                        output = owner.embedding(indices, snapshot, dtype=dtype)
                    self.assertEqual(output.device.type, "mps")
                    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)

    def _paged_embedding_fixture(self, rows, columns):
        paging = importlib.import_module(PACKAGE + ".ultra_paged_connections")
        if not C._COLD_RUNTIME or not paging._slice_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 startup witness")
        pool = paging.UltraPagePool(self.root / "embedding-pages", "fixture:actual-embedding",
            page_bytes=65536, cache_bytes=2 * O.MIB, resources=self.binding.hooks())
        # Register first: if construction fails before an owner exists, the
        # real file/page grants still get their original explicit retirement.
        self.addCleanup(pool.close)
        count = rows * columns
        resident = C.UltraConnectionMatrix.from_values(rows, columns,
            (index % 3 - 1 for index in range(count)), (index % 26 + 1 for index in range(count)),
            (index % 16 for index in range(count)))
        resident = resident.with_parallel_contact(rows - 1, columns - 1, sign=1, strength=26, resistance=15)
        resident = resident.with_parallel_contact(rows - 1, columns - 1, sign=-1, strength=25, resistance=7)
        with closing(paging.UltraPagedConnectionMatrix.from_resident(pool, resident)) as source:
            owner = self.owner(source, scale=.25)
        def close_owner():
            owner.retry_retired_leases()
            owner.close()
            pool.retry_cleanup()
        self.addCleanup(close_owner)
        self.assertGreater(pool.disk_bytes, 0)
        return paging, pool, owner

    def test_real_ssd_embedding_gather_matches_scalar_mps_on_cold_and_warm_requests(self):
        paging, pool, owner = self._paged_embedding_fixture(32, 513)
        cpu = torch.tensor([[31, 0, 5, 31], [4, 31, 5, 0]], dtype=torch.int64)
        indices = self.allocator.from_cpu(cpu, device="mps", purpose="caller persisted embedding indices").t()
        self.assertFalse(indices.is_contiguous())
        offer = paging.device_embedding_packed_handoff
        stitched = []

        def record(matrix, ids, column, width):
            receipt = offer(matrix, ids, column, width)
            if receipt is None: return None
            key, handoff = receipt
            # Observe the actual post-first-cell result without replacing
            # the native-pinned handoff implementation or its dependencies.
            def complete(first):
                result = handoff(first)
                stitched.append((column, width, result is not None))
                return result
            return key, complete

        def bits(value):
            return value.cpu().contiguous().view(torch.uint8)

        with closing(owner.capture_projection()) as snapshot:
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(dtype=dtype):
                    pool.trim_cache(0)
                    # Compare actual MPS scalar staging to actual MPS
                    # gathered staging, not CPU-vs-MPS rounding behavior.
                    with patch.object(paging, "device_embedding_packed_handoff", return_value=None):
                        expected = bits(owner.embedding(indices, snapshot, dtype=dtype))
                    expected_lru = tuple(pool._cache)
                    pool.trim_cache(0)
                    self.assertEqual(pool.cached_bytes, 0)
                    for state in ("cold-first-cell", "warm"):
                        with self.subTest(state=state):
                            stitched.clear()
                            with patch.object(paging, "device_embedding_packed_handoff", record):
                                output = owner.embedding(indices, snapshot, dtype=dtype)
                            self.assertEqual(output.shape, (4, 2, 513))
                            self.assertEqual(output.device.type, "mps")
                            self.assertEqual(output.dtype, dtype)
                            self.assertTrue(torch.equal(bits(output), expected))
                            self.assertEqual(stitched, [(0, 256, True), (256, 256, True)])
                            self.assertEqual(tuple(pool._cache), expected_lru)
                            self.assertFalse(any(entry.borrows for entry in pool._cache.values()))

    def test_cross_page_ssd_embedding_tile_resumes_its_literal_mps_gather(self):
        paging, pool, owner = self._paged_embedding_fixture(405, 259)
        # At row 404 a 256-contact strengths span crosses the 64 KiB page;
        # neither cold-first-cell nor a warmed cache makes that handoff safe.
        indices = self.device([404, 0], torch.int64)
        offer = paging.device_embedding_packed_handoff
        stitched = []

        def record(matrix, ids, column, width):
            receipt = offer(matrix, ids, column, width)
            if receipt is None: return None
            key, handoff = receipt
            def complete(first):
                result = handoff(first)
                stitched.append((column, width, result is not None))
                return result
            return key, complete

        with closing(owner.capture_projection()) as snapshot:
            pool.trim_cache(0)
            with patch.object(paging, "device_embedding_packed_handoff", return_value=None):
                expected = owner.embedding(indices, snapshot, dtype=torch.float32).cpu().view(torch.int32)
            expected_lru = tuple(pool._cache)
            pool.trim_cache(0)
            for state in ("cold-first-cell", "warm"):
                with self.subTest(state=state):
                    stitched.clear()
                    with patch.object(paging, "device_embedding_packed_handoff", record):
                        output = owner.embedding(indices, snapshot, dtype=torch.float32)
                    self.assertTrue(torch.equal(output.cpu().view(torch.int32), expected))
                    self.assertEqual(stitched, [(0, 256, False)])
                    self.assertEqual(tuple(pool._cache), expected_lru)
                    self.assertFalse(any(entry.borrows for entry in pool._cache.values()))

    def test_parallel_streaming_has_no_1024_contact_truncation_or_strength_coalescing(self):
        matrix = C.UltraConnectionMatrix.from_values(1, 1, [1], [1])
        matrix = matrix.with_parallel_contacts(C.UltraContact(0, 0, 1, 26, index % 16) for index in range(1027))
        owner = self.owner(matrix)
        incoming, indices = self.device([[1.]]), self.device([0], torch.int64)
        with closing(owner.capture_projection()) as snapshot:
            projected = owner.project(incoming, snapshot)
            embedded = owner.embedding(indices, snapshot, dtype=torch.float32)
            self.assertEqual(projected.cpu().item(), 1 + 1027 * 26)
            self.assertEqual(embedded.cpu().item(), 1 + 1027 * 26)
        self.assertEqual(len(owner.matrix.parallel), 1027)

    def test_actual_linear_autograd_and_discrete_credit_match_cpu_for_integer_derivatives(self):
        matrix = C.UltraConnectionMatrix.from_values(2, 3, [1, -1, 0, -1, 1, 1], [26, 17, 1, 5, 19, 8], [0, 1, 2, 3, 4, 5])
        matrix = matrix.with_parallel_contact(0, 1, sign=1, strength=21, resistance=2)
        matrix = matrix.with_parallel_contact(0, 1, sign=-1, strength=2, resistance=1)
        bias = C.UltraConnectionMatrix.from_values(1, 2, [1, -1], [9, 23], [1, 4])
        actual_owner, reference_owner = self.owner(matrix, bias=bias, scale=.5, learning_rate=.5), self.owner(matrix, bias=bias, scale=.5, learning_rate=.5)
        cpu = torch.tensor([[2., -3., 1.], [-4., 1., 0.]], requires_grad=True)
        inputs = self.device(cpu.detach().tolist()).requires_grad_(True)
        downstream = torch.tensor([[1., 3.], [-2., 4.]])
        reference = T.UltraPackedLinear(reference_owner)(cpu); reference.backward(downstream)
        with patch.object(T, "_activity", side_effect=AssertionError("CPU derivative arithmetic must not run")):
            output = T.UltraPackedLinear(actual_owner)(inputs)
            output.backward(self.device(downstream.tolist()))
        torch.testing.assert_close(output.cpu(), reference.detach(), rtol=0, atol=0)
        torch.testing.assert_close(inputs.grad.cpu(), cpu.grad, rtol=0, atol=0)
        actual, expected = actual_owner.get_extra_state(), reference_owner.get_extra_state()
        actual.pop("owner_id"); expected.pop("owner_id")
        self.assertEqual(actual, expected)

    def test_actual_embedding_backward_uses_gpu_reduction_and_preserves_padding_and_contact_identities(self):
        matrix = C.UltraConnectionMatrix.from_values(4, 3, [0] * 12, [1] * 12, (index % 4 for index in range(12)))
        matrix = matrix.with_parallel_contact(2, 1, sign=1, strength=26, resistance=3)
        matrix = matrix.with_parallel_contact(2, 1, sign=-1, strength=25, resistance=1)
        actual_owner, reference_owner = self.owner(matrix, learning_rate=.5), self.owner(matrix, learning_rate=.5)
        ids = torch.tensor([2, 0, 2, 1], dtype=torch.int64)
        downstream = torch.tensor([[1., 2., -3.], [2., -1., 4.], [3., -2., 1.], [7., 7., 7.]])
        T.UltraPackedEmbedding(reference_owner, padding_idx=1)(ids).backward(downstream)
        with patch.object(T, "_activity", side_effect=AssertionError("CPU embedding derivative must not run")), patch.object(
                T, "_index_values", side_effect=AssertionError("CPU index gather must not run")):
            output = T.UltraPackedEmbedding(actual_owner, padding_idx=1)(self.device(ids.tolist(), torch.int64))
            output.backward(self.device(downstream.tolist()))
        actual, expected = actual_owner.get_extra_state(), reference_owner.get_extra_state()
        actual.pop("owner_id"); expected.pop("owner_id")
        self.assertEqual(actual, expected)
        self.assertTrue(all(actual_owner.matrix.contact(1, column).weight == 0 for column in range(3)))
        self.assertEqual([contact.contact_id for contact in actual_owner.matrix.parallel.iter_contacts()], [0, 1])

    def test_missing_allocator_cuda_and_device_pressure_never_use_cpu_fallback_or_mutate_authority(self):
        matrix = C.UltraConnectionMatrix.from_values(1, 2, [1, -1], [26, 25], [15, 7])
        unbound = T.UltraTorchMatrixOwner("unbound", matrix); self.owners.append(unbound)
        inputs = self.device([[1., 2.]])
        with closing(unbound.capture_projection()) as snapshot, self.assertRaisesRegex(T.UltraTemporalPause, "main-granted"):
            unbound.project(inputs, snapshot)
        with self.assertRaisesRegex(T.UltraTemporalPause, "CUDA"):
            D.allocator_for(unbound, "cuda:0")
        owner = self.owner(matrix); before = owner.get_extra_state(); original = self.allocator.empty
        def refuse(*args, **kwargs):
            if kwargs.get("purpose") == "Ultra device packed projection activity": raise MemoryError("inert actual device pressure")
            return original(*args, **kwargs)
        with closing(owner.capture_projection()) as snapshot, patch.object(self.allocator, "empty", side_effect=refuse):
            with self.assertRaisesRegex(MemoryError, "device pressure"): owner.project(inputs, snapshot)
        self.assertEqual(owner.get_extra_state(), before)

    def test_nonfinite_device_activity_is_rejected_before_any_discrete_update(self):
        owner = self.owner(C.UltraConnectionMatrix.from_values(1, 1, [1], [26]), learning_rate=1.)
        before = owner.get_extra_state()
        with closing(owner.capture_projection()) as snapshot, self.assertRaisesRegex(ValueError, "nonfinite"):
            owner.project(self.device([[float("nan")]]), snapshot)
        self.assertEqual(owner.get_extra_state(), before)

    def test_projection_and_embedding_learning_cross_the_128_sample_boundary(self):
        matrix = C.UltraConnectionMatrix.from_values(2, 3, [1, -1, 0, 1, 1, -1], [26, 25, 1, 23, 22, 21], [1, 2, 3, 4, 5, 6])
        actual, reference = self.owner(matrix, learning_rate=.125), self.owner(matrix, learning_rate=.125)
        cpu = torch.tensor([[float(index % 3), float(index % 5 - 2), 1.] for index in range(129)])
        values = self.allocator.from_cpu(cpu, device="mps", purpose="bounded two-batch caller activity")
        downstream = torch.tensor([[1., -1.] for _ in range(129)])
        gradient = self.allocator.from_cpu(downstream, device="mps", purpose="bounded two-batch caller derivative")
        with closing(actual.capture_projection()) as snapshot, closing(reference.capture_projection()) as cpu_snapshot:
            torch.testing.assert_close(actual.project(values, snapshot).cpu(), reference.project(cpu, cpu_snapshot), rtol=0, atol=0)
        actual.learn_from_gradient(values, gradient); reference.learn_from_gradient(cpu, downstream)
        first, second = actual.get_extra_state(), reference.get_extra_state()
        first.pop("owner_id"); second.pop("owner_id"); self.assertEqual(first, second)
        indices = torch.tensor([index % 2 for index in range(129)], dtype=torch.int64)
        gpu_indices = self.allocator.from_cpu(indices, device="mps", purpose="two-batch caller index activity")
        embedding_gradient = torch.tensor([[1., -1., 2.] for _ in range(129)])
        gpu_gradient = self.allocator.from_cpu(embedding_gradient, device="mps", purpose="two-batch embedding derivative")
        actual.learn_embedding_gradient(gpu_indices, gpu_gradient); reference.learn_embedding_gradient(indices, embedding_gradient)
        first, second = actual.get_extra_state(), reference.get_extra_state()
        first.pop("owner_id"); second.pop("owner_id"); self.assertEqual(first, second)


if __name__ == "__main__": unittest.main()
