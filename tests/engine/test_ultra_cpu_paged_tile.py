"""Actual owned paged CPU FP64 component, never a Brain or decoder."""
from contextlib import contextmanager
from contextvars import copy_context
import gc
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import torch

from omni_core import jsonl_span_runtime as J, offload as O, ultra_connections as C, ultra_cpu_paged_tile as P, ultra_native_kernel as K, ultra_paged_connections as PC, ultra_torch as U
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.ultra_connections import UltraContact
from omni_core.ultra_host_resources import UltraHostResources
from omni_core.ultra_native_construction import UltraNativeConstruction
from omni_core.ultra_paged_connections import UltraPagePool, UltraPagedConnectionMatrix


@contextmanager
def owned(rows=32, columns=256, *, repeats=1, tombstones=False, clustered=False, repeat_origin=(0, 0)):
    with TemporaryDirectory(prefix="ultra-paired-staging-cpu-") as directory:
        root = Path(directory).resolve()
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        policy = O.ResourcePolicy(root, hardware_tier="ultra-workstation", disk_reserve_bytes=0, execution_device="cpu",
            shared_ledger=ledger, shared_resource_owner_id="paged-cpu-owner-fixture", shared_storage_pool_bytes=8 * O.MIB)
        host = UltraHostResources(policy)
        pool = UltraPagePool(root / "pack", "paged-cpu-tile", resources=host.hooks(), reserve_spill=host.reserve_spill,
            max_disk_bytes=8 * O.MIB, page_bytes=65536, cache_bytes=2 * O.MIB)
        matrix = owner = bias = backend = None
        try:
            n = rows * columns
            matrix = UltraPagedConnectionMatrix.from_values(pool, rows, columns, (i % 3 - 1 for i in range(n)),
                (i % 26 + 1 for i in range(n)), (i % 16 for i in range(n)))
            if repeats == 1:
                repeated = matrix.with_parallel_contact(0, columns - 1, sign=-1, strength=17, resistance=6)
            else:
                repeat_rows = min(rows, 17) if clustered else rows
                repeat_columns = min(columns, 169) if clustered else columns
                contacts = tuple(UltraContact(repeat_origin[0] + i * 13 % repeat_rows,
                    repeat_origin[1] + (i // rows * 79 + i * 41) % repeat_columns,
                    i % 3 - 1, 1 + i % 26, i % 16) for i in range(repeats))
                repeated = matrix.with_parallel_contacts(contacts)
            matrix.close()
            matrix = repeated
            if tombstones:
                for identity in (5, repeats - 1):
                    replaced = matrix.without_parallel_contact(identity)
                    matrix.close()
                    matrix = replaced
            bias = UltraPagedConnectionMatrix.from_values(pool, 1, rows, (i % 3 - 1 for i in range(rows)))
            executor = K.UltraProjectionExecutor(native=K.load_packaged_ultra_kernel())
            # The real direct constructor resource namespace (only a leaf
            # fixture, no decoder). Production owners receive this adapter.
            backend = UltraNativeConstruction("paged-cpu-owner-fixture", resources=host.hooks(), executor=executor, page_pool=pool)
            owner = U.UltraTorchMatrixOwner("paged-cpu-owner-fixture", matrix, bias=bias, scale=.71875,
                resources=backend.resources, executor=executor,
                paged_state_pool=pool).eval()
            values = torch.randn((1, 1, columns), generator=torch.Generator().manual_seed(1735))
            yield owner, pool, ledger, values
        finally:
            if owner is not None: owner.close()
            if backend is not None: backend.close()
            if matrix is not None: matrix.close()
            if bias is not None: bias.close()
            pool.close(); host.close()
            with ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0


def project(owner, inputs, *, transpose=False):
    snapshot = owner.capture_projection(pinned_activity_bytes=inputs.numel() * inputs.element_size())
    try:
        output = owner.project(inputs, snapshot, transpose=transpose, use_bias=not transpose)
    except BaseException as error:
        owner._close_failed_projection(snapshot, error)
        raise
    snapshot.close()
    return output.detach().contiguous().view(torch.uint8).numpy().tobytes()


def exercise_empty_repeat_audit_stop():
    assert J.initialize_at_worker_startup() and P._STOCK_PLATFORM
    with torch.no_grad(), owned(96, 768, repeats=128, clustered=True, repeat_origin=(64, 512)) as (
            owner, pool, ledger, inputs):
        expected = project(owner, inputs)
        geometry = U._MEASURED_EMPTY_B1_PROJECTIONS
        slot_code = type(owner.matrix.parallel)._slot.__code__
        base_code = type(owner.matrix)._resident_base_tile.__code__
        stop = InterruptedError("original occupied repeat validator Stop")
        late = InterruptedError("original zero-tile cursor Stop after base-read audit")
        active, limit, watch_slot, armed, seen = False, None, False, False, 0

        def trace_slot(frame, event, _args):
            if event == "call" and frame.f_code is slot_code:
                raise late

        def audit(event, args):
            nonlocal armed, seen
            if not (active and event == "object.__getattr__" and args == (C._read, "__code__")):
                return
            seen += 1
            if seen == limit:
                raise stop
            if watch_slot and not armed:
                frame = sys._getframe(1)
                while frame is not None and frame.f_code is not base_code:
                    frame = frame.f_back
                if frame is not None and frame.f_locals["row"] == 0 and frame.f_locals["column"] == 0:
                    armed = True
                    sys.setprofile(trace_slot)

        def leased():
            with ledger._transaction() as db:
                return tuple(db.execute("SELECT token,kind,bytes FROM leases WHERE state='pending' ORDER BY token"))

        before = leased()
        sys.addaudithook(audit)
        def run(candidate, threshold=None, install_late=False):
            nonlocal active, limit, watch_slot, armed, seen
            gc.collect()
            armed, seen = False, 0
            limit, watch_slot = threshold, install_late
            actual, caught = None, None
            with patch.object(U, "_MEASURED_EMPTY_B1_PROJECTIONS", geometry if candidate else frozenset()):
                try:
                    active = True
                    actual = project(owner, inputs)
                except InterruptedError as error:
                    assert error is stop or error is late
                    caught = error
                finally:
                    active = False
                    sys.setprofile(None)
                    stop.__traceback__ = stop.__context__ = late.__traceback__ = late.__context__ = None
            assert leased() == before
            return actual, caught, seen, armed

        stock = run(False)
        assert stock[0] == expected and stock[2] > 64
        assert run(True) == stock
        # The nonempty final tile still performs each actual validation.
        limit = stock[2] - 1
        assert run(False, limit) == run(True, limit) == (None, stop, limit, False)
        # A profile observer installed by a real first-base-read hook is
        # active only *after* the original empty proof and outer admission.
        literal_late = run(False, install_late=True)
        assert literal_late[0] is None and literal_late[1] is late and literal_late[3]
        assert run(True, install_late=True) == literal_late


def exercise_incremental_repeat_audit(*, dense_receipt=False):
    assert J.initialize_at_worker_startup() and P._STOCK_PLATFORM
    with torch.no_grad(), owned(64, 512, repeats=384) as (owner, pool, ledger, values):
        option = "_DENSE_REPEAT_VALIDATION_GEOMETRIES" if dense_receipt else "_INCREMENTAL_REPEAT_GEOMETRIES"
        geometry = getattr(P, option)
        original_pack, extend, role = C._pack, P._extend_packed_repeat, C._dense_validation_role
        stop = InterruptedError("original recurrent packed validator Stop")
        active, seen, limit, install, calls, optimized = False, 0, None, False, 0, 0
        events = []

        def diverted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return (min if dense_receipt else original_pack)(*args, **kwargs)

        def observe_extend(*args, **kwargs):
            nonlocal optimized
            assert C._pack is original_pack, "packed append bypassed the live substituted packer"
            optimized += 1
            return extend(*args, **kwargs)

        def observe_role(receipt, *args, **kwargs):
            nonlocal optimized
            value = role(receipt, *args, **kwargs)
            if value & receipt.checked:
                assert getattr(C, "min", min) is min, "receipt bypassed the live substituted scan"
                optimized += 1
            return value

        def audit(event, args):
            nonlocal seen
            if active:
                events.append((event, args[1] if event == "object.__getattr__" else None))
            if active and event == "object.__getattr__" and args == (C._read, "__code__"):
                seen += 1
                if install and seen == 77:
                    if dense_receipt: C.min = diverted
                    else: C._pack = diverted
                if seen == limit:
                    raise stop

        learned, rng = owner.matrix.identity(), torch.get_rng_state().clone()
        project(owner, values)
        lru = tuple(pool._cache)
        def pending():
            with ledger._transaction() as db:
                return tuple(db.execute("SELECT token,kind,bytes FROM leases WHERE state='pending' ORDER BY token"))
        standing = pending()
        sys.addaudithook(audit)

        def run(group, threshold=None, rebind=False):
            nonlocal active, seen, limit, install, calls, optimized
            gc.collect()  # test isolates the original owner; no runtime GC policy change
            seen, calls, optimized = 0, 0, 0
            events.clear()
            limit, install = threshold, rebind
            out = error = None
            watched = (patch.object(C, "_dense_validation_role", observe_role) if dense_receipt else
                patch.object(P, "_extend_packed_repeat", observe_extend))
            with patch.object(P, option, geometry if group else frozenset()), watched:
                try:
                    active = True
                    out = project(owner, values)
                except InterruptedError as stopped:
                    error = stopped
                finally:
                    active = False
                    C._pack = original_pack
                    if dense_receipt: vars(C).pop("min", None)
                    stop.__traceback__ = stop.__context__ = None
            read_order = tuple(pool._cache)
            assert pending() == standing and owner.matrix.identity() == learned
            assert torch.equal(rng, torch.get_rng_state())
            assert C._DENSE_VALIDATION_SCOPE.get() is None
            for digest in lru: pool._cache.move_to_end(digest)
            return out, error, seen, calls, optimized, read_order, tuple(events)

        stock, candidate = run(False), run(True)
        assert stock[:4] == candidate[:4] and stock[5:] == candidate[5:]
        assert stock[2] > 77 and candidate[4] > 0 and stock[4] == 0
        for threshold in (77, stock[2] - 1):
            earlier, later = run(False, threshold), run(True, threshold)
            assert earlier[:4] == later[:4] == (None, stop, threshold, 0) and earlier[5:] == later[5:]
        earlier, later = run(False, rebind=True), run(True, rebind=True)
        assert earlier[:4] == later[:4] and earlier[5:] == later[5:] and earlier[3] > 0 and later[4] > 0


class PagedCpuTileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not P._STOCK_PLATFORM or not J.initialize_at_worker_startup() or K.load_packaged_ultra_kernel() is None:
            raise unittest.SkipTest("qualified signed Ultra CPU environment unavailable")

    def test_incremental_repeat_preserves_all_validator_events_and_live_packer_fallback(self):
        result = subprocess.run([sys.executable, "-B", "-c",
            "from tests.engine.test_ultra_cpu_paged_tile import exercise_incremental_repeat_audit; "
            "exercise_incremental_repeat_audit()"], cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_dense_receipt_preserves_all_validator_events_and_live_scan_fallback(self):
        result = subprocess.run([sys.executable, "-B", "-c",
            "from tests.engine.test_ultra_cpu_paged_tile import exercise_incremental_repeat_audit; "
            "exercise_incremental_repeat_audit(dense_receipt=True)"], cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_dense_receipt_cannot_follow_copied_bytes_geometry_or_thread(self):
        tile = C.UltraConnectionMatrix.from_values(16, 128, (i % 3 - 1 for i in range(16 * 128)))
        receipt = C._DenseValidationReceipt(tile)
        token = C._DENSE_VALIDATION_SCOPE.set(receipt)
        try:
            C._validate_stream(tile.signs, 16, 128, 2, largest_code=2, padding=0x55, label="sign")
            self.assertEqual(receipt.checked, 1)
            role = C._dense_validation_role
            self.assertEqual(role(receipt, tile.signs, 16, 128, 2, 2, 0x55, "sign", 32), 1)
            self.assertEqual(role(receipt, bytes(bytearray(tile.signs)), 16, 128, 2, 2, 0x55, "sign", 32), 0)
            self.assertEqual(role(receipt, tile.signs, 16, 127, 2, 2, 0x55, "sign", 32), 0)
            self.assertEqual(role(receipt, tile.signs, 16, 128, 2, 2, 0, "sign", 32), 0)
            self.assertEqual(role(receipt, tile.signs, 16, 128, 2, 2, 0x55, "sign", 33), 0)
            changed = bytes([tile.signs[0] | 3]) + tile.signs[1:]
            with self.assertRaisesRegex(C.UltraConnectionError, "reserved code"):
                C._validate_stream(changed, 16, 128, 2, largest_code=2, padding=0x55, label="sign")
            observed = []
            capture = copy_context()
            def check():
                actual = C._DENSE_VALIDATION_SCOPE.get()
                observed.append((actual is receipt, role(actual, tile.signs, 16, 128, 2, 2, 0x55, "sign", 32)))
            worker = Thread(target=capture.run, args=(check,))
            worker.start(); worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(observed, [(True, 0)])
        finally:
            C._DENSE_VALIDATION_SCOPE.reset(token)

    @torch.no_grad()
    def test_actual_b1_outputs_and_existing_scratch_receipts_match(self):
        for rows, columns, expected in ((32, 256, 1), (64, 512, 4), (35, 259, 4), (64, 672, 6), (7, 256, 0)):
            with self.subTest(rows=rows, columns=columns), owned(rows, columns) as (owner, pool, ledger, values):
                with patch.object(U, "maybe_paged_cpu_tile", return_value=None):
                    reference = project(owner, values)
                original, receipts = U.maybe_paged_cpu_tile, []
                rng = torch.get_rng_state().clone()
                matrix = owner.matrix
                learned = matrix.identity()

                def watch(*args):
                    out = original(*args)
                    if out is not None:
                        native = args[3].lease.token._lease
                        with ledger._transaction() as db:
                            receipts.append(db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (native.token,)).fetchone())
                        self.assertEqual(receipts[-1], (args[4], "pending"))
                    return out

                with patch.object(U, "maybe_paged_cpu_tile", watch):
                    self.assertEqual(project(owner, values), reference)
                self.assertEqual(len(receipts), expected)
                self.assertIs(owner.matrix, matrix)
                self.assertEqual(matrix.identity(), learned)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    @torch.no_grad()
    def test_warm_repeat_census_matches_live_b1_and_tombstone_lru(self):
        with owned(64, 672, repeats=128, tombstones=True) as (owner, pool, _ledger, inputs):
            count = P.maybe_paged_cpu_repeat_count
            matrix = owner.matrix
            with patch.object(U, "maybe_paged_cpu_repeat_count", return_value=None):
                expected = project(owner, inputs)
            order = tuple(pool._cache)
            learned = matrix.identity()
            rng = torch.get_rng_state().clone()
            def restore_order():
                for digest in order:
                    pool._cache.move_to_end(digest)

            restore_order()
            literal = sum(32 <= entry.row < 64 and 512 <= entry.column < 672 for entry in matrix.parallel.iter_contacts())
            literal_order = tuple(pool._cache)
            restore_order()
            gc.collect()
            self.assertEqual(count(matrix, 32, 32, 512, 160), literal)
            self.assertEqual(tuple(pool._cache), literal_order)
            restore_order()
            seen = []
            def routed(*args):
                selected = count(*args)
                if selected is not None: seen.append(selected)
                return selected
            with patch.object(U, "maybe_paged_cpu_repeat_count", routed):
                self.assertEqual(project(owner, inputs), expected)
            self.assertEqual(len(seen), 6)
            self.assertEqual(sum(seen), len(matrix.parallel))
            self.assertEqual(tuple(pool._cache), order)
            self.assertEqual(matrix.identity(), learned)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    @torch.no_grad()
    def test_large_warm_repeat_census_keeps_native_output_grant_and_lru(self):
        with owned(128, 1024, repeats=1024, tombstones=True) as (owner, pool, ledger, inputs):
            matrix = owner.matrix
            learned = matrix.identity()
            rng = torch.get_rng_state().clone()
            contacts = tuple(matrix.parallel.iter_contacts())
            with patch.object(U, "maybe_paged_cpu_repeat_count", return_value=None):
                expected = project(owner, inputs)
            order = tuple(pool._cache)

            def pending():
                with ledger._transaction() as db:
                    return tuple(db.execute("SELECT token,kind,bytes FROM leases WHERE state='pending' ORDER BY token"))

            before = pending()
            actual, receipts = [], []
            count, tile = P.maybe_paged_cpu_repeat_count, U.maybe_paged_cpu_tile

            def routed(matrix, row, rows, column, columns):
                selected = count(matrix, row, rows, column, columns)
                if selected is not None:
                    actual.append((row, rows, column, columns, selected))
                return selected

            def witness(*args):
                result = tile(*args)
                if result is not None:
                    token = args[3].lease.token._lease.token
                    with ledger._transaction() as db:
                        receipt = db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()
                    receipts.append((args[4], receipt))
                return result

            gc.collect()  # Put the fixture above the existing live GC margin.
            with patch.object(U, "maybe_paged_cpu_repeat_count", routed), patch.object(U, "maybe_paged_cpu_tile", witness):
                self.assertEqual(project(owner, inputs), expected)
            self.assertTrue(actual)
            for row, rows, column, columns, selected in actual:
                self.assertEqual(selected, sum(row <= c.row < row + rows and column <= c.column < column + columns
                    for c in contacts))
            self.assertEqual(len(receipts), 16)
            self.assertTrue(all(receipt == (size, "pending") for size, receipt in receipts))
            self.assertEqual(tuple(pool._cache), order)
            self.assertEqual(pending(), before)
            self.assertEqual(matrix.identity(), learned)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    @torch.no_grad()
    def test_warm_projection_gap_preserves_output_and_selected_contact_order(self):
        with owned(128, 1024, repeats=1024, tombstones=True) as (owner, pool, ledger, values):
            matrix, parallel = owner.matrix, owner.matrix.parallel
            learned, rng = matrix.identity(), torch.get_rng_state().clone()
            with patch.object(P, "_WARM_PROJECTION_REPEAT_GEOMETRY", None):
                expected = project(owner, values)
            order = tuple(pool._cache)
            with ledger._transaction() as db:
                standing = db.execute("SELECT token,bytes FROM leases WHERE state='pending' ORDER BY token").fetchall()
            self.assertEqual(project(owner, values), expected)
            self.assertEqual(tuple(pool._cache), order)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT token,bytes FROM leases WHERE state='pending' ORDER BY token").fetchall(), standing)
            full = tuple(parallel.iter_contact_slots())
            order = tuple(pool._cache)
            bounds = (64, 96, 256, 512)
            gc.collect()
            self.assertGreater(PC._projection_warm_gap(parallel, 1, bounds), 1)
            expected_slots = tuple(record for record in full if record[0] == 0 or (
                bounds[0] <= record[1].row < bounds[1] and bounds[2] <= record[1].column < bounds[3]))
            self.assertEqual(tuple(parallel.iter_contact_slots(_projection=bounds)), expected_slots)
            self.assertEqual(tuple(pool._cache), order)
            self.assertEqual(matrix.identity(), learned)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_warm_projection_gap_resumes_original_slot_after_late_stop_observer(self):
        with owned(128, 1024, repeats=1024, tombstones=True) as (owner, _pool, ledger, values):
            slot = type(owner.matrix.parallel)._slot.__code__
            original = C.UltraConnectionMatrix.with_parallel_contact
            stop = InterruptedError("late selected-contact validator installed exact Stop")
            events = []
            def observe(frame, event, _arg):
                if event == "call" and frame.f_code is slot:
                    events.append(frame.f_locals["index"])
                    if frame.f_locals["index"] == 1:
                        raise stop
            def append_then_install(owner, *args, **kwargs):
                result = original(owner, *args, **kwargs)
                sys.setprofile(observe)
                return result
            def pending():
                with ledger._transaction() as db:
                    return db.execute("SELECT token,bytes FROM leases WHERE state='pending' ORDER BY token").fetchall()
            project(owner, values)
            before = pending()
            for geometry in (None, (128, 1024)):
                with self.subTest(geometry=geometry):
                    gc.collect()
                    events.clear()
                    try:
                        with patch.object(P, "_WARM_PROJECTION_REPEAT_GEOMETRY", geometry), \
                                patch.object(C.UltraConnectionMatrix, "with_parallel_contact", append_then_install), \
                                self.assertRaises(InterruptedError) as actual:
                            project(owner, values)
                    finally:
                        sys.setprofile(None)
                    self.assertIs(actual.exception, stop)
                    self.assertEqual(events, [1])
                    self.assertEqual(pending(), before)
                    stop.__traceback__ = None

    @torch.no_grad()
    def test_warm_projection_gap_keeps_literal_digest_and_selected_code_failure(self):
        with owned(128, 1024, repeats=1024, tombstones=True) as (owner, pool, _ledger, values):
            project(owner, values)  # The five complete parallel streams are warm.
            parallel = owner.matrix.parallel
            page, = owner.matrix._streams["parallel_signs"].pages
            original_digest = page.digest
            entry = pool._cache[original_digest]
            data = entry.data
            # Exact stock readers accept and materialize a reserved sign in a
            # raw cached slot; only the actual selected-tile constructor rejects
            # it. Model the malformed receipt in isolation, then restore it.
            changed = bytes((data[0] | 0x0c,)) + data[1:]  # Slot 1 sign code 3.
            corrupt_digest = PC._COLD_DIGEST(changed).hexdigest()
            expected_order = tuple(pool._cache)
            try:
                entry.data = changed
                gc.collect()
                self.assertIsNone(PC._projection_warm_gap(parallel, 1, (64, 96, 256, 512)))
                self.assertEqual(tuple(pool._cache), expected_order)
                pool._cache.pop(original_digest)
                object.__setattr__(page, "digest", corrupt_digest)
                pool._cache[corrupt_digest] = entry
                self.assertEqual(parallel._contact(1, *parallel._slot(1)[:3]).sign, 2)
                gc.collect()
                self.assertGreater(PC._projection_warm_gap(parallel, 1, (64, 96, 256, 512)), 1)
                messages = []
                for geometry in (None, (128, 1024)):
                    gc.collect()
                    with patch.object(P, "_WARM_PROJECTION_REPEAT_GEOMETRY", geometry), \
                            self.assertRaisesRegex(C.UltraConnectionError, "sign must be an integer") as actual:
                        project(owner, values)
                    messages.append(str(actual.exception))
                self.assertEqual(*messages)
            finally:
                pool._cache.pop(corrupt_digest, None)
                object.__setattr__(page, "digest", original_digest)
                entry.data = data
                pool._cache[original_digest] = entry
                for key in expected_order:
                    pool._cache.move_to_end(key)

    def test_large_one_page_bound_and_old_empty_repeat_bound(self):
        count = P.maybe_paged_cpu_repeat_count
        for repeats in (1024, 1025):
            with self.subTest(repeats=repeats), torch.no_grad(), owned(128, 1024, repeats=repeats,
                    clustered=True) as (owner, pool, _ledger, _inputs):
                matrix = owner.matrix
                tuple(matrix.parallel.iter_contacts())  # Same real paid cache entries as projection.
                self.assertEqual(len(matrix._streams["parallel_endpoints"].pages), 1)
                before = tuple(pool._cache)
                gc.collect()
                self.assertIsNone(count(matrix, 31, 1, 0, 256, _empty_only=True))
                self.assertEqual(tuple(pool._cache), before)
                self.assertEqual(count(matrix, 31, 1, 0, 256), 0 if repeats == 1024 else None)

    @torch.no_grad()
    def test_warm_repeat_census_matches_qualified_forward_prefill_only(self):
        with owned(64, 672, repeats=256, tombstones=True) as (owner, pool, _ledger, _inputs):
            matrix = owner.matrix
            count, learned = P.maybe_paged_cpu_repeat_count, matrix.identity()
            rng = torch.get_rng_state().clone()
            generator = torch.Generator().manual_seed(161)
            for batch, transpose, tiles in ((2, False, 6), (4, False, 6), (9, False, 6),
                    (10, False, 6), (16, False, 6), (32, False, 6), (33, False, 0),
                    (2, True, 0), (32, True, 0)):
                with self.subTest(batch=batch, transpose=transpose):
                    inputs = torch.randn((1, batch, 64 if transpose else 672), generator=generator)
                    inputs[..., 0] = -0.0
                    with patch.object(U, "maybe_paged_cpu_repeat_count", return_value=None):
                        expected = project(owner, inputs, transpose=transpose)
                    old_order, counts = tuple(pool._cache), []

                    def capture(*args):
                        hit = count(*args)
                        self.assertIsNotNone(hit)
                        counts.append(hit)
                        return hit

                    gc.collect()
                    with patch.object(U, "maybe_paged_cpu_repeat_count", capture):
                        self.assertEqual(project(owner, inputs, transpose=transpose), expected)
                    self.assertEqual(len(counts), tiles)
                    if tiles:
                        self.assertEqual(sum(counts), len(matrix.parallel))
                    self.assertEqual(tuple(pool._cache), old_order)
            self.assertIs(owner.matrix, matrix)
            self.assertEqual(matrix.identity(), learned)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_warm_repeat_census_refuses_bad_cache_cold_page_and_live_stop(self):
        self._check_repeat_census_fallbacks(128, (1, 4, 32))

    @torch.no_grad()
    def test_large_warm_repeat_census_keeps_cold_corrupt_and_observed_fallback(self):
        self._check_repeat_census_fallbacks(1024, (1,), shape=(128, 1024))

    def _check_repeat_census_fallbacks(self, repeats, batches, *, shape=(64, 512)):
        with owned(*shape, repeats=repeats) as (owner, pool, _ledger, inputs):
            project(owner, inputs)  # Warm the exact published cache pages.
            matrix = owner.matrix
            digest = matrix._streams["parallel_strengths"].pages[0].digest
            order = tuple(pool._cache)
            count = P.maybe_paged_cpu_repeat_count
            cold = pool._cache.pop(digest)
            try:
                self.assertIsNone(count(matrix, 0, 32, 0, 256))
                self.assertEqual(tuple(pool._cache), tuple(key for key in order if key != digest))
            finally:
                pool._cache[digest] = cold
                for key in order: pool._cache.move_to_end(key)
            data = cold.data
            cold.data = bytes((data[0] ^ 1,)) + data[1:]
            try:
                self.assertIsNone(count(matrix, 0, 32, 0, 256))
                self.assertEqual(tuple(pool._cache), order)
            finally:
                cold.data = data
            expected = InterruptedError("ordinary paged slot census Stop")
            code = type(matrix.parallel)._slot.__code__
            prior = sys.getprofile()
            def stop_at_slot(frame, event, _arg):
                if event == "call" and frame.f_code is code:
                    raise expected
            def observed(*args):
                sys.setprofile(stop_at_slot)
                selected = count(*args)
                self.assertIsNone(selected)
                return selected
            for batch in batches:
                with self.subTest(batch=batch):
                    values = inputs if batch == 1 else inputs.repeat(1, batch, 1)
                    try:
                        with patch.object(U, "maybe_paged_cpu_repeat_count", observed):
                            with self.assertRaises(InterruptedError) as error:
                                project(owner, values)
                        self.assertIs(error.exception, expected)
                    finally:
                        expected.__traceback__ = None
                        sys.setprofile(prior)

    @torch.no_grad()
    def test_b1_empty_repeat_tile_preserves_real_output_authority_and_lru(self):
        with owned(96, 768, repeats=256, tombstones=True, clustered=True) as (owner, pool, ledger, inputs):
            with patch.object(U, "_MEASURED_EMPTY_B1_PROJECTIONS", frozenset()):
                expected = project(owner, inputs)
            cache_order = tuple(pool._cache)
            authority = owner.matrix
            learned = authority.identity()
            rng = torch.get_rng_state().clone()

            def pending_leases():
                with ledger._transaction() as db:
                    return tuple(db.execute("SELECT token,kind,bytes FROM leases WHERE state='pending' ORDER BY token"))

            pending = pending_leases()
            gc.collect()
            empty = [(row, column) for row in range(0, 96, 32) for column in range(0, 768, 256)
                if P.maybe_paged_cpu_repeat_count(authority, row, 32, column, 256, _empty_only=True) == 0]
            self.assertEqual(len(empty), 8)
            self.assertNotIn((0, 0), empty)
            for digest in cache_order: pool._cache.move_to_end(digest)
            self.assertEqual(project(owner, inputs), expected)
            self.assertEqual(tuple(pool._cache), cache_order)
            self.assertEqual(pending_leases(), pending)
            self.assertIs(owner.matrix, authority)
            self.assertEqual(authority.identity(), learned)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_empty_repeat_reproof_does_not_skip_selected_or_stale_contacts(self):
        with owned(96, 768, repeats=128, tombstones=True, clustered=True) as (owner, pool, _ledger, inputs):
            expected = project(owner, inputs)
            matrix = owner.matrix
            order = tuple(pool._cache)
            gc.collect()
            self.assertIsNone(P.maybe_paged_cpu_repeat_count(matrix, 0, 32, 0, 256, _empty_only=True))
            self.assertEqual(tuple(pool._cache), order)
            digest = matrix._streams["parallel_strengths"].pages[0].digest
            entry = pool._cache.pop(digest)
            try:
                self.assertIsNone(P.maybe_paged_cpu_repeat_count(matrix, 32, 32, 256, 256, _empty_only=True))
                self.assertEqual(tuple(pool._cache), tuple(value for value in order if value != digest))
            finally:
                pool._cache[digest] = entry
                for value in order: pool._cache.move_to_end(value)
            original = U.maybe_paged_cpu_tile
            seen = []
            def witness(*args):
                self.assertEqual(len(args), 9)  # A custom tile keeps its original portable call signature.
                seen.append((args[5], args[7]))
                return original(*args, empty_repeat_hint=True)
            with patch.object(U, "maybe_paged_cpu_tile", witness):
                self.assertEqual(project(owner, inputs), expected)
            self.assertEqual(seen, [(row, column) for row in range(0, 96, 32) for column in range(0, 768, 256)])
            self.assertEqual(tuple(pool._cache), order)

    def test_empty_repeat_reproof_keeps_real_validator_and_late_cursor_stops(self):
        command = [sys.executable, "-B", "-c", "from tests.engine.test_ultra_cpu_paged_tile import "
            "exercise_empty_repeat_audit_stop; exercise_empty_repeat_audit_stop()"]
        completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=28)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    @torch.no_grad()
    def test_single_adjoint_and_qualified_prefill_use_same_real_receipts_at_tail(self):
        with owned(64, 672) as (owner, _pool, ledger, _values):
            g = torch.Generator().manual_seed(113)
            original = U.maybe_paged_cpu_tile
            for transpose, batch, expected in ((True, 1, 6), (False, 4, 6), (False, 9, 6),
                    (False, 10, 6), (False, 16, 6), (False, 32, 6), (False, 33, 0),
                    (True, 2, 0), (True, 32, 0)):
                with self.subTest(transpose=transpose, batch=batch):
                    inputs = torch.randn((1, batch, 64 if transpose else 672), generator=g)
                    inputs[..., 0] = -0.0
                    rng = torch.get_rng_state().clone()
                    used = []

                    def watch(*args):
                        out = original(*args)
                        if out is not None:
                            native = args[3].lease.token._lease
                            with ledger._transaction() as db:
                                self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                    (native.token,)).fetchone(), (args[4], "pending"))
                            used.append(args[-1])
                        return out

                    with patch.object(U, "maybe_paged_cpu_tile", return_value=None), patch.object(
                            U, "_MEASURED_PAGED_CPU_EXTENDED_PREFILL", 9):
                        reference = project(owner, inputs, transpose=transpose)
                    with patch.object(U, "maybe_paged_cpu_tile", watch):
                        self.assertEqual(project(owner, inputs, transpose=transpose), reference)
                    self.assertEqual(len(used), expected)
                    if expected:
                        self.assertEqual(used, [256, 256, 160, 256, 256, 160])
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    @torch.no_grad()
    def test_extended_prefill_preserves_literal_unmeasured_geometries(self):
        for rows, columns in ((32, 256), (97, 512), (64, 769)):
            with self.subTest(rows=rows, columns=columns), owned(rows, columns) as (owner, pool, _ledger, values):
                inputs = values.repeat(1, 32, 1)
                with patch.object(U, "_MEASURED_PAGED_CPU_EXTENDED_PREFILL", 9):
                    reference = project(owner, inputs)
                lru = tuple(pool._cache)
                with patch.object(U, "maybe_paged_cpu_tile") as join, patch.object(U, "maybe_paged_cpu_repeat_count") as count:
                    self.assertEqual(project(owner, inputs), reference)
                self.assertEqual(tuple(pool._cache), lru)
                join.assert_not_called()
                count.assert_not_called()

    @torch.no_grad()
    def test_long_prefill_borrows_original_grants_and_keeps_unmeasured_shapes_literal(self):
        g = torch.Generator().manual_seed(2041589)
        original = U.maybe_paged_cpu_tile
        for rows, columns, batch, used in ((64, 672, 48, 6), (65, 513, 96, 9),
                (128, 256, 128, 4), (64, 672, 65, 0)):
            with self.subTest(rows=rows, columns=columns, batch=batch), owned(rows, columns) as (
                    owner, pool, ledger, _values):
                inputs = torch.randn((1, batch, columns), generator=g)
                inputs[..., 0] = -0.0
                rng, identity = torch.get_rng_state().clone(), owner.matrix.identity()
                with patch.object(U, "_MEASURED_PAGED_CPU_LONG_PREFILL", frozenset()):
                    reference = project(owner, inputs)
                lru, grants, visited = tuple(pool._cache), [], []

                def watch(*args):
                    visited.append(None)
                    result = original(*args)
                    if result is not None:
                        token = args[3].lease.token._lease.token
                        with ledger._transaction() as db:
                            self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?",
                                (token,)).fetchone(), (args[4], "pending"))
                        grants.append(token)
                    return result

                with patch.object(U, "maybe_paged_cpu_tile", watch):
                    self.assertEqual(project(owner, inputs), reference)
                self.assertEqual(len(set(grants)), used)
                self.assertEqual(len(visited), used)
                with ledger._transaction() as db:
                    self.assertTrue(all(db.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone()
                        is None for token in grants))
                self.assertEqual(tuple(pool._cache), lru)
                self.assertEqual(owner.matrix.identity(), identity)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_midprompt_full_tiles_borrow_the_f64_buffers_but_partial_tiles_do_not(self):
        with owned(64, 672, repeats=128) as (owner, pool, ledger, _values):
            rng, identity = torch.get_rng_state().clone(), owner.matrix.identity()
            generator = torch.Generator().manual_seed(4157)
            views, visits = U._F64_FORWARD_VIEWS, []

            class ObservedViews(tuple):
                def __getitem__(self, slot):
                    visits.append(slot * 16)
                    return super().__getitem__(slot)

            def pending():
                with ledger._transaction() as db:
                    return tuple(db.execute("SELECT token,bytes FROM leases WHERE state='pending' ORDER BY token"))

            for batch, expected_hits in ((64, 4), (65, 0)):
                with self.subTest(batch=batch):
                    inputs = torch.randn((1, batch, 672), generator=generator)
                    inputs[..., 0] = -0.0
                    before = inputs.clone().view(torch.int32)
                    visits.clear()
                    with patch.object(U, '_F64_FORWARD_VIEWS', ObservedViews(views)):
                        with patch.object(U, '_MEASURED_F64_FORWARD_BRIDGE', frozenset()):
                            expected = project(owner, inputs)
                        self.assertFalse(visits)
                        grants, lru = pending(), tuple(pool._cache)
                        self.assertEqual(project(owner, inputs), expected)
                    self.assertEqual(visits, [batch] * expected_hits)
                    self.assertEqual(pending(), grants)
                    self.assertEqual(tuple(pool._cache), lru)
                    self.assertTrue(torch.equal(inputs.view(torch.int32), before))

            inputs = torch.randn((1, 64, 672), generator=generator)
            before = pending()
            snapshot = owner.capture_projection(pinned_activity_bytes=inputs.numel() * inputs.element_size())
            try:
                held = dict(pending())
                stop = InterruptedError("original late bias Stop after the full-tile buffers retire")

                def stop_at_bias(*_args, **_kwargs):
                    active = dict(pending())
                    self.assertEqual({k: active.get(k) for k in held}, held)
                    self.assertEqual([size for token, size in active.items() if token not in held], [8192])
                    self.assertEqual(visits, [64] * 4)
                    raise stop

                visits.clear()
                with patch.object(U, '_F64_FORWARD_VIEWS', ObservedViews(views)), \
                        patch.dict(vars(snapshot.bias), {'decode_tile': stop_at_bias}):
                    with self.assertRaises(InterruptedError) as caught:
                        owner.project(inputs, snapshot, use_bias=True)
                self.assertIs(caught.exception, stop)
                self.assertEqual(dict(pending()), held)
            finally:
                snapshot.close()
            self.assertEqual(pending(), before)
            self.assertEqual(owner.matrix.identity(), identity)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_observed_inner_scratch_preserves_original_stop(self):
        for batch, rows, columns in ((1, 32, 256), (32, 35, 259), (64, 65, 513)):
            with self.subTest(batch=batch), owned(rows, columns) as (owner, _pool, _ledger, values):
                expected = InterruptedError("original paged scratch observer Stop")
                method = UltraPagePool._temporary.__wrapped__.__code__
                original, prior = U.maybe_paged_cpu_tile, sys.getprofile()

                def stop_at_inner(frame, event, arg):
                    if event == "call" and frame.f_code is method and frame.f_locals.get("purpose") == "Ultra paged resident tile scratch":
                        raise expected

                def observe_after_outer(*args):
                    sys.setprofile(stop_at_inner)
                    return original(*args)

                try:
                    inputs = values if batch == 1 else values.repeat(1, batch, 1)
                    with patch.object(U, "maybe_paged_cpu_tile", observe_after_outer):
                        with self.assertRaises(InterruptedError) as stop:
                            project(owner, inputs)
                    self.assertIs(stop.exception, expected)
                finally:
                    sys.setprofile(prior)

    @torch.no_grad()
    def test_stop_in_real_page_call_keeps_original_failed_outer_lease(self):
        with owned(35, 259) as (owner, pool, ledger, values):
            expected, refused = InterruptedError("original page read Stop"), RuntimeError("outer RAM acknowledgement failed")
            original, resumes, tokens = U.maybe_paged_cpu_tile, [], []
            borrow = pool.borrow

            def fail_outer_once(*args):
                if args[-4:] != (32, 3, 256, 3):
                    return original(*args)
                token = args[3].lease.token._lease
                release = token.release
                tokens.append(token.token)

                def settle():
                    resumes.append(1)
                    if len(resumes) == 1:
                        raise refused
                    release()

                token.release = settle
                return original(*args)

            def stop_only_at_tile_read(*args, **kwargs):
                # The original repeated-contact census visits the pool before
                # the actual tile loan. Preserve that separate boundary.
                if tokens:
                    raise expected
                return borrow(*args, **kwargs)

            with patch.object(U, "maybe_paged_cpu_tile", fail_outer_once), patch.object(pool, "borrow", stop_only_at_tile_read):
                try:
                    project(owner, values.repeat(1, 32, 1))
                except InterruptedError as stop:
                    self.assertIs(stop, expected)
                    trace, from_join = stop.__traceback__, False
                    while trace is not None:
                        from_join |= trace.tb_frame.f_code is original.__code__
                        trace = trace.tb_next
                    self.assertTrue(from_join, "Stop must originate inside the admitted partial tile")
                else:
                    self.fail("expected original Stop")
            self.assertIs(expected.cleanup_retirement_owner, owner)
            self.assertEqual(resumes, [1])
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT state FROM leases WHERE token=?", (tokens[0],)).fetchone(), ("pending",))
            owner.retry_retired_leases()
            self.assertEqual(resumes, [1, 1])
