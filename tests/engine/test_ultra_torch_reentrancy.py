"""Resource callback failure paths of actual tiny packed26 owners."""
from __future__ import annotations

import copy
import gc
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_torch_reentrancy_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
U = importlib.import_module(PACKAGE + ".ultra_torch")
C = importlib.import_module(PACKAGE + ".ultra_connections")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
O = importlib.import_module(PACKAGE + ".ultra_torch_ops")


class Ledger:
    def __init__(self):
        self.held, self.serial = {}, 0
        self.reserve_callback, self.release_callback = None, None
        self.fail_release_label = None

    def reserve(self, size, label):
        if self.reserve_callback is not None:
            self.reserve_callback(label)
        self.serial += 1
        self.held[self.serial] = (size, label)
        return self.serial

    def release(self, token):
        if token not in self.held:
            raise AssertionError("owner released a charge twice")
        label = self.held[token][1]
        if self.release_callback is not None:
            self.release_callback(label)
        if self.fail_release_label is not None and self.fail_release_label in label:
            raise RuntimeError("injected failure-atomic release denial")
        del self.held[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


def matrix(sign=1):
    return C.UltraConnectionMatrix.from_values(1, 1, [sign], [2])


class UltraTorchReentrancyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make(self):
        ledger = Ledger()
        canonical = U.UltraTorchMatrixOwner("reentrancy:owner", matrix(), learning_rate=1, resources=ledger.hooks())
        def cleanup():
            ledger.reserve_callback = ledger.release_callback = None
            ledger.fail_release_label = None
            canonical.close()
        self.addCleanup(cleanup)
        return canonical, ledger

    def actions(self, canonical, state):
        return {
            "restore": lambda: canonical.set_extra_state(state),
            "configure": lambda: canonical.configure_packed_stability(enabled=True, strength=0.025),
            "drain": canonical.drain_packed_stability_events,
            "close": canonical.close,
            "learn": lambda: canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1))),
            "capture": lambda: canonical.capture_projection().close(),
        }

    def test_packaged_f64_tile_matches_literal_and_preserves_late_stop(self):
        if not U._F64_TORCH_STOCK or not U._tile_runtime.initialize_at_worker_startup():
            self.skipTest("requires qualified arm64 CPython/Torch CPU runtime")
        kernel = U._tile_kernel.load_packaged_ultra_kernel()
        if kernel is None:
            self.skipTest("packaged ABI2 has not been built")
        rows, width, batch = U._ROW_TILE, U._COLUMN_TILE, U._BATCH_TILE
        count = rows * width
        matrix = C.UltraConnectionMatrix.from_values(rows, width,
            (i % 3 - 1 for i in range(count)), (i % 26 + 1 for i in range(count)))
        matrix = matrix.with_parallel_contact(0, 0, sign=-1, strength=26)
        matrix = matrix.with_parallel_contact(rows - 1, width - 1, sign=1, strength=25)
        bias = C.UltraConnectionMatrix.from_values(1, rows, (i % 3 - 1 for i in range(rows)))
        ledger = Ledger()
        owner = U.UltraTorchMatrixOwner("fp64-tile:owner", matrix, bias=bias, scale=.123456789,
            executor=U.UltraProjectionExecutor(native=kernel), resources=ledger.hooks()).eval()
        self.addCleanup(owner.close)
        values = ((torch.arange(batch * width, dtype=torch.float32) % 47) - 23).reshape(batch, width) / 31
        values[0, :4] = torch.tensor([-0., 2. ** -149, -2. ** -149, 0.])
        start, state = torch.get_rng_state().clone(), copy.deepcopy(owner.get_extra_state())
        original = values.clone().view(torch.int32)
        resident = ledger.held.copy()
        with torch.no_grad():
            snapshot = owner.capture_projection(pinned_activity_bytes=values.numel() * values.element_size())
            try:
                entry = U._f64_tile_entry(owner, values, matrix)
                self.assertIs(entry, U._tile_kernel._PACKAGED_F64_FORWARD[2])
                with patch.object(U.ctypes, "_cast", object()):
                    self.assertIsNone(U._f64_tile_entry(owner, values, matrix))
                entry.errcheck = lambda status, *_: status
                try:
                    self.assertIsNone(U._f64_tile_entry(owner, values, matrix))
                finally:
                    del entry.errcheck
                incoming = U._activity(values, 0, batch, 0, width)
                self.assertIsNotNone(U._project_f64_tile(entry, matrix, incoming))
                actual = owner.project(values, snapshot, use_bias=True)
                with patch.object(U, "_F64_TORCH_STOCK", False):
                    expected = owner.project(values, snapshot, use_bias=True)
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
                gradient = values[:, :rows].contiguous()
                adjoint_entry = U._f64_tile_entry(owner, gradient, matrix, transpose=True)
                self.assertIs(adjoint_entry, U._tile_kernel._PACKAGED_F64_ADJOINT[2])
                adjoint = owner.project(gradient, snapshot, transpose=True)
                with patch.object(kernel, "input_gradient", wraps=kernel.input_gradient) as literal:
                    self.assertIsNone(U._f64_tile_entry(owner, gradient, matrix, transpose=True))
                    baseline_adjoint = owner.project(gradient, snapshot, transpose=True)
                literal.assert_called_once()
                self.assertTrue(torch.equal(adjoint.view(torch.int32), baseline_adjoint.view(torch.int32)))
                stop = importlib.import_module(PACKAGE + ".working_attention_paging").WorkingAttentionCancelled("stop at bias")
                def stop_at_bias(label):
                    if label == "Ultra packed bias activation tile":
                        self.assertFalse(any(purpose == "Ultra tensor packed projection tile" for _, purpose in ledger.held.values()))
                        raise stop
                ledger.reserve_callback = stop_at_bias
                with self.assertRaises(type(stop)) as stopped:
                    owner.project(values, snapshot, use_bias=True)
                self.assertIs(stopped.exception, stop)
            finally:
                ledger.reserve_callback = None
                snapshot.close()
        self.assertEqual(ledger.held, resident)
        self.assertTrue(torch.equal(start, torch.get_rng_state()))
        self.assertTrue(torch.equal(original, values.view(torch.int32)))
        self.assertEqual(owner.get_extra_state(), state)
        owner.close()
        self.assertEqual(ledger.held, {})

    def test_capture_owner_allocation_failure_does_not_issue_a_real_ram_token(self):
        O = importlib.import_module(PACKAGE + ".offload")
        H = importlib.import_module(PACKAGE + ".ultra_host_resources")
        L = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        with tempfile.TemporaryDirectory(prefix="ultra-capture-metadata-") as folder:
            root = Path(folder).resolve()
            ledger = L.SharedResourceLedger(root / "quota.sqlite3")
            policy = O.ResourcePolicy(root, hardware_tier="ultra-workstation", execution_device="cpu", shared_ledger=ledger,
                shared_resource_owner_id="ultra-capture-metadata", shared_storage_pool_bytes=8*O.MIB)
            host = H.UltraHostResources(policy)
            canonical = U.UltraTorchMatrixOwner("capture:typed-fixture", matrix(), resources=host.hooks())
            def pending():
                with ledger._transaction() as db:
                    return tuple(db.execute("SELECT token, bytes FROM leases WHERE state='pending' ORDER BY token"))
            before, state = pending(), canonical.get_extra_state()
            stop = MemoryError("projection metadata allocation refused")
            try:
                with patch.object(U, "_PackedOwnerResources", side_effect=stop):
                    with self.assertRaises(MemoryError) as caught: canonical.capture_projection()
                self.assertIs(caught.exception, stop)
                self.assertEqual(pending(), before)
                self.assertEqual(canonical.get_extra_state(), state)
                self.assertIsNone(canonical._mutation_phase)
                self.assertFalse(canonical.pending_retirements)
                canonical.capture_projection().close()
            finally:
                # An intentionally failing old-version regression keeps any
                # orphan tokens in its own discarded SQLite fixture only.
                stop.__traceback__ = None
                canonical.close()
                host.close()

    @torch.no_grad()
    def test_cpu_projection_stop_survives_failed_tile_release_without_replaying_work(self):
        offload = importlib.import_module(PACKAGE + ".offload")
        resources = importlib.import_module(PACKAGE + ".ultra_host_resources")
        storage = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        kernel = importlib.import_module(PACKAGE + ".ultra_native_kernel")
        paging = importlib.import_module(PACKAGE + ".working_attention_paging")
        for phase in ("base", "bias"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory(prefix="ultra-projection-stop-") as folder:
                directory = Path(folder).resolve()
                ledger = storage.SharedResourceLedger(directory / "quota.sqlite3")
                policy = offload.ResourcePolicy(directory, hardware_tier="ultra-workstation", execution_device="cpu",
                    shared_ledger=ledger, shared_resource_owner_id="ultra-projection-stop", shared_storage_pool_bytes=8*offload.MIB)
                host = resources.UltraHostResources(policy)
                executor = kernel.UltraProjectionExecutor(native=kernel.load_packaged_ultra_kernel())
                owner = U.UltraTorchMatrixOwner("projection-stop:owner", matrix(), bias=matrix(-1),
                    resources=host.hooks(), executor=executor).eval()
                snapshot = owner.capture_projection()
                state, held, activity, reached = owner.get_extra_state(), [], torch.tensor([[.25]]), []
                stop_type = InterruptedError if phase == "base" else paging.WorkingAttentionCancelled
                stop, failure = stop_type("native CPU projection was stopped"), OSError("lost tile release acknowledgement")
                original_reserve, original_forward = policy.reserve_ram, executor.forward
                original_decode = C.UltraConnectionMatrix.decode_tile
                purpose = "Ultra tensor packed projection tile" if phase == "base" else "Ultra packed bias activation tile"

                def reserve(size, label):
                    lease = original_reserve(size, label)
                    if label == purpose:
                        release = lease.release
                        held.append((lease, release))
                        def retire():
                            if phase == "bias": release()  # Actual commit, then lost return ACK.
                            raise failure
                        lease.release = retire
                    return lease

                def forward(*args):
                    value = original_forward(*args)
                    reached.append("base")
                    if phase == "base": raise stop
                    return value

                def decode(value, *args):
                    result = original_decode(value, *args)
                    if phase == "bias" and value is snapshot.bias:
                        reached.append("bias")
                        raise stop
                    return result

                def pending(lease):
                    with ledger._transaction() as db:
                        return db.execute("SELECT state FROM leases WHERE token=?", (lease._lease.token,)).fetchone()

                try:
                    with patch.object(policy, "reserve_ram", reserve), patch.object(executor, "forward", forward), \
                            patch.object(C.UltraConnectionMatrix, "decode_tile", decode):
                        with self.assertRaises(stop_type) as caught:
                            owner.project(activity, snapshot, use_bias=True)
                    self.assertIs(caught.exception, stop)
                    self.assertEqual(reached, ["base"] if phase == "base" else ["base", "bias"])
                    self.assertIs(stop.cleanup_retirement_owner, owner)
                    self.assertIs(stop.cleanup_error.__cause__, failure)
                    self.assertEqual(owner.pending_retirements, 1)
                    lease, release = held[0]
                    self.assertIs(owner._retired_leases[0].lease.token, lease)
                    self.assertEqual(pending(lease), ("pending",) if phase == "base" else None)
                    lease.release = release
                    self.assertEqual(owner.retry_retired_leases(), 1)
                    self.assertIsNone(pending(lease))
                    self.assertEqual(owner.get_extra_state(), state)
                    self.assertFalse(snapshot.closed)
                finally:
                    for lease, release in held: lease.release = release
                    snapshot.close()
                    owner.close()
                    host.close()

    @torch.no_grad()
    def test_actual_linear_stop_queues_snapshot_without_retrying_failed_tile_in_the_unwind(self):
        offload = importlib.import_module(PACKAGE + ".offload")
        resources = importlib.import_module(PACKAGE + ".ultra_host_resources")
        storage = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        kernel = importlib.import_module(PACKAGE + ".ultra_native_kernel")
        for operation, failed in (("forward", "tile"), ("transpose", "tile"), ("forward", "snapshot")):
            with self.subTest(operation=operation, failed=failed), tempfile.TemporaryDirectory(prefix="ultra-linear-stop-") as folder:
                directory = Path(folder).resolve()
                ledger = storage.SharedResourceLedger(directory / "quota.sqlite3")
                policy = offload.ResourcePolicy(directory, hardware_tier="ultra-workstation", execution_device="cpu",
                    shared_ledger=ledger, shared_resource_owner_id="ultra-linear-stop", shared_storage_pool_bytes=8*offload.MIB)
                host = resources.UltraHostResources(policy)
                executor = kernel.UltraProjectionExecutor(native=kernel.load_packaged_ultra_kernel())
                owner = U.UltraTorchMatrixOwner("linear-stop:owner", matrix(), resources=host.hooks(), executor=executor).eval()
                linear = U.UltraPackedLinear(owner).eval()
                state, rng = owner.get_extra_state(), torch.random.get_rng_state().clone()
                original_reserve, admissions, released, projected = policy.reserve_ram, {}, [], []
                original_projection = executor.forward if operation == "forward" else executor.input_gradient
                stop, fault = InterruptedError("Stop from the original CPU operator"), OSError("release acknowledgement lost")

                def reserve(amount, purpose):
                    lease = original_reserve(amount, purpose)
                    name = {"Ultra immutable forward contacts and graph activity pins": "snapshot",
                        "Ultra tensor packed projection tile": "tile"}.get(purpose)
                    if name is not None:
                        release = lease.release
                        admissions[name] = lease, release
                        def observe():
                            released.append(name)
                            if name == failed:
                                if name == "snapshot": release()  # SQLite committed, acknowledgement did not return.
                                raise fault
                            release()
                        lease.release = observe
                    return lease

                def project(*args):
                    original_projection(*args)
                    projected.append(operation)
                    raise stop

                def pending(lease):
                    with ledger._transaction() as db:
                        return db.execute("SELECT state FROM leases WHERE token=?", (lease._lease.token,)).fetchone()

                try:
                    target = "forward" if operation == "forward" else "input_gradient"
                    with patch.object(policy, "reserve_ram", reserve), patch.object(executor, target, project):
                        with self.assertRaises(InterruptedError) as caught:
                            call = linear if operation == "forward" else linear.transpose_projection
                            call(torch.tensor([[.25]]))
                    self.assertIs(caught.exception, stop)
                    self.assertEqual(projected, [operation])
                    self.assertIs(stop.cleanup_retirement_owner, owner)
                    self.assertIs(stop.cleanup_error.__cause__, fault)
                    names = ["tile", "snapshot"] if failed == "tile" else ["snapshot"]
                    self.assertEqual(released, ["tile"] if failed == "tile" else ["tile", "snapshot"])
                    self.assertEqual(owner.pending_retirements, len(names))
                    for entry, name in zip(owner._retired_leases, names):
                        captured = entry.lease.lease.token if name == "snapshot" else entry.lease.token
                        self.assertIs(captured, admissions[name][0])
                    self.assertEqual(pending(admissions[failed][0]), ("pending",) if failed == "tile" else None)
                    for lease, release in admissions.values(): lease.release = release
                    self.assertEqual(owner.retry_retired_leases(), len(names))
                    self.assertTrue(all(pending(lease) is None for lease, _ in admissions.values()))
                    self.assertEqual(owner.get_extra_state(), state)
                    self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                finally:
                    for lease, release in admissions.values(): lease.release = release
                    owner.close()
                    host.close()

    def test_capture_admission_fences_every_public_mutation_and_recursive_capture(self):
        for name in ("restore", "configure", "drain", "close", "learn", "capture"):
            with self.subTest(action=name):
                canonical, ledger = self.make()
                before = canonical.get_extra_state()
                action = self.actions(canonical, before)[name]
                seen = []
                def callback(label):
                    if "immutable forward contacts" in label:
                        ledger.reserve_callback = None
                        with self.assertRaisesRegex(RuntimeError, "reenter"):
                            action()
                        seen.append(name)
                ledger.reserve_callback = callback
                snapshot = canonical.capture_projection()
                snapshot.close()
                self.assertEqual(seen, [name])
                self.assertEqual(canonical.get_extra_state(), before)

    def test_learning_candidate_admission_is_fenced_before_callbacks(self):
        for name in ("restore", "configure", "drain", "close", "learn", "capture"):
            with self.subTest(action=name):
                canonical, ledger = self.make()
                before = canonical.get_extra_state()
                action = self.actions(canonical, before)[name]
                seen = []
                def callback(label):
                    if "atomic tensor-to-discrete" in label:
                        ledger.reserve_callback = None
                        with self.assertRaisesRegex(RuntimeError, "reenter"):
                            action()
                        seen.append(name)
                ledger.reserve_callback = callback
                canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
                self.assertEqual(seen, [name])
                self.assertEqual(canonical.revision, 1)

    def test_normal_nested_read_and_immutable_old_forward_remain_usable(self):
        canonical, ledger = self.make()
        old = canonical.capture_projection()
        observations = []
        def callback(label):
            observations.append((canonical.get_extra_state()["revision"], canonical.generation_signature(),
                                 canonical.packed_stability_status(), canonical.logical_ternary_parameter_count))
        ledger.reserve_callback = callback
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertTrue(observations)
        self.assertEqual(canonical.project(torch.ones((1, 1)), old).item(), 2)
        old.close()
        self.assertEqual(canonical.revision, 1)

    def test_restore_release_failure_keeps_committed_new_authority_and_old_charge_retryable(self):
        canonical, ledger = self.make()
        replacement = copy.deepcopy(canonical.get_extra_state())
        replacement["matrix"] = matrix(-1).snapshot()
        replacement["revision"] = 7
        ledger.fail_release_label = "packed authority and integer eligibility"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            canonical.set_extra_state(replacement)
        self.assertTrue(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, canonical)
        self.assertEqual(canonical.get_extra_state(), replacement)
        self.assertEqual(canonical.pending_retirements, 1)
        self.assertGreater(canonical.retired_bytes, 0)
        with self.assertRaises(T.UltraTemporalPause):
            canonical.configure_packed_stability(enabled=True, strength=0.025)
        ledger.fail_release_label = None
        self.assertEqual(canonical.retry_retired_leases(), 1)
        self.assertEqual(canonical.pending_retirements, 0)
        self.assertEqual(len(ledger.held), 1)

    def test_snapshot_release_failure_survives_snapshot_destruction(self):
        canonical, ledger = self.make()
        snapshot = canonical.capture_projection()
        ledger.fail_release_label = "immutable forward contacts"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            snapshot.close()
        self.assertTrue(raised.exception.committed)
        self.assertTrue(snapshot.closed)
        self.assertEqual(canonical.pending_retirements, 1)
        del snapshot
        gc.collect()
        self.assertEqual(len(ledger.held), 2)
        ledger.fail_release_label = None
        self.assertEqual(canonical.retry_retired_leases(), 1)
        self.assertEqual(len(ledger.held), 1)

    def test_close_release_failure_is_published_closed_and_close_retries(self):
        canonical, ledger = self.make()
        ledger.fail_release_label = "packed authority and integer eligibility"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            canonical.close()
        self.assertTrue(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, canonical)
        self.assertTrue(canonical._closed)
        self.assertIsNone(canonical._resident_lease)
        self.assertEqual(canonical.pending_retirements, 1)
        ledger.fail_release_label = None
        canonical.close()
        self.assertFalse(ledger.held)

    def test_learning_scratch_release_failure_reports_already_committed_credit(self):
        canonical, ledger = self.make()
        ledger.fail_release_label = "atomic tensor-to-discrete"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertTrue(raised.exception.committed)
        self.assertEqual(canonical.revision, 1)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 1)
        self.assertGreater(canonical.pending_retirements, 0)
        ledger.fail_release_label = None
        canonical.retry_retired_leases()
        self.assertEqual(len(ledger.held), 1)

    def test_failed_staged_restore_cleanup_has_no_canonical_publication(self):
        canonical, ledger = self.make()
        before = canonical.get_extra_state()
        invalid = copy.deepcopy(before)
        invalid["eligibility"] = b""
        ledger.fail_release_label = "restored packed authority"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            canonical.set_extra_state(invalid)
        self.assertFalse(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, canonical)
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertEqual(canonical.pending_retirements, 1)
        ledger.fail_release_label = None
        canonical.retry_retired_leases()
        self.assertEqual(len(ledger.held), 1)

    def test_multi_owner_admission_fences_not_yet_captured_other_owner(self):
        for action_name in ("close", "configure", "restore", "learn", "capture"):
            with self.subTest(action=action_name):
                canonical, ledger = self.make()
                other = U.UltraTorchMatrixOwner("reentrancy:z", matrix(), learning_rate=1, resources=ledger.hooks())
                self.addCleanup(other.close)
                before = other.get_extra_state()
                action = self.actions(other, before)[action_name]
                calls = []
                def callback(label):
                    if "multi-owner learning rollback" in label:
                        ledger.reserve_callback = None
                        with self.assertRaisesRegex(RuntimeError, "reenter"):
                            action()
                        calls.append(action_name)
                ledger.reserve_callback = callback
                transaction = O.UltraLearningTransaction((canonical, other)).begin()
                transaction.discard()
                self.assertEqual(calls, [action_name])
                self.assertEqual(other.get_extra_state(), before)

    def test_multi_owner_discard_restores_history_before_retirement_error_and_unlocks(self):
        canonical, ledger = self.make()
        other = U.UltraTorchMatrixOwner("reentrancy:z", matrix(), learning_rate=1, resources=ledger.hooks())
        def cleanup_other():
            ledger.fail_release_label = None
            other.close()
        self.addCleanup(cleanup_other)
        before = canonical.get_extra_state(), other.get_extra_state()
        transaction = O.UltraLearningTransaction((canonical, other)).begin()
        for item in (canonical, other):
            item.configure_packed_stability(enabled=True, strength=0.025)
            item.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        ledger.fail_release_label = "multi-owner learning rollback"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            transaction.discard()
        self.assertFalse(raised.exception.committed)
        self.assertEqual((canonical.get_extra_state(), other.get_extra_state()), before)
        self.assertFalse(transaction.active)
        self.assertFalse(transaction._locks)
        self.assertIsNone(canonical._mutation_phase)
        self.assertIsNone(other._mutation_phase)
        self.assertEqual((canonical.pending_retirements, other.pending_retirements), (1, 1))
        ledger.fail_release_label = None
        canonical.retry_retired_leases()
        other.retry_retired_leases()
        self.assertEqual(len(ledger.held), 2)

    def test_multi_owner_commit_cleanup_failure_keeps_credit_and_known_retirees(self):
        canonical, ledger = self.make()
        transaction = O.UltraLearningTransaction((canonical,)).begin()
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        ledger.fail_release_label = "multi-owner learning rollback"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            transaction.commit()
        self.assertTrue(raised.exception.committed)
        self.assertEqual(canonical.revision, 1)
        self.assertFalse(transaction.active)
        self.assertEqual(canonical.pending_retirements, 1)
        ledger.fail_release_label = None
        canonical.retry_retired_leases()

    def test_transaction_retirement_callbacks_cannot_mutate_another_owner(self):
        canonical, ledger = self.make()
        other = U.UltraTorchMatrixOwner("reentrancy:z", matrix(), resources=ledger.hooks())
        self.addCleanup(other.close)
        calls = []
        def callback(label):
            if "multi-owner learning rollback" in label:
                ledger.release_callback = None
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    other.close()
                calls.append("blocked")
        ledger.release_callback = callback
        O.UltraLearningTransaction((canonical, other)).begin().commit()
        self.assertEqual(calls, ["blocked"])
        self.assertFalse(other._closed)

    def test_gradient_tile_retirement_failure_retains_charge_without_learning(self):
        canonical, ledger = self.make()
        before = canonical.get_extra_state()
        ledger.fail_release_label = "bounded loss-gradient tile"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertFalse(raised.exception.committed)
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertGreater(canonical.pending_retirements, 0)
        ledger.fail_release_label = None
        canonical.retry_retired_leases()
        self.assertEqual(len(ledger.held), 1)

    def test_failed_constructor_exposes_owned_cleanup_instead_of_orphaning_charge(self):
        ledger = Ledger()
        ledger.fail_release_label = "packed authority and integer eligibility"
        with patch.object(torch, "zeros", side_effect=MemoryError("trigger allocation denied")):
            with self.assertRaises(T.UltraTemporalCleanupError) as raised:
                U.UltraTorchMatrixOwner("reentrancy:partial", matrix(), resources=ledger.hooks())
        partial = raised.exception.retirement_owner
        self.assertFalse(raised.exception.committed)
        self.assertTrue(partial._closed)
        self.assertEqual(len(partial._eligibility), 0)
        self.assertIsNone(partial._matrix)
        self.assertEqual(partial.pending_retirements, 1)
        ledger.fail_release_label = None
        partial.retry_retired_leases()
        partial.close()
        self.assertFalse(ledger.held)

    def test_graph_gc_during_mutation_transfers_lease_without_reentrant_callbacks(self):
        canonical, ledger = self.make()
        snapshot = canonical.capture_projection()
        with canonical._mutation("inert-private-control"):
            del snapshot
            gc.collect()
            self.assertEqual(canonical.pending_retirements, 1)
        self.assertEqual(canonical.retry_retired_leases(), 1)
        self.assertEqual(len(ledger.held), 1)

    def test_private_mutation_requires_the_explicit_local_capability(self):
        canonical, ledger = self.make()
        before = canonical.get_extra_state()
        for attempt in (
            lambda: canonical._capture_projection_in_phase(capability=object()),
            lambda: canonical._learn_tiles_in_phase(None, (), capability=object()),
            lambda: canonical._restore_extra_state(before, capability=object()),
        ):
            with self.assertRaisesRegex(RuntimeError, "explicit"):
                attempt()
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertEqual(len(ledger.held), 1)

    def test_rejected_transaction_reentry_releases_recursive_locks_without_new_owner_phase(self):
        canonical, ledger = self.make()
        transactions = []
        def callback(label):
            if "immutable forward contacts" in label:
                ledger.reserve_callback = None
                transaction = O.UltraLearningTransaction((canonical,))
                transactions.append(transaction)
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    transaction.begin()
                self.assertFalse(transaction._locks)
                self.assertIsNone(transaction._thread_id)
        ledger.reserve_callback = callback
        canonical.capture_projection().close()
        self.assertEqual(len(transactions), 1)
        self.assertIsNone(canonical._mutation_phase)


if __name__ == "__main__":
    unittest.main()
