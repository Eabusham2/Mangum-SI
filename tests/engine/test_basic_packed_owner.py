"""NEW tiny actual Basic owner/policy/pager/checkpoint CPU controls.

There are no Brain/Decoder constructors, generation, random initialization,
training, public descriptor/readiness changes or device/quality claims. The
separate ABI3 is built ONLY into one owned temporary component directory.
ResourcePolicy/SQLite leases use actual OS memory/statfs; the disk reserve is
explicitly fixture-only 1GiB (production default remains untouched).
"""
from contextlib import ExitStack
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import threading
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M
from omni_core import offload as O
from omni_core.basic_packed_owner import (BasicOwnerCleanupPending, BasicPackedOwner,
    BasicReadSource, BasicSourceIntegrityError, READ_WINDOW_BYTES, OWNER_CONTROL_BYTES)
from omni_core.basic_ternary_codec import iter_pack_scales, iter_pack_trits, validate_plain_streams
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded, load_module_bounded
from omni_core.native_core_paging import NativeCorePager
from omni_core.shared_resource_ledger import SharedResourceLedger


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""): digest.update(block)
    return digest.hexdigest()


class BasicPackedOwnerCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.kernel_temp = tempfile.TemporaryDirectory(prefix="omni-basic-owner-abi3-")
        cls.addClassCleanup(cls.kernel_temp.cleanup)
        cls.kernel_directory = Path(cls.kernel_temp.name)
        spec = importlib.util.spec_from_file_location("omni_basic_owner_component_build", ROOT / "scripts/build-basic-native-kernels.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        builder.build(cls.kernel_directory)

    def setUp(self):
        import tempfile
        self.scope = ExitStack()
        self.addCleanup(self.scope.close)
        self.directory = Path(self.scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-basic-owner-")))
        self.scope.enter_context(patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("no full Brain")))
        self.scope.enter_context(patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("no full Decoder")))
        self.scope.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-owner", shared_storage_pool_bytes=8 * O.MIB, shared_ledger=self.ledger,
            execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 8 * O.MIB:
            self.skipTest("actual statfs does not cover fixture's 1GiB reserve plus tiny pool")
        status = self.policy.status(estimated_ram_bytes=2 * O.MIB, fresh_memory_sample=True)
        if status["memoryPressure"]:
            self.skipTest("actual ResourcePolicy memory preflight refused tiny Basic owner: " + str({
                key: status.get(key) for key in ("availableMemoryBytes", "ramReserveBytes", "availableSafeRamBytes")}))
        self.owners, self.pagers = [], []
        self.scope.callback(self.retire)

    def retire(self):
        for owner in reversed(self.owners):
            owner.retry_cleanup()
            owner.close()
        for pager in reversed(self.pagers): pager.close()
        # Native allocations can remain real RSS escrow. No live pending
        # source/output/control promises may be invented-away for this check.
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)

    def pager(self, name, *, hot=O.MIB):
        value = NativeCorePager(self.directory / name, cpu_hot_bytes=hot,
            resource_policy=self.policy, chunk_bytes=65536)
        self.pagers.append(value)
        return value

    def owner(self, *, rows=3, width=73, bias=False, hot=O.MIB, name="matrix", loading=False):
        layout = BasicOwnerLayout(rows, width, bias)
        trits = [index % 3 - 1 for index in range(layout.weights.count)]
        scales = [0.25 * (group + 1) for group in range(layout.weights.groups)]
        kwargs = {} if loading else {"codes": b"".join(iter_pack_trits(trits, len(trits))),
            "scales": b"".join(iter_pack_scales(scales, len(scales)))}
        if bias and not loading:
            kwargs.update(bias_codes=b"".join(iter_pack_trits([1] * rows, rows)),
                bias_scales=b"".join(iter_pack_scales([0.125] * layout.bias_stream.groups, layout.bias_stream.groups)))
        pager = self.pager(name, hot=hot)
        with pager.construction(from_checkpoint=loading):
            owner = BasicPackedOwner(layout, policy=self.policy, owner_id=name,
                kernel_directory=self.kernel_directory, **kwargs)
        pager.bind_names(((name, owner),))
        self.owners.append(owner)
        return owner, pager, trits, scales

    def pending_tokens(self):
        with self.ledger._transaction() as db:
            return tuple(db.execute("SELECT token,bytes FROM leases WHERE kind='ram' AND state='pending' ORDER BY token"))

    def test_projection_rows_match_alone_and_in_biased_owner_batches(self):
        owner, pager, _, _ = self.owner(rows=7, width=137, bias=True)
        learned, rng = owner._digests(), torch.get_rng_state().clone()
        activity = torch.arange(5 * 137, dtype=torch.float32).remainder(67).sub(32).div(73).reshape(1, 5, 137)
        activity[0, 0, :5] = torch.tensor([2. ** 52, -2. ** 52, 1., -0., 2. ** -149])
        gradient = activity[:, :, :7].contiguous()
        with torch.no_grad():
            for project, inputs in ((owner, activity), (owner.input_gradient, gradient)):
                serial = torch.cat([project(inputs[:, index:index + 1]) for index in range(5)], dim=1)
                for count in (2, 4, 5):
                    actual = project(inputs[:, :count])
                    self.assertTrue(torch.equal(actual.view(torch.int32), serial[:, :count].view(torch.int32)), count)
        self.assertEqual(pager._owners[owner].pins, 0)
        self.assertEqual(owner._digests(), learned)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_actual_plain_owner_forward_adjoint_cross_row_scales_bias_and_storage_lifetime(self):
        rng = torch.random.get_rng_state().clone()
        owner, pager, trits, scales = self.owner(bias=True)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(set(owner.state_dict()), {"_basic_codes", "_basic_scales_le", "_basic_bias_codes", "_basic_bias_scales_le"})
        self.assertEqual(sum(value.numel() for value in owner.buffers()), owner.layout.payload_bytes)
        self.assertTrue(all(value.dtype == torch.uint8 for value in owner.buffers()))
        self.assertEqual(list(owner.parameters()), [])
        self.assertEqual(owner._custody_lease._lease.kind, "ram")
        canonical_charge = owner.layout.payload_bytes + READ_WINDOW_BYTES + OWNER_CONTROL_BYTES
        self.assertIn(canonical_charge, [count for _token, count in self.pending_tokens()])
        activity = torch.arange(146, dtype=torch.float32).reshape(2, 73) / 128
        weights = torch.tensor([trit * scales[index // 128] for index, trit in enumerate(trits)]).reshape(3, 73)
        gradient = torch.tensor([[0.25, -1., 2.], [-1., 0.5, 0.125]])
        with torch.no_grad():
            output = owner(activity)
            adjoint = owner.input_gradient(gradient)
        self.assertTrue(torch.allclose(output, activity @ weights.T + 0.125, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(adjoint, gradient @ weights, atol=1e-6, rtol=1e-6))
        self.assertEqual(pager._owners[owner].pins, 0)
        view = output.detach()[:, :1]
        del output, adjoint
        owner.retry_cleanup()
        with self.assertRaisesRegex(BasicOwnerCleanupPending, "retains"):
            owner.close()
        self.assertFalse(owner._closed)
        self.assertTrue(any(promise.lease is not None for promise in owner._outputs))
        del view
        owner.retry_cleanup()
        owner.close()
        self.assertTrue(owner._closed)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_first_resource_callback_cannot_edit_data_alias_or_retire_original_owner(self):
        owner, pager, _trits, _scales = self.owner()
        activity = torch.ones((1, 73))
        before = owner._digests()
        reserve = self.policy.reserve_ram
        entered = []
        def callback(count, operation="native RAM allocation"):
            if operation == "Basic CPU original activity/scratch full-touch":
                entered.append(True)
                self.assertEqual(pager._owners[owner].pins, 1)
                for value in (owner._basic_codes, activity):
                    with self.assertRaisesRegex(RuntimeError, "read-only"):
                        value.data.add_(1)
                with self.assertRaisesRegex(RuntimeError, "pinned"):
                    pager.retire(owner)
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    owner.read_source(activity)
                with self.assertRaisesRegex(RuntimeError, "inside"):
                    owner._active_source.close()
            return reserve(count, operation)
        with patch.object(self.policy, "reserve_ram", side_effect=callback), torch.no_grad():
            with owner.read_source(activity) as source:
                self.assertIs(source.require(), source)
        self.assertEqual(entered, [True])
        self.assertEqual(owner._digests(), before)
        self.assertEqual(pager._owners[owner].pins, 0)

    def test_raw_callback_byte_edit_is_not_pointer_version_proof_or_rebaseline(self):
        owner, pager, _trits, _scales = self.owner()
        activity = torch.ones((1, 73))
        version, pointer = activity._version, activity.data_ptr()
        reserve = self.policy.reserve_ram
        def callback(count, operation="native RAM allocation"):
            lease = reserve(count, operation)
            if operation == "Basic CPU original activity/scratch full-touch":
                ctypes.c_float.from_address(pointer).value = 9.0
            return lease
        with patch.object(self.policy, "reserve_ram", side_effect=callback), torch.no_grad():
            with self.assertRaises(BasicSourceIntegrityError): owner.read_source(activity)
        self.assertEqual(activity._version, version)
        self.assertEqual(activity.data_ptr(), pointer)
        self.assertEqual(float(activity[0, 0]), 9.0)  # Never roll back other input.
        self.assertIsNone(owner._active_source)
        self.assertEqual(pager._owners[owner].pins, 0)
        canonical_pointer = owner._basic_codes.data_ptr()
        ctypes.c_ubyte.from_address(canonical_pointer).value ^= 1
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("no new baseline/admission")), torch.no_grad():
            with self.assertRaises(BasicSourceIntegrityError): owner.read_source(activity)
        with self.assertRaises(BasicSourceIntegrityError): owner._validate_packed()
        owner.close()  # Cleanup only, not an acknowledgement of preserved bytes.

    def test_workspace_pin_and_owner_lease_lost_close_acks_retry_same_custody_without_admission(self):
        owner, pager, _trits, _scales = self.owner()
        activity = torch.ones((1, 73))
        with torch.no_grad(): source = owner.read_source(activity)
        lease, pin = source._lease, source._pin
        release, unpin = lease.release, pin.close
        faults = {"lease": True, "pin": True}
        def release_ack():
            with self.assertRaisesRegex(RuntimeError, "reenter"):
                source.close()
            with self.assertRaisesRegex(RuntimeError, "reenter"):
                source.forward()
            release()
            if faults["lease"]:
                faults["lease"] = False
                raise OSError("lost actual workspace release ACK")
        def pin_ack():
            unpin()
            if faults["pin"]:
                faults["pin"] = False
                raise OSError("lost actual pin close ACK")
        with patch.object(lease, "release", side_effect=release_ack), patch.object(pin, "close", side_effect=pin_ack), \
                patch.object(self.policy, "reserve_ram", side_effect=AssertionError("cleanup cannot admit")):
            with self.assertRaises(BasicOwnerCleanupPending): source.close()
            self.assertIs(owner._active_source, source)
            self.assertEqual(pager._owners[owner].pins, 1)
            with self.assertRaisesRegex(RuntimeError, "read-only"): activity.data.add_(1)
            with self.assertRaises(BasicOwnerCleanupPending): source.close()
            self.assertIs(owner._active_source, source)
            self.assertEqual(pager._owners[owner].pins, 0)
            source.close()
        self.assertIsNone(owner._active_source)
        self.assertTrue(source._closed)
        custody = owner._custody_lease
        release_custody = custody.release
        fail = [True]
        def custody_ack():
            with self.assertRaises(BasicOwnerCleanupPending): owner.close()
            release_custody()
            if fail.pop() if fail else False: raise OSError("lost owner lease ACK")
        with patch.object(custody, "release", side_effect=custody_ack):
            with self.assertRaises(BasicOwnerCleanupPending): owner.close()
            self.assertFalse(owner._closed)
            self.assertNotIn(owner, pager._owners)
            with patch.object(pager, "retire", side_effect=AssertionError("already retired")), \
                    patch.object(self.policy, "reserve_ram", side_effect=AssertionError("no new owner grant")):
                owner.close()
        self.assertTrue(owner._closed)

    def test_actual_mutable_state_generation_to_deferred_mapped_owner_strict_bounded_load(self):
        owner, pager, _trits, _scales = self.owner(rows=5, width=137, bias=True, hot=0, name="matrix")
        self.assertEqual(pager.status()["cpuMappedLogicalBytes"], owner.layout.payload_bytes)
        before = owner._digests()
        pager.flush()
        replay = O.DurableReplayBuffer(self.directory / "replay.sqlite3", self.policy)
        store = O.MutableStateStore(self.directory / "state", "basic-owner-component", self.policy)
        pointer = store.stage_generation(core={"matrix." + name: value for name, value in owner.state_dict().items()},
            plasticity={}, optimizer_state={}, replay=replay,
            metadata={"component": "plain-Basic-packed-owner-not-brain", "rows": 5, "columns": 137, "bias": True})
        store.publish(pointer)
        self.assertEqual(json.loads((store.path / "manifest.json").read_text()), pointer)
        target = self.directory / "restored"
        result = store.recover(pointer, target, replay)
        self.assertEqual(result["generation"]["metadata"]["component"], "plain-Basic-packed-owner-not-brain")
        checkpoint = target / "core.safetensors"
        immutable_sha = sha(checkpoint)
        restored, target_pager, _unused, _unused_scales = self.owner(rows=5, width=137, bias=True, hot=0,
            name="restored", loading=True)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "loaded"):
            restored.read_source(torch.ones((1, 137)))
        reader = BoundedTensorFile(checkpoint, chunk_bytes=64)
        restored.load_bounded(reader, "matrix.")
        target_pager.finish_load()
        self.assertEqual(restored._digests(), before)
        self.assertLessEqual(reader.peak_transfer_bytes, 64)
        with torch.no_grad():
            left = owner(torch.ones((1, 137)))
            right = restored(torch.ones((1, 137)))
        self.assertTrue(torch.equal(left, right))
        del left, right
        restored.retry_cleanup(); owner.retry_cleanup()
        self.assertEqual(sha(checkpoint), immutable_sha)
        wrong = self.directory / "wrong.safetensors"
        values = {"matrix." + name: value for name, value in owner.state_dict().items()}
        values["matrix._basic_scales_le"] = torch.ones((1,), dtype=torch.uint8)
        atomic_save_tensors_bounded(wrong, values)
        wrong_target, _wrong_pager, _unused, _unused_scales = self.owner(rows=5, width=137, bias=True,
            name="wrong", loading=True)
        snapshots = [value.clone() for value in wrong_target.buffers()]
        with self.assertRaisesRegex(ValueError, "shape/dtype"):
            wrong_target.load_bounded(BoundedTensorFile(wrong, chunk_bytes=64), "matrix.")
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(snapshots, wrong_target.buffers())))
        self.assertTrue(wrong_target._native_loading_checkpoint)

    def test_real_bounded_on_chunk_cannot_bless_an_earlier_valid_modified_code_stream(self):
        source, _pager, _trits, _scales = self.owner(rows=5, width=137)
        checkpoint = self.directory / "immutable.safetensors"
        atomic_save_tensors_bounded(checkpoint, {"matrix." + name: value for name, value in source.state_dict().items()},
            chunk_bytes=64)
        original_sha = sha(checkpoint)
        target, pager, _unused, _unused_scales = self.owner(rows=5, width=137, loading=True, name="deferred")
        reader = BoundedTensorFile(checkpoint, chunk_bytes=64)
        changed = []
        def mutate_earlier(name, _start, _count):
            if name == "matrix._basic_scales_le" and not changed:
                target._basic_codes.data[0].bitwise_xor_(1)
                changed.append(True)
        with self.assertRaisesRegex(BasicSourceIntegrityError, "pre-callback checkpoint"):
            target.load_bounded(reader, "matrix.", on_chunk=mutate_earlier)
        self.assertEqual(changed, [True])
        self.assertIsNone(target._canonical_digest)
        self.assertFalse(target._load_verified)
        self.assertIsNone(target._load_source)
        self.assertFalse(pager._owners[target].loaded)
        # The edit really is another valid rank, not merely malformed data
        # caught by the pre-existing rank/scale validator.
        codes = bytes(target._read_bytes(target._basic_codes, 0, target.layout.weights.code_bytes))
        scales = bytes(target._read_bytes(target._basic_scales_le, 0, target.layout.weights.scale_bytes))
        validate_plain_streams(target.layout.weights, codes, scales)
        with self.assertRaises(BasicSourceIntegrityError): pager.finish_load()
        self.assertEqual(sha(checkpoint), original_sha)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "loaded"):
            target.read_source(torch.ones((1, 137)))

    def test_expired_output_never_poison_unrelated_actual_policy_status_or_auto_retire_lease(self):
        owner, _pager, _trits, _scales = self.owner()
        with torch.no_grad(): output = owner(torch.ones((1, 73)))
        tracker = owner._outputs[0]
        token = tracker.lease._lease.token
        del output
        unrelated = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="unrelated-owner", shared_storage_pool_bytes=8 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(unrelated.reading_provider)
        with patch.object(owner, "retry_cleanup", side_effect=AssertionError("unrelated status cannot reap Basic outputs")):
            status = unrelated.status(fresh_memory_sample=True)
        self.assertTrue(status["ramAdmissionVerified"])
        self.assertIn(token, [value for value, _count in self.pending_tokens()])
        self.assertIsNotNone(tracker.lease)
        owner.retry_cleanup()
        self.assertIsNone(tracker.lease)
        self.assertNotIn(token, [value for value, _count in self.pending_tokens()])

    def test_later_output_callback_cannot_replace_native_scratch_or_raw_edit_derived_bias_activity(self):
        reserve = self.policy.reserve_ram
        for change in ("scratch", "bias_activity"):
            with self.subTest(change=change):
                owner, pager, _trits, _scales = self.owner(bias=True, name="matrix_" + change)
                original = owner._digests()
                changed = []
                def callback(count, operation="native RAM allocation"):
                    lease = reserve(count, operation)
                    if operation == "Basic CPU output native storage custody":
                        source = owner._active_source
                        if change == "scratch": source._scratch = torch.empty((1,), dtype=torch.int32)
                        else: ctypes.c_float.from_address(source._ones.data_ptr()).value = 2.
                        changed.append(True)
                    return lease
                with patch.object(self.policy, "reserve_ram", side_effect=callback), torch.no_grad():
                    with self.assertRaises(BasicSourceIntegrityError): owner(torch.ones((1, 73)))
                self.assertEqual(changed, [True])
                self.assertIsNone(owner._active_source)
                self.assertEqual(pager._owners[owner].pins, 0)
                self.assertEqual(owner._digests(), original)
                # Refusal preceded output binding and therefore any native
                # call: the original grant is only cleanup custody, not a
                # substituted undersized scratch/allocation capability.
                self.assertEqual(owner._outputs[0].storages, {})
                owner.retry_cleanup()
                self.assertEqual(owner._outputs, [])

    def test_constructor_callback_valid_earlier_field_replacement_and_window_pointer_drift_refuse_before_hash(self):
        layout = BasicOwnerLayout(3, 73)
        values = [index % 3 - 1 for index in range(layout.weights.count)]
        original_codes = b"".join(iter_pack_trits(values, len(values)))
        original_scales = b"".join(iter_pack_scales([0.25] * layout.weights.groups, layout.weights.groups))
        reserve = self.policy.reserve_ram
        for change in ("registered_field", "window_pointer"):
            with self.subTest(change=change):
                pager = self.pager("ctor_" + change)
                alternate = bytearray([0xA5]) * READ_WINDOW_BYTES
                alternate_pointer = ctypes.addressof(ctypes.c_ubyte.from_buffer(alternate))
                changed, replacements = [], []
                def callback(count, operation="native RAM allocation"):
                    lease = reserve(count, operation)
                    if operation == "native packed hot owner" and not changed:
                        active = next(iter(pager._owners))
                        if "_basic_codes" in active._buffers:
                            if change == "registered_field":
                                replacement = active._basic_codes.clone()
                                replacement[0].bitwise_xor_(1)
                                validate_plain_streams(layout.weights, bytes(replacement.tolist()), original_scales)
                                active._buffers["_basic_codes"] = replacement
                                replacements.append(replacement)
                            else: active._window_address = alternate_pointer
                            changed.append(True)
                    return lease
                with patch.object(self.policy, "reserve_ram", side_effect=callback):
                    with self.assertRaises(BasicSourceIntegrityError) as raised:
                        with pager.construction():
                            BasicPackedOwner(layout, policy=self.policy, owner_id="ctor_" + change,
                                codes=original_codes, scales=original_scales, kernel_directory=self.kernel_directory)
                partial = raised.exception.retirement_owner
                self.assertIs(type(partial), BasicPackedOwner)
                self.owners.append(partial)
                self.assertEqual(changed, [True])
                self.assertIsNone(partial._canonical_digest)
                self.assertEqual(bytes(alternate), bytes([0xA5]) * READ_WINDOW_BYTES)
                if replacements:
                    self.assertNotEqual(bytes(replacements[0].tolist()), original_codes)
                self.assertEqual(pager.status()["registeredPackedOwners"], 0)

    def test_unsupported_autograd_device_copy_forgery_and_missing_defaults_refuse_before_admission(self):
        owner, _pager, _trits, _scales = self.owner()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("unsupported request cannot admit")):
            with self.assertRaisesRegex(RuntimeError, "inference-only"): owner(torch.ones((1, 73)))
            with self.assertRaisesRegex(RuntimeError, "training"): owner.train()
            with self.assertRaisesRegex(RuntimeError, "move/cast"): owner.to("meta")
            with torch.no_grad():
                for activity in (torch.ones((1, 73), dtype=torch.float64), torch.ones((1, 144))[:, ::2],
                        torch.empty((1, 73), device="meta")):
                    with self.assertRaises((ValueError, RuntimeError)): owner.read_source(activity)
            with self.assertRaises(TypeError): BasicReadSource(object(), owner, torch.ones((1, 73)), "forward")
            pager = self.pager("invalid")
            with pager.construction(), self.assertRaisesRegex(ValueError, "immutable"):
                BasicPackedOwner(BasicOwnerLayout(1, 1), policy=self.policy, owner_id="invalid")
            with self.assertRaisesRegex(RuntimeError, "load_module_bounded"):
                owner.load_state_dict(owner.state_dict())
        # Positive-strided activity of the correct logical width is valid;
        # the existing owner admits and copies that exact logical view.
        activity = torch.arange(146, dtype=torch.float32).reshape(1, 146)[:, ::2]
        with torch.no_grad():
            strided = owner(activity)
            contiguous = owner(activity.contiguous())
        self.assertTrue(torch.equal(strided.view(torch.int32), contiguous.view(torch.int32)))
        del strided, contiguous
        errors = []
        with torch.no_grad(): source = owner.read_source(torch.ones((1, 73)))
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("captured source cannot drop gradients")):
            with self.assertRaisesRegex(RuntimeError, "no_grad"): source.forward()
        thread = threading.Thread(target=lambda: self._foreign_read(source, errors))
        thread.start(); thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        source.close()

    @staticmethod
    def _foreign_read(source, errors):
        try: source.require()
        except RuntimeError as error: errors.append(error)

    def _matrix_loan_fixture(self):
        from omni_core import basic_tables, jsonl_span_runtime
        if not basic_tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires qualified unobserved M1/Torch Basic output projection")
        owner, pager, _trits, _scales = self.owner(rows=261, width=672, name="decoder.language_head")
        activity = torch.linspace(-1, 1, 672).reshape(1, 1, 672)
        # Load the actual sealed kernel first. Cold mapping still has its
        # original allocation order. The warm operation is the only offer.
        with torch.no_grad():
            reference = owner(activity).view(torch.uint8).clone()
        owner.retry_cleanup()
        return owner, pager, activity, reference

    def test_single_token_cpu_matrix_lends_original_output_grant_through_view_lifetime(self):
        from omni_core import basic_packed_owner as matrix, basic_tables
        owner, pager, activity, reference = self._matrix_loan_fixture()
        prior = self.pending_tokens()
        rng, state = torch.get_rng_state(), owner._digests()
        proofs = []
        handoff = basic_tables._handoff_workspace_output

        def verify(loans, source):
            self.assertIs(loans, matrix._MATRIX_LOANS)
            self.assertIs(source.owner, owner)
            self.assertTrue(all(value is None for value in (source._scratch, source._ones, source._bias, source._dense_activity)))
            loan = loans[source]
            token = loan.lease._lease.token
            self.assertIs(source._lease, loan.output.lease)
            self.assertIn((token, loan.source_bytes + loan.output_bytes), self.pending_tokens())
            handoff(loans, source)
            self.assertIn((token, 4 * 261 + 4096), self.pending_tokens())
            proofs.append(token)

        with torch.no_grad(), patch.object(basic_tables, "_handoff_workspace_output", verify):
            output = owner(activity)
            self.assertTrue(torch.equal(output.view(torch.uint8), reference))
            # A direct, manually multi-use Source must keep independent output
            # custody on both calls. So must a two-token prefill and adjoint.
            with owner.read_source(activity) as source:
                self.assertTrue(torch.equal(source.forward().view(torch.uint8), reference))
                self.assertTrue(torch.equal(source.forward().view(torch.uint8), reference))
            self.assertTrue(torch.equal(owner(activity.repeat(1, 2, 1)).view(torch.uint8), reference.repeat(1, 2, 1)))
            self.assertEqual(tuple(owner.input_gradient(torch.ones((1, 261))).shape), (1, 672))
        self.assertEqual(len(proofs), 1)
        self.assertEqual(pager._owners[owner].pins, 0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(state, owner._digests())
        alias = output[..., :1]
        del output
        owner.retry_cleanup()
        self.assertIn((proofs[0], 4 * 261 + 4096), self.pending_tokens())
        del alias
        owner.retry_cleanup()
        self.assertEqual(self.pending_tokens(), prior)

        small, _pager, _trits, _scales = self.owner(rows=261, width=256, name="small_head_control")
        small_activity = torch.ones((1, 256))
        with torch.no_grad():
            small(small_activity)
            with patch.object(basic_tables, "_prepay_workspace_output",
                    side_effect=AssertionError("subthreshold owner must not attempt coalescing")):
                self.assertEqual(tuple(small(small_activity).shape), (1, 261))
        small.retry_cleanup()

    def test_named_vocabulary_workspace_preserves_every_row_and_retains_same_output_token(self):
        from omni_core import basic_packed_owner as matrix, basic_tables, jsonl_span_runtime
        if not basic_tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified M1 Basic vocabulary projection")
        owner, pager, _, _ = self.owner(rows=261, width=128, name="decoder.language_head")
        activity = torch.arange(4 * 128, dtype=torch.float32).sub(180).div(311).reshape(1, 4, 128)
        inputs = tuple(activity[:, :count] for count in (1, 2, 4))

        def snapshot(output):
            return output.view(torch.uint8).numpy().tobytes(), tuple(output.shape), tuple(output.stride()), output._version

        with torch.no_grad(), patch.object(matrix, "_MATRIX_VOCABULARY_WORKSPACE_GEOMETRIES", frozenset()):
            expected = tuple(snapshot(owner(source)) for source in inputs)
        owner.retry_cleanup()
        before, learned, rng = self.pending_tokens(), owner._digests(), torch.get_rng_state().clone()
        original = basic_tables._handoff_workspace_output
        tokens, aliases = [], []

        def witness(loans, source):
            self.assertIs(loans, matrix._MATRIX_LOANS)
            self.assertIs(source.owner, owner)
            self.assertIsNone(source._scratch)
            loan = loans[source]
            ident = loan.lease._lease.token
            self.assertIs(source._lease, loan.output.lease)
            self.assertIn((ident, loan.source_bytes + loan.output_bytes), self.pending_tokens())
            original(loans, source)
            self.assertIn((ident, loan.output_bytes), self.pending_tokens())
            tokens.append((ident, loan.output_bytes))

        with torch.no_grad(), patch.object(basic_tables, "_handoff_workspace_output", witness):
            for source, reference in zip(inputs, expected, strict=True):
                output = owner(source)
                self.assertEqual(snapshot(output), reference)
                aliases.append(output[:, -1:, :1])
                del output
                owner.retry_cleanup()
        self.assertEqual([size for _, size in tokens], [4096 + 4 * count * 261 for count in (1, 2, 4)])
        self.assertEqual(len({ident for ident, _ in tokens}), len(inputs))
        self.assertTrue(all(token in self.pending_tokens() for token in tokens))
        self.assertEqual(pager._owners[owner].pins, 0)
        self.assertEqual(owner._digests(), learned)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        aliases.clear()
        owner.retry_cleanup()
        self.assertEqual(self.pending_tokens(), before)

    def test_named_vocabulary_workspace_retains_early_row_failure_original_stop_and_literal_refusals(self):
        from omni_core import basic_packed_owner as matrix, basic_tables, exact_prefix_reuse, jsonl_span_runtime
        from omni_core.basic_native_kernel import BasicNativeKernelError
        if not basic_tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified M1 Basic vocabulary projection")
        owner, pager, _, _ = self.owner(rows=261, width=128, name="decoder.language_head")
        other, _, _, _ = self.owner(rows=261, width=128, name="ordinary.vocabulary_projection")
        x = torch.linspace(-1, 1, 2 * 128).reshape(1, 2, 128)
        with torch.no_grad(), patch.object(matrix, "_MATRIX_VOCABULARY_WORKSPACE_GEOMETRIES", frozenset()):
            expected = owner(x).view(torch.uint8).clone()
            other(x)
        owner.retry_cleanup()
        other.retry_cleanup()
        before = self.pending_tokens()

        original_prepay = basic_tables._prepay_workspace_output
        refusals = []

        def decline(loans, source, amount, kept, purpose):
            self.ledger.set_ram_ceiling(0)
            try:
                with patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                        side_effect=AssertionError("optional join must not reclaim")):
                    accepted = original_prepay(loans, source, amount, kept, purpose)
            finally:
                self.ledger.set_ram_ceiling(None)
            self.assertFalse(accepted)
            self.assertNotIn(source, basic_tables._RAM_PENDING)
            refusals.append(accepted)
            return accepted

        with torch.no_grad(), patch.object(basic_tables, "_prepay_workspace_output", decline):
            self.assertTrue(torch.equal(owner(x).view(torch.uint8), expected))
        self.assertEqual(refusals, [False])
        owner.retry_cleanup()

        original_admit = self.policy.reserve_ram
        stop = InterruptedError("original vocabulary output admission stopped")

        def admit(amount, purpose="native RAM allocation", **options):
            if purpose == "Basic CPU output native storage custody":
                raise stop
            return original_admit(amount, purpose, **options)

        with torch.no_grad(), patch.object(self.policy, "reserve_ram", admit):
            with self.assertRaises(InterruptedError) as interrupted:
                owner(x)
        self.assertIs(interrupted.exception, stop)
        owner.retry_cleanup()

        bad = x.clone()
        bad[0, 0, 0] = float("nan")
        errors = []
        for geometries in (frozenset(), matrix._MATRIX_VOCABULARY_WORKSPACE_GEOMETRIES):
            with torch.no_grad(), patch.object(matrix, "_MATRIX_VOCABULARY_WORKSPACE_GEOMETRIES", geometries):
                with self.assertRaises(BasicNativeKernelError) as failed:
                    owner(bad)
            errors.append(str(failed.exception))
            owner.retry_cleanup()
        self.assertIn("activity", errors[0])
        self.assertEqual(*errors)

        with torch.no_grad(), patch.object(basic_tables, "_prepay_workspace_output",
                side_effect=AssertionError("unmeasured shapes and foreign modules must remain literal")):
            self.assertEqual(tuple(owner(torch.ones(1, 3, 128)).shape), (1, 3, 261))
            self.assertTrue(torch.equal(other(x).view(torch.uint8), expected))
        owner.retry_cleanup()
        other.retry_cleanup()
        self.assertEqual(pager._owners[owner].pins, 0)
        self.assertEqual(self.pending_tokens(), before)

    def test_single_token_biased_matrix_preserves_original_ones_fence_and_error(self):
        from omni_core import basic_packed_owner as matrix, basic_tables as tables, jsonl_span_runtime
        from omni_core.basic_native_kernel import BasicNativeKernelError
        from torch.utils._python_dispatch import TorchDispatchMode
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified M1 biased Basic decode projection")
        owner, pager, _trits, _scales = self.owner(rows=128, width=128, bias=True, name="biased")
        x = torch.linspace(-1, 1, 128).reshape(1, 1, 128)
        with torch.no_grad(), patch.object(tables, "_TABLE_LOAN_TARGET", False):
            original = owner(x).view(torch.uint8).clone()
        owner.retry_cleanup()
        before = self.pending_tokens()
        learned, rng = owner._digests(), torch.get_rng_state().clone()
        seen = []
        borrow = matrix._borrow_matrix_output

        class ForeignMode(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                return function(*args, **({} if kwargs is None else kwargs))

        def check(source, output, amount):
            loan = matrix._MATRIX_LOANS[source]
            self.assertTrue(source._extra_fence.active)
            self.assertEqual(source._extra_fence.mode.storages, {source._ones.untyped_storage()._cdata})
            if seen:
                with ForeignMode(): self.assertFalse(borrow(source, output, amount))
                self.assertIsNone(output.lease)
                self.assertIn((loan.lease._lease.token, loan.source_bytes), self.pending_tokens())
                seen.append(False)
                return False
            selected = borrow(source, output, amount)
            self.assertIs(source._lease, output.lease)
            seen.append(selected)
            return selected

        with torch.no_grad(), patch.object(matrix, "_borrow_matrix_output", check):
            self.assertTrue(torch.equal(owner(x).view(torch.uint8), original))
            self.assertTrue(torch.equal(owner(x).view(torch.uint8), original))
        self.assertEqual(seen, [True, False])
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(owner._digests(), learned)
        self.assertEqual(pager._owners[owner].pins, 0)

        huge = torch.zeros_like(x); huge[..., 0] = torch.finfo(torch.float32).max
        errors = []
        for enabled in (False, True):
            with torch.no_grad(), patch.object(tables, "_TABLE_LOAN_TARGET", enabled):
                with self.assertRaises(BasicNativeKernelError) as failure:
                    owner(huge)
            errors.append(str(failure.exception))
        self.assertIn("unrepresentable F32 output", errors[0])
        self.assertEqual(*errors)
        owner.retry_cleanup()
        self.assertEqual(self.pending_tokens(), before)

    def test_single_token_cpu_matrix_combined_refusal_uses_original_admissions(self):
        from omni_core import basic_packed_owner as matrix, basic_tables, exact_prefix_reuse
        owner, pager, activity, reference = self._matrix_loan_fixture()
        prior = self.pending_tokens()
        decisions = []
        prepay = basic_tables._prepay_workspace_output

        def decline(loans, source, amount, kept, purpose):
            self.assertIs(loans, matrix._MATRIX_LOANS)
            self.ledger.set_ram_ceiling(0)
            try:
                with patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                        side_effect=AssertionError("optional combined admission must not reclaim")):
                    decision = prepay(loans, source, amount, kept, purpose)
            finally:
                self.ledger.set_ram_ceiling(None)
            self.assertFalse(decision)
            self.assertNotIn(source, basic_tables._RAM_PENDING)
            decisions.append(decision)
            return decision

        with torch.no_grad(), patch.object(basic_tables, "_prepay_workspace_output", decline):
            output = owner(activity)
            self.assertTrue(torch.equal(output.view(torch.uint8), reference))
            self.assertEqual(owner._outputs[-1].lease.operation, "Basic CPU output native storage custody")
        self.assertEqual(decisions, [False])
        self.assertEqual(pager._owners[owner].pins, 0)
        del output
        owner.retry_cleanup()
        self.assertEqual(self.pending_tokens(), prior)

    def test_single_token_cpu_matrix_shrink_ack_retries_original_source_and_live_output(self):
        from omni_core import basic_packed_owner as matrix, basic_tables
        owner, pager, activity, _reference = self._matrix_loan_fixture()
        prior = self.pending_tokens()
        handoff = basic_tables._handoff_workspace_output
        shrink = self.ledger.shrink_pending_ram
        stop = InterruptedError("committed original matrix shrink acknowledgement lost")
        receipts = []

        def interrupt(loans, source):
            loan = loans[source]

            def lose_ack(token, size):
                shrink(token, size)
                receipts.append((source, token, size, loan.lease, loan.output))
                raise stop

            with patch.object(self.ledger, "shrink_pending_ram", lose_ack):
                handoff(loans, source)

        with torch.no_grad(), patch.object(basic_tables, "_handoff_workspace_output", interrupt):
            try:
                owner(activity)
            except BasicOwnerCleanupPending as pending:
                self.assertIs(pending.__cause__, stop)
            else:
                self.fail("lost ACK must not publish its output")
        self.assertEqual(len(receipts), 1)
        source, token, amount, lease, output = receipts[0]
        self.assertIs(owner._active_source, source)
        self.assertIs(source._lease, lease)
        self.assertIs(output.lease, lease)
        self.assertIn((token, amount), self.pending_tokens())
        source.retry_cleanup()
        self.assertNotIn(source, matrix._MATRIX_LOANS)
        self.assertEqual(pager._owners[owner].pins, 0)
        stop.__traceback__ = None
        owner.retry_cleanup()
        self.assertEqual(self.pending_tokens(), prior)


if __name__ == "__main__": unittest.main()
