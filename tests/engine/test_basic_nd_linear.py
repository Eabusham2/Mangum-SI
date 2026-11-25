"""NEW native-constructor/N-D Basic COMPONENT controls, not full coverage.

Uses actual private birth/policy/pagers/ABI3 and tiny reference activity only.
Fault injection below is explicitly not a RAM-capacity/throughput claim. No
Brain/Decoder constructor, corpus, optimizer loop or token sampler is allowed.
Temp ABI output only; real OS readings, fixture1GiB floor/pool8MiB. Draft only
until Root reviews the joined source; no old green cohort is collected here.
"""
from contextlib import ExitStack
import ctypes
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import basic_native_factory as F, basic_native_state as S
from omni_core import basic_autograd as A
from omni_core.basic_learning import basic_packed_online_step
from omni_core.basic_packed_owner import BasicOwnerCleanupPending, BasicPackedOwner, BasicSourceIntegrityError
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.basic_ternary_codec import iter_unpack_trits
from omni_core.native_core_paging import NativeCorePager
from omni_core.native_projection_construction import construct_native_projection
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


ROOT = Path(__file__).resolve().parents[2]


class BasicNdLinearCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Path(tempfile.mkdtemp(prefix="omni-basic-nd-abi3-", dir=os.environ.get("OMNI_BASIC_ND_SCRATCH_ROOT")))
        cls.retain_native = True
        cls.addClassCleanup(cls.retire_native)
        spec = importlib.util.spec_from_file_location("omni_basic_nd_build", ROOT / "scripts/build-basic-native-kernels.py")
        builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
        builder.build(cls.native)
        cls.retain_native = False

    @classmethod
    def retire_native(cls):
        print("BASIC_ND_ABI " + json.dumps({"path": str(cls.native), "retained": cls.retain_native}), flush=True)
        if not cls.retain_native: shutil.rmtree(cls.native)

    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.directory = Path(tempfile.mkdtemp(prefix="omni-basic-nd-", dir=os.environ.get("OMNI_BASIC_ND_SCRATCH_ROOT")))
        self.domains, self.pagers, self.activities, self.ledger = [], [], [], None
        self.addCleanup(self.retire)
        for kind in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-nd-component", shared_storage_pool_bytes=8 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 8 * O.MIB:
            self.skipTest("actual statfs cannot cover tiny pool plus fixture1GiB floor")
        if self.policy.status(estimated_ram_bytes=8 * O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual OS policy refused component headroom; no fabricated readings")

    def retire(self):
        result = None if self._outcome is None else self._outcome.result
        failed = result is not None and any(test is self for test, _error in result.failures + result.errors)
        skipped = result is not None and any(test is self for test, _reason in result.skipped)
        cleanup = None
        try:
            gc.collect()
            for domain in reversed(self.domains):
                if domain._learning_step is not None: domain._learning_step.retry_cleanup()
                for owner in domain._children: owner.retry_cleanup()
                domain.close()
            for pager in reversed(self.activities): pager.close()
            for pager in reversed(self.pagers): pager.close()
            if self.ledger is not None:
                with self.ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
        except BaseException as error: cleanup = error
        physical, seen = 0, set()
        for path in self.directory.rglob("*"):
            value = path.lstat()
            if (value.st_dev, value.st_ino) not in seen:
                seen.add((value.st_dev, value.st_ino)); physical += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
        if physical > 8 * O.MIB and cleanup is None: cleanup = AssertionError("actual physical scratch exceeded8MiB")
        retained = failed or cleanup is not None
        type(self).retain_native |= retained
        print("BASIC_ND_SCRATCH " + json.dumps({"test": self.id(), "path": str(self.directory), "physicalBytes": physical,
            "retained": retained, "cleanupAcknowledged": cleanup is None, "verified": not failed and not skipped and cleanup is None}), flush=True)
        if not retained: shutil.rmtree(self.directory)
        if cleanup is not None: raise cleanup

    def pager(self, name):
        result = NativeCorePager(self.directory / name, resource_policy=self.policy, cpu_hot_bytes=O.MIB, chunk_bytes=65536)
        self.pagers.append(result); return result

    def born(self):
        declaration = F.BasicMatrixDeclaration("decoder.blocks.0.attention.qkv", BasicOwnerLayout(3, 73, True), 0.125)
        with patch.object(M.PackedAdaptiveBitLinear, "__init__", side_effect=AssertionError("legacy linear initializer must not run")):
            domain = F.BasicNativeDomain.native_linear_component(self.policy, self.pager("born"), (declaration,),
                seed=9103, kernel_directory=self.native)
        self.domains.append(domain)
        working = WorkingAttentionPager(self.directory / "activity", resident_budget_bytes=O.MIB, scratch_budget_bytes=65536,
            device_tile_budget_bytes=65536, resource_policy=self.policy, compute_device="cpu", page_tokens=8)
        self.activities.append(working); domain.bind_working_pager(working)
        return domain, next(iter(domain._owners.values()))

    @staticmethod
    def raw(owner, name):
        value = owner._buffers[name]
        return bytes(owner._read_bytes(value, 0, value.numel()))

    def reference(self, owner):
        values = tuple(iter_unpack_trits(owner.layout.weights, self.raw(owner, "_basic_codes")))
        scales = self.raw(owner, "_basic_scales_le")
        weights = torch.tensor([value * struct.unpack_from("<e", scales, index // 128 * 2)[0]
            for index, value in enumerate(values)], dtype=torch.float32).reshape(owner.layout.rows, owner.layout.columns)
        values = tuple(iter_unpack_trits(owner.layout.bias_stream, self.raw(owner, "_basic_bias_codes")))
        scales = self.raw(owner, "_basic_bias_scales_le")
        bias = torch.tensor([value * struct.unpack_from("<e", scales, index // 128 * 2)[0]
            for index, value in enumerate(values)], dtype=torch.float32)
        return weights, bias

    def test_actual_native_constructor_skips_legacy_and_preserves_rank1_rank3_and_mss_layout(self):
        native_type, global_rng = M.PackedAdaptiveBitLinear, torch.get_rng_state().clone()
        original_construct, original_reserve, observed, reentry = F._BasicNativeLinearConstructor.construct, self.policy.reserve_ram, [], []
        def construct(backend, kind, arguments, keywords):
            if kind is native_type and not observed:
                observed.append(backend)
                with self.assertRaisesRegex(TypeError, "unsupported"):
                    M.PackedAdaptiveTernaryEmbedding(1, 7)
                with self.assertRaises(ValueError): original_construct(backend, kind, (1, 1), {})
                forged = object.__new__(F._BasicNativeLinearConstructor)
                with self.assertRaises(TypeError): forged.construct(kind, arguments, keywords)
            return original_construct(backend, kind, arguments, keywords)
        def reserve(count, purpose, *args, **kwargs):
            if purpose == "Basic packed owner/read custody" and not reentry:
                reentry.append(True)
                with self.ledger._transaction() as db: before = db.execute("SELECT COUNT(*) FROM leases").fetchone()[0]
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    M.PackedAdaptiveBitLinear(73, 3, bias=True, scale=0.125)
                with self.ledger._transaction() as db: self.assertEqual(db.execute("SELECT COUNT(*) FROM leases").fetchone()[0], before)
            return original_reserve(count, purpose, *args, **kwargs)
        with patch.object(F._BasicNativeLinearConstructor, "construct", construct), \
                patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                patch.object(M.PackedAdaptiveTernaryEmbedding, "__init__", side_effect=AssertionError("unsupported old initializer must not run")):
            domain, owner = self.born()
        self.assertEqual(len(observed), 1); self.assertEqual(reentry, [True])
        self.assertIs(type(owner), BasicPackedOwner); self.assertIs(M.PackedAdaptiveBitLinear, native_type)
        self.assertIs(construct_native_projection(native_type, (), {}), NotImplemented)
        self.assertEqual((owner.in_features, owner.out_features, owner.has_bias), (73, 3, True))
        self.assertEqual(list(domain.root.parameters()), [])
        self.assertTrue(all(value.dtype == torch.uint8 for value in owner.buffers()))
        self.assertFalse(hasattr(owner, "_connection_state")); self.assertFalse(hasattr(owner, "_packed_forward_weight"))
        unsafe_empty = torch.empty_strided((0, 1 << 54, 73), (0, 0, 1), dtype=torch.float32)
        with torch.no_grad(), patch.object(self.policy, "reserve_ram", side_effect=AssertionError("unsafe extent cannot admit")):
            with self.assertRaisesRegex(ValueError, "safe logical extents"): owner(unsafe_empty)
        weights, bias = self.reference(owner)
        with torch.no_grad():
            for shape in ((73,), (2, 4, 73), (1, 2, 3, 73), (0, 73)):
                inputs = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) / 128
                output = owner(inputs)
                self.assertEqual(tuple(output.shape), (*shape[:-1], 3))
                self.assertTrue(torch.allclose(output, inputs @ weights.t() + bias, atol=1e-5, rtol=1e-5))
            output = inputs = None
        store = O.MutableStateStore(self.directory / "state", domain.source_id, self.policy)
        replay = O.DurableReplayBuffer(self.directory / "replay.sqlite3", self.policy)
        with domain.checkpoint_source() as source:
            pointer = source.stage(store, replay); source.publish(store, pointer)
        record = store._generation(pointer)["metadata"]["basicComponent"]
        self.assertEqual(record["version"], 1)
        target = S.restore_basic_component(store, pointer, self.pager("restored"), replay,
            self.directory / "restored-engine", kernel_directory=self.native)
        self.domains.append(target)
        with torch.no_grad():
            input3 = torch.ones((2, 3, 73)); actual = next(iter(target._owners.values()))(input3)
            self.assertTrue(torch.equal(actual, owner(input3)))
            actual = input3 = None
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()

    def test_nondense_leading_and_last_axis_native_activity_has_real_preallocation_lease(self):
        domain, owner = self.born()
        inputs = torch.arange(2 * 73 * 4, dtype=torch.float32).reshape(2, 73, 4).transpose(1, 2) / 128
        self.assertFalse(inputs.is_contiguous())
        weights, bias = self.reference(owner)
        original, observed = torch.empty, []
        def allocate(*args, **kwargs):
            shape = tuple(args[0]) if args and isinstance(args[0], (tuple, list, torch.Size)) else args
            if shape == tuple(inputs.shape):
                source = owner._active_source
                self.assertIs(source._activity, inputs)
                self.assertIsNotNone(source._lease)
                with self.ledger._transaction() as db:
                    held = db.execute("SELECT bytes,state FROM leases WHERE token=?", (source._lease._lease.token,)).fetchone()
                self.assertEqual(held[1], "pending")
                self.assertGreaterEqual(held[0], inputs.untyped_storage().nbytes() + inputs.numel() * 4)
                observed.append(source._geometry)
            return original(*args, **kwargs)
        with torch.no_grad(), patch.object(torch, "empty", side_effect=allocate):
            output = owner(inputs)
        self.assertEqual(observed, [((2, 4), 8)])
        self.assertTrue(torch.allclose(output, inputs @ weights.t() + bias, atol=1e-5, rtol=1e-5))
        output = None
        domain.require_ready()

    def test_actual_nd_strided_forward_and_downstream_use_one_copy_and_unchanged_input_adjoint(self):
        domain, owner = self.born()
        # Saver chunks may exceed the Step's generic small scratch allowance.
        # The separate saved-input promise must exist before either of the
        # actual bounded contiguous copies, never a whole-input staging clone.
        working = domain._working_pager
        working.resident_budget_bytes = working.scratch_budget_bytes = working.device_tile_budget_bytes = 4 * O.MIB
        weights, bias = self.reference(owner)
        base = (torch.arange(2 * 2400 * 73, dtype=torch.float32).remainder(97).reshape(2, 2400, 73) / 128).requires_grad_()
        inputs = base.transpose(0, 1); inputs.retain_grad()
        downstream = torch.arange(2 * 2400 * 3, dtype=torch.float32).remainder(17).reshape(2, 2400, 3).transpose(0, 1) / 7
        original_state, global_rng = owner._canonical_state, torch.get_rng_state().clone()
        original, copies, saved_leases, saved_copies, active = self.policy.reserve_ram, [], [], [], {}
        def reserve(count, purpose, *args, **kwargs):
            result = original(count, purpose, *args, **kwargs)
            if purpose == "Basic actual noncontiguous derivative activity": copies.append(result)
            if purpose == "Basic bounded saved-input staging scratch": saved_leases.append(result)
            return result
        contiguous, clone = torch.Tensor.contiguous, torch.Tensor.clone
        def before_copy(value):
            if value.untyped_storage()._cdata != inputs.untyped_storage()._cdata: return
            binding = active["step"]._bindings[-1]
            self.assertIs(binding._saved_stage_lease, saved_leases[-1])
            with self.ledger._transaction() as db:
                held = db.execute("SELECT bytes,state FROM leases WHERE token=?", (binding._saved_stage_lease._lease.token,)).fetchone()
            self.assertEqual(held[1], "pending")
            self.assertEqual(held[0], 2 * binding._saved_stage_chunk_bytes + 4096)
            self.assertLessEqual(value.numel() * value.element_size(), binding._saved_stage_chunk_bytes)
            saved_copies.append(value.numel() * value.element_size())
        def make_contiguous(value, *args, **kwargs):
            before_copy(value); return contiguous(value, *args, **kwargs)
        def make_clone(value, *args, **kwargs):
            before_copy(value); return clone(value, *args, **kwargs)
        with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                patch.object(torch.Tensor, "contiguous", make_contiguous), patch.object(torch.Tensor, "clone", make_clone):
            with basic_packed_online_step((domain.root,), learning_rate=0.03) as step:
                active["step"] = step
                output = owner(inputs)
                self.assertTrue(torch.allclose(output, inputs @ weights.t() + bias, atol=1e-5, rtol=1e-5))
                torch.autograd.backward(output, downstream)
                self.assertIs(owner._canonical_state, original_state)
                self.assertTrue(torch.allclose(inputs.grad, downstream @ weights, atol=1e-5, rtol=1e-5))
                expected = downstream.reshape(-1, 3).t() @ inputs.detach().reshape(-1, 73)
                for group, trits, raw in step.controller.database.execute("SELECT group_index,trits,gradient FROM basic_derivatives WHERE stream='weights' ORDER BY group_index"):
                    self.assertTrue(torch.allclose(torch.frombuffer(bytearray(raw), dtype=torch.float32),
                        expected.reshape(-1)[group * 128:group * 128 + trits], atol=1e-5, rtol=1e-5))
                output = None; inputs.grad = None; base.grad = None
        self.assertEqual(len(copies), 1)
        self.assertEqual(len(saved_leases), 1)
        self.assertTrue(saved_copies)
        self.assertGreater(max(saved_copies), 512 * 1024)
        self.assertLess(max(saved_copies), inputs.numel() * inputs.element_size())
        self.assertEqual(domain._learning_head[0], 1)
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))

    def test_injected_strided_copy_admission_refusal_precedes_activity_allocation_and_kernel(self):
        domain, owner = self.born()
        inputs = torch.ones((2, 73, 3)).transpose(1, 2)
        denied, allocations, reserve, allocate = [], [], self.policy.reserve_ram, torch.empty
        marker = RuntimeError("injected PRE-GRANT activity admission refusal; not a capacity claim")
        def admission(count, purpose, *args, **kwargs):
            if purpose == "Basic CPU original activity/scratch full-touch": denied.append(count); raise marker
            return reserve(count, purpose, *args, **kwargs)
        def empty(*args, **kwargs): allocations.append(args); return allocate(*args, **kwargs)
        state = owner._canonical_state
        with torch.no_grad(), patch.object(self.policy, "reserve_ram", side_effect=admission), patch.object(torch, "empty", side_effect=empty):
            with self.assertRaisesRegex(RuntimeError, "PRE-GRANT"): owner(inputs)
        self.assertEqual(len(denied), 1); self.assertEqual(allocations, [])
        self.assertGreaterEqual(denied[0], inputs.untyped_storage().nbytes() + inputs.numel() * 4)
        self.assertIs(owner._canonical_state, state); self.assertIsNone(owner._active_source)
        self.assertIsNone(owner._kernel)
        domain.require_ready()

    def test_original_shape_and_raw_bytes_cannot_rebaseline_after_actual_activity_reserve(self):
        domain, owner = self.born()
        original, state = self.policy.reserve_ram, owner._canonical_state
        for mutation in ("shape", "raw"):
            with self.subTest(mutation=mutation):
                inputs = torch.arange(2 * 3 * 73, dtype=torch.float32).reshape(2, 3, 73).transpose(0, 1)
                fired = []
                def reserve(count, purpose, *args, **kwargs):
                    lease = original(count, purpose, *args, **kwargs)
                    if purpose == "Basic CPU original activity/scratch full-touch":
                        fired.append(lease)
                        if mutation == "shape": inputs.data = inputs.data.transpose(0, 1)
                        else: ctypes.c_float.from_address(inputs.data_ptr()).value = 987.25
                    return lease
                with torch.no_grad(), patch.object(self.policy, "reserve_ram", side_effect=reserve):
                    with self.assertRaises(BasicSourceIntegrityError): owner(inputs)
                self.assertEqual(len(fired), 1); self.assertIs(owner._canonical_state, state)
                self.assertIsNone(owner._active_source)
                if mutation == "shape": self.assertEqual(tuple(inputs.shape), (2, 3, 73))
                else: self.assertEqual(float(inputs.flatten()[0]), 987.25)
                # User/caller input mutation is NOT undone as a learned rollback.

    def test_original_adjoint_error_and_exact_copy_lease_survive_until_cleanup_without_more_work(self):
        domain, owner = self.born()
        original, captured = self.policy.reserve_ram, []
        marker = RuntimeError("original actual input-adjoint admission error")
        def reserve(count, purpose, *args, **kwargs):
            if (purpose == "Basic CPU original activity/scratch full-touch" and owner._active_source is not None
                    and owner._active_source._operation == "input-adjoint"):
                raise marker
            lease = original(count, purpose, *args, **kwargs)
            if purpose == "Basic actual noncontiguous derivative activity": captured.append(lease)
            return lease
        inputs = torch.ones((2, 3, 73), requires_grad=True)
        downstream = torch.ones((3, 2, 3)).transpose(0, 1)
        with self.assertRaises(BasicOwnerCleanupPending) as raised:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve), basic_packed_online_step((domain.root,), learning_rate=0.03) as step:
                output = owner(inputs)
                try: torch.autograd.backward(output, downstream)
                except BasicOwnerCleanupPending as pending:
                    self.assertIs(pending.operation_error, marker); self.assertIs(pending.__cause__, marker)
                    self.assertIs(step._retained_activity_lease, captured[0])
                    with self.assertRaises(BasicOwnerCleanupPending): step.require_compute_entry(owner)
                    self.assertIs(step._retained_activity_lease, captured[0])
                    output = None; inputs.grad = None
                    raise
                self.fail("injected adjoint error did not run")
        self.assertIs(raised.exception.operation_error, marker)
        self.assertEqual(len(captured), 1)
        self.assertIsNone(domain._learning_step); self.assertIsNone(domain._batch_snapshot)
        with self.subTest(fate="actual-canonical-staging-RETURN-ACK"):
            returned, marker = [], RuntimeError("actual canonical staging RETURN ACK loss")
            canonical = O.ResourcePolicy.reserve_ram
            def trace(frame, event, argument):
                if (event == "return" and frame.f_code is canonical.__code__ and frame.f_locals.get("self") is self.policy
                        and frame.f_locals.get("operation") == "Basic bounded saved-input staging scratch"
                        and type(argument) is O._PolicyResourceLease and not returned):
                    binding = step._bindings[-1]
                    admission = A._RAM_ADMISSIONS.get(binding)
                    self.assertIsNotNone(admission); self.assertTrue(admission.pending)
                    self.assertIs(admission.policy, self.policy)
                    self.assertIsNone(binding._saved_stage_lease)
                    with self.ledger._transaction() as db:
                        actual = db.execute("SELECT bytes,state FROM leases WHERE token=?", (argument._lease.token,)).fetchone()
                    self.assertEqual(actual, (admission.amount, "pending"))
                    returned.append(argument)
                    raise marker
                return trace
            strided = torch.ones((2, 3, 73), requires_grad=True).transpose(0, 1)
            with self.assertRaisesRegex(RuntimeError, "actual canonical staging RETURN ACK loss"):
                with basic_packed_online_step((domain.root,), learning_rate=0.03) as step:
                    previous = sys.gettrace(); sys.settrace(trace)
                    try: owner(strided)
                    finally: sys.settrace(previous)
            self.assertEqual(len(returned), 1)
            with self.ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (returned[0]._lease.token,)).fetchone())
            self.assertIsNone(domain._learning_step); self.assertIsNone(domain._batch_snapshot)

    def test_real_output_view_custody_and_strided_source_close_ack_retry_do_not_reallocate(self):
        domain, owner = self.born()
        inputs = torch.ones((2, 73, 3)).transpose(1, 2)
        with torch.no_grad():
            source = owner.read_source(inputs); output = source.forward()
        surviving = output[..., 0]
        self.assertEqual(surviving.untyped_storage()._cdata, output.untyped_storage()._cdata)
        lease, original = source._lease, source._lease.release
        def lost(): original(); raise RuntimeError("injected source release ACK loss")
        with patch.object(lease, "release", side_effect=lost), self.assertRaises(BasicOwnerCleanupPending): source.close()
        with self.assertRaises(RuntimeError): source.forward()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("cleanup cannot admit new storage")):
            source.close()
        self.assertTrue(source._closed)
        with self.assertRaises(RuntimeError): owner.close()
        output = None; gc.collect()
        with self.assertRaises(RuntimeError): owner.close()
        surviving = None; gc.collect(); owner.retry_cleanup()
        self.assertTrue(all(promise.lease is None for promise in owner._outputs))
        domain.require_ready()


if __name__ == "__main__": unittest.main()
