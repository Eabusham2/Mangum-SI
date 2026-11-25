"""DRAFT genuine numeric LTC component/MSS controls, never full integration.

Opt-in only after joined SOURCE review. Existing separately approved ABI3+4
temporary dependencies are required; no implicit build, Brain/decoder/source
producer, sampler, optimizer loop or hand-assembled model authority. Tiny
dense coefficients/matrices are diagnostic references ONLY in this fixture.
"""
from contextlib import ExitStack
import ctypes
import gc
import importlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
import weakref
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("OMNI_BASIC_LTC_COMPONENT_REVIEWED") == "1", "draft joined LTC source awaits review")
class BasicLtcComponentCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name, module in {"torch": "torch", "B": "omni_core.brain", "M": "omni_core.model",
                "O": "omni_core.offload", "F": "omni_core.basic_native_factory", "C": "omni_core.basic_native_state",
                "Q": "omni_core.basic_ltc", "L": "omni_core.basic_ltc_learning", "D": "omni_core.basic_ltc_layout",
                "P": "omni_core.basic_ternary_codec", "N": "omni_core.basic_training_namespace",
                "A": "omni_core.native_core_paging", "W": "omni_core.working_attention_paging",
                "R": "omni_core.shared_resource_ledger", "S": "omni_core.basic_learning", "V": "omni_core.liquid"}.items():
            setattr(cls, name, importlib.import_module(module))
        supplied = os.environ.get("OMNI_BASIC_LTC_KERNEL_DIRECTORY")
        if not supplied: raise RuntimeError("LTC controls require the approved existing temporary ABI3+4 bundle; never auto-build")
        cls.native = Path(supplied).resolve()
        from omni_core.basic_native_kernel import basic_library_name
        from omni_core.basic_table_kernel import basic_table_library_name
        for name in (basic_library_name(), basic_table_library_name(), "basic-manifest.json", "basic-tables-manifest.json"):
            if (cls.native / name).is_symlink() or not (cls.native / name).is_file():
                raise RuntimeError("LTC fixture lacks a plain approved native dependency: " + name)
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.directory = Path(tempfile.mkdtemp(prefix="omni-basic-ltc-", dir=os.environ.get("OMNI_BASIC_LTC_SCRATCH_ROOT")))
        self.domains, self.pagers, self.activities, self.namespaces = [], [], [], []
        self.ledger = None; self.addCleanup(self.retire)
        for kind in (self.B.AdaptiveBrain, self.M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(self.O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: self.O.GIB)))
        self.ledger = self.R.SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = self.O.ResourcePolicy(self.directory, ram_reserve_bytes=self.O.MIB, disk_reserve_bytes=self.O.GIB,
            shared_resource_owner_id="basic-ltc-component", shared_storage_pool_bytes=8 * self.O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < self.O.GIB + 8 * self.O.MIB: self.skipTest("actual disk floor/pool refused")
        if self.policy.status(estimated_ram_bytes=8 * self.O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual OS policy refused tiny component; no fabricated readings")
    def retire(self):
        outcome = self._outcome; result = None if outcome is None else outcome.result
        failed = (any(test is self and error is not None for test, error in getattr(outcome, "errors", ()))
            or result is not None and any(test is self for test, _error in result.failures + result.errors))
        skipped = (any(test is self for test, _reason in getattr(outcome, "skipped", ()))
            or result is not None and any(test is self for test, _reason in result.skipped))
        cleanup = None
        try:
            gc.collect()
            for namespace in reversed(self.namespaces): namespace.close()
            for domain in reversed(self.domains):
                if domain._learning_step is not None: domain._learning_step.retry_cleanup()
                domain.discard_ltc_activity()
                gc.collect()
                for owner in domain._children: owner.retry_cleanup()
                domain.close()
            for pager in reversed(self.activities): pager.close()
            for pager in reversed(self.pagers): pager.close()
            if self.ledger is not None:
                with self.ledger._transaction() as database:
                    self.assertEqual(database.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
        except BaseException as error: cleanup = error
        physical, seen = 0, set()
        for path in self.directory.rglob("*"):
            info = path.lstat(); identity = info.st_dev, info.st_ino
            if identity not in seen:
                seen.add(identity); physical += info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
        if physical > 8 * self.O.MIB and cleanup is None: cleanup = AssertionError("LTC physical fixture scratch exceeded8MiB")
        retained = failed or cleanup is not None
        print("BASIC_LTC_SCRATCH " + json.dumps({"test": self.id(), "path": str(self.directory), "physicalBytes": physical,
            "retained": retained, "cleanupAcknowledged": cleanup is None, "verified": not failed and not skipped and cleanup is None,
            "wholeIntegrationVerified": False}), flush=True)
        if not retained: shutil.rmtree(self.directory)
        if cleanup is not None: raise cleanup
    def pager(self, name):
        value = self.A.NativeCorePager(self.directory / name, resource_policy=self.policy, cpu_hot_bytes=self.O.MIB, chunk_bytes=65536)
        self.pagers.append(value); return value
    def activity(self, domain, name):
        value = self.W.WorkingAttentionPager(self.directory / name, resource_policy=self.policy, compute_device="cpu",
            resident_budget_bytes=self.O.MIB, scratch_budget_bytes=65536, device_tile_budget_bytes=65536, page_tokens=8)
        self.activities.append(value); domain.bind_working_pager(value)
    def born(self, name="born", *, hidden=3, steps=3):
        declaration = self.D.BasicLtcDeclaration("liquid.cell", 2, hidden, steps)
        with patch.object(self.V.LTCCell, "__init__", side_effect=AssertionError("old LTC initializer forbidden")), \
                patch.object(self.M.PackedAdaptiveBitLinear, "__init__", side_effect=AssertionError("old native16 projection forbidden")):
            domain = self.F.BasicNativeDomain.native_ltc_component(self.policy, self.pager(name), (declaration,),
                seed=91037, kernel_directory=self.native)
        self.domains.append(domain); self.activity(domain, name + "-working")
        return domain, domain._nodes[declaration.module_name]
    def reference_weights(self, cell, *, grad=False):
        result = []
        for owner in self.Q.require_basic_ltc(cell)[1]:
            def raw(value):
                return b"".join(owner._read_bytes(value, start, min(65536, value.numel() - start)) for start in range(0, value.numel(), 65536))
            def tensor(spec, codes, scales):
                levels = tuple(self.P.iter_unpack_trits(spec, raw(codes))); shared = raw(scales)
                return self.torch.tensor([level * struct.unpack_from("<e", shared, index // 128 * 2)[0]
                    for index, level in enumerate(levels)], dtype=self.torch.float32)
            weight = tensor(owner.layout.weights, owner._basic_codes, owner._basic_scales_le).view(owner.layout.rows, owner.layout.columns)
            bias = None if not owner.layout.bias else tensor(owner.layout.bias_stream, owner._basic_bias_codes, owner._basic_bias_scales_le)
            result.append((weight.requires_grad_(grad), None if bias is None else bias.requires_grad_(grad)))
        return result
    def reference(self, cell, inputs, state, elapsed, *, grad=False):
        weights = self.reference_weights(cell, grad=grad)
        x, h = inputs.detach().clone().requires_grad_(grad), state.detach().clone().requires_grad_(grad)
        original_h = h
        def projection(index, value):
            weight, bias = weights[index]
            output = value.double().matmul(weight.double().t()).float()
            return output if bias is None else output + bias
        leak = self.torch.nn.functional.softplus(weights[3][0].flatten()) + .05
        cap = self.torch.nn.functional.softplus(weights[4][0].flatten()) + .25
        drive = projection(2, x); dt = float(elapsed) / cell.solver_steps
        for _ in range(cell.solver_steps):
            joined = self.torch.cat((x, h), dim=-1)
            g, r = self.torch.sigmoid(projection(0, joined)), self.torch.tanh(projection(1, joined))
            derivative = (-leak * h + g * (r - h) + drive) / cap
            h = self.torch.tanh(h + dt * derivative)
        return h, x, original_h, weights
    def close_outputs(self, domain):
        gc.collect()
        for _name, owner in domain.owners: owner.retry_cleanup()
    def train(self, domain, cell, *, rate=.03125, elapsed=.5, inspect=True, lifetime=False):
        x = self.torch.tensor([[.25, -.5], [.125, .375]], dtype=self.torch.float32, requires_grad=True)
        state = self.torch.full((2, cell.hidden_size), .5, dtype=self.torch.float32, requires_grad=True)
        expected, ref_x, ref_state, refs = self.reference(cell, x, state, elapsed, grad=True)
        dy = (self.torch.arange(expected.numel(), dtype=self.torch.float32).view_as(expected) % 5) / 8 + .125
        original_states = {name: owner._canonical_state for name, owner in domain.owners}; rng = domain._rng_state()
        witnesses = ()
        with self.S.basic_packed_online_step((domain.root,), learning_rate=rate) as step:
            actual = cell(x, state, elapsed=elapsed)
            if lifetime:
                frame = cell._frames[-1]
                witnesses = tuple(weakref.ref(value) for value in (step, frame, frame.guard, *frame.physical_bindings))
                frame = None
            self.torch.testing.assert_close(actual, expected.detach(), rtol=3e-6, atol=3e-7)
            loss = (actual * dy).sum(); loss.backward()
            (expected * dy).sum().backward()
            self.torch.testing.assert_close(x.grad, ref_x.grad, rtol=5e-5, atol=2e-7)
            self.torch.testing.assert_close(state.grad, ref_state.grad, rtol=5e-5, atol=2e-7)
            if inspect:
                self.assertTrue(self.torch.equal(domain._rng_state(), rng))
                found = {}
                for owner, stream, group, gradient in step.controller.basic_groups.gradients():
                    spec = owner.layout.weights if stream == "weights" else owner.layout.bias_stream
                    span = self.L.group_bit_span(spec, group)
                    key = owner.owner_id, stream
                    if key not in found: found[key] = self.torch.zeros(spec.count)
                    found[key][span.logical_start:span.logical_start + span.trits] = gradient
                for owner, (weight, bias) in zip(self.Q.require_basic_ltc(cell)[1], refs):
                    self.assertIs(owner._canonical_state, original_states[owner.owner_id])
                    self.torch.testing.assert_close(found[(owner.owner_id, "weights")], weight.grad.flatten(), rtol=7e-5, atol=3e-7)
                    if bias is not None:
                        self.torch.testing.assert_close(found[(owner.owner_id, "bias")], bias.grad.flatten(), rtol=7e-5, atol=3e-7)
            actual = loss = None
        x = state = expected = ref_x = ref_state = refs = dy = None
        self.close_outputs(domain)
        return witnesses
    def test_actual_constructor_direct_initial_logits_bounded_tiles_and_solver_configuration(self):
        before = self.torch.get_rng_state().clone()
        for index, steps in enumerate((1, 3, 5)):
            domain, cell = self.born("steps" + str(steps), hidden=133 if index == 0 else 3, steps=steps)
            self.assertIs(type(cell), self.Q.BasicLTCCell); self.assertEqual(list(cell.parameters()), [])
            self.assertTrue(all(value.dtype == self.torch.uint8 for value in cell.buffers()))
            coefficients = self.reference_weights(cell)
            # Distinguish sign/trit from physical value: -1*.25*unit = -.25.
            self.assertTrue(self.torch.equal(coefficients[3][0], self.torch.full_like(coefficients[3][0], -.25)))
            self.assertTrue(self.torch.equal(coefficients[4][0], self.torch.zeros_like(coefficients[4][0])))
            calls, original = [], self.Q._CoefficientRead.coefficients
            def observed(source, first, count):
                self.assertLessEqual(count, 128); calls.append((first, count))
                values = original(source, first, count)
                self.assertTrue(all(value.numel() <= 128 for value in values)); return values
            x, h = self.torch.tensor([[.125, -.25]]), self.torch.full((1, cell.hidden_size), .5)
            expected, _x, _h, _w = self.reference(cell, x, h, .75)
            with patch.object(self.Q._CoefficientRead, "coefficients", observed), self.torch.no_grad(): result = cell(x, h, elapsed=.75)
            self.torch.testing.assert_close(result, expected, rtol=3e-6, atol=3e-7)
            self.assertEqual(len(calls), steps * ((cell.hidden_size + 127) // 128))
            result = expected = _x = _h = _w = coefficients = x = h = None
            self.close_outputs(domain)
        self.assertTrue(self.torch.equal(before, self.torch.get_rng_state()))
        normalized = self.D.ltc_declaration_from_constructor("cell", (2, 3, 0), {})
        self.assertEqual(normalized.solver_steps, 1)
    def test_actual_analytical_input_state_and_all_five_owner_derivatives_share_original_step(self):
        before = self.torch.get_rng_state().clone()
        for steps in (1, 4):
            domain, cell = self.born("derivatives" + str(steps), steps=steps)
            self.train(domain, cell)
            self.assertEqual(domain._learning_head[0], 1)
        self.assertTrue(self.torch.equal(before, self.torch.get_rng_state()))
    def test_direct_physical_owners_really_learn_without_strengths_or_floating_masters(self):
        domain, cell = self.born(steps=1)
        owners = self.Q.require_basic_ltc(cell)[1]
        before = tuple(owner._digests() for owner in owners[3:])
        self.train(domain, cell, rate=1e6)
        self.assertTrue(all(owner._digests() != old for owner, old in zip(owners[3:], before)))
        self.assertTrue(all(not hasattr(owner, "_connection_state") for owner in owners))
        self.assertEqual(tuple(cell.parameters()), ())
        self.assertTrue(all(value.dtype == self.torch.uint8 for value in cell.buffers()))
    def test_genuine_mss_v7_keeps_direct_weights_solver_and_actual_returned_state_as_data(self):
        domain, cell = self.born(steps=4); self.train(domain, cell)
        x, h = self.torch.tensor([[.125, -.25]]), self.torch.full((1, 3), .5)
        with self.torch.no_grad(): output = cell(x, h, elapsed=.5)
        domain.adopt_ltc_activity(cell, output)
        store = self.O.MutableStateStore(self.directory / "state", domain.source_id, self.policy)
        replay = self.O.DurableReplayBuffer(self.directory / "replay.sqlite3", self.policy)
        with domain.checkpoint_source() as source: pointer = source.stage(store, replay); source.publish(store, pointer)
        record = store._generation(pointer)["metadata"]["basicComponent"]
        self.assertEqual(record["version"], 7)
        target = self.C.restore_basic_component(store, pointer, self.pager("restored"), replay, self.directory / "engine", kernel_directory=self.native)
        self.domains.append(target); self.activity(target, "restored-working")
        restored = target._nodes["liquid.cell"]
        self.assertEqual(restored.solver_steps, 4); self.assertIsNot(restored, cell)
        self.assertEqual({name: owner._digests() for name, owner in domain.owners}, {name: owner._digests() for name, owner in target.owners})
        self.assertTrue(self.torch.equal(domain._rng_state(), target._rng_state()))
        self.assertTrue(self.torch.equal(target.ltc_activity(restored), output.detach()))
        for changed in (dict(record, version=6), dict(record, coverage=["whole-brain"]), dict(record, factory="fake")):
            with self.assertRaises((TypeError, ValueError)): self.C._parse_record(changed)
        output = x = h = None
    def test_actual_envelope_callback_blocks_reentry_projection_borrow_and_domain_close(self):
        domain, cell = self.born(); owner = self.Q.require_basic_ltc(cell)[1][0]
        x, h = self.torch.tensor([[.125, -.25]]), self.torch.full((1, 3), .5)
        reserve, seen = self.policy.reserve_ram, []
        def callback(amount, purpose="native RAM allocation", *args, **kwargs):
            if purpose == "Basic LTC complete activity/autograd envelope":
                seen.append(True)
                with self.assertRaises(RuntimeError): cell(x, h)
                with self.assertRaises(RuntimeError): owner(self.torch.zeros((1, 5)))
                with self.assertRaises(RuntimeError): domain.close()
                self.assertEqual(domain._phase, "ready")
            return reserve(amount, purpose, *args, **kwargs)
        with patch.object(self.policy, "reserve_ram", side_effect=callback), self.torch.no_grad(): output = cell(x, h)
        self.assertEqual(seen, [True]); output = None; self.close_outputs(domain)
        # A later reversal Source callback may not silently rebaseline a raw
        # mutation of the already-consumed conductance owner. Restore ONLY
        # the exact original byte, never a digest/epoch/RNG frontier.
        origin = self.Q.require_basic_ltc(cell)
        code = origin[1][0]._basic_codes
        original_byte = ctypes.c_ubyte.from_address(code.data_ptr()).value
        changed = []
        def raw_drift(amount, purpose="native RAM allocation", *args, **kwargs):
            lease = reserve(amount, purpose, *args, **kwargs)
            if purpose == "Basic CPU original activity/scratch full-touch" and origin[1][1]._active_source is not None and not changed:
                ctypes.c_ubyte.from_address(code.data_ptr()).value = original_byte ^ 1
                changed.append(True)
            return lease
        try:
            with patch.object(self.policy, "reserve_ram", side_effect=raw_drift), self.torch.no_grad(), self.assertRaises(RuntimeError) as failure:
                cell(x, h)
        finally: ctypes.c_ubyte.from_address(code.data_ptr()).value = original_byte
        self.assertEqual(changed, [True])
        actual_frame = getattr(failure.exception, "retirement_owner", None)
        if type(actual_frame) is self.Q._Frame: actual_frame.retry_cleanup()
        failure = actual_frame = None; gc.collect(); self.close_outputs(domain)
        self.ledger.set_ram_ceiling(0)
        try:
            with self.torch.no_grad(), self.assertRaises(self.O.NeuralStateResourcePause): cell(x, h)
        finally: self.ledger.set_ram_ceiling(None)
        self.close_outputs(domain)
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()
    def test_actual_return_ack_and_private_namespace_retire_original_activity_and_rng(self):
        domain, cell = self.born(steps=2); owner = self.Q.require_basic_ltc(cell)[1][0]
        caught = []
        def trace(frame, event, value):
            if (event == "return" and frame.f_code is self.O.ResourcePolicy.reserve_ram.__code__
                    and frame.f_locals.get("self") is self.policy and not caught
                    and frame.f_locals.get("operation") == "Basic LTC complete activity/autograd envelope"):
                caught.append(value); raise RuntimeError("actual LTC envelope RETURN ACK lost")
            return trace
        previous = sys.gettrace(); sys.settrace(trace)
        try:
            with self.torch.no_grad(), self.assertRaisesRegex(RuntimeError, "RETURN ACK"):
                cell(self.torch.tensor([[.125, -.25]]))
        finally: sys.settrace(previous)
        self.assertEqual(len(caught), 1); self.assertTrue(any(self.Q.ltc_output_pending(value) for value in owner._outputs))
        owner.retry_cleanup(); self.assertFalse(any(self.Q.ltc_output_pending(value) for value in owner._outputs))
        # Actual child RAM-release return ACK loss must retain ONLY that
        # child's LIFO mode, never leave a cell-wide tracker above it.
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        top_before = _get_current_dispatch_mode()
        retained = []
        physical = self.Q.require_basic_ltc(cell)[1][3]
        def close_trace(frame, event, value):
            source = physical._active_source
            if (event == "return" and frame.f_code is self.O._PolicyResourceLease.release.__code__
                    and type(source) is self.Q._CoefficientRead and not retained
                    and frame.f_locals.get("self") is source._lease):
                retained.append(source)
                raise RuntimeError("actual LTC child close RETURN ACK lost")
            return close_trace
        previous = sys.gettrace(); sys.settrace(close_trace)
        try:
            with self.torch.no_grad(), self.assertRaises(self.Q.BasicOwnerCleanupPending) as failed:
                cell(self.torch.tensor([[.125, -.25]]), self.torch.full((1, 3), .5))
        finally: sys.settrace(previous)
        self.assertEqual(len(retained), 1)
        source = retained[0]
        expected = source._extra if source._extra is not None and source._extra.active else source._fence
        self.assertIs(_get_current_dispatch_mode(), expected.mode)
        actual_frame = failed.exception.retirement_owner
        actual_frame.retry_cleanup()
        self.assertIs(_get_current_dispatch_mode(), top_before)
        retained.clear(); source = failed = actual_frame = None; gc.collect(); self.close_outputs(domain)
        before, rng = {name: (value._canonical_state, value._digests()) for name, value in domain.owners}, domain._rng_state()
        namespace = self.N.BasicTrainingNamespace.prepare(domain, self.directory / "private", cancelled=lambda: False)
        self.namespaces.append(namespace)
        witnesses = self.train(namespace.private_domain, cell, lifetime=True); namespace.close()
        # The ACTUAL base constructor rejects empty causal activity before
        # retain/prepare. Its own partial metadata must not acquire a global
        # origin cycle even though no binding reaches Step._bindings.
        rejected, original_ctor, head = [], self.L.BasicLtcGuardBinding.__init__, domain._learning_head
        def observed_ctor(binding, key, step, frame, joined):
            try: return original_ctor(binding, key, step, frame, joined)
            finally: rejected.extend(weakref.ref(value) for value in (step, frame, binding))
        with patch.object(self.L.BasicLtcGuardBinding, "__init__", observed_ctor), \
                self.assertRaisesRegex(ValueError, "empty causal learning"):
            with self.S.basic_packed_online_step((domain.root,), learning_rate=.03125) as rejected_step:
                cell(self.torch.empty((0, 2)), self.torch.empty((0, 3)))
        rejected_step = None
        self.close_outputs(domain)
        self.assertIs(domain._learning_head, head)
        gc.collect()
        self.assertTrue(witnesses and len(rejected) == 3 and all(reference() is None for reference in (*witnesses, *rejected)),
            "actual completed/rejected LTC frame/Step/bindings survived exact output/close ACKs")
        for name, value in domain.owners:
            self.assertIs(value._canonical_state, before[name][0]); self.assertEqual(value._digests(), before[name][1])
        self.assertTrue(self.torch.equal(domain._rng_state(), rng))


if __name__ == "__main__": unittest.main()
