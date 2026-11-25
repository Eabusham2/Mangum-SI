"""NEW tiny CPU Basic causal-learning COMPONENT controls, not a brain.

Actual factory/owned Generator, policy/SQLite/pagers, separate temporary ABI3
native operators and existing MSS are used. Dense reference matrices exist
ONLY in these tiny assertions, never as learned engine state. No Brain or
Decoder constructor, corpus, optimizer loop, token sampler or public enabling.
The disk floor1GiB/pool8MiB are fixture-only; OS readings are not fabricated.
Only source drafting/AST is authorized until Root reviews this complete cut.
"""
from contextlib import ExitStack
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import threading
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import basic_autograd as A, basic_batch_snapshot as S, basic_group_update as G
from omni_core import basic_native_factory as F, basic_native_state as C
from omni_core.basic_learning import basic_packed_online_step
from omni_core.basic_packed_owner import BasicOwnerCleanupPending
from omni_core.basic_training_namespace import BasicTrainingNamespace
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.basic_ternary_codec import iter_unpack_trits
from omni_core.native_core_paging import NativeCorePager
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


ROOT = Path(__file__).resolve().parents[2]


class BasicLearningCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Path(tempfile.mkdtemp(prefix="omni-basic-learning-abi3-",
            dir=os.environ.get("OMNI_BASIC_LEARNING_SCRATCH_ROOT")))
        cls.retain_native = True
        cls.addClassCleanup(cls.retire_native)
        spec = importlib.util.spec_from_file_location("omni_basic_learning_component_build",
            ROOT / "scripts/build-basic-native-kernels.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        builder.build(cls.native)  # Explicit temp output ONLY; never the installed ABI1/2/3 paths.
        cls.retain_native = False

    @classmethod
    def retire_native(cls):
        print("BASIC_LEARNING_ABI " + json.dumps({"path": str(cls.native), "retained": cls.retain_native}), flush=True)
        if not cls.retain_native: shutil.rmtree(cls.native)

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(tempfile.mkdtemp(prefix="omni-basic-learning-",
            dir=os.environ.get("OMNI_BASIC_LEARNING_SCRATCH_ROOT")))
        self.domains, self.pagers, self.activities, self.namespaces = [], [], [], []
        self.ledger = None
        self.addCleanup(self.retire_scratch)
        for kind in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-learning-component", shared_storage_pool_bytes=8 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 8 * O.MIB:
            self.skipTest("actual statfs does not cover pool plus fixture1GiB floor")
        if self.policy.status(estimated_ram_bytes=8 * O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual OS policy refused bounded component; no synthetic free/RSS reading")

    def retire_scratch(self):
        result = None if self._outcome is None else self._outcome.result
        failed = result is not None and any(test is self for test, _error in result.failures + result.errors)
        skipped = result is not None and any(test is self for test, _reason in result.skipped)
        cleanup = None
        try:
            gc.collect()  # Expire actual Python graph/storage views, never force-end a lease.
            for namespace in reversed(self.namespaces): namespace.close()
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
        physical, logical, seen = 0, 0, set()
        for path in self.directory.rglob("*"):
            value = path.lstat()
            if (value.st_dev, value.st_ino) not in seen:
                seen.add((value.st_dev, value.st_ino)); logical += value.st_size
                physical += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
        if physical > 8 * O.MIB and cleanup is None:
            cleanup = AssertionError("actual component physical scratch exceeded8MiB")
        retained = failed or cleanup is not None
        type(self).retain_native |= retained
        print("BASIC_LEARNING_SCRATCH " + json.dumps({"test": self.id(), "path": str(self.directory),
            "physicalBytes": physical, "logicalBytes": logical, "retained": retained,
            "verified": not failed and not skipped and cleanup is None, "cleanupAcknowledged": cleanup is None}, sort_keys=True), flush=True)
        if not retained: shutil.rmtree(self.directory)
        if cleanup is not None: raise cleanup

    def pager(self, name):
        value = NativeCorePager(self.directory / name, resource_policy=self.policy, cpu_hot_bytes=O.MIB, chunk_bytes=65536)
        self.pagers.append(value)
        return value

    def bind_activity(self, domain, name):
        value = WorkingAttentionPager(self.directory / name, resident_budget_bytes=O.MIB,
            scratch_budget_bytes=65536, device_tile_budget_bytes=65536,
            resource_policy=self.policy, page_tokens=8, compute_device="cpu")
        self.activities.append(value)
        domain.bind_working_pager(value)

    def born(self, name="born", declarations=None):
        values = declarations or (F.BasicMatrixDeclaration("matrix", BasicOwnerLayout(3, 73, True), 0.125),)
        domain = F.BasicNativeDomain.component(self.policy, self.pager(name), values, seed=9187, kernel_directory=self.native)
        self.domains.append(domain)
        self.bind_activity(domain, name + "-activity")
        return domain

    @staticmethod
    def raw(owner, name):
        value = owner._buffers[name]
        return bytes(owner._read_bytes(value, 0, value.numel()))

    def matrix(self, owner):
        values = tuple(iter_unpack_trits(owner.layout.weights, self.raw(owner, "_basic_codes")))
        scales = self.raw(owner, "_basic_scales_le")
        import struct
        actual = torch.tensor([value * struct.unpack_from("<e", scales, index // 128 * 2)[0]
            for index, value in enumerate(values)], dtype=torch.float32).reshape(owner.layout.rows, owner.layout.columns)
        bias = torch.zeros(owner.layout.rows)
        if owner.layout.bias:
            b = tuple(iter_unpack_trits(owner.layout.bias_stream, self.raw(owner, "_basic_bias_codes")))
            s = self.raw(owner, "_basic_bias_scales_le")
            bias = torch.tensor([value * struct.unpack_from("<e", s, index // 128 * 2)[0]
                for index, value in enumerate(b)], dtype=torch.float32)
        return actual, bias

    def operator(self, domain, *, worker=False, inspect=None):
        owner = next(iter(domain._owners.values()))
        inputs = (torch.arange(2 * owner.layout.columns, dtype=torch.float32).reshape(2, -1) / 128).requires_grad_()
        downstream = torch.arange(2 * owner.layout.rows, dtype=torch.float32).reshape(2, -1) / 7 - 0.5
        with basic_packed_online_step((domain.root,), learning_rate=0.07) as step:
            output = owner(inputs)
            loss = (output * downstream).sum()
            observed = output.detach().clone()
            errors = []
            if worker:
                def backward():
                    try: loss.backward()
                    except BaseException as error: errors.append(error)
                thread = threading.Thread(target=backward, daemon=True)
                thread.start(); thread.join(10)
                self.assertFalse(thread.is_alive(), "actual autograd worker did not settle; retain exact custody")
                if errors: raise errors[0]
            else: loss.backward()
            gradient = inputs.grad.detach().clone()
            if inspect is not None: inspect(step, owner, inputs, downstream, observed, gradient)
            inputs.grad = None
            output = loss = None
        return observed, gradient

    def save(self, domain, name):
        store = O.MutableStateStore(self.directory / (name + "-state"), domain.source_id, self.policy)
        replay = O.DurableReplayBuffer(self.directory / (name + "-replay.sqlite3"), self.policy)
        with domain.checkpoint_source() as source:
            pointer = source.stage(store, replay); source.publish(store, pointer)
        return store, replay, pointer

    def test_actual_worker_backward_uses_unchanged_native_weights_exact_flat_groups_and_private_rng(self):
        domain = self.born()
        owner = domain._owners["matrix"]
        before_state, global_rng = owner._canonical_state, torch.get_rng_state().clone()
        weight, bias = self.matrix(owner)
        threads, original, planned = [], A.BasicBackwardBinding.activate, {}
        from contextlib import contextmanager
        @contextmanager
        def observed(binding, actual_owner):
            with original(binding, actual_owner):
                threads.append(threading.get_ident()); yield
        def inspect(step, actual_owner, inputs, downstream, output, gradient):
            self.assertIs(actual_owner._canonical_state, before_state)
            self.assertTrue(torch.allclose(output, inputs.detach() @ weight.t() + bias, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(gradient, downstream @ weight, atol=1e-5, rtol=1e-5))
            rows = list(step.controller.database.execute("SELECT stream,group_index,trits,gradient FROM basic_derivatives ORDER BY stream,group_index"))
            expected = {"weights": (downstream.t() @ inputs.detach()).reshape(-1), "bias": downstream.sum(0)}
            self.assertEqual(len(rows), owner.layout.weights.groups + owner.layout.bias_stream.groups)
            source = {"weights": list(iter_unpack_trits(owner.layout.weights, self.raw(owner, "_basic_codes"))),
                "bias": list(iter_unpack_trits(owner.layout.bias_stream, self.raw(owner, "_basic_bias_codes")))}
            reference_rng = torch.Generator(device="cpu"); reference_rng.set_state(domain._rng_state())
            for stream, group, trits, raw in rows:
                actual = torch.frombuffer(bytearray(raw), dtype=torch.float32)
                self.assertTrue(torch.allclose(actual, expected[stream][group * 128:group * 128 + trits], atol=1e-5, rtol=1e-5))
                probability = -torch.expm1(-actual.abs() * (0.07 / 0.125))
                draws = torch.rand((trits,), dtype=torch.float32, generator=reference_rng)
                for index in range(trits):
                    position, old = group * 128 + index, source[stream][group * 128 + index]
                    direction = 1 if float(actual[index]) < 0 else -1 if float(actual[index]) > 0 else 0
                    source[stream][position] = max(-1, min(1, old + direction)) if bool(draws[index] < probability[index]) else old
            planned.update(source); planned["rng"] = reference_rng.get_state()
            self.assertTrue(all(not value.backward_complete or value.forward_complete for value in step._bindings))
        with patch.object(A.BasicBackwardBinding, "activate", observed): self.operator(domain, worker=True, inspect=inspect)
        self.assertTrue(threads)
        self.assertTrue(all(value != threading.get_ident() for value in threads))
        self.assertEqual(domain._learning_head[0], 1)
        self.assertEqual(tuple(iter_unpack_trits(owner.layout.weights, self.raw(owner, "_basic_codes"))), tuple(planned["weights"]))
        self.assertEqual(tuple(iter_unpack_trits(owner.layout.bias_stream, self.raw(owner, "_basic_bias_codes"))), tuple(planned["bias"]))
        self.assertTrue(torch.equal(domain._rng_state(), planned["rng"]))
        self.assertIsNone(domain._learning_step); self.assertIsNone(domain._batch_snapshot)
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertEqual(list(domain.root.parameters()), [])
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()

    def test_actual_mss_v1_baseline_v2_local_epochs_and_fresh_learning_continuation(self):
        domain = self.born()
        store, replay, baseline = self.save(domain, "baseline")
        self.assertEqual(store._generation(baseline)["metadata"]["basicComponent"]["version"], 1)
        owner = domain._owners["matrix"]
        before_rng = domain._rng_state()
        fixed_trits = list(iter_unpack_trits(owner.layout.weights, self.raw(owner, "_basic_codes")))[:128]
        fixed_trits[0] = 1 if fixed_trits[0] != 1 else -1
        with torch.no_grad(), owner.prepare_group_update((G.BasicGroupReplacement("weights", 0, tuple(fixed_trits)),), expected_epoch=0) as tx:
            tx.apply()
        fixed_store, fixed_replay, fixed = self.save(domain, "fixed")
        fixed_record = fixed_store._generation(fixed)["metadata"]["basicComponent"]
        self.assertEqual(fixed_record["version"], 2)
        self.assertEqual(fixed_record["learningHead"]["sequence"], 0)
        self.assertEqual(fixed_record["learningHead"]["owners"][0]["epoch"], owner.mutation_epoch)
        self.assertTrue(torch.equal(before_rng, domain._rng_state()))
        self.operator(domain)
        learned_store, learned_replay, learned = self.save(domain, "learned")
        record = learned_store._generation(learned)["metadata"]["basicComponent"]
        self.assertEqual((record["version"], record["learningHead"]["sequence"]), (2, 1))
        target = C.restore_basic_component(learned_store, learned, self.pager("restored"), learned_replay,
            self.directory / "restored-engine", kernel_directory=self.native)
        self.domains.append(target); self.bind_activity(target, "restored-activity")
        self.assertIsNot(target.root, domain.root)
        self.assertEqual(target._learning_head[0], 1)
        self.assertEqual(target._owners["matrix"].mutation_epoch, owner.mutation_epoch)
        self.assertEqual(target._owners["matrix"]._digests(), owner._digests())
        self.assertTrue(torch.equal(target._rng_state(), domain._rng_state()))
        self.operator(domain); self.operator(target)
        self.assertEqual(target._owners["matrix"]._digests(), owner._digests())
        self.assertEqual((target._learning_head[0], domain._learning_head[0]), (2, 2))
        self.assertTrue(torch.equal(target._rng_state(), domain._rng_state()))

    def test_two_actual_owners_partial_second_native_union_restores_only_enclosing_original_pairs(self):
        domain = self.born(declarations=(F.BasicMatrixDeclaration("alpha", BasicOwnerLayout(3, 73), 0.125),
            F.BasicMatrixDeclaration("omega", BasicOwnerLayout(2, 3, True), 0.125)))
        alpha, omega = domain._owners.values()
        before = {owner: (owner._canonical_state, owner._digests()) for owner in domain._owners.values()}
        rng, original, fired = domain._rng_state(), G._write_bytes, []
        low, high = omega._basic_codes.data_ptr(), omega._basic_codes.data_ptr() + omega._basic_codes.numel()
        def fail(destination, source):
            original(destination, source)
            if not fired and low <= destination < high:
                fired.append(True)
                self.assertIsNot(alpha._canonical_state, before[alpha][0])
                raise RuntimeError("injected second actual native union failure")
        # Select a genuine nonzero tiny edge so BOTH the first owner and the
        # failing second owner's chosen edge move toward zero. This is fixed
        # numeric fault-fixture data, not a probabilistic "probably changed"
        # assertion or a semantic/model training example.
        alpha_weight, _bias = self.matrix(alpha)
        omega_weight, _bias = self.matrix(omega)
        selected = next((row, column) for row in range(2) for column in range(3)
            if float(omega_weight[row, column]) != 0 and bool((alpha_weight[column] != 0).any()))
        row, column = selected
        sign = 1. if float(omega_weight[row, column]) > 0 else -1.
        inputs = alpha_weight[column].repeat(2, 1).requires_grad_()
        with self.assertRaisesRegex(RuntimeError, "injected second actual native union failure"):
            with patch.object(G, "_write_bytes", side_effect=fail), basic_packed_online_step((domain.root,), learning_rate=1000000.) as step:
                output = omega(alpha(inputs)); loss = output[:, row].sum() * sign; loss.backward()
                inputs.grad = None; output = loss = None
        self.assertTrue(fired)
        for owner, (state, digest) in before.items():
            self.assertIs(owner._canonical_state, state); self.assertEqual(owner._digests(), digest)
        self.assertTrue(torch.equal(rng, domain._rng_state()))
        self.assertEqual(domain._learning_head, (0, None))
        self.assertIsNone(domain._learning_step); self.assertIsNone(domain._batch_snapshot)

    def test_actual_rng_install_lost_ack_restores_joint_original_bytes_and_generator(self):
        domain = self.born()
        owner, rng = domain._owners["matrix"], domain._rng_state()
        state, raw = owner._canonical_state, owner._digests()
        original, seen = S._Publication.install_rng, []
        def lost(publication):
            original(publication)
            self.assertFalse(torch.equal(rng, domain._rng_state()))
            seen.append(publication)
            raise RuntimeError("injected real owned RNG install ACK loss")
        with patch.object(S._Publication, "install_rng", lost), self.assertRaisesRegex(RuntimeError, "injected real owned RNG install ACK loss"):
            self.operator(domain)
        self.assertEqual(len(seen), 1)
        self.assertIs(owner._canonical_state, state); self.assertEqual(owner._digests(), raw)
        self.assertTrue(torch.equal(domain._rng_state(), rng))
        self.assertEqual(domain._learning_head, (0, None))

    def test_actual_private_namespace_trials_never_change_original_storage_epochs_or_rng(self):
        domain = self.born()
        before = [(owner, owner._canonical_state, tuple(owner._canonical()), owner._digests()) for owner in domain._owners.values()]
        rng, global_rng = domain._rng_state(), torch.get_rng_state().clone()
        namespace = BasicTrainingNamespace.prepare(domain, self.directory / "private", cancelled=lambda: False)
        self.namespaces.append(namespace)
        with namespace:
            private = namespace.private_domain
            self.assertIsNot(private, domain)
            self.assertIsNot(private._generator, domain._generator)
            self.operator(private)
            self.assertEqual(private._learning_head[0], 1)
            namespace.require_original()
        for owner, state, values, raw in before:
            self.assertIs(owner._canonical_state, state); self.assertEqual(owner._digests(), raw)
            self.assertTrue(all(owner._buffers[name] is value for name, value in values))
        self.assertTrue(torch.equal(rng, domain._rng_state()))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        domain.require_ready()

    def test_forward_binding_alias_callback_and_foreign_forged_issuers_refuse_before_publication(self):
        domain, foreign = self.born(), self.born("foreign")
        owner = domain._owners["matrix"]
        state, raw, rng = owner._canonical_state, owner._digests(), domain._rng_state()
        inputs, original, fired = torch.ones((2, 73), requires_grad=True), self.policy.reserve_ram, []
        class StopBeforeProjection(RuntimeError): pass
        stop = StopBeforeProjection("fixture stops after the genuine framing admission")

        def reserve(size, purpose, *args, **kwargs):
            if purpose == "Basic original causal backward binding/source framing":
                # A denial injected outside ResourcePolicy has no canonical
                # lease receipt. Observe the guard here, then let the actual
                # admission return and stop at the next boundary instead.
                with self.assertRaisesRegex(RuntimeError, "read-only during output admission"):
                    inputs.data.add_(1)  # Actual shared storage alias, not a version-only assertion.
                fired.append(True)
            return original(size, purpose, *args, **kwargs)
        with self.assertRaises(StopBeforeProjection) as raised:
            with basic_packed_online_step((domain.root,), learning_rate=0.1) as step:
                with self.assertRaises(TypeError): A.require_basic_backward_binding(object.__new__(A.BasicBackwardBinding))
                with self.assertRaises(TypeError): A.capture_basic_backward_binding(step, foreign._owners["matrix"], inputs)
                with patch.object(step, "_trial_generator", torch.Generator(device="cpu")):
                    with self.assertRaisesRegex(RuntimeError, "privately witnessed"): step.require_trial_generator()
                with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                        patch.object(A._BasicInputAutograd, "apply", side_effect=stop) as projection:
                    owner(inputs)
        self.assertIs(raised.exception, stop)
        projection.assert_called_once()
        self.assertEqual(fired, [True]); self.assertTrue(torch.equal(inputs.detach(), torch.ones((2, 73))))
        self.assertIsNone(domain._learning_step); self.assertIsNone(domain._batch_snapshot)
        self.assertEqual(domain._learning_head[0], 0)
        self.assertIs(owner._canonical_state, state); self.assertEqual(owner._digests(), raw)
        self.assertTrue(torch.equal(rng, domain._rng_state()))

    def test_final_snapshot_close_ack_loss_retries_same_cleanup_without_source_or_allocation(self):
        domain = self.born()
        original, seen = S.BasicBatchSnapshot.close_for_step, []
        def lost(snapshot, step):
            original(snapshot, step)
            if not seen:
                seen.append((snapshot, step)); raise RuntimeError("injected final close ACK loss")
        with patch.object(S.BasicBatchSnapshot, "close_for_step", lost), self.assertRaises(BasicOwnerCleanupPending) as raised:
            self.operator(domain)
        snapshot, step = seen[0]
        self.assertIs(raised.exception.retirement_owner, step)
        self.assertTrue(snapshot._closed); self.assertFalse(step._closed)
        self.assertIs(domain._learning_step, step)
        with self.assertRaises(RuntimeError): domain.close()
        raw, rng, head = domain._owners["matrix"]._digests(), domain._rng_state(), domain._learning_head
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("cleanup cannot re-admit")), \
                patch.object(snapshot, "require_step", side_effect=AssertionError("closed ACK cannot re-read source")):
            step.retry_cleanup()
        self.assertTrue(step._closed); self.assertIsNone(domain._learning_step)
        self.assertEqual(domain._owners["matrix"]._digests(), raw)
        self.assertTrue(torch.equal(rng, domain._rng_state())); self.assertIs(domain._learning_head, head)


if __name__ == "__main__": unittest.main()
