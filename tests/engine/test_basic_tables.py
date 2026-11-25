"""NEW tiny TABLE ABI4/operator COMPONENT controls, not whole Basic coverage.

Genuine native constructors/domain/private RNG/policy/pagers/MSS are used;
numeric dense reference matrices exist ONLY in these small test assertions.
No Brain/Decoder constructor, corpus, optimizer loop or text sampler. The
temp ABI4 output, fixture1GiB disk floor and pool8MiB do not change production.
Draft ONLY until the joined source is reviewed and Root authorizes runtime.
"""
from contextlib import ExitStack, contextmanager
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

from omni_core import brain as B, model as M, modalities as V, offload as O
from omni_core import basic_native_factory as F, basic_native_state as C, basic_tables as T
from omni_core import basic_table_learning as L, basic_group_update as G, basic_batch_snapshot as S
from omni_core.basic_learning import basic_packed_online_step
from omni_core.basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError
from omni_core.basic_table_layout import BasicTableDeclaration
from omni_core.basic_ternary_codec import iter_unpack_trits
from omni_core.basic_training_namespace import BasicTrainingNamespace
from omni_core.native_core_paging import NativeCorePager
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager
from omni_core.training_randomness import learning_rand


ROOT = Path(__file__).resolve().parents[2]


class BasicTableCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Path(tempfile.mkdtemp(prefix="omni-basic-table-abi4-", dir=os.environ.get("OMNI_BASIC_TABLE_SCRATCH_ROOT")))
        cls.retain_native = True; cls.addClassCleanup(cls.retire_native)
        spec = importlib.util.spec_from_file_location("omni_basic_table_temp_build", ROOT / "scripts/build-basic-table-native-kernels.py")
        builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
        builder.build(cls.native)  # Separate temp ABI4 ONLY, no installed/old ABI writes.
        cls.retain_native = False

    @classmethod
    def retire_native(cls):
        print("BASIC_TABLE_ABI " + json.dumps({"path": str(cls.native), "retained": cls.retain_native}), flush=True)
        if not cls.retain_native: shutil.rmtree(cls.native)

    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.directory = Path(tempfile.mkdtemp(prefix="omni-basic-table-", dir=os.environ.get("OMNI_BASIC_TABLE_SCRATCH_ROOT")))
        self.domains, self.pagers, self.activities, self.namespaces = [], [], [], []
        self.ledger = None; self.addCleanup(self.retire)
        for kind in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-table-component", shared_storage_pool_bytes=8 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 8 * O.MIB: self.skipTest("actual statfs refused fixture floor/pool")
        if self.policy.status(estimated_ram_bytes=8 * O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual OS policy refused headroom; no fabricated readings")

    def retire(self):
        result = None if self._outcome is None else self._outcome.result
        failed = result is not None and any(test is self for test, _error in result.failures + result.errors)
        skipped = result is not None and any(test is self for test, _reason in result.skipped)
        cleanup = None
        try:
            gc.collect()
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
        physical, seen = 0, set()
        for path in self.directory.rglob("*"):
            value = path.lstat()
            if (value.st_dev, value.st_ino) not in seen:
                seen.add((value.st_dev, value.st_ino)); physical += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
        if physical > 8 * O.MIB and cleanup is None: cleanup = AssertionError("actual physical scratch exceeded8MiB")
        retained = failed or cleanup is not None; type(self).retain_native |= retained
        print("BASIC_TABLE_SCRATCH " + json.dumps({"test": self.id(), "path": str(self.directory), "physicalBytes": physical,
            "retained": retained, "cleanupAcknowledged": cleanup is None, "verified": not failed and not skipped and cleanup is None}), flush=True)
        if not retained: shutil.rmtree(self.directory)
        if cleanup is not None: raise cleanup

    def pager(self, name):
        pager = NativeCorePager(self.directory / name, resource_policy=self.policy, cpu_hot_bytes=O.MIB, chunk_bytes=65536)
        self.pagers.append(pager); return pager

    def activity(self, domain, name):
        working = WorkingAttentionPager(self.directory / name, resource_policy=self.policy, compute_device="cpu",
            resident_budget_bytes=O.MIB, scratch_budget_bytes=65536, device_tile_budget_bytes=65536, page_tokens=8)
        self.activities.append(working); domain.bind_working_pager(working)

    def born(self, name="born", *, views=None):
        views = views or (BasicTableDeclaration("decoder.embedding", "embedding", 5, 73, 0.125, 0),
            BasicTableDeclaration("modalities.audio.codebook", "column-codebook", 137, 3, 0.25))
        with patch.object(M.PackedAdaptiveTernaryEmbedding, "__init__", side_effect=AssertionError("old embedding initializer forbidden")), \
                patch.object(V.PackedTernaryTable, "__init__", side_effect=AssertionError("old native16 table initializer forbidden")):
            domain = F.BasicNativeDomain.native_table_component(self.policy, self.pager(name), views,
                seed=9201, kernel_directory=self.native)
        self.domains.append(domain); self.activity(domain, name + "-activity")
        return domain, tuple(domain._nodes[view.module_name] for view in views)

    @staticmethod
    def raw(owner, key):
        value = owner._buffers[key]
        return bytes(owner._read_bytes(value, 0, value.numel()))

    def reference(self, view):
        owner = view.table_owner
        trits = tuple(iter_unpack_trits(owner.layout.weights, self.raw(owner, "_basic_codes")))
        scales = self.raw(owner, "_basic_scales_le")
        return torch.tensor([value * struct.unpack_from("<e", scales, index // 128 * 2)[0]
            for index, value in enumerate(trits)], dtype=torch.float32).view(owner.layout.rows, owner.layout.columns)

    def save(self, domain, name):
        store = O.MutableStateStore(self.directory / (name + "-state"), domain.source_id, self.policy)
        replay = O.DurableReplayBuffer(self.directory / (name + "-replay.sqlite3"), self.policy)
        with domain.checkpoint_source() as source:
            pointer = source.stage(store, replay); source.publish(store, pointer)
        return store, replay, pointer

    def train_gather(self, domain, view, *, inspect=None):
        ids = torch.tensor([[1, 2, 1], [0, 3, 2]], dtype=torch.int64).t()
        dy = torch.arange(ids.numel() * view.dimensions, dtype=torch.float32).reshape(*ids.shape, view.dimensions) / 71 - 0.2
        with basic_packed_online_step((domain.root,), learning_rate=0.07) as step:
            output = view(ids)
            loss = (output * dy).sum(); loss.backward()
            if inspect is not None: inspect(step, ids, dy)
            output = loss = None

    def test_real_native_row_column_gather_cross_groups_and_original_constructor_routes(self):
        before = torch.get_rng_state().clone()
        domain, (embedding, codebook) = self.born()
        self.assertIs(type(embedding), T.BasicPackedEmbedding); self.assertIs(type(codebook), T.BasicColumnCodebook)
        self.assertIs(F.require_basic_component(domain), domain)
        self.assertEqual(list(domain.root.parameters()), [])
        self.assertTrue(all(value.dtype == torch.uint8 for value in domain.root.buffers()))
        self.assertFalse(hasattr(embedding.table_owner, "_connection_state"))
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()
        for view in (embedding, codebook):
            matrix = self.reference(view)
            ids = torch.tensor([[1, 2, 1], [0, view.entries - 1, 2]], dtype=torch.int32).t()
            expected = matrix[ids.long()] if view is embedding else matrix.t()[ids.long()]
            with torch.no_grad():
                actual = view(ids); empty = view(torch.empty((2, 0), dtype=torch.int64)); scalar = view(torch.tensor(1))
            self.assertEqual(tuple(actual.shape), (*ids.shape, view.dimensions)); self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(tuple(empty.shape), (2, 0, view.dimensions)); self.assertTrue(torch.equal(scalar, expected[0, 0]))
            actual = empty = scalar = None
        self.assertTrue(torch.equal(self.reference(embedding)[0], torch.zeros(73)))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_native_scores_norms_nearest_windows_f32_ties_and_activity_only_score_backward(self):
        domain, (_embedding, view) = self.born()
        matrix = self.reference(view); owner = view.table_owner
        inputs = (torch.arange(2 * 4 * 3, dtype=torch.float32).view(2, 3, 4).transpose(1, 2) / 13).requires_grad_()
        expected = (2 * inputs.detach().double().matmul(matrix.double()) - matrix.double().square().sum(0)).float()
        state, rng = owner._canonical_state, domain._rng_state()
        with torch.no_grad():
            scores, norms, nearest = view.scores(inputs.detach()), view.squared_norms(), view.nearest_indices(inputs.detach())
        self.assertTrue(torch.equal(scores, expected)); self.assertTrue(torch.equal(norms, matrix.square().sum(0)))
        self.assertTrue(torch.equal(nearest, expected.argmax(-1)))
        scores = norms = nearest = None
        dy = torch.arange(8 * view.entries, dtype=torch.float32).view(2, view.entries, 4).transpose(1, 2) / 109
        with basic_packed_online_step((domain.root,), learning_rate=0.05) as step:
            output = view.scores(inputs); loss = (output * dy).sum(); loss.backward()
            self.assertIs(owner._canonical_state, state)
            self.assertTrue(torch.allclose(inputs.grad, (2 * dy.double().matmul(matrix.double().t())).float(), atol=1e-5, rtol=1e-6))
            self.assertEqual(step.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0], 0)
            output = loss = None; inputs.grad = None
        self.assertIs(owner._canonical_state, state); self.assertTrue(torch.equal(domain._rng_state(), rng))
        tied, (tie,) = self.born("ties", views=(BasicTableDeclaration("codebook", "column-codebook", 257, 3, 0.5, initial_level=0),))
        with torch.no_grad():
            result = tie.nearest_indices(torch.tensor([[1., -2., 3.]]))
        self.assertEqual(result.tolist(), [0]); result = None

    def test_selected_repeated_ids_padding_journal_root_component_arm_and_unchanged_forward_weights(self):
        domain, (embedding, _codebook) = self.born()
        owner, before = embedding.table_owner, embedding.table_owner._canonical_state
        global_rng = torch.get_rng_state().clone()
        callbacks, reserve, active = [], self.policy.reserve_ram, []
        def callback(count, purpose, *args, **kwargs):
            if active and purpose in ("Basic TABLE original activity/full-touch and bounded native workspace",
                    "Basic TABLE output native storage custody", "Basic TABLE ABI4 verified code mapping"):
                step = active[0]
                callbacks.append(purpose)
                before_trial = step.require_trial_generator().get_state()
                with self.assertRaisesRegex(RuntimeError, "planning scope"):
                    learning_rand((1,), device="cpu", dtype=torch.float32)
                with self.assertRaisesRegex(RuntimeError, "cannot reenter"):
                    step.close()
                self.assertTrue(torch.equal(before_trial, step.require_trial_generator().get_state()))
            return reserve(count, purpose, *args, **kwargs)
        original_activate = L.BasicTableBackwardBinding.__init__
        def bind(binding, key, step, actual_view, inputs, operation):
            if not active: active.append(step)
            return original_activate(binding, key, step, actual_view, inputs, operation)
        def inspect(step, ids, dy):
            self.assertIs(owner._canonical_state, before)
            self.assertIs(step.snapshot.domain, domain)
            self.assertIsNone(step.snapshot.outer_owner)
            self.assertTrue(all(type(binding) is L.BasicTableBackwardBinding for binding in step._bindings))
            dense = torch.zeros((embedding.entries, embedding.dimensions), dtype=torch.float32)
            for index, value in enumerate(ids.reshape(-1).tolist()):
                if value: dense[value].add_(dy.reshape(-1, embedding.dimensions)[index])
            found = torch.zeros(owner.layout.weights.count)
            for actual_owner, stream, group, gradient in step.controller.basic_groups.gradients():
                self.assertIs(actual_owner, owner); self.assertEqual(stream, "weights")
                span = G.group_bit_span(owner.layout.weights, group)
                found[span.logical_start:span.logical_start + span.trits] = gradient
            self.assertTrue(torch.equal(found.reshape_as(dense), dense))
        with patch.object(self.policy, "reserve_ram", side_effect=callback), patch.object(L.BasicTableBackwardBinding, "__init__", bind):
            self.train_gather(domain, embedding, inspect=inspect)
        self.assertTrue(callbacks)
        self.assertEqual(domain._learning_head[0], 1); self.assertIsNone(domain._batch_snapshot)
        self.assertTrue(torch.equal(self.reference(embedding)[0], torch.zeros(73)))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        trits = list(iter_unpack_trits(owner.layout.weights, self.raw(owner, "_basic_codes")))[:128]; trits[0] = 1
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "padding"):
            owner.prepare_group_update((G.BasicGroupReplacement("weights", 0, tuple(trits)),), expected_epoch=owner.mutation_epoch)

    def test_actual_mss_v3_new_view_identities_rng_and_private_selected_column_continuation(self):
        domain, (_embedding, view) = self.born()
        self.train_gather(domain, view)
        store, replay, pointer = self.save(domain, "saved")
        record = store._generation(pointer)["metadata"]["basicComponent"]
        self.assertEqual(record["version"], 3); self.assertEqual(len(record["views"]), 2)
        target = C.restore_basic_component(store, pointer, self.pager("restored"), replay,
            self.directory / "restore-engine", kernel_directory=self.native)
        self.domains.append(target); self.activity(target, "restore-activity")
        restored = target._nodes["modalities.audio.codebook"]
        self.assertIsNot(restored, view); self.assertIsNot(restored.table_owner, view.table_owner)
        self.assertEqual(restored.table_owner._digests(), view.table_owner._digests())
        self.assertTrue(torch.equal(target._rng_state(), domain._rng_state()))
        self.train_gather(domain, view); self.train_gather(target, restored)
        self.assertEqual(restored.table_owner._digests(), view.table_owner._digests())
        self.assertTrue(torch.equal(target._rng_state(), domain._rng_state()))
        source_pair, source_rng = view.table_owner._canonical_state, domain._rng_state()
        namespace = BasicTrainingNamespace.prepare(domain, self.directory / "private", cancelled=lambda: False)
        self.namespaces.append(namespace)
        self.train_gather(namespace.private_domain, view)
        namespace.close()
        self.assertIs(view.table_owner._canonical_state, source_pair)
        self.assertTrue(torch.equal(domain._rng_state(), source_rng))
        malformed = json.loads(json.dumps(record)); malformed["views"][0]["paddingIndex"] = False
        with self.assertRaises(ValueError): C._parse_record(malformed)

    def test_callback_view_replacement_refuses_raw_read_and_same_original_source_cleans(self):
        domain, (_embedding, view) = self.born()
        owner, fired, original = view.table_owner, [], self.policy.reserve_ram
        def replace(count, purpose, *args, **kwargs):
            lease = original(count, purpose, *args, **kwargs)
            if purpose == "Basic TABLE original activity/full-touch and bounded native workspace" and not fired:
                fired.append(True); view._modules = dict(view._modules)
            return lease
        with patch.object(self.policy, "reserve_ram", side_effect=replace), torch.no_grad():
            with self.assertRaises((BasicSourceIntegrityError, RuntimeError)):
                view.scores(torch.tensor([[1., 2., 3.]]))
        self.assertEqual(fired, [True]); self.assertIsNone(owner._active_source); self.assertEqual(owner._phase, "idle")
        # Restore ONLY the exact original structural dictionary after the
        # negative assertion; no raw learned bytes were edited/rebaselined.
        view._modules = T._VIEWS[view][4]
        self.assertIs(F.require_basic_component(domain), domain)
        # Real SQLite quota with actual unchanged OS readings; not an OS
        # capacity claim or a made-up RAM sample. The exact canonical no-row
        # fate permits later reuse; a JSON pressure flag would not suffice.
        self.ledger.set_ram_ceiling(0)
        try:
            with torch.no_grad(), self.assertRaises(O.NeuralStateResourcePause): view.scores(torch.ones((1, 3)))
        finally: self.ledger.set_ram_ceiling(None)
        self.assertIsNone(owner._active_source)

    def test_actual_ram_return_ack_and_output_view_lifetime_cleanup_retry_same_custody(self):
        domain, (_embedding, view) = self.born()
        owner, caught = view.table_owner, []
        def trace(frame, event, arg):
            if (event == "return" and frame.f_code is O.ResourcePolicy.reserve_ram.__code__
                    and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("operation") == "Basic TABLE output native storage custody" and not caught):
                caught.append(arg); raise RuntimeError("actual canonical TABLE output RETURN ACK lost")
            return trace
        sys.settrace(trace)
        try:
            with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "RETURN ACK"):
                view(torch.tensor([1, 2]))
        finally: sys.settrace(None)
        self.assertEqual(len(caught), 1); self.assertIsNotNone(caught[0]._lease)
        self.assertIsNone(owner._active_source)
        self.assertTrue(any(T.table_output_pending(value) for value in owner._outputs))
        owner.retry_cleanup()
        self.assertFalse(any(T.table_output_pending(value) for value in owner._outputs))
        with torch.no_grad(): output = view(torch.tensor([1, 2])); alias = output[:, :1]
        output = None; gc.collect(); owner.retry_cleanup()
        self.assertTrue(any(value.lease is not None for value in owner._outputs))
        alias = None; gc.collect(); owner.retry_cleanup()
        self.assertFalse(any(value.lease is not None for value in owner._outputs))

    def test_single_token_table_workspace_handoff_and_refused_optional_prepay(self):
        self._require_table_loan_runtime()
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.embedding", "embedding", 261, 256, .125, 0),))
        owner = view.table_owner
        indices = torch.tensor([[117]])
        batches = []
        handoff = T._handoff_table_output

        def record(source):
            loan = T._TABLE_LOANS[source]
            token = loan.lease._lease.token
            self.assertIs(source._lease, loan.output.lease)
            self.assertEqual(self._table_grant(token), (loan.source_bytes + loan.output_bytes, "pending"))
            handoff(source)
            batches.append(token)

        with torch.no_grad(), patch.object(T, "_TABLE_LOAN_TARGET", False):
            reference = view(indices).view(torch.uint8).clone()
        with torch.no_grad(), patch.object(T, "_handoff_table_output", record):
            output = view(indices)
            self.assertTrue(torch.equal(output.view(torch.uint8), reference))
            alias = output[..., :1]
        self.assertEqual(len(batches), 1)
        token = batches[0]
        self.assertEqual(self._table_grant(token), (256 * 4 + 4096, "pending"))
        output = None; owner.retry_cleanup()
        self.assertEqual(self._table_grant(token), (256 * 4 + 4096, "pending"))
        alias = None; gc.collect(); owner.retry_cleanup()
        self.assertIsNone(self._table_grant(token))

        attempts = []
        prepay = T._prepay_table_output
        from omni_core import exact_prefix_reuse
        def refuse_only_combined(source, amount, purpose):
            self.assertTrue(T._stock_table_loan(source))
            self.ledger.set_ram_ceiling(0)
            try:
                with patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                        side_effect=AssertionError("only the ordinary admissions may reclaim")):
                    attempts.append(prepay(source, amount, purpose))
            finally:
                self.ledger.set_ram_ceiling(None)
            self.assertNotIn(source, T._RAM_PENDING)
            return attempts[-1]

        with torch.no_grad(), patch.object(T, "_prepay_table_output", refuse_only_combined):
            self.assertTrue(torch.equal(view(indices).view(torch.uint8), reference))
        self.assertEqual(attempts, [False])
        self.assertIsNone(owner._active_source)

    def test_short_decoder_embedding_retains_its_actual_output_token_and_original_stop(self):
        from omni_core import basic_cortical_inspection as observe

        self._require_table_loan_runtime()
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.embedding", "embedding", 261, 256, .125, 0),))
        owner = view.table_owner
        indices = torch.tensor([[117, 0, 117, 260]], dtype=torch.int64)
        state, rng = owner._digests(), torch.get_rng_state().clone()
        seen, handoff = [], T._handoff_table_output

        def record(source):
            loan = T._TABLE_LOANS[source]
            token = loan.lease._lease.token
            self.assertIs(source.value, indices)
            self.assertIs(source._lease, loan.output.lease)
            self.assertEqual(self._table_grant(token), (loan.source_bytes + loan.output_bytes, "pending"))
            handoff(source)
            seen.append(token)

        with torch.no_grad(), patch.object(T, "_SHORT_DECODER_INPUT_GEOMETRIES", frozenset()):
            reference = view(indices).view(torch.uint8).clone()
        owner.retry_cleanup()
        with torch.no_grad(), patch.object(T, "_handoff_table_output", record):
            output = view(indices)
            self.assertTrue(torch.equal(output.view(torch.uint8), reference))
            self.assertEqual((tuple(output.shape), tuple(output.stride()), output._version), ((1, 4, 256), (1024, 256, 1), 0))
            alias = output[..., :1]
        self.assertEqual(len(seen), 1)
        self.assertEqual(self._table_grant(seen[0]), (4 * 256 * 4 + 4096, "pending"))
        output = None; gc.collect(); owner.retry_cleanup()
        self.assertEqual(self._table_grant(seen[0]), (4 * 256 * 4 + 4096, "pending"))
        alias = None; gc.collect(); owner.retry_cleanup()
        self.assertIsNone(self._table_grant(seen[0]))

        stop = InterruptedError("original Basic embedding output Stop")
        with torch.no_grad(), patch.object(observe, "observe_basic_output", side_effect=stop):
            with self.assertRaises(InterruptedError) as caught:
                view(indices)
        self.assertIs(caught.exception, stop)
        stop.__traceback__ = None
        gc.collect(); owner.retry_cleanup()
        self.assertIsNone(owner._active_source)
        self.assertFalse(owner._outputs)
        self.assertEqual(owner._digests(), state)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_short_decoder_embedding_real_refusal_and_unmeasured_ids_stay_literal(self):
        from omni_core import exact_prefix_reuse

        self._require_table_loan_runtime()
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.embedding", "embedding", 261, 512, .125, 0),))
        owner = view.table_owner
        indices = torch.tensor([[117, 0]], dtype=torch.int64)
        attempts, prepay = [], T._prepay_table_output

        def refuse_only_combined(source, amount, purpose):
            self.assertIs(source.value, indices)
            self.ledger.set_ram_ceiling(0)
            try:
                with patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                        side_effect=AssertionError("only the ordinary admissions may reclaim")):
                    attempts.append(prepay(source, amount, purpose))
            finally:
                self.ledger.set_ram_ceiling(None)
            self.assertNotIn(source, T._RAM_PENDING)
            return attempts[-1]

        with torch.no_grad(), patch.object(T, "_SHORT_DECODER_INPUT_GEOMETRIES", frozenset()):
            reference = view(indices).view(torch.uint8).clone()
        with torch.no_grad(), patch.object(T, "_prepay_table_output", refuse_only_combined):
            self.assertTrue(torch.equal(view(indices).view(torch.uint8), reference))
        self.assertEqual(attempts, [False])
        three = torch.tensor([[117, 0, 117]], dtype=torch.int64)
        with torch.no_grad(), patch.object(T, "_prepay_table_output",
                side_effect=AssertionError("unmeasured 3-token input must stay literal")):
            self.assertEqual(tuple(view(three).shape), (1, 3, 512))
        owner.retry_cleanup()
        self.assertIsNone(owner._active_source)
        self.assertFalse(owner._outputs)

    def test_single_token_table_handoff_recovers_the_same_token_after_lost_ack(self):
        self._require_table_loan_runtime()
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.embedding", "embedding", 261, 256, .125, 0),))
        owner = view.table_owner
        handoff, shrink = T._handoff_table_output, self.ledger.shrink_pending_ram
        proof = []

        def interrupted(source):
            loan = T._TABLE_LOANS[source]
            def lose_ack(token, count):
                shrink(token, count)
                proof.append((source, token, count, loan.lease))
                raise InterruptedError("original shrink acknowledgement lost")
            with patch.object(self.ledger, "shrink_pending_ram", lose_ack):
                handoff(source)

        with torch.no_grad(), patch.object(T, "_handoff_table_output", interrupted):
            with self.assertRaises(BasicOwnerCleanupPending) as stopped:
                view(torch.tensor([[117]]))
        self.assertIsInstance(stopped.exception.__cause__, InterruptedError)
        self.assertEqual(len(proof), 1)
        source, token, amount, lease = proof[0]
        self.assertIs(owner._active_source, source)
        self.assertIs(source._lease, lease)
        self.assertEqual(self._table_grant(token), (amount, "pending"))
        source.retry_cleanup()
        self.assertIsNone(owner._active_source)
        self.assertNotIn(source, T._TABLE_LOANS)
        stopped = None; gc.collect(); owner.retry_cleanup()
        self.assertIsNone(self._table_grant(token))

    def test_single_token_table_uses_original_output_admission_when_late_observed(self):
        self._require_table_loan_runtime()
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.embedding", "embedding", 261, 256, .125, 0),))
        indices = torch.tensor([[117]])
        borrow = T._borrow_table_output
        observed = []

        def profile(frame, event, _arg):
            if event == "call" and frame.f_code is O.ResourcePolicy.reserve_ram.__code__:
                observed.append(frame.f_locals["operation"])

        def install_after_prepay(source, output, amount):
            loan = T._TABLE_LOANS[source]
            sys.setprofile(profile)
            self.assertFalse(borrow(source, output, amount))
            self.assertEqual(self._table_grant(loan.lease._lease.token), (loan.source_bytes, "pending"))
            return False

        with torch.no_grad(), patch.object(T, "_TABLE_LOAN_TARGET", False):
            reference = view(indices).view(torch.uint8).clone()
        try:
            with torch.no_grad(), patch.object(T, "_borrow_table_output", install_after_prepay):
                self.assertTrue(torch.equal(view(indices).view(torch.uint8), reference))
        finally:
            sys.setprofile(None)
        self.assertIn("Basic TABLE output native storage custody", observed)

    def test_single_token_table_retries_an_interrupted_owner_marker_retirement(self):
        self._require_table_loan_runtime()
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.embedding", "embedding", 261, 256, .125, 0),))
        owner, borrow = view.table_owner, T._borrow_table_output
        indices = torch.tensor([[117]])

        class InterruptOnce(dict):
            def __delitem__(self, key):
                if not self.failed:
                    self.failed = True
                    raise KeyboardInterrupt("interrupted loan marker retirement")
                super().__delitem__(key)

        for finish_native in (True, False):
            with self.subTest(finish_native=finish_native):
                loans = InterruptOnce(); loans.failed = False
                operation_stop = InterruptedError("stopped before binding any result storage")

                def borrow_then_stop(source, output, amount):
                    self.assertTrue(borrow(source, output, amount))
                    raise operation_stop

                borrow_path = borrow if finish_native else borrow_then_stop
                with torch.no_grad(), patch.object(T, "_TABLE_LOANS", loans), patch.object(T, "_borrow_table_output", borrow_path):
                    with self.assertRaises(BasicOwnerCleanupPending) as stopped:
                        view(indices)
                    self.assertIsInstance(stopped.exception.__cause__, KeyboardInterrupt)
                    if not finish_native:
                        self.assertIs(stopped.exception.operation_error, operation_stop)
                    source = owner._active_source
                    loan = loans[source]
                    raw_token = loan.lease._lease.token
                    self.assertIs(source._lease, None if finish_native else loan.lease)
                    self.assertIs(loan.output.lease, loan.lease if finish_native else None)
                    source.retry_cleanup()
                    self.assertFalse(loans)
                    self.assertIsNone(owner._active_source)
                stopped = operation_stop = None
                gc.collect(); owner.retry_cleanup()
                self.assertIsNone(self._table_grant(raw_token))

    def test_workspace_range_keeps_original_index_grant_and_exact_slot_data(self):
        self._require_table_loan_runtime()
        rows, width = 8, 256
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.global_workspace.latent_table",
            "embedding", rows, width, .125),))
        workspace = object.__new__(M.GlobalWorkspace)
        torch.nn.Module.__init__(workspace)
        workspace.latent_table = view
        owner = view.table_owner
        with torch.no_grad(), patch.object(T, "_TABLE_LOAN_TARGET", False):
            expected = workspace._latent_rows(0, rows).view(torch.uint8).clone()
        owner.retry_cleanup()
        learned, rng = owner._digests(), torch.get_rng_state().clone()
        proofs = []
        handoff = T._handoff_table_output

        def verify(source):
            original_view, original_ids = T._WORKSPACE_FULL_RANGE.get()
            self.assertIs(original_view, view)
            self.assertIs(original_ids, source.value)
            self.assertEqual(tuple(original_ids.shape), (rows,))
            live = [promise for promise in owner._outputs if type(promise) is T._RangeIndices and promise.active]
            self.assertEqual(len(live), 1)
            index_grant = live[0].lease._lease.token
            loan = T._TABLE_LOANS[source]
            output_grant = loan.lease._lease.token
            self.assertNotEqual(index_grant, output_grant)
            self.assertIs(T._PREPAID_RANGE.get().promise, live[0])
            self.assertIs(loan.lease.status, live[0].lease.status)
            self.assertEqual(self._table_grant(index_grant), (rows * 8 + 4096, "pending"))
            handoff(source)
            self.assertEqual(self._table_grant(output_grant), (rows * width * 4 + 4096, "pending"))
            proofs.append((index_grant, output_grant))

        with torch.no_grad(), patch.object(T, "_handoff_table_output", verify):
            output = workspace._latent_rows(0, rows)
            self.assertTrue(torch.equal(output.view(torch.uint8), expected))
            direct = view(torch.arange(rows))
            self.assertTrue(torch.equal(direct.view(torch.uint8), expected))
            partial = workspace._latent_rows(1, rows)
            self.assertTrue(torch.equal(partial.view(torch.uint8), expected[1:]))
        self.assertIsNone(T._WORKSPACE_FULL_RANGE.get())
        self.assertEqual(len(proofs), 1)
        token = proofs[0][1]
        alias = output[:, :1]
        output = direct = partial = None
        gc.collect(); owner.retry_cleanup()
        self.assertIsNone(self._table_grant(proofs[0][0]))
        self.assertEqual(self._table_grant(token), (rows * width * 4 + 4096, "pending"))
        alias = None; gc.collect(); owner.retry_cleanup()
        self.assertIsNone(self._table_grant(token))
        self.assertEqual(owner._digests(), learned)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_workspace_range_split_lost_ack_keeps_both_original_token_owners(self):
        self._require_table_loan_runtime()
        rows, width = 8, 256
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.global_workspace.latent_table",
            "embedding", rows, width, .125),))
        owner = view.table_owner
        with torch.no_grad():
            T.basic_table_range_rows(view, 0, rows, torch.device("cpu"))
        gc.collect(); owner.retry_cleanup()
        split = T._RangePrepay.lend
        transaction = self.ledger._transaction
        stop = InterruptedError("original SQLite range split committed before acknowledgement")
        held = []

        def refuse_after_commit(join, source, amount, kept, purpose):
            @contextmanager
            def transaction_with_stop(*args, **kwargs):
                with transaction(*args, **kwargs) as db:
                    yield db
                child = join.promise.staged_table_lease
                if child is not None and not held:
                    held.append((join.promise.lease._lease.token, child._lease.token, amount + kept))
                    raise stop
            with patch.object(self.ledger, "_transaction", transaction_with_stop):
                return split(join, source, amount, kept, purpose)

        with torch.no_grad(), patch.object(T._RangePrepay, "lend", refuse_after_commit):
            with self.assertRaises(InterruptedError) as failure:
                T.basic_table_range_rows(view, 0, rows, torch.device("cpu"))
        self.assertIs(failure.exception, stop)
        self.assertEqual(len(held), 1)
        parent, child, amount = held[0]
        self.assertEqual(self._table_grant(parent), (4096 + rows * 8, "pending"))
        self.assertEqual(self._table_grant(child), (amount, "pending"))
        self.assertIsNone(T._PREPAID_RANGE.get())
        self.assertIsNone(T._WORKSPACE_FULL_RANGE.get())
        stop.__traceback__ = stop.__context__ = None
        gc.collect(); owner.retry_cleanup()
        self.assertIsNone(self._table_grant(parent))
        self.assertIsNone(self._table_grant(child))

    def test_workspace_range_late_observer_retires_only_unused_prepay_before_stock_admission(self):
        self._require_table_loan_runtime()
        rows, width = 8, 256
        _, (view,) = self.born(views=(BasicTableDeclaration("decoder.global_workspace.latent_table",
            "embedding", rows, width, .125),))
        original = T._prepay_table_output
        tokens, admitted = [], []

        def observe(frame, event, _arg):
            if (event == "call" and frame.f_code is O.ResourcePolicy.reserve_ram.__code__
                    and frame.f_locals["operation"] == "Basic TABLE original activity/full-touch and bounded native workspace"):
                admitted.append(self._table_grant(tokens[-1]))

        def late_observer(source, amount, purpose):
            tokens.append(T._PREPAID_RANGE.get().promise.lease._lease.token)
            sys.setprofile(observe)
            return original(source, amount, purpose)

        with torch.no_grad(), patch.object(T, "_RANGE_PREPAY_GEOMETRIES", frozenset()):
            reference = T.basic_table_range_rows(view, 0, rows, torch.device("cpu")).view(torch.uint8).clone()
        try:
            with torch.no_grad(), patch.object(T, "_prepay_table_output", late_observer):
                result = T.basic_table_range_rows(view, 0, rows, torch.device("cpu"))
        finally:
            sys.setprofile(None)
        self.assertEqual(len(tokens), 1)
        self.assertEqual(admitted, [(4096 + rows * 8, "pending")])
        self.assertTrue(torch.equal(result.view(torch.uint8), reference))
        result = None; gc.collect(); view.table_owner.retry_cleanup()
        self.assertIsNone(self._table_grant(tokens[0]))

    def _require_table_loan_runtime(self):
        if not T._table_loan_runtime() or not T._share_observer.initialize_at_worker_startup():
            self.skipTest("needs the qualified one-token M1/Torch TABLE route")

    def _table_grant(self, token):
        with self.ledger._transaction() as db:
            return db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone()

if __name__ == "__main__": unittest.main()
