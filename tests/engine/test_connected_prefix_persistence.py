"""Pure connected-leaf Store codec with existing tiny typed-cortex fixtures.

No Brain/full decoder constructors, provider, training corpus or model run.
The fixture's operators are fixed arithmetic, not learned neural projections.
Synthetic timing tests cost guards only; no hardware throughput is inferred.
"""
from __future__ import annotations

import importlib
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_connected_prefix_bank as C
from . import test_persistent_prefix_reuse as D


class ConnectedCodecPrimitiveCases(unittest.TestCase):
    def setUp(self):
        self.M = importlib.import_module(D.U.PACKAGE + ".connected_prefix_codec")

    def test_positive_presence_hint_does_not_hide_the_real_listing_stop(self):
        # Names are only a hint. This deliberately has no record bytes or
        # read authority; the test exercises the observable listing itself.
        with TemporaryDirectory(prefix="prefix-listing-audit-") as directory:
            engine = Path(directory)
            path = engine / "state" / "pure-prefix-cache"
            path.mkdir(parents=True)
            (path / ("p-9-" + "f" * 64)).touch()
            owner = SimpleNamespace(engine_path=engine, resource_policy=object())
            root = os.fspath(path)
            state = {"marker": InterruptedError("second listing audit Stop"), "calls": 0}

            def audit(event, args):
                marker = state["marker"]
                if (marker is None or event != "os.listdir" or not args
                        or not isinstance(args[0], (str, bytes, os.PathLike)) or os.fspath(args[0]) != root):
                    return
                state["calls"] += 1
                if state["calls"] == 2:
                    raise marker

            sys.addaudithook(audit)
            hints = self.M.disk
            try:
                self.assertTrue(hints.may_have_pure_records(owner, cut=9))
                with self.assertRaises(InterruptedError) as stopped:
                    hints.may_have_pure_records(owner, cut=9)
                self.assertIs(stopped.exception, state["marker"])
                self.assertEqual(state["calls"], 2)
            finally:
                # Audit hooks cannot be removed. Retain only an inert gate,
                # not a request, Store or exception traceback.
                state["marker"] = None

    def test_portable_cache_proof_removes_only_ephemeral_ids_not_bytes_or_cuts(self):
        def proof(identifier, digest="a" * 64, ends=(2,)):
            return (("PagedTensorSequence", (1, 1, 2, 1), "torch.float64", 2, ends,
                ((identifier, (2, 1, 1, 1), "torch.float64", 16, digest),)), None,
                ((1, 1), (1, 1), "torch.float64", "b" * 64))
        first = self.M.canonical_cache_proof(proof("original-private-page"))
        second = self.M.canonical_cache_proof(proof("restored-private-page"))
        self.assertEqual(first, second)
        self.assertNotEqual(first, self.M.canonical_cache_proof(proof("restored", "c" * 64)))
        self.assertNotEqual(first, self.M.canonical_cache_proof(proof("restored", ends=(1, 2))))
        with self.assertRaisesRegex(ValueError, "opaque"):
            self.M.canonical_cache_proof((object(),))

    def test_incremental_original_root_token_sha_is_bounded_time_major_and_version_guarded(self):
        root = torch.tensor([[1, 2, 3, 4], [11, 12, 13, 14]], dtype=torch.long)
        class Lease:
            def __enter__(self): return self
            def __exit__(self, *_args): pass
        reservations = []
        def reserve(size, label): reservations.append((size, label)); return Lease()
        ops = SimpleNamespace(stage_source=(None, None, None, (0,), "workspace", -1, 0),
            value=root[:, :1], window=root, request=object(), wave=SimpleNamespace(disk_prefixes={}),
            policy=SimpleNamespace(reserve_ram=reserve), leaf=SimpleNamespace(blocks=()), unchanged=lambda: True)
        before_rng = torch.get_rng_state()
        first = self.M.root_prefix_sha(ops)
        self.assertEqual(first, hashlib.sha256(root[:, :1].movedim(1, 0).contiguous().numpy().tobytes()).hexdigest())
        ops.stage_source = (*ops.stage_source[:6], 2)
        third = self.M.root_prefix_sha(ops)
        expected = hashlib.sha256(root[:, :3].movedim(1, 0).contiguous().numpy().tobytes()).hexdigest()
        self.assertEqual(third, expected)
        self.assertEqual(self.M.root_prefix_sha(ops), expected)
        self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))
        self.assertEqual(len(ops.wave.disk_prefixes), 1)
        self.assertTrue(all(size <= self.M.common._METADATA_LIMIT for size, _label in reservations))
        root[0, 3] = 99
        with self.assertRaisesRegex(ValueError, "cursor changed"):
            self.M.root_prefix_sha(ops)

    def test_interrupted_store_read_is_not_a_codec_miss(self):
        with patch.object(self.M.disk, "may_have_pure_records", return_value=True), \
                patch.object(self.M, "coordinates", return_value=((), "block", 0, 0, 1)), \
                patch.object(self.M, "record_key", return_value=("a" * 64, 1, "b" * 64, ())), \
                patch.object(self.M.disk, "get_pure_record", side_effect=InterruptedError("actual stopped read")):
            with self.assertRaisesRegex(InterruptedError, "actual stopped read"):
                self.M.restore_stage(SimpleNamespace(), None, (), started=0)

    def test_store_borrow_exit_cost_is_included_before_caller_state_can_transfer(self):
        now, closed = [0], []
        class Read:
            compute_ns, setup_ns = 1000, 0
            def __enter__(self): return {}
            def __exit__(self, *_args): now[0] += 2000
        result = SimpleNamespace(close=lambda: closed.append(True), prepare_delivery=lambda: None)
        ops = SimpleNamespace(unchanged=lambda: True, container=lambda value: value, proof=lambda _state: ())
        with patch.object(self.M.disk, "may_have_pure_records", return_value=True), \
                patch.object(self.M, "coordinates", return_value=((), "block", 0, 0, 1)), \
                patch.object(self.M, "record_key", return_value=("a" * 64, 1, "b" * 64, ())), \
                patch.object(self.M.disk, "get_pure_record", return_value=Read()), \
                patch.object(self.M, "decode_stage", return_value=result), \
                patch.object(self.M, "_StageReadWitness", return_value=object()), \
                patch.object(self.M.common, "_clock_ns", side_effect=lambda: now[0]):
            self.assertIsNone(self.M.restore_stage(ops, None, (), started=0))
        self.assertEqual(closed, [True])

    def test_context_pressure_retirement_resumes_body_without_optional_reallocation(self):
        bank = importlib.import_module(D.U.PACKAGE + ".connected_prefix_bank")
        calls = []
        wave = SimpleNamespace(closed=False, revoked=False, busy=False,
            thread=__import__("threading").get_ident(), requests=(object(), object()))
        def context(*_args): wave.revoked = True; return object()
        wave.context = context
        token = bank._CONNECTED.set(wave)
        try:
            def body(): calls.append(True); return "ordinary"
            self.assertEqual(bank.connected_stage(None, 0, None, None, 0, "workspace", -1, None, None, body), "ordinary")
        finally: bank._CONNECTED.reset(token)
        self.assertEqual(calls, [True])

    def test_closed_codec_rejects_temporal_fields_and_post_cortical_carriers_before_decode(self):
        value = torch.ones((1, 1, 1), dtype=torch.float64)
        ops = SimpleNamespace(stage_source=(None, None, None, (0,), "block", 0, 0),
            value=value, window=torch.ones((1, 1), dtype=torch.long), kind="block",
            leaf=SimpleNamespace(blocks=(object(),), config=SimpleNamespace(d_model=1)))
        key = "a" * 64, 1, "b" * 64, ()
        body = dict(format=self.M.FORMAT, coordinates=self.M.coordinates(ops), group=key[0], prefix=key[2],
            before=(), after=(), input=None, outputs=(None,), workspace=(), attention=((None, None),),
            temporal={"copiedCortex": True})
        with patch.object(self.M.disk, "_Decode", side_effect=AssertionError("schema failure must precede materialization")):
            with self.assertRaisesRegex(ValueError, "pure route/cache schema"):
                self.M.decode_stage(ops, body, key)
        cache = SimpleNamespace(hidden_sum=None, memory_hidden=None, neural_state=value)
        entry = SimpleNamespace(after=SimpleNamespace(cache=cache))
        with self.assertRaisesRegex(ValueError, "cannot carry neural/conditioning state"):
            self.M.encode_stage(ops, entry, key)


class ConnectedDurableStageCases(unittest.TestCase):
    cleanup_prefix = C.ConnectedPureStageCases.cleanup_prefix
    native_region = C.ConnectedPureStageCases.native_region
    join = C.ConnectedPureStageCases.join
    graph = C.ConnectedPureStageCases.graph
    consume = C.ConnectedPureStageCases.consume
    assert_state_equal = C.ConnectedPureStageCases.assert_state_equal

    def setUp(self):
        C.ConnectedPureStageCases.setUp(self)
        self.D = D.enable_typed_persistence(self, self.U.PACKAGE)
        self.codec = importlib.import_module(self.U.PACKAGE + ".connected_prefix_codec")

    def prepare(self, branch, *, tokens=None):
        request, activity = C.ConnectedPureStageCases.prepare(self, branch, tokens=tokens)
        request.prefix_coordinates = (0, 0, None)
        return request, activity

    def execute(self, requests):
        observed, traces = {}, {}
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, tuple(requests)), \
                    self.K.connected_prefix_wave(self.brain, tuple(requests)) as wave:
                for request in requests:
                    request.run(lambda: False)
                    self.assertIsNone(request.error)
                observed.update(hits=0 if wave is None else wave.hits,
                    disk_hits=0 if wave is None else wave.disk_hits,
                    refused_writes=0 if wave is None else len(wave.disk_write_refused))
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), C.observe_connected_calls(self, traces):
            self.C.request_prefix_reuse(run)(self.brain)
        observed["traces"] = traces
        return observed

    def populate(self):
        first, first_activity = self.prepare("first")
        second, second_activity = self.prepare("second")
        observed = self.execute((first, second))
        self.assertEqual(observed["hits"], 16)
        self.assertEqual(observed["disk_hits"], 0)
        self.assertTrue(self.brain.__dict__[self.D._SLOT].entries)
        for entry in self.brain.__dict__[self.D._SLOT].entries.values():
            record = entry.store.load(entry.pointer, lazy=True)["body"]
            self.assertEqual(record["format"], "omni-connected-pure-leaf-v2")
            self.assertIs(type(record["input"]), tuple)
            self.assertEqual(len(record["input"]), 4)
            shape, stride, dtype, digest = record["input"]
            self.assertIs(type(shape), tuple); self.assertIs(type(stride), tuple)
            self.assertIs(type(dtype), str); self.assertIs(type(digest), str)
            self.assertEqual(len(digest), 64)
        return first, first_activity, second, second_activity

    def signed_metadata_owner(self):
        """Real private pipe/key and issued metadata anchor, not a Brain load."""
        from . import test_persistent_cache_auth as A
        helper = A.PersistentAuthenticationCases()
        helper.setUp(); self.addCleanup(helper.doCleanups)
        source = self.brain
        self.brain = A.BrainMetadata(helper.owner)
        self.brain.__dict__.update(source.__dict__)
        self.brain.brain_id = helper.owner
        self.brain.engine_path = self.brain._live_paging_cache_directory.parent / "signed-engine"
        (self.brain.engine_path / "state").mkdir(parents=True)
        auth = importlib.import_module(self.U.PACKAGE + ".persistent_cache_auth")
        anchor = importlib.import_module(self.U.PACKAGE + ".checkpoint_cache_anchor")
        worker = A.WorkerMetadata(); worker.brains[helper.owner] = self.brain
        self.assertTrue(anchor.note_verified_checkpoint_load(self.brain))
        self.assertTrue(auth.register_cache_auth_worker(worker, helper.capture()))
        self.assertTrue(auth.bind_cache_auth_brain(worker, self.brain))
        self.addCleanup(anchor.retire_checkpoint_anchor, self.brain)
        self.addCleanup(self.D.retire_persistent_prefixes, self.brain)
        return helper, worker, auth, anchor

    def test_private_store_reuses_only_pure_leaf_work_in_a_new_original_wave(self):
        self.populate()
        reference, reference_activity = self.prepare("reference")
        reference.run(lambda: False)
        self.assertIsNone(reference.error)
        current, activity = self.prepare("disk-current")
        calls_before = sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves)
        observed = self.execute((current,))
        self.assertEqual(observed["disk_hits"], 16)
        self.assertEqual(observed["traces"], dict(joined=1, condition=8, exchange=8, cortex=8))
        self.assertEqual(sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves), calls_before)
        actual, state = self.consume(current, activity)
        expected, expected_state = self.consume(reference, reference_activity)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))
        self.assert_state_equal(state, expected_state)
        sampler = importlib.import_module(self.U.PACKAGE + ".native_token_sampling")
        left, right = torch.Generator().manual_seed(37), torch.Generator().manual_seed(37)
        options = dict(temperature=.75, top_k=3, noise=.1, text_boundaries=None, remaining_tokens=4)
        a, b = sampler.sample_native_token(actual, left, **options), sampler.sample_native_token(expected, right, **options)
        self.assertTrue(torch.equal(a[0], b[0])); self.assertEqual(a[1:], b[1:])
        self.assertTrue(torch.equal(left.get_state(), right.get_state()))

    def test_real_checkpoint_and_private_signer_bind_the_connected_leaf_group(self):
        _helper, worker, _auth, _anchor = self.signed_metadata_owner()
        bindings = []
        original = self.D.persistent_cache_binding
        def binding(ops):
            result = original(ops)
            if result is not None: bindings.append(result)
            return result
        with patch.object(self.D, "persistent_cache_binding", binding):
            self.populate()
            current, activity = self.prepare("signed-current")
            observed = self.execute((current,))
        self.assertEqual(observed["disk_hits"], 16)
        self.assertTrue(bindings)
        self.assertTrue(all(set(value) == {"sourceSha256", "runtimeSha256", "controlsSha256", "coordinatesSha256", "cueSha256"}
            for value in bindings))
        self.assertIs(worker.brains[self.brain.brain_id], self.brain)
        actual, state = self.consume(current, activity)
        reference, reference_activity = self.prepare("signed-reference")
        reference.run(lambda: False)
        expected, expected_state = self.consume(reference, reference_activity)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))
        self.assert_state_equal(state, expected_state)

    def _signed_delivery_fault(self, fault):
        compatibility = importlib.import_module(self.U.PACKAGE + ".ultra_execution_compatibility")
        # This uses the same stand-in runtime fingerprint as the genuine
        # signed-reopen fixture; signer, Store, parent and epoch stay real.
        with patch.object(compatibility, "capture_ultra_execution_compatibility", return_value={"sha256": "c" * 64}):
            self._exercise_signed_delivery_fault(fault)

    def _exercise_signed_delivery_fault(self, fault):
        _helper, worker, auth, _anchor = self.signed_metadata_owner()
        self.populate()
        bank = self.brain.__dict__[self.D._SLOT]
        key, entry = next(iter(bank.entries.items()))
        self.assertTrue(entry.persisted)
        root = entry.store.root
        index = importlib.import_module(self.U.PACKAGE + ".authenticated_prefix_index")
        with index._LOCK:
            binding = index._READS[entry.store][4]
        # Use the original authenticated Store/RecordRead, but hold the raw
        # prior and new cache scopes ourselves. No changes to canonical leaf
        # definitions can turn a positive candidate into a pre-lookup miss.
        import threading
        stop = InterruptedError("exact connected signed scratch Stop")
        seen, prior_closed, replacement_closed, ordinary = [], [], [], []
        def close_prior():
            prior_closed.append(True)
            if fault == "old-close":
                seen.append(bank.busy)
                self.assertTrue(auth.revoke_persistent_cache(self.brain))
        prior = SimpleNamespace(close=close_prior)
        replacement = SimpleNamespace(close=lambda: replacement_closed.append(True))
        ops = SimpleNamespace(brain=self.brain, policy=self.policy, pager=self.pager,
            stage_source=("test-current-stage", None, None, (0,)), unchanged=lambda: True,
            state=lambda cache: cache, container=lambda state: state, proof=lambda _state: ())
        wave = SimpleNamespace(brain=self.brain, policy=self.policy, requests=(object(),),
            closed=False, revoked=False, busy=False, thread=threading.get_ident(), lease=object(),
            entries={}, refused=set(), hits=0, disk_hits=0, context=lambda *_args: ops, retire=lambda: None)
        read = self.D.RecordRead(ops, bank, entry, entry.store.load(entry.pointer, lazy=True), binding)
        bank.busy += 1
        stage = self.codec.DecodedStage(ops)
        stage.cache, stage.outputs = replacement, (torch.ones(1),)
        scratch_lease = scratch_release = None
        if fault == "scratch":
            stage.decoder.tensor(dict(dtype="float32", shape=(2,), endianness="little", data=bytes(8)))
            scratch_lease = stage.decoder.owners[-1].promise.lease
            scratch_release = scratch_lease.release
            def interrupt():
                seen.append(bank.busy)
                raise stop
            scratch_lease.release = interrupt

        reserve = self.policy.reserve_ram
        def admit(size, label):
            lease = reserve(size, label)
            if fault == "verify-ack" and label == "Persistent exact cache verification metadata" and not seen:
                release = lease.release
                def revoke():
                    release()
                    if not seen:
                        seen.append(bank.busy)
                        self.assertTrue(auth.revoke_persistent_cache(self.brain))
                lease.release = revoke
            return lease
        def body():
            ordinary.append(len(prior_closed))
            return "original result"
        control = self.K._CONNECTED.set(wave)
        try:
            with patch.object(self.D, "may_have_pure_records", return_value=True), \
                    patch.object(self.D, "get_pure_record", return_value=read), \
                    patch.object(self.codec, "coordinates", return_value=((0,), "block", 0, 1, key[1])), \
                    patch.object(self.codec, "record_key", return_value=(*key, ())), \
                    patch.object(self.codec, "decode_stage", return_value=stage), \
                    patch.object(self.C, "_clock_ns", self.clock), patch.object(self.policy, "reserve_ram", admit):
                def join():
                    return self.K.connected_stage(None, 0, None, None, 1, "block", 0, None, prior, body)
                if fault == "old-close":
                    with self.assertRaisesRegex(ValueError, "lost source or signer"):
                        join()
                elif fault == "scratch":
                    with self.assertRaises(InterruptedError) as caught:
                        join()
                    self.assertIs(caught.exception, stop)
                else:
                    self.assertEqual(join(), "original result")
            self.assertEqual(seen, [0 if fault == "old-close" else 1])
            self.assertEqual(bank.busy, 0)
            self.assertTrue(root.exists())
            self.assertIs(worker.brains[self.brain.brain_id], self.brain)
            self.assertEqual(prior_closed, [True] if fault == "old-close" else [])
            self.assertEqual(ordinary, [0] if fault == "verify-ack" else [])
            self.assertEqual(replacement_closed, [True])
            self.assertEqual(wave.disk_hits, 0)
        finally:
            self.K._CONNECTED.reset(control)
            if scratch_lease is not None:
                scratch_lease.release = scratch_release
            read.close()
            stage.close()
            self.C.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
            stop.__traceback__ = None

    def test_signed_scratch_stop_happens_before_retiring_caller_kv(self):
        self._signed_delivery_fault("scratch")

    def test_signed_epoch_changes_during_prior_kv_close_without_replaying(self):
        self._signed_delivery_fault("old-close")

    def test_signed_epoch_changes_on_last_store_verification_ack_before_transition(self):
        self._signed_delivery_fault("verify-ack")

    def test_signed_store_reopens_after_live_owner_retirement_with_fresh_private_authority(self):
        # This reopens derived Store/worker/anchor lifetimes, NOT a full Brain
        # or trained-model lifecycle. Fixed small cortical operators stay live.
        from . import test_persistent_cache_auth as A
        helper, worker, auth, anchor = self.signed_metadata_owner()
        compatibility = importlib.import_module(self.U.PACKAGE + ".ultra_execution_compatibility")
        with patch.object(compatibility, "capture_ultra_execution_compatibility", return_value={"sha256": "c" * 64}):
            self.populate()
            entries = tuple(self.brain.__dict__[self.D._SLOT].entries.values())
            self.assertTrue(entries and all(entry.persisted for entry in entries))
            roots = [entry.store.root for entry in entries]
            original = self.brain
            self.D.retire_persistent_prefixes(original)
            anchor.retire_checkpoint_anchor(original); worker.brains.clear()
            self.assertTrue(all(root.exists() for root in roots))
            self.brain = A.BrainMetadata(helper.owner)
            self.brain.__dict__.update(original.__dict__)
            self.brain._live_paging_cache_directory = original._live_paging_cache_directory.parent / ("c" * 32)
            self.brain._live_paging_cache_directory.mkdir()
            worker2 = A.WorkerMetadata(); worker2.brains[helper.owner] = self.brain
            self.assertTrue(anchor.note_verified_checkpoint_load(self.brain))
            self.assertTrue(auth.register_cache_auth_worker(worker2, helper.capture()))
            self.assertTrue(auth.bind_cache_auth_brain(worker2, self.brain))
            self.addCleanup(anchor.retire_checkpoint_anchor, self.brain)
            self.addCleanup(self.D.retire_persistent_prefixes, self.brain, erase=True)
            before = sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves)
            current, activity = self.prepare("reopened-current")
            observed = self.execute((current,))
            self.assertEqual(observed["disk_hits"], 16)
            self.assertEqual(sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves), before)
            self.assertEqual(observed["traces"], dict(joined=1, condition=8, exchange=8, cortex=8))
            actual, state = self.consume(current, activity)
            reference, expected_activity = self.prepare("reopened-reference"); reference.run(lambda: False)
            expected, expected_state = self.consume(reference, expected_activity)
            self.assertTrue(torch.equal(actual, expected)); self.assert_state_equal(state, expected_state)

    def test_explicit_clear_revokes_live_and_reopened_signed_prefix_values(self):
        helper, worker, auth, anchor = self.signed_metadata_owner()
        compatibility = importlib.import_module(self.U.PACKAGE + ".ultra_execution_compatibility")
        with patch.object(compatibility, "capture_ultra_execution_compatibility", return_value={"sha256": "c" * 64}):
            self.populate()
            entries = tuple(self.brain.__dict__[self.D._SLOT].entries.values())
            self.assertTrue(entries and all(entry.persisted for entry in entries))
            roots = [entry.store.root for entry in entries]
            self.C.retire_exact_prefixes(self.brain, forget=True)
            self.assertNotIn(self.D._SLOT, self.brain.__dict__)
            self.assertTrue(all(not root.exists() for root in roots))
            before = sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves)
            current, activity = self.prepare("cleared-current")
            observed = self.execute((current,))
            self.assertEqual(observed["disk_hits"], 0)
            self.assertEqual(sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves) - before, 16)
            self.consume(current, activity)

    def test_nested_routes_restore_leaf_carriers_without_skipping_joined_execution(self):
        self.decoder = self.graph(nested=True); self.brain.decoder = self.decoder
        first, _ = self.prepare("nested-first")
        second, _ = self.prepare("nested-second")
        populated = self.execute((first, second))
        self.assertGreater(populated["hits"], 0)
        current, activity = self.prepare("nested-store")
        observed = self.execute((current,))
        self.assertEqual(observed["disk_hits"], 24)
        self.assertEqual(observed["traces"], dict(joined=5, condition=16, exchange=16, cortex=12))
        actual, state = self.consume(current, activity)
        reference, reference_activity = self.prepare("nested-reference")
        reference.run(lambda: False)
        expected, expected_state = self.consume(reference, reference_activity)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))
        self.assert_state_equal(state, expected_state)

    def test_live_temporal_change_still_runs_and_prevents_downstream_stale_block_reuse(self):
        self.populate()
        self.decoder.regions[0].liquid_state.add_(.25)
        current, activity = self.prepare("new-condition")
        observed = self.execute((current,))
        self.assertGreater(observed["disk_hits"], 0)
        self.assertLess(observed["disk_hits"], 16)
        reference, reference_activity = self.prepare("new-reference")
        reference.run(lambda: False)
        actual, state = self.consume(current, activity)
        expected, expected_state = self.consume(reference, reference_activity)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))
        self.assert_state_equal(state, expected_state)

    def test_single_request_without_candidate_cut_skips_optional_source_scans(self):
        self.populate()
        current, activity = self.prepare("no-candidate-cut")
        reference, reference_activity = self.prepare("ordinary-no-cut")
        reference.run(lambda: False)
        def hint(_owner, cut=None): return cut is None
        with patch.object(self.D, "may_have_pure_records", side_effect=hint), \
                patch.object(self.K.ConnectedStageWave, "context", side_effect=AssertionError("no candidate cut needs no source scan")):
            observed = self.execute((current,))
        self.assertEqual(observed["hits"], 0)
        self.assertEqual(observed["traces"], dict(joined=1, condition=8, exchange=8, cortex=8))
        actual, state = self.consume(current, activity)
        expected, expected_state = self.consume(reference, reference_activity)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))
        self.assert_state_equal(state, expected_state)

    def test_current_storage_permission_denial_does_not_open_a_single_request_wave(self):
        request, _ = self.prepare("storage-denied")
        self.policy.device_resources = SimpleNamespace(settings={"allowStorageSpill": False})
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (request,)), self.K.connected_prefix_wave(self.brain, (request,)) as wave:
                self.assertIsNone(wave)
        try:
            with patch.object(self.D, "may_have_pure_records", side_effect=AssertionError("denied storage needs no directory probe")):
                self.C.request_prefix_reuse(run)(self.brain)
        finally:
            del self.policy.device_resources

    def test_single_durable_miss_does_not_capture_useless_ram_templates(self):
        self.populate()
        tokens = torch.tensor([[18, 3, 4, 5]], dtype=torch.long)
        current, activity = self.prepare("different-root-prefix", tokens=tokens)
        reference, reference_activity = self.prepare("ordinary-different-prefix", tokens=tokens)
        reference.run(lambda: False)
        with patch.object(self.K.StageOps, "copy_tensor", side_effect=AssertionError("single request must not capture RAM templates")):
            observed = self.execute((current,))
        self.assertEqual(observed["hits"], 0)
        self.assertEqual(observed["traces"], dict(joined=1, condition=8, exchange=8, cortex=8))
        actual, state = self.consume(current, activity)
        expected, expected_state = self.consume(reference, reference_activity)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))
        self.assert_state_equal(state, expected_state)

    def test_failed_disk_probe_is_bounded_by_family_and_misses_never_write(self):
        first, _ = self.prepare("first")
        second, _ = self.prepare("second")
        observed = {}
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)), \
                    self.K.connected_prefix_wave(self.brain, (first, second)) as wave:
                first.run(lambda: False)
                self.assertIsNone(first.error)
                self.assertEqual(writer.call_count, 0)
                second.run(lambda: False)
                self.assertIsNone(second.error)
                observed.update(hits=wave.hits, refused=len(wave.disk_write_refused))
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), patch.object(self.D, "put_pure_record", return_value=False) as writer:
            self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(observed, dict(hits=16, refused=4))
        self.assertEqual(writer.call_count, 4)

    def test_stop_in_optional_restore_never_runs_the_original_pure_body_afterward(self):
        first, _ = self.prepare("stopped")
        second, _ = self.prepare("unused")
        before = sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves)
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)), self.K.connected_prefix_wave(self.brain, (first, second)):
                first.run(lambda: False)
                self.assertIsInstance(first.error, InterruptedError)
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), \
                patch.object(self.codec, "restore_stage", side_effect=InterruptedError("actual optional read stopped")):
            self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(sum(leaf.embedding.calls + leaf.blocks[0].calls for leaf in self.leaves), before)

    def test_outer_connected_cache_retirement_does_not_replace_restore_stop(self):
        first, _ = self.prepare("primary-stop")
        second, _ = self.prepare("unused-wave-member")
        stop, refusal = InterruptedError("connected optional restore stopped"), OSError("old cache close ACK refused")
        armed, attempted = [], []
        original = self.Z._ConnectedInferenceCache.close

        def restore(*_args, **_kwargs):
            armed.append(True)
            raise stop

        def close(cache):
            if armed and not attempted:
                attempted.append(cache)
                raise refusal
            return original(cache)

        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)), self.K.connected_prefix_wave(self.brain, (first, second)):
                first.run(lambda: False)
                self.assertIs(first.error, stop)
                self.assertIs(stop.cleanup_error, refusal)
                self.assertEqual(self.brain._exact_prefix_retirements, attempted)

        try:
            with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                    patch.object(self.C, "_clock_ns", self.clock), patch.object(self.codec, "restore_stage", restore), \
                    patch.object(self.Z._ConnectedInferenceCache, "close", close):
                self.C.request_prefix_reuse(run)(self.brain)
            self.assertEqual((len(armed), len(attempted)), (1, 1))
        finally:
            self.C.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
            stop.__traceback__ = refusal.__traceback__ = None

    def test_stop_in_disk_write_leaves_callers_previous_pure_cache_owned(self):
        first, _ = self.prepare("capture")
        second, _ = self.prepare("write-stop")
        closed, probed = [], []
        original_container, original_write = self.K.StageOps.container, self.codec.remember_stage
        def target(ops):
            return ops.kind == "block" and ops.stage_source[3] == (0,) and ops.stage_source[6] == 1
        def container(ops, state):
            cache = original_container(ops, state)
            if target(ops) and state is not None and state.key.shape[-2] == 1:
                close = cache.close
                def watched_close(): closed.append(id(state)); close()
                cache.close = watched_close
            return cache
        def write(ops, entry, before):
            if target(ops):
                self.assertFalse(closed, "optional IO must precede caller ownership transfer")
                probed.append(True)
                raise InterruptedError("actual write stopped")
            return original_write(ops, entry, before)
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)), self.K.connected_prefix_wave(self.brain, (first, second)):
                first.run(lambda: False)
                self.assertIsNone(first.error)
                second.run(lambda: False)
                self.assertIsInstance(second.error, InterruptedError)
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), patch.object(self.K.StageOps, "container", container), \
                patch.object(self.codec, "remember_stage", write):
            self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(probed, [True])
        self.assertFalse(closed)

    def test_stop_in_ram_hit_ack_leaves_callers_prior_kv_owned(self):
        first, _ = self.prepare("capture")
        second, _ = self.prepare("ram-hit-stop")
        stop = InterruptedError("connected hit allocation release stopped")
        closed, releases = [], []
        original_container, original_fork = self.K.StageOps.container, self.K.StageOps.fork

        def target(ops):
            return (second.running and ops.kind == "block" and ops.stage_source[3] == (0,)
                and ops.stage_source[6] == 1)

        def container(ops, state):
            cache = original_container(ops, state)
            if target(ops) and state is not None and state.key.shape[-2] == 1:
                close = cache.close

                def watched_close():
                    closed.append(id(state))
                    close()

                cache.close = watched_close
            return cache

        def fork(ops, source):
            value = original_fork(ops, source)
            if target(ops):
                lease = value.leases[-1]
                original_release = lease.release

                def refuse():
                    releases.append((lease, original_release))
                    self.assertFalse(closed)
                    raise stop

                lease.release = refuse
            return value

        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (first, second)), self.K.connected_prefix_wave(self.brain, (first, second)):
                first.run(lambda: False)
                self.assertIsNone(first.error)
                second.run(lambda: False)
                self.assertIs(second.error, stop)
                self.assertEqual(len(releases), 1)  # Not retried during the failed hit.
                self.assertFalse(closed)
                for lease, release in releases:
                    lease.release = release

        try:
            with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                    patch.object(self.C, "_clock_ns", self.clock), patch.object(self.K.StageOps, "container", container), \
                    patch.object(self.K.StageOps, "fork", fork):
                self.C.request_prefix_reuse(run)(self.brain)
        finally:
            for lease, release in releases:
                lease.release = release
            self.C.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
            stop.__traceback__ = None


if __name__ == "__main__": unittest.main()
