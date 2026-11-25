"""Real bounded-loop + safe Store/pager components, no Brain/model constructor.

Only the existing raw-operator authority resolver is supplied by the fixture;
actual forward-request coordinates, live index, disk codec and computation run.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
from contextlib import nullcontext
import gc
import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_exact_prefix_reuse as B
from . import test_ultra_torch_cortex as U
from . import test_prefix_feature_bank as F

# Use the actual existing Store/tensor/page codecs. The raw decoder fixture's
# intentionally minimal offload module cannot import unrelated neural modules;
# shared codec aliases avoid inventing a replacement codec or constructor.
for name in ("ultra_state_store", "ultra_host_activity_state", "ultra_working_state"):
    module = importlib.import_module(U.PACKAGE + "." + name)
    sys.modules[B.PACKAGE + "." + name] = module
    setattr(sys.modules[B.PACKAGE], name, module)


D = importlib.import_module(B.PACKAGE + ".persistent_prefix_reuse")
I = importlib.import_module(B.PACKAGE + ".generation_invocation")
R = importlib.import_module(B.PACKAGE + ".generation_forward")


class AnchoredRawOwner(B.TinyRawOwner, I.GenerationMetadataOwner):
    def _generation_signature(self, cue, *, learned_only=False):
        return ("inert-pure-owner", id(self), *super()._generation_signature(cue))


B.P._register_canonical_pure(AnchoredRawOwner)


class DurableTensorLeaseCases(unittest.TestCase):
    """Restore scratch against the actual SQLite RAM escrow, no model."""
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="omni-durable-tensor-custody-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        def module(name): return importlib.import_module(U.PACKAGE + "." + name)
        self.disk, self.history, self.host, self.store = map(module, (
            "persistent_prefix_reuse", "generation_history", "ultra_host_activity_state", "ultra_state_store"))
        offload, ledger = map(module, ("offload", "shared_resource_ledger"))
        self.lease_type = offload._PolicyResourceLease
        self.ledger = ledger.SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = offload.ResourcePolicy(self.root, shared_ledger=self.ledger,
            shared_resource_owner_id="brain:durable-tensor", shared_storage_pool_bytes=1024 * 1024, execution_device="cpu")
        self.decoder = self.disk._Decode(SimpleNamespace(policy=self.policy, brain=SimpleNamespace()))
        self.addCleanup(self.decoder.close)
        self.record = {"dtype": "float32", "shape": (16,), "endianness": "little",
            "data": torch.arange(16, dtype=torch.float32).numpy().tobytes()}

    def view_at_stop(self, record, stop, frame_name):
        try:
            self.decoder.tensor(record)
        except InterruptedError as actual:
            self.assertIs(actual, stop)
            trace = actual.__traceback__
            while trace.tb_frame.f_code.co_name != frame_name: trace = trace.tb_next
            view = trace.tb_frame.f_locals["value"].view(torch.uint8)
            actual.__traceback__ = None
            return view
        self.fail("the original Stop did not reach the reader")

    def assert_retirement_follows_view(self, expected):
        self.decoder.close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], expected)
        self.history.retry_generation_history_cleanup()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], expected)

    def test_allocation_mark_stop_does_not_credit_live_decoded_bytes(self):
        stop = InterruptedError("after decoding, before SQLite allocation marks the reservation")
        with patch.object(self.lease_type, "mark_allocated", side_effect=stop):
            view = self.view_at_stop(self.record, stop, "tensor")
        try:
            self.assert_retirement_follows_view(32768 + 2 * 64)
            self.assertEqual(view.numpy().tobytes(), self.record["data"])
        finally:
            del view
            gc.collect()
            self.history.retry_generation_history_cleanup()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_verified_file_read_stop_keeps_the_partial_destination_charged(self):
        store = self.store.UltraStateStore.create_ephemeral(self.root / "store", "brain:durable-tensor", chunk_bytes=32)
        self.addCleanup(store.discard_ephemeral)
        store.save(self.record, 0)
        record = store.load(lazy=True)
        original = self.store.UltraStateStore._blob_chunks
        stop = InterruptedError("during the second verified file chunk")
        def stop_after_first(owner, blob):
            chunks = original(owner, blob)
            try: yield next(chunks)
            finally: chunks.close()
            raise stop
        with patch.object(self.store.UltraStateStore, "_blob_chunks", stop_after_first):
            view = self.view_at_stop(record, stop, "decode_tensor")
        try:
            self.assert_retirement_follows_view(32768 + 2 * 64)
            self.assertEqual(view[:32].numpy().tobytes(), self.record["data"][:32])
        finally:
            del view
            gc.collect()
            self.history.retry_generation_history_cleanup()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)


class DurablePurePrefixCases(unittest.TestCase):
    step = B.ExactPrefixReuseCases.step
    resolve = B.ExactPrefixReuseCases.resolve
    def setUp(self):
        B.ExactPrefixReuseCases.setUp(self)
        class RawOwner(B.TinyRawOwner, I.GenerationMetadataOwner): pass
        B.P._register_canonical_pure(RawOwner)
        self.decoder = RawOwner(self.pager)
        self.decoder.clock = self.decoder.blocks[0].clock = self.clock
        self.brain.decoder = self.decoder
        self.brain.config = SimpleNamespace(disk_state_offload=True, device_resource_settings=None)
        self.brain.brain_id = "inert:pure-prefix-owner"
        self.brain._live_paging_cache_directory = Path(self.temporary.name).resolve() / ("a" * 32)
        self.brain._live_paging_cache_directory.mkdir()
        self.spills, self.spill_inventory = [], {}
        # The real Store admits bounded JSON encoding scratch (32x metadata),
        # slightly over the raw pager fixture's 1 MiB envelope, not model RAM.
        def reserve_ram(size, label):
            self.assertLessEqual(size, 2 * 1024 * 1024)
            self.clock.advance(self.policy.costs.get(label, 0)); self.policy.admissions.append(label)
            if self.policy.reject and self.policy.reject in label: raise B.C.Pause("inert RAM admission", {})
            lease = B.C.Lease(self.policy, size); self.policy.leases.append(lease); return lease
        self.policy.reserve_ram = reserve_ram
        test = self
        class Spill:
            def __init__(self, size, label): self.size, self.label, self.path, self.released = size, label, None, False
            def bind_path(self, path): self.path = Path(path)
            def commit(self, _allocated=None, *, path, promised_bytes=None):
                info = Path(path).stat(); identity = info.st_dev, info.st_ino
                if self.size == 0:
                    test.assertIn(identity, test.spill_inventory)
                else:
                    test.assertLessEqual(info.st_size, self.size)
                    test.spill_inventory[identity] = info.st_size
                self.path = Path(path)
            def release(self): self.released = True
            def backing_closed(self): self.released = True
        def reserve(size, label):
            if self.policy.reject and self.policy.reject in label: raise B.C.Pause("inert disk admission", {})
            lease = Spill(size, label); self.spills.append(lease); return lease
        self.policy.reserve_spill = reserve
        self.frames, self.requests = [], []
    def _use_literal_runtime(self):
        # These assertions exercise the current cache caller, not the old
        # AST component shared by the metadata-only tests below.
        def module(name): return importlib.import_module(U.PACKAGE + "." + name)
        model, common, paging, invocation, forward, disk = map(module, (
            "model", "exact_prefix_reuse", "working_attention_paging",
            "generation_invocation", "generation_forward", "persistent_prefix_reuse"))
        offload, history, sampler = map(module, ("offload", "generation_history", "native_token_sampling"))
        clock = self.clock

        class Policy(offload.ResourcePolicy):
            # Only inject decision costs and the one requested fault;
            # successful allocations always use OS and private SQLite RCC.
            reject = None
            def reserve_ram(self, size, purpose="native RAM allocation"):
                if self.reject and self.reject in purpose: raise offload.NeuralStateResourcePause("fixture RAM refusal", {})
                clock.advance(self.costs.get(purpose, 0))
                return super().reserve_ram(size, purpose)
            def reserve_spill(self, size, purpose="native spill allocation", allocation_key=None):
                if self.reject and self.reject in purpose: raise offload.NeuralStateResourcePause("fixture disk refusal", {})
                return super().reserve_spill(size, purpose, allocation_key)

        class Workspace(B.Workspace):
            def causal_summaries(self, hidden, *, _inference_cache):
                _inference_cache.append(model._WorkspaceInferenceChunk(
                    paging.SavedActivityTensor(self.pager, torch.ones(1, 1, 2)),
                    paging.SavedActivityTensor(self.pager, torch.ones(1, 1, 1)),
                    paging.SavedActivityTensor(self.pager, torch.zeros(1, 1, 2))))
                return hidden * .25

        class Block(B.Block):
            def forward_cached(self, hidden, layer):
                self.calls += 1; clock.advance(500)
                values = hidden.unsqueeze(1)
                if layer is None:
                    layer = model._AttentionInferenceCache(self.pager.sequence(values), self.pager.sequence(values * 2))
                else:
                    layer.key.append(values); layer.value.append(values * 2)
                previous = layer.key.read(0, layer.key.length, torch.device("cpu")).sum()
                return hidden * .75 + previous * .001, layer

        class Decoder(B.TinyRawOwner, invocation.GenerationMetadataOwner):
            _generation_step_bounded = model.OmniDecoder._generation_step_bounded

        common._register_canonical_pure(Decoder, Workspace, Block)
        self.assertIsNotNone(common.canonical_pure_global(Decoder._generation_step_bounded.__globals__, "", None))
        root = Path(self.temporary.name).resolve()
        ledger = module("shared_resource_ledger").SharedResourceLedger(root / "literal-quota.sqlite3")
        policy = Policy(root, shared_ledger=ledger, shared_resource_owner_id=self.brain.brain_id,
            shared_storage_pool_bytes=16 * offload.MIB, execution_device="cpu")
        policy.costs = {}
        pager = paging.WorkingAttentionPager(root / "literal-pages", resident_budget_bytes=0,
            scratch_budget_bytes=offload.MIB, device_tile_budget_bytes=65536, resource_policy=policy, page_tokens=4)
        self.addCleanup(pager.close)
        self.pager.close()  # The unused legacy pager has no work or cache.
        self.pager, self.policy = pager, policy
        self.decoder = Decoder(pager)
        self.decoder.global_workspace, self.decoder.blocks = Workspace(pager), [Block(pager)]
        self.decoder.clock = clock
        self.brain.decoder, self.brain.resource_policy = self.decoder, policy
        self._literal_runtime = SimpleNamespace(common=common, disk=disk, invocation=invocation, forward=forward,
            sampler=sampler, history=history, ledger=ledger)

    def _literal_request(self, window, coordinates):
        runtime = self._literal_runtime
        common = runtime.common
        frame = runtime.invocation.GenerationInvocation((("", self.decoder),)); self.frames.append(frame)
        with frame.activate(), torch.no_grad():
            requests = tuple(runtime.forward.NativeForwardRequest(self.decoder, window, self.cue, None, use_cache=True,
                prefix_coordinates=coordinates) for _ in range(2))
        first, spare = requests
        self.requests.extend(requests)
        def resolve(decoder, ids, cue, signature):
            # Same explicit inert-operator adapter as the legacy fixture.
            # Actual source, request, guard, pager and Store remain in force.
            actual = common.current_prefix_invocation(decoder, ids, cue)
            scope = common._REQUEST.get()
            if actual is not first or signature != actual.signature or scope is None: return None
            code = common._code(decoder)
            if code is None: return None
            source = (signature, decoder._prefill_block_tokens(ids.shape[0]), code, common._execution(),
                id(self.pager), id(self.policy), tuple(ids.shape), str(ids.dtype), str(ids.device), id(None))
            ops = common.NativePrefixOps(decoder, ids, cue, source, self.pager, self.policy, brain=self.brain)
            ops.request = actual
            return scope, ops
        def body(_brain):
            with common.native_prefix_wave(self.brain, requests): first.run(lambda: False)
        try:
            with patch.object(common, "_ops", resolve), patch.object(common, "_clock_ns", self.clock):
                common.request_prefix_reuse(body)(self.brain)
            if first.error is not None: raise first.error
            with frame.activate():
                logits, cache, _state = first.take()
                self.caches.append(cache)
                return logits, cache
        finally:
            first.close(); spare.close()

    def _close_literal_runtime(self, runtime):
        try:
            for request in self.requests: request.close()
            for cache in self.caches: cache.close()
            self.requests.clear(); self.caches.clear(); cache = None
            self.decoder.__dict__.pop("last_generation_neural_state", None)
            runtime.common.retire_exact_prefixes(self.brain)
            for frame in self.frames: frame.close_ultra_activity()
            self.frames.clear(); frame = None
            gc.collect(); runtime.history.retry_generation_history_cleanup()
            self.pager.close()
            # Prove retired spill inodes no longer exist and allow the
            # existing newer verified OS sample to settle allocated RAM.
            self.policy.reconcile_shared_owner(max_entries=256)
            self.assertTrue(self.policy.status(fresh_memory_sample=True)["ramAdmissionVerified"])
            with runtime.ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT kind, state, SUM(bytes) FROM leases GROUP BY kind,state").fetchall(), [])
        finally:
            self.temporary.cleanup()

    def tearDown(self):
        literal = getattr(self, "_literal_runtime", None)
        if literal is not None:
            self._close_literal_runtime(literal)
            return
        for request in self.requests: request.close()
        self.requests.clear()
        D.retire_persistent_prefixes(self.brain)
        B.P.retire_exact_prefixes(self.brain)
        for frame in self.frames: frame.close_ultra_activity()
        B.ExactPrefixReuseCases.tearDown(self)
        self.assertTrue(all(lease.released for lease in self.spills))
    def request(self, window, *, coordinates=(0, 0, None)):
        if getattr(self, "_literal_runtime", None) is not None:
            return self._literal_request(window, coordinates)
        frame = I.GenerationInvocation((("", self.decoder),)); self.frames.append(frame)
        with frame.activate(), torch.no_grad():
            first = R.NativeForwardRequest(self.decoder, window, self.cue, None, use_cache=True, prefix_coordinates=coordinates)
            second = R.NativeForwardRequest(self.decoder, window, self.cue, None, use_cache=True, prefix_coordinates=coordinates)
        self.requests.extend((first, second))
        result = []
        def run(_brain):
            with frame.activate(), B.P.native_prefix_wave(self.brain, (first, second)):
                first.running = True
                try: result.extend(self.step(window))
                finally: first.running, first.done = False, True
        with patch.object(B.P, "_ops", self.resolve), patch.object(B.P, "_clock_ns", self.clock):
            B.P.request_prefix_reuse(run)(self.brain)
        return result
    def test_real_disk_values_survive_request_exit_and_longest_full_cut_skips_only_matching_work(self):
        self._use_literal_runtime()
        longer = torch.arange(36, dtype=torch.long).reshape(1, -1)
        expected, reference = self.step(longer)
        self.request(self.window)
        bank = self.brain.__dict__[self._literal_runtime.disk._SLOT]
        self.assertEqual(len(bank.entries), 1)
        self.assertIsNone(self._literal_runtime.common._REQUEST.get())
        self.assertTrue(all(value.store.root.exists() for value in bank.entries.values()))
        before = self.decoder.embedding_calls
        actual, cache = self.request(longer)
        self.assertEqual(self.decoder.embedding_calls - before, 1)
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.equal(reference.hidden_sum, cache.hidden_sum))
        self.assertEqual((cache.length, len(bank.entries)), (36, 2))
        longest = torch.arange(40, dtype=torch.long).reshape(1, -1)
        expected, reference = self.step(longest)
        before = self.decoder.embedding_calls
        actual, cache = self.request(longest)
        self.assertEqual(self.decoder.embedding_calls - before, 1)
        self.assertTrue(torch.equal(expected, actual)); self.assertTrue(torch.equal(reference.hidden_sum, cache.hidden_sum))
        for seed in (3, 99):
            old, new = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
            options = dict(temperature=.8, top_k=2, noise=.1, text_boundaries=None, remaining_tokens=4)
            sampler = self._literal_runtime.sampler.sample_native_token
            left, right = sampler(expected, old, **options), sampler(actual, new, **options)
            self.assertTrue(torch.equal(left[0], right[0])); self.assertEqual(left[1:], right[1:])
            self.assertTrue(torch.equal(old.get_state(), new.get_state()))
    def test_partial_tail_is_not_reinterpreted_as_a_different_original_chunk(self):
        self._use_literal_runtime()
        partial = torch.arange(33, dtype=torch.long).reshape(1, -1)
        self.request(partial)
        longer = torch.arange(36, dtype=torch.long).reshape(1, -1)
        expected, _cache = self.step(longer)
        before = self.decoder.embedding_calls
        actual, _cache = self.request(longer)
        # The ladder's FULL 32 cut is eligible; the old 33-token partial
        # chunk is not. Recompute the complete original 32:36 tail chunk.
        self.assertEqual(self.decoder.embedding_calls - before, 1)
        self.assertTrue(torch.equal(expected, actual))

    def test_full_restore_cost_including_borrow_exit_can_decline_after_exact_result_once(self):
        self._use_literal_runtime()
        expected, _cache = self.request(self.window)
        bank = self.brain.__dict__[self._literal_runtime.disk._SLOT]
        entry = next(iter(bank.entries.values()))
        body = entry.store.load(entry.pointer, lazy=True)["body"]
        self.assertEqual(body["format"], "omni-derived-pure-prefix-v2")
        self.assertNotIn("tokens", body); self.assertNotIn("cue", body)
        self.assertEqual(len(body["prefixSha256"]), 64); self.assertEqual(len(body["cueSha256"]), 64)
        self.policy.costs["durable pure prefix tensor restore"] = 20_000
        before = self.decoder.embedding_calls
        actual, _cache = self.request(self.window)
        self.assertEqual(self.decoder.embedding_calls, before)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(bank.refused, next(iter(bank.entries)))
        self.assertEqual(bank.refused[1], 32)
        self.policy.costs.clear()
        before = self.decoder.embedding_calls
        actual, _cache = self.request(self.window)
        self.assertEqual(self.decoder.embedding_calls - before, 8)
        self.assertTrue(torch.equal(actual, expected))
    def test_intermediate_cut_inside_one_longer_prompt_is_available_for_a_new_tail(self):
        self._use_literal_runtime()
        original = torch.arange(64, dtype=torch.long).reshape(1, -1)
        before = self.decoder.embedding_calls
        self.request(original)
        self.assertEqual(self.decoder.embedding_calls - before, 16)
        bank = self.brain.__dict__[self._literal_runtime.disk._SLOT]
        self.assertIn(32, {key[1] for key in bank.entries})
        changed = torch.arange(36, dtype=torch.long).reshape(1, -1); changed[:, 32:] += 9
        expected, reference = self.step(changed)
        before = self.decoder.embedding_calls
        actual, cache = self.request(changed)
        self.assertEqual(self.decoder.embedding_calls - before, 1)
        self.assertTrue(torch.equal(expected, actual)); self.assertTrue(torch.equal(reference.hidden_sum, cache.hidden_sum))
    def test_shifted_original_window_keeps_ordinary_path_even_with_identical_token_bytes(self):
        self._use_literal_runtime()
        self.request(self.window)
        self.assertTrue(self.brain.__dict__[self._literal_runtime.disk._SLOT].entries)
        before = self.decoder.embedding_calls
        actual, _cache = self.request(self.window, coordinates=(1, 0, None))
        self.assertEqual(self.decoder.embedding_calls - before, 8)
        expected, _cache = self.step()
        self.assertTrue(torch.equal(expected, actual))
    def test_changed_early_token_or_live_learned_epoch_cannot_consume_old_derived_state(self):
        self._use_literal_runtime()
        self.request(self.window)
        changed = self.window.clone(); changed[0, 3] = 71
        expected, _cache = self.step(changed)
        before = self.decoder.embedding_calls
        actual, _cache = self.request(changed)
        self.assertEqual(self.decoder.embedding_calls - before, 8); self.assertTrue(torch.equal(expected, actual))
        bank = self.brain.__dict__[self._literal_runtime.disk._SLOT]
        roots = [entry.store.root for entry in bank.entries.values()]
        self.assertTrue(roots)
        self.decoder.epoch += 1
        self.request(self.window)
        self.assertTrue(all(not root.exists() for root in roots))
    def test_blob_corruption_recomputes_once_and_never_reads_a_cache_current_pointer_as_authority(self):
        self._use_literal_runtime()
        expected, _cache = self.request(self.window)
        bank = self.brain.__dict__[self._literal_runtime.disk._SLOT]
        disk = next(iter(bank.entries.values()))
        blob = next((disk.store.root / disk.pointer.generation / "blobs").iterdir())
        with blob.open("r+b") as stream:
            raw = stream.read(1); stream.seek(0); stream.write(bytes([raw[0] ^ 1]))
        before = self.decoder.embedding_calls
        actual, _cache = self.request(self.window)
        self.assertEqual(self.decoder.embedding_calls - before, 8)
        self.assertTrue(torch.equal(expected, actual))
    def test_existing_storage_opt_out_admission_refusal_and_clear_retain_original_outputs(self):
        self._use_literal_runtime()
        slot = self._literal_runtime.disk._SLOT
        expected, _cache = self.step()
        self.brain.config.disk_state_offload = False
        actual, _cache = self.request(self.window)
        self.assertNotIn(slot, self.brain.__dict__); self.assertTrue(torch.equal(expected, actual))
        self.brain.config.disk_state_offload = True
        self.policy.reject = "Ultra immutable state file"
        try: actual, _cache = self.request(self.window)
        finally: self.policy.reject = None
        self.assertTrue(torch.equal(expected, actual))
        self.request(self.window)
        roots = [entry.store.root for entry in self.brain.__dict__[slot].entries.values()]
        self.assertTrue(roots)
        self._literal_runtime.common.retire_exact_prefixes(self.brain)
        self.assertNotIn(slot, self.brain.__dict__)
        self.assertTrue(all(not root.exists() for root in roots))

    def test_signed_basic_cut_reopens_for_a_fresh_owner_decoder_and_equal_new_cue_storage(self):
        """Real signed Store and current runtime; only the tiny decoder authority is inert."""
        from . import test_persistent_cache_auth as auth_fixture
        signer = auth_fixture.PersistentAuthenticationCases()
        signer.setUp()
        self.addCleanup(signer.doCleanups)

        package = U.PACKAGE  # One actual, definition-enrolled runtime namespace.
        def module(name): return importlib.import_module(package + "." + name)
        model, common, paging, invocation, forward, disk = map(module, (
            "model", "exact_prefix_reuse", "working_attention_paging",
            "generation_invocation", "generation_forward", "persistent_prefix_reuse"))
        # The signed CPU owner's generic K/V pages must not depend on loading
        # the distinct Ultra accepted-continuation module. Do not replace
        # builtins.__import__ (that would itself invalidate code provenance).
        unrelated_working_state = package + ".ultra_working_state"
        former = sys.modules.pop(unrelated_working_state, None)

        class RejectUltraContinuation:
            def find_spec(self, fullname, _path=None, _target=None):
                if fullname == unrelated_working_state:
                    raise AssertionError("signed CPU prefix reached the Ultra continuation codec")

        finder = RejectUltraContinuation()
        sys.meta_path.insert(0, finder)
        self.addCleanup(sys.meta_path.remove, finder)
        if former is not None:
            self.addCleanup(sys.modules.__setitem__, unrelated_working_state, former)
        offload, auth, anchor, compatibility, sampler = map(module, (
            "offload", "persistent_cache_auth", "checkpoint_cache_anchor",
            "execution_compatibility", "native_token_sampling"))
        ledger = module("shared_resource_ledger").SharedResourceLedger(signer.root.parent / "quota.sqlite3")
        engine = signer.root.parent / "engine"; engine.mkdir()
        policy = offload.ResourcePolicy(engine, shared_ledger=ledger, shared_resource_owner_id=signer.owner,
            shared_storage_pool_bytes=16 * offload.MIB, execution_device="cpu")
        store = offload.MutableStateStore(engine / "state", signer.owner, policy)
        replay = offload.DurableReplayBuffer(engine / "replay.sqlite3", policy)
        runtime = compatibility.capture_execution_compatibility("cpu")
        field = "fixture.block.gain"
        checked = store.stage_generation(core={field: torch.tensor(.75)}, plasticity={}, optimizer_state={},
            replay=replay, metadata={"runtime": runtime, "fixture": "one literal prefix probe control"})
        store.publish(checked)
        clock = B.Clock()  # Decision fixture, not performance or source authority.

        class Workspace(B.Workspace):
            def causal_summaries(self, hidden, *, _inference_cache):
                _inference_cache.append(model._WorkspaceInferenceChunk(
                    paging.SavedActivityTensor(self.pager, torch.ones(1, 1, 2)),
                    paging.SavedActivityTensor(self.pager, torch.ones(1, 1, 1)),
                    paging.SavedActivityTensor(self.pager, torch.zeros(1, 1, 2))))
                return hidden * .25

        class Block(B.Block):
            def forward_cached(self, hidden, layer):
                self.calls += 1; clock.advance(500)
                values = hidden.unsqueeze(1)
                if layer is None:
                    layer = model._AttentionInferenceCache(self.pager.sequence(values), self.pager.sequence(values * 2))
                else:
                    layer.key.append(values); layer.value.append(values * 2)
                previous = layer.key.read(0, layer.key.length, torch.device("cpu")).sum()
                return hidden * self.gain + previous * .001, layer

        class Decoder(B.TinyRawOwner, invocation.GenerationMetadataOwner):
            # Truly original module/code, no AST re-registration as native.
            _generation_step_bounded = model.OmniDecoder._generation_step_bounded
            def _generation_signature(self, cue, *, learned_only=False):
                epoch = ("literal-prefix-probe", id(self), self.epoch, self.blocks[0].gain)
                return epoch if learned_only else (epoch, None if cue is None else (id(cue), cue._version))

        class Brain:
            pass

        common._register_canonical_pure(Decoder, Workspace, Block)
        self.assertIsNotNone(common.canonical_pure_global(Decoder._generation_step_bounded.__globals__, "", None))

        def install(stamp):
            # Re-read the committed selector and all checked recovery roles,
            # then install the actual saved control before issuing the anchor.
            selected = offload.read_json(store.path / "manifest.json")
            self.assertEqual(selected, checked)
            verified = store.recover(selected, engine, replay)
            compatibility.require_execution_compatibility(verified["generation"]["metadata"]["runtime"], "cpu")
            tensors = offload.load_tensors(engine / "core.safetensors", device="cpu")
            self.assertEqual(set(tensors), {field})
            gain = tensors[field]
            self.assertEqual((gain.shape, gain.dtype, gain.item()), (torch.Size([]), torch.float32, .75))
            directory = engine / stamp; directory.mkdir()
            pager = paging.WorkingAttentionPager(directory / "pages", resident_budget_bytes=0,
                scratch_budget_bytes=offload.MIB, device_tile_budget_bytes=65536, resource_policy=policy, page_tokens=4)
            self.addCleanup(pager.close)
            decoder = Decoder(pager)
            decoder.global_workspace, decoder.blocks = Workspace(pager), [Block(pager)]
            decoder.blocks[0].gain, decoder.clock = gain.item(), clock
            brain = Brain()
            brain.brain_id, brain.decoder, brain.resource_policy = signer.owner, decoder, policy
            brain.engine_path, brain.device, brain.mutable_state_manifest = engine, "cpu", verified["pointer"]
            brain._live_paging_cache_directory = directory
            brain.config = SimpleNamespace(disk_state_offload=True, device_resource_settings=None)
            worker = auth_fixture.WorkerMetadata(); worker.brains[signer.owner] = brain
            self.assertTrue(anchor.note_verified_checkpoint_load(brain))
            self.addCleanup(anchor.retire_checkpoint_anchor, brain)
            self.addCleanup(common.retire_exact_prefixes, brain)
            self.assertTrue(auth.register_cache_auth_worker(worker, signer.capture()))
            self.assertTrue(auth.bind_cache_auth_brain(worker, brain))
            return worker, brain

        def run(brain, tokens, cue, *, scoped):
            decoder, pager = brain.decoder, brain.decoder.pager
            frame = invocation.GenerationInvocation((("", decoder),))
            with frame.activate(), torch.no_grad():
                requests = tuple(forward.NativeForwardRequest(decoder, tokens, cue, None, use_cache=True,
                    prefix_coordinates=(0, 0, None)) for _ in range(2))
            first, spare = requests
            # Same explicit inert-operator authority adapter as legacy fixture;
            # original code, invocation, source/codec and Store checks still run.
            def resolve(current, window, memory, signature):
                source = common.current_prefix_invocation(current, window, memory)
                scope = common._REQUEST.get()
                if source is not first or source.signature != signature or scope is None: return None
                code = common._code(current)
                if code is None: return None
                identity = (signature, current._prefill_block_tokens(window.shape[0]), code, common._execution(),
                    id(pager), id(policy), tuple(window.shape), str(window.dtype), str(window.device), id(None))
                ops = common.NativePrefixOps(current, window, memory, identity, pager, policy, brain=brain)
                ops.request = source
                return scope, ops
            hits = []
            def body(_brain):
                with common.native_prefix_wave(brain, requests): first.run(lambda: False)
                hits.append(common._REQUEST.get().hits)
            try:
                if scoped:
                    with patch.object(common, "_ops", resolve), patch.object(common, "_clock_ns", clock):
                        common.request_prefix_reuse(body)(brain)
                else:
                    first.run(lambda: False)
                if first.error is not None: raise first.error
                with frame.activate():
                    logits, cache, _state = first.take()
                    try: return logits, cache.hidden_sum.clone(), hits
                    finally: cache.close()
            finally:
                first.close(); spare.close(); frame.close_ultra_activity()

        original_worker, original = install("a" * 32)
        short, longer = torch.arange(32).reshape(1, -1), torch.arange(36).reshape(1, -1)
        cue = torch.tensor([[.5, -.25]])
        _logits, _hidden, hits = run(original, short, cue, scoped=True)
        self.assertEqual(hits, [0])
        bank = original.__dict__[disk._SLOT]
        entry, = bank.entries.values()
        self.assertTrue(entry.persisted)
        self.assertEqual(bank.runtime_sha, runtime["sha256"])
        prefix_root = entry.store.root
        self.assertTrue((prefix_root / "AUTH.json").is_file())
        common.retire_exact_prefixes(original); anchor.retire_checkpoint_anchor(original)
        original_worker.brains.clear(); original.decoder.pager.close()
        self.assertTrue(prefix_root.is_dir())

        worker, restored = install("b" * 32)
        self.assertIsNot(worker, original_worker)
        self.assertIsNot(restored.decoder, original.decoder)
        new_cue = cue.clone()
        self.assertNotEqual(new_cue.data_ptr(), cue.data_ptr())
        self.assertTrue(torch.equal(new_cue.view(torch.uint8), cue.view(torch.uint8)))
        expected, expected_sum, _hits = run(restored, longer, new_cue, scoped=False)
        before = restored.decoder.embedding_calls
        actual, actual_sum, hits = run(restored, longer, new_cue, scoped=True)
        self.assertEqual(hits, [1])
        self.assertNotIn(unrelated_working_state, sys.modules)
        self.assertEqual(restored.decoder.embedding_calls - before, 1)
        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
        self.assertTrue(torch.equal(actual_sum.view(torch.uint8), expected_sum.view(torch.uint8)))
        self.assertEqual(restored.__dict__[disk._SLOT].runtime_sha, runtime["sha256"])
        a, b = torch.Generator().manual_seed(17), torch.Generator().manual_seed(17)
        options = dict(temperature=.8, top_k=2, noise=.1, text_boundaries=None, remaining_tokens=4)
        left, right = sampler.sample_native_token(expected, a, **options), sampler.sample_native_token(actual, b, **options)
        self.assertTrue(torch.equal(left[0], right[0]) and torch.equal(a.get_state(), b.get_state()))
        self.assertEqual(left[1:], right[1:])
        self.assertIs(worker.brains[signer.owner], restored)
        common.retire_exact_prefixes(restored, forget=True); anchor.retire_checkpoint_anchor(restored)
        restored.decoder.pager.close(); gc.collect()
        self.assertFalse(prefix_root.exists())
        self.assertEqual(offload.read_json(store.path / "manifest.json"), checked)
        with ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT kind, state, SUM(bytes) FROM leases GROUP BY kind,state").fetchall(), [])


class DurablePrefixCapacityCases(unittest.TestCase):
    """Real tiny Stores and the actual32-slot index, not a speed/model test.

    Reuse the actual request/frame and Store APIs without qualifying or running
    the fixture's AST-extracted neural loop. Generic leaf-codec Ops validate
    current owner/input bindings; no P._code/position/enabled grant is supplied.
    Byte-only bodies, quota adapters and costs are metadata/fault inputs only.
    """
    setUp = DurablePurePrefixCases.setUp
    tearDown = DurablePurePrefixCases.tearDown

    def metadata(self, window, operation):
        binding = importlib.import_module(B.PACKAGE + ".standard_regional_tensor_read")._binding
        frame = I.GenerationInvocation((("", self.decoder),)); self.frames.append(frame)
        with frame.activate(), torch.no_grad():
            first = R.NativeForwardRequest(self.decoder, window, self.cue, None,
                use_cache=True, prefix_coordinates=(0, 0, None))
            second = R.NativeForwardRequest(self.decoder, window, self.cue, None,
                use_cache=True, prefix_coordinates=(0, 0, None))
        self.requests.extend((first, second))
        result = []
        def run(_brain):
            with frame.activate(), B.P.native_prefix_wave(self.brain, (first, second)):
                first.running = True
                try:
                    scope = B.P._REQUEST.get()
                    before = binding(window), binding(self.cue)
                    def unchanged():
                        return (B.P._REQUEST.get() is scope and not scope.closed
                            and scope.brain is self.brain and scope.policy is self.policy
                            and self.brain.resource_policy is self.policy and self.brain.decoder is self.decoder
                            and first.owner_unchanged()
                            and B.P.current_prefix_invocation(self.decoder, window, self.cue, actual=first) is first
                            and before == (binding(window), binding(self.cue)))
                    ops = SimpleNamespace(brain=self.brain, decoder=self.decoder, window=window, cue=self.cue,
                        policy=self.policy, pager=self.pager, source=(first.signature, 4), request=first, unchanged=unchanged)
                    self.assertTrue(ops.unchanged())
                    result.append(operation(ops))
                finally: first.running, first.done = False, True
        B.P.request_prefix_reuse(run)(self.brain)
        return result[0]

    def write_metadata(self, number, *, compute_ns=1_000_000_000_000, setup_ns=0):
        window = self.window.clone(); window[0, 0] += (number + 1) * 1000
        body = {"byteOnlyMetadata": str(number).encode("ascii")}
        def write(ops):
            cut, prefix = tuple(D._prefixes(ops))[-1]
            key = D._sha(("byte-only-writer-metadata-test", ops.source)), cut, prefix
            return key, D.put_pure_record(ops, *key, body, compute_ns=compute_ns,
                setup_ns=setup_ns, validate_source=ops.unchanged)
        return self.metadata(window, write)

    def full_bank(self):
        self.assertEqual(D._LIMIT, 32)
        for number in range(D._LIMIT): self.assertTrue(self.write_metadata(number)[1])
        bank = self.brain.__dict__[D._SLOT]
        self.assertEqual(len(bank.entries), 32)
        self.assertEqual((self.decoder.embedding_calls, self.decoder.expert_calls, self.decoder.readout_calls), (0, 0, 0))
        return bank

    def held_bank(self, bank):
        return (tuple(bank.entries), tuple(bank.entries.values()),
            tuple(entry.store.root for entry in bank.entries.values()),
            tuple(lease for lease in self.policy.leases if not lease.released),
            tuple(lease for lease in self.spills if not lease.released))

    def assert_held_bank(self, bank, before):
        keys, entries, roots, ram, spill = before
        self.assertEqual(tuple(bank.entries), keys)
        self.assertTrue(all(bank.entries[key] is entry for key, entry in zip(keys, entries)))
        self.assertTrue(all(root.exists() for root in roots))
        self.assertTrue(all(not lease.released for lease in (*ram, *spill)))
        self.assertEqual((len(bank.entries), bank.busy), (32, 0))

    def test_full_bank_admission_refusal_keeps_existing_keys_order_files_and_leases(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        self.policy.reject = "Ultra immutable state file"
        try: self.assertFalse(self.write_metadata(40)[1])
        finally: self.policy.reject = None
        self.assert_held_bank(bank, before)

    def test_full_bank_losing_capture_keeps_existing_keys_order_files_and_leases(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        self.assertFalse(self.write_metadata(40, compute_ns=100, setup_ns=100)[1])
        self.assert_held_bank(bank, before)

    def test_index_insertion_oom_before_or_after_link_preserves_all_old_records(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        class InsertionFailure(OrderedDict):
            def __init__(self, values, after):
                self.armed, self.after = False, after
                super().__init__(values)
                self.armed = True
            def __setitem__(self, key, value):
                if self.armed and key not in self:
                    if self.after: super().__setitem__(key, value)
                    raise MemoryError("inert new-slot insertion acknowledgement failure")
                return super().__setitem__(key, value)
        for after in (False, True):
            with self.subTest(after_link=after):
                bank.entries = InsertionFailure(bank.entries, after)
                try: self.assertFalse(self.write_metadata(40)[1])
                finally: bank.entries = OrderedDict(bank.entries)
                self.assert_held_bank(bank, before)

    def test_success_retires_exactly_one_lru_after_new_slot_and_keeps32(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        key, success = self.write_metadata(40)
        self.assertTrue(success)
        self.assertEqual(tuple(bank.entries), before[0][1:] + (key,))
        self.assertIsNone(before[1][0].store)
        self.assertFalse(before[2][0].exists())
        self.assertTrue(all(path.exists() for path in before[2][1:]))
        self.assertEqual((len(bank.entries), bank.busy), (32, 0))
        self.assertFalse(self.brain.__dict__.get("_exact_prefix_retirements"))
        window = self.window.clone(); window[0, 0] += 41 * 1000
        def read(ops):
            borrowed = D.get_pure_record(ops, *key)
            self.assertIsNotNone(borrowed)
            with borrowed as record:
                self.assertEqual(set(record), {"byteOnlyMetadata"})
                self.assertEqual(record["byteOnlyMetadata"].materialize(), b"40")
        rng = torch.get_rng_state().clone()
        self.metadata(window, read)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual((self.decoder.embedding_calls, self.decoder.expert_calls, self.decoder.readout_calls), (0, 0, 0))

    def test_stop_before_old_retire_rolls_back_temporary33_and_keeps_same_stop(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        stop = InterruptedError("inert Stop between insertion and old retire")
        def stopped(owner, _key, *, erase=False):
            self.assertIs(owner, bank)
            self.assertEqual((len(bank.entries), bank.busy, erase), (33, 1, True))
            raise stop
        with patch.object(D.LivePrefixBank, "retire_entry", stopped):
            with self.assertRaises(InterruptedError) as caught: self.write_metadata(40)
        self.assertIs(caught.exception, stop)
        self.assert_held_bank(bank, before)

    def test_victim_stop_queues_same_store_propagates_and_keeps_bounded_new_entry(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        victim = before[1][0]
        stop = InterruptedError("inert victim retirement Stop")
        with patch.object(victim.store, "discard_ephemeral", side_effect=stop):
            with self.assertRaises(InterruptedError) as caught: self.write_metadata(40)
        self.assertIs(caught.exception, stop)
        self.assertEqual((len(bank.entries), bank.busy), (32, 0))
        self.assertEqual(tuple(bank.entries)[:31], before[0][1:])
        self.assertIs(self.brain._exact_prefix_retirements[0], victim)
        self.assertTrue(before[2][0].exists())
        self.assertTrue(all(not lease.released for lease in before[4]))
        B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        self.assertFalse(self.brain._exact_prefix_retirements)
        self.assertFalse(before[2][0].exists())

    def test_victim_close_ack_failure_keeps_real_custody_queued_without_false_credit(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        victim = before[1][0]
        fault = RuntimeError("inert original close acknowledgement failure")
        with patch.object(victim.store, "discard_ephemeral", side_effect=fault):
            key, success = self.write_metadata(40)
        self.assertTrue(success)
        self.assertEqual(tuple(bank.entries), before[0][1:] + (key,))
        self.assertEqual((len(bank.entries), bank.busy), (32, 0))
        self.assertIs(self.brain._exact_prefix_retirements[0], victim)
        self.assertTrue(before[2][0].exists())
        self.assertTrue(all(not lease.released for lease in before[4]))
        B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        self.assertFalse(self.brain._exact_prefix_retirements)
        self.assertFalse(before[2][0].exists())

    def test_whole_bank_stop_retains_remaining_entries_and_index_on_same_queue(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        stop = InterruptedError("inert whole-bank retirement Stop")
        victim = before[1][0]
        with patch.object(victim.store, "discard_ephemeral", side_effect=stop):
            with self.assertRaises(InterruptedError) as caught: D.retire_persistent_prefixes(self.brain, erase=True)
        self.assertIs(caught.exception, stop)
        self.assertNotIn(D._SLOT, self.brain.__dict__)
        self.assertEqual((len(bank.entries), bank.busy), (31, 0))
        self.assertIs(self.brain._exact_prefix_retirements[0], victim)
        self.assertIs(self.brain._exact_prefix_retirements[1], bank)
        self.assertFalse(bank.lease.released)
        self.assertTrue(all(path.exists() for path in before[2]))
        B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        self.assertFalse(self.brain._exact_prefix_retirements)
        self.assertIsNone(bank.lease)
        self.assertTrue(all(not path.exists() for path in before[2]))

    def test_disk_custody_allocation_oom_precedes_any_store_or_lease_issue(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        store = importlib.import_module(B.PACKAGE + ".ultra_state_store").UltraStateStore
        with patch.object(D, "_DiskEntry", side_effect=MemoryError("inert custody allocation refusal")), \
                patch.object(store, "create_ephemeral", wraps=store.create_ephemeral) as issued:
            self.assertFalse(self.write_metadata(40)[1])
            issued.assert_not_called()
        self.assert_held_bank(bank, before)

    def test_index_lease_stop_queues_original_bank_lease_without_second_release(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        lease = bank.lease
        stop = InterruptedError("inert index lease release Stop")
        with patch.object(lease, "release", side_effect=stop) as release:
            with self.assertRaises(InterruptedError) as caught: D.retire_persistent_prefixes(self.brain, erase=True)
            self.assertEqual(release.call_count, 1)
        self.assertIs(caught.exception, stop)
        self.assertIs(bank.lease, lease)
        self.assertFalse(lease.released)
        self.assertIs(self.brain._exact_prefix_retirements[0], bank)
        self.assertFalse(bank.entries)
        self.assertTrue(all(not path.exists() for path in before[2]))
        B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        self.assertTrue(lease.released)
        self.assertIsNone(bank.lease)
        self.assertFalse(self.brain._exact_prefix_retirements)

    def test_refused_index_ack_has_no_same_unwind_retry(self):
        bank = self.full_bank()
        lease = bank.lease
        refusal = OSError("inert index lease acknowledgement was lost")
        with patch.object(lease, "release", side_effect=refusal) as release:
            D.retire_persistent_prefixes(self.brain, erase=True)
            self.assertEqual(release.call_count, 1)
        self.assertIs(bank.lease, lease)
        self.assertFalse(lease.released)
        self.assertEqual(self.brain._exact_prefix_retirements, [bank])
        B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        self.assertTrue(lease.released)
        self.assertIsNone(bank.lease)
        self.assertFalse(self.brain._exact_prefix_retirements)

    def test_original_stop_survives_different_staged_cleanup_stop_with_owned_queue(self):
        bank = self.full_bank(); before = self.held_bank(bank)
        original_stop = InterruptedError("inert original publication Stop")
        cleanup_stop = InterruptedError("different inert staged cleanup Stop")
        store = importlib.import_module(B.PACKAGE + ".ultra_state_store").UltraStateStore
        original_discard = store.discard_ephemeral
        def blocked(_owner, _key, *, erase=False): raise original_stop
        def cleanup(actual):
            if actual.root not in before[2]: raise cleanup_stop
            return original_discard(actual)
        with patch.object(D.LivePrefixBank, "retire_entry", blocked), patch.object(store, "discard_ephemeral", cleanup):
            with self.assertRaises(InterruptedError) as caught: self.write_metadata(40)
        self.assertIs(caught.exception, original_stop)
        self.assertIs(original_stop.cleanup_error, cleanup_stop)
        self.assertIs(original_stop.cleanup_retirement_owner, self.brain)
        self.assert_held_bank(bank, before)
        staged = self.brain._exact_prefix_retirements[0]
        self.assertNotIn(staged, bank.entries.values())
        root = staged.store.root
        self.assertTrue(root.exists())
        self.assertTrue(all(not lease.released for lease in staged.store._spill_leases.values()))
        B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        self.assertFalse(root.exists())
        self.assertFalse(self.brain._exact_prefix_retirements)

    def signed_bank(self, *, populate=None):
        # Use the existing issued metadata checkpoint + private pipe/HMAC
        # fixture, not a supplied binding or a mocked source/eligibility gate.
        from . import test_persistent_cache_auth as A
        helper = A.PersistentAuthenticationCases(); helper.setUp(); self.addCleanup(helper.doCleanups)
        self.decoder = AnchoredRawOwner(self.pager)
        self.decoder.clock = self.decoder.blocks[0].clock = self.clock
        source = self.brain
        self.brain = A.BrainMetadata(helper.owner); self.brain.__dict__.update(source.__dict__)
        self.brain.brain_id, self.brain.decoder = helper.owner, self.decoder
        self.brain.engine_path = self.brain._live_paging_cache_directory.parent / "signed-capacity-engine"
        (self.brain.engine_path / "state").mkdir(parents=True)
        for name in ("checkpoint_cache_anchor", "persistent_cache_auth", "authenticated_prefix_index"):
            module = importlib.import_module(U.PACKAGE + "." + name)
            sys.modules[B.PACKAGE + "." + name] = module
            setattr(sys.modules[B.PACKAGE], name, module)
        auth = importlib.import_module(B.PACKAGE + ".persistent_cache_auth")
        anchor = importlib.import_module(B.PACKAGE + ".checkpoint_cache_anchor")
        bank = self.full_bank() if populate is None else populate()
        worker = A.WorkerMetadata(); worker.brains[helper.owner] = self.brain
        self.assertTrue(anchor.note_verified_checkpoint_load(self.brain))
        self.assertTrue(auth.register_cache_auth_worker(worker, helper.capture()))
        self.assertTrue(auth.bind_cache_auth_brain(worker, self.brain))
        self.addCleanup(anchor.retire_checkpoint_anchor, self.brain)
        # The actual signer registration is weakly bound to this worker.
        return bank, worker

    def test_publication_exception_keeps_old_bank_but_benign_false_keeps_live_fallback(self):
        bank, _worker = self.signed_bank(); before = self.held_bank(bank)
        label = "authenticated prefix publication metadata"
        original_ram = self.policy.reserve_ram
        def refused(size, purpose):
            if purpose == label:
                self.policy.admissions.append(purpose)
                raise MemoryError("inert authenticated publication allocation failure")
            return original_ram(size, purpose)
        with patch.object(self.policy, "reserve_ram", refused): self.assertFalse(self.write_metadata(40)[1])
        self.assertIn(label, self.policy.admissions)
        self.assert_held_bank(bank, before)
        self.policy.reject = label
        try: key, success = self.write_metadata(41)
        finally: self.policy.reject = None
        self.assertTrue(success)
        self.assertEqual(tuple(bank.entries), before[0][1:] + (key,))
        self.assertEqual((len(bank.entries), bank.busy), (32, 0))
        self.assertFalse(bank.entries[key].persisted)
        self.assertFalse((bank.entries[key].store.root / "AUTH.json").exists())
        window = self.window.clone(); window[0, 0] += 42 * 1000
        def read(ops):
            borrowed = D.get_pure_record(ops, *key)
            self.assertIsNotNone(borrowed)
            with borrowed as record: self.assertEqual(record["byteOnlyMetadata"].materialize(), b"41")
        self.metadata(window, read)

    def test_authenticated_reopen_stages_before_eviction_and_keeps_failed_custody(self):
        bank, _worker = self.signed_bank()
        key, saved = self.write_metadata(40)
        self.assertTrue(saved)
        self.assertTrue(bank.entries[key].persisted)
        root = bank.entries[key].store.root
        self.assertEqual(bank.retire_entry(key), 1)
        self.assertTrue(root.is_dir())
        self.assertTrue(self.write_metadata(41)[1])
        before = self.held_bank(bank)
        self.assertEqual(len(bank.entries), 32)
        signed = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
        window = self.window.clone(); window[0, 0] += 41 * 1000
        def reopen(ops):
            return D.get_pure_record(ops, *key)
        # Quota/authority loss is not emulated: the normal signer and actual
        # Store open, proof and load run; inject only downstream allocations.
        with patch.object(D, "_DiskEntry", side_effect=MemoryError("return owner allocation")), \
                patch.object(signed, "open_index", wraps=signed.open_index) as issued:
            self.assertIsNone(self.metadata(window, reopen))
            issued.assert_not_called()
        self.assert_held_bank(bank, before)
        with patch.object(D, "RecordRead", side_effect=MemoryError("borrow allocation")), \
                patch.object(signed, "open_index", wraps=signed.open_index) as issued:
            self.assertIsNone(self.metadata(window, reopen))
            issued.assert_called_once()
        self.assert_held_bank(bank, before)
        self.assertTrue(root.is_dir())  # Failed read never erases the signed cut.
        stop = InterruptedError("inert Stop before read replacement eviction")
        cleanup = InterruptedError("inert staged reader close lost acknowledgement")
        original_open, original_close = signed.open_index, D._DiskEntry.close
        readers = []
        def opened(*args):
            result = original_open(*args)
            self.assertIsNotNone(result)
            readers.append(result[0])
            return result
        def retire_entry(owner, _key, *, erase=False):
            self.assertIs(owner, bank)
            self.assertEqual((len(bank.entries), bank.busy, erase), (33, 1, False))
            raise stop
        def close(entry):
            if readers and entry.store is readers[-1]: raise cleanup
            return original_close(entry)
        with patch.object(signed, "open_index", opened), patch.object(D.LivePrefixBank, "retire_entry", retire_entry), \
                patch.object(D._DiskEntry, "close", close):
            with self.assertRaises(InterruptedError) as caught: self.metadata(window, reopen)
        self.assertIs(caught.exception, stop)
        self.assertIs(stop.cleanup_error, cleanup)
        self.assertIs(stop.cleanup_retirement_owner, self.brain)
        self.assert_held_bank(bank, before)
        queued, = self.brain._exact_prefix_retirements
        self.assertIs(queued.store, readers[-1])
        self.assertTrue(queued.persisted)
        B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        self.assertFalse(self.brain._exact_prefix_retirements)
        self.assertTrue(root.is_dir())
        # Original request lifetime must cover consumption of the borrow.
        def consume(ops):
            read = reopen(ops)
            self.assertIsNotNone(read)
            with read as record:
                self.assertEqual(record["byteOnlyMetadata"].materialize(), b"40")
        self.metadata(window, consume)
        self.assertEqual(tuple(bank.entries), before[0][1:] + (key,))
        self.assertEqual((len(bank.entries), bank.busy), (32, 0))

    def test_reopened_record_is_not_returned_if_retirement_revokes_its_epoch(self):
        bank, _worker = self.signed_bank()
        key, saved = self.write_metadata(40)
        self.assertTrue(saved and bank.entries[key].persisted)
        root = bank.entries[key].store.root
        self.assertEqual(bank.retire_entry(key), 1)
        self.assertTrue(self.write_metadata(41)[1])
        old_order = tuple(bank.entries)
        original = D.LivePrefixBank.retire_entry
        auth = importlib.import_module(B.PACKAGE + ".persistent_cache_auth")
        def retire_and_revoke(owner, victim, *, erase=False):
            result = original(owner, victim, erase=erase)
            if victim == old_order[0]: self.assertTrue(auth.revoke_persistent_cache(self.brain))
            return result
        window = self.window.clone(); window[0, 0] += 41 * 1000
        with patch.object(D.LivePrefixBank, "retire_entry", retire_and_revoke):
            self.assertIsNone(self.metadata(window, lambda ops: D.get_pure_record(ops, *key)))
        self.assertEqual(tuple(bank.entries), old_order[1:])
        self.assertEqual(bank.busy, 0)
        self.assertTrue(root.is_dir())  # Revocation isn't an unauthorized file erase.


class DurablePrefixLadderLookupCases(unittest.TestCase):
    """Actual record selection, Store decode and signer; no neural forward."""
    setUp = DurablePurePrefixCases.setUp
    tearDown = DurablePurePrefixCases.tearDown
    metadata = DurablePrefixCapacityCases.metadata
    signed_bank = DurablePrefixCapacityCases.signed_bank

    def window_at(self, length): return torch.arange(length, dtype=torch.long).reshape(1, -1)

    def keys(self, ops):
        group = D._group(ops)
        return {cut: (group, cut, digest) for cut, digest in D._prefixes(ops)}

    def save(self, window, cut, *, other_group=False, saved_workspace=False):
        model = importlib.import_module(B.PACKAGE + ".model")
        Cache = model._DecoderInferenceCache
        def write(ops):
            group, _cut, digest = self.keys(ops)[cut]
            if other_group: group = D._sha(("other ladder coordinates", group))
            # Pure tiny tensor data exercise the normal Store payload codec;
            # the restored cache is never passed to a neural forward.
            hidden = torch.tensor([[float(cut), -.875]])
            workspace = []
            if saved_workspace:
                paging = importlib.import_module(B.PACKAGE + ".working_attention_paging")
                saved = paging.SavedActivityTensor(ops.pager, hidden)
                second = (paging.SavedActivityTensor(ops.pager, hidden + 1)
                    if saved_workspace == 2 else None)
                workspace.append(model._WorkspaceInferenceChunk(saved, second, None))
            cache = Cache(cut, ops.source[0], workspace, [], hidden, None, None)
            compute_ns = 1_000_000_000_000
            entry = SimpleNamespace(fork=SimpleNamespace(cache=cache), compute_ns=compute_ns)
            try:
                body = D._payload(entry, ops, group, digest)
                self.assertTrue(D.put_pure_record(ops, group, cut, digest, body, compute_ns=compute_ns,
                    setup_ns=0, validate_source=ops.unchanged))
            finally: cache.close()
            return group, cut, digest
        return self.metadata(window, write)

    def restore(self, window, *, cut):
        result = self.metadata(window, D.restore_persistent_prefix)
        self.assertIsNotNone(result)
        cache, _cost = result; self.caches.append(cache)
        self.assertEqual(cache.length, cut)
        self.assertTrue(torch.equal(cache.hidden_sum, torch.tensor([[float(cut), -.875]])))
        self.assertEqual((self.decoder.embedding_calls, self.decoder.expert_calls, self.decoder.readout_calls), (0, 0, 0))

    def empty_signed_bank(self):
        return self.signed_bank(populate=lambda: self.metadata(self.window, lambda ops: D._bank(ops, create=True)))

    def test_unrelated_live_longer_keys_do_not_hide_the_exact_ladder_cut(self):
        window = self.window_at(40)
        self.save(window, 32)
        other = window.clone(); other[:, 32:] += 100
        self.save(other, 36)
        self.save(window, 40, other_group=True)
        self.assertTrue(D.may_have_pure_records(self.brain, 40))  # Old hint is deliberately broad.
        self.restore(window, cut=32)
        self.save(window, 36)
        self.restore(window, cut=36)

    def test_all_live_ladder_keeps_original_no_directory_probe(self):
        window = self.window_at(8)
        self.save(window, 4)
        self.save(window, 8)
        with patch.object(D, "_prefix_index_hint_root", side_effect=AssertionError("live exact cuts are already held")):
            self.restore(window, cut=8)

    def test_unreadable_longer_hint_keeps_signed_shorter_cut_but_stop_propagates(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        held = self.save(window, 4)
        self.assertTrue(bank.entries[held].persisted)
        longer = self.metadata(window, lambda ops: self.keys(ops)[8])
        index = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
        bad_leaf = D._prefix_index_hint_root(self.brain) / index._leaf_name(longer)
        original, probes = Path.lstat, []
        failure = PermissionError("unreadable disk hint")

        def unreadable(path, *args, **kwargs):
            if path == bad_leaf:
                probes.append(path)
                raise failure
            return original(path, *args, **kwargs)

        with patch.object(Path, "lstat", unreadable):
            self.restore(window, cut=4)
            self.assertEqual(probes, [bad_leaf])
            failure = InterruptedError("original lookup Stop")
            with self.assertRaises(InterruptedError) as caught:
                self.metadata(window, D.restore_persistent_prefix)
            self.assertIs(caught.exception, failure)

    def test_late_tensor_scratch_release_revocation_cannot_return_the_restored_cut(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        key = self.save(window, 8, saved_workspace=True)
        entry = bank.entries[key]
        self.assertTrue(entry.persisted)
        root = entry.store.root
        auth = importlib.import_module(B.PACKAGE + ".persistent_cache_auth")
        original, attempts = self.policy.reserve_ram, []
        def reserve(size, label):
            lease = original(size, label)
            if label == "durable pure prefix tensor restore":
                release = lease.release
                def release_and_revoke():
                    release()
                    if not attempts:
                        self.assertTrue(auth.revoke_persistent_cache(self.brain))
                        attempts.append((lease, bank.busy))
                lease.release = release_and_revoke
            return lease
        with patch.object(self.policy, "reserve_ram", reserve):
            result = self.metadata(window, D.restore_persistent_prefix)
        if result is not None: self.caches.append(result[0])  # Retire old failing behavior too.
        self.assertEqual(len(attempts), 1)
        self.assertIsNone(result)
        self.assertEqual(attempts[0][1], 1)
        self.assertEqual(bank.busy, 0)
        self.assertTrue(root.is_dir())  # Authentication failure is not erase permission.
        self.assertEqual((self.decoder.embedding_calls, self.decoder.expert_calls, self.decoder.readout_calls), (0, 0, 0))

    def test_deferred_reclaim_revokes_a_signed_cut_only_after_its_read_borrow(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        entry = bank.entries[self.save(window, 8, saved_workspace=True)]
        self.assertTrue(entry.persisted)
        root = entry.store.root
        auth = importlib.import_module(B.PACKAGE + ".persistent_cache_auth")
        finish, release = D._Decode.finish, bank.lease.release
        boundaries = []

        def schedule(decoded):
            finish(decoded)
            boundaries.append(("decoded", bank.busy))
            self.assertFalse(B.P.reclaim_optional_prefixes(self.policy))
            self.assertTrue(B.P._REQUEST.get().reclaim_requested)

        def revoke():
            boundaries.append(("retire", bank.busy))
            self.assertTrue(auth.revoke_persistent_cache(self.brain))
            release()

        def read(ops):
            scope = B.P._REQUEST.get()
            with patch.object(B.P, "_ops", return_value=(scope, ops)):
                value = B.P.restore_exact_prefill(self.decoder, window, self.cue, ops.source[0])
            if value is not None:
                self.caches.append(value)
            return value, scope.hits

        with patch.object(D._Decode, "finish", schedule), patch.object(bank.lease, "release", revoke):
            self.assertEqual(self.metadata(window, read), (None, 0))
        self.assertEqual(boundaries, [("decoded", 1), ("retire", 0)])
        self.assertTrue(root.is_dir())  # Revocation grants no erase authority.

    def test_restore_stop_keeps_failed_page_and_returns_the_signed_read_borrow(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        key = self.save(window, 8, saved_workspace=True)
        entry = bank.entries[key]
        root = entry.store.root
        stop = InterruptedError("restore Stop after the first saved workspace field")
        release_error = OSError("saved page retirement is temporarily refused")
        reserve, release, borrow = self.policy.reserve_ram, self.pager.release_page, D.get_pure_record
        attempts, retained, reads = [], [], []

        def stop_later(size, label):
            if label == "durable pure prefix tensor restore":
                attempts.append(size)
                if len(attempts) == 2: raise stop
            return reserve(size, label)

        def fail_once(identifier):
            if not retained:
                page = self.pager._pages[identifier]
                retained.append((identifier, page.path))
                raise release_error
            return release(identifier)

        def observe(*args):
            read = borrow(*args)
            reads.append(read)
            return read

        try:
            with patch.object(self.policy, "reserve_ram", stop_later), patch.object(self.pager, "release_page", fail_once), \
                    patch.object(D, "get_pure_record", observe), self.assertRaises(InterruptedError) as raised:
                self.metadata(window, D.restore_persistent_prefix)
            self.assertIs(raised.exception, stop)
            self.assertIs(raised.exception.cleanup_error, release_error)
            self.assertEqual(bank.busy, 0)
            self.assertIsNone(reads[0].bank)
            self.assertIs(bank.entries[key], entry)
            self.assertTrue(root.is_dir())
            identifier, path = retained[0]
            self.assertIn(identifier, self.pager._pages)
            self.assertTrue(path.is_file())
            B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
            self.assertNotIn(identifier, self.pager._pages)
            self.assertFalse(path.exists())
            self.assertFalse(self.brain.__dict__.get("_exact_prefix_retirements"))
        finally:
            for read in reads:
                if read is not None: read.close()

    def test_restore_stop_does_not_pin_independent_page_or_tensor_owners(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        key = self.save(window, 8, saved_workspace=2)
        entry = bank.entries[key]
        root = entry.store.root
        initial = set(self.pager._pages)
        stop = InterruptedError("restore Stop after two independent saved workspace fields")
        refusal = OSError("last saved field retirement refused once")
        reserve, release = self.policy.reserve_ram, self.pager.release_page
        attempts, issued, released = [], [], []

        def stop_after_two(size, label):
            if label == "durable pure prefix tensor restore" and len(issued) == 2:
                raise stop
            lease = reserve(size, label)
            if label == "durable pure prefix tensor restore": issued.append(lease)
            return lease

        def close_page(identifier):
            attempts.append(identifier)
            if len(attempts) == 1: raise refusal
            result = release(identifier)
            released.append(identifier)
            return result

        with patch.object(self.policy, "reserve_ram", stop_after_two), patch.object(self.pager, "release_page", close_page), \
                self.assertRaises(InterruptedError) as raised:
            self.metadata(window, D.restore_persistent_prefix)
        self.assertIs(raised.exception, stop)
        self.assertIs(raised.exception.cleanup_error, refusal)
        self.assertEqual((len(attempts), len(released)), (2, 1))
        self.assertEqual(set(self.pager._pages) - initial, {attempts[0]})
        self.assertTrue(all(lease.released for lease in issued))
        self.assertEqual(bank.busy, 0)
        self.assertIs(bank.entries[key], entry)
        self.assertTrue(root.is_dir())
        self.assertEqual(len(self.brain._exact_prefix_retirements), 1)
        pending = self.brain._exact_prefix_retirements[0]
        self.assertIs(type(pending), D._Decode)
        self.assertEqual(len(pending.pages), 1)
        self.assertFalse(pending.owners)
        with patch.object(self.pager, "release_page", wraps=release) as retry:
            B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        retry.assert_called_once_with(attempts[0])
        self.assertEqual(set(self.pager._pages), initial)
        self.assertFalse(self.brain._exact_prefix_retirements)

    def test_transient_tensor_pressure_keeps_the_live_signed_entry_reusable(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        key = self.save(window, 8, saved_workspace=2)
        entry = bank.entries[key]
        store = entry.store
        auth = (store.root / "AUTH.json").read_bytes()
        initial = set(self.pager._pages)
        original, probes = self.policy.reserve_ram, []
        pressure = B.C.Pause("temporary signed tensor working set", {})

        def refuse_second(size, label):
            if label == "durable pure prefix tensor restore":
                probes.append(size)
                if len(probes) == 2: raise pressure
            return original(size, label)

        with patch.object(self.policy, "reserve_ram", refuse_second):
            self.assertIsNone(self.metadata(window, D.restore_persistent_prefix))
        self.assertEqual(len(probes), 2)
        self.assertEqual(set(self.pager._pages), initial)
        self.assertEqual(bank.busy, 0)
        self.assertIs(bank.entries[key], entry)
        self.assertIs(entry.store, store)
        self.assertEqual((store.root / "AUTH.json").read_bytes(), auth)
        self.restore(window, cut=8)

    def test_longest_typed_pressure_reuses_one_shorter_held_signed_cut(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(12)
        smallest = self.save(window, 4)
        shorter = self.save(window, 8)
        longest = self.save(window, 12, saved_workspace=2)
        entries = dict(bank.entries)
        native_read, reserve = D.get_pure_record, self.policy.reserve_ram
        file_reserve = entries[longest].store.reserve
        pressure = B.C.Pause("temporary longest signed prefix ceiling", {})
        paths = [entry.store.root / "AUTH.json" for entry in entries.values()]
        auth = [path.read_bytes() for path in paths]
        for stage in ("file", "wrapped-file", "tensor", "both"):
            with self.subTest(stage=stage):
                attempts, tensor_grants = [], []
                initial_pages = set(self.pager._pages)
                def read(ops, group, cut, digest, **kwargs):
                    self.assertEqual(bank.busy, 0)  # Prior borrow has been closed.
                    self.assertEqual(set(self.pager._pages), initial_pages)
                    self.assertFalse(self.brain.__dict__.get("_exact_prefix_retirements"))
                    attempts.append((group, cut, digest))
                    return native_read(ops, group, cut, digest, **kwargs)
                def file_denial(size, label):
                    if stage in ("file", "wrapped-file") and label == "Ultra closed blob verification": raise pressure
                    return file_reserve(size, label)
                def tensor_denial(size, label):
                    if label == "durable pure prefix tensor restore":
                        tensor_grants.append(attempts[-1])
                        if stage == "tensor" and tensor_grants == [longest, longest]:
                            raise pressure  # One real saved field must be retired.
                        if stage == "both": raise pressure
                    return reserve(size, label)
                store = entries[longest].store
                loader = store.load
                def old_loader(pointer, *, lazy):
                    return loader(pointer, lazy=lazy)
                wrapper = patch.object(store, "load", old_loader) if stage == "wrapped-file" else nullcontext()
                with wrapper, patch.object(D, "get_pure_record", read), patch.object(self.policy, "reserve_ram", tensor_denial), \
                        patch.object(entries[longest].store, "reserve", file_denial):
                    if stage == "both":
                        self.assertIsNone(self.metadata(window, D.restore_persistent_prefix))
                    else:
                        self.restore(window, cut=8)
                self.assertEqual(attempts, [longest, shorter])
                self.assertNotIn(smallest, attempts)
                self.assertEqual(bank.busy, 0)
                self.assertEqual(set(bank.entries), set(entries))
                self.assertTrue(all(bank.entries[key] is entry for key, entry in entries.items()))
                self.assertEqual([path.read_bytes() for path in paths], auth)

    def test_longest_integrity_failure_or_stop_never_retries_a_shorter_cut(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        shorter = self.save(window, 4)
        longest = self.save(window, 8)
        store = bank.entries[longest].store
        original, reserve = D.get_pure_record, store.reserve
        steps = []
        def read(ops, group, cut, digest, **kwargs):
            steps.append((group, cut, digest))
            return original(ops, group, cut, digest, **kwargs)
        for failure in (InterruptedError("exact original signed Stop"), ValueError("invalid signed record fixture")):
            steps.clear()
            def refuse(size, label):
                if label == "Ultra closed blob verification": raise failure
                return reserve(size, label)
            with patch.object(D, "get_pure_record", read), patch.object(store, "reserve", refuse):
                if isinstance(failure, InterruptedError):
                    with self.assertRaises(InterruptedError) as stopped:
                        self.metadata(window, D.restore_persistent_prefix)
                    self.assertIs(stopped.exception, failure)
                else:
                    self.assertIsNone(self.metadata(window, D.restore_persistent_prefix))
            self.assertEqual(steps, [longest])
            self.assertIn(shorter, bank.entries)
            self.assertEqual(bank.busy, 0)

    def test_longest_pressure_does_not_retry_past_reclaim_or_with_a_cold_shorter_cut(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        shorter = self.save(window, 4)
        longest = self.save(window, 8)
        old = bank.entries[longest]
        reserve = old.store.reserve
        calls = []
        original = D.get_pure_record
        pressure = B.C.Pause("typed pause with independently queued reclaim", {})
        def read(ops, group, cut, digest, **kwargs):
            calls.append((group, cut, digest))
            return original(ops, group, cut, digest, **kwargs)
        def refuse(size, label):
            if label == "Ultra closed blob verification":
                self.assertFalse(B.P.reclaim_optional_prefixes(self.policy))
                raise pressure
            return reserve(size, label)
        with patch.object(D, "get_pure_record", read), patch.object(old.store, "reserve", refuse):
            self.assertIsNone(self.metadata(window, D.restore_persistent_prefix))
        self.assertEqual(calls, [longest])
        self.assertEqual(bank.busy, 0)
        self.assertTrue(bank.revoked)

        # Both exact signed files still exist, but only the longer one is
        # held. Typed pressure must not start any cold lookup of the shorter.
        self.restore(window, cut=8)
        bank = self.brain.__dict__[D._SLOT]
        self.assertNotIn(shorter, bank.entries)
        store = bank.entries[longest].store
        reserve = store.reserve
        def without_reclaim(size, label):
            if label == "Ultra closed blob verification": raise pressure
            return reserve(size, label)
        calls.clear()
        with patch.object(D, "get_pure_record", read), patch.object(store, "reserve", without_reclaim):
            self.assertIsNone(self.metadata(window, D.restore_persistent_prefix))
        self.assertEqual(calls, [longest])
        self.assertNotIn(shorter, bank.entries)

    def test_longest_pressure_does_not_retry_while_tensor_retirement_is_pending(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(8)
        shorter = self.save(window, 4)
        longest = self.save(window, 8, saved_workspace=2)
        reserve, original = self.policy.reserve_ram, D.get_pure_record
        attempts, leases, release_attempts = [], [], []
        pressure = B.C.Pause("temporary largest cut admission refusal", {})
        cleanup = OSError("pending tensor release acknowledgment")
        def read(ops, group, cut, digest, **kwargs):
            attempts.append((group, cut, digest))
            return original(ops, group, cut, digest, **kwargs)
        def refuse(size, label):
            if label == "durable pure prefix tensor restore" and leases:
                raise pressure
            lease = reserve(size, label)
            if label == "durable pure prefix tensor restore":
                leases.append(lease)
                release = lease.release
                def once():
                    release_attempts.append(lease)
                    if len(release_attempts) == 1: raise cleanup
                    return release()
                lease.release = once
            return lease
        with patch.object(D, "get_pure_record", read), patch.object(self.policy, "reserve_ram", refuse):
            self.assertIsNone(self.metadata(window, D.restore_persistent_prefix))
        self.assertEqual(attempts, [longest])
        self.assertIn(shorter, bank.entries)
        self.assertEqual(bank.busy, 0)
        self.assertEqual(release_attempts, leases)
        self.assertTrue(self.brain._exact_prefix_retirements)
        self.assertFalse(leases[0].released)
        B.P.retire_exact_prefixes(self.brain, persistent=False, code_metadata=False)
        self.assertTrue(leases[0].released)
        self.assertFalse(self.brain._exact_prefix_retirements)

    def test_known_key_borrow_reopens_signed_store_without_listing_index(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(40)
        key = self.save(window, 40)
        root = bank.entries[key].store.root
        self.assertTrue(bank.entries[key].persisted)
        D.retire_persistent_prefixes(self.brain)
        self.assertNotIn(D._SLOT, self.brain.__dict__)
        def consume(ops):
            read = D.get_pure_record(ops, *key)
            self.assertIsNotNone(read)
            with read as record:
                kind, data = record["hiddenSum"]
                self.assertEqual(kind, "tensor")
                self.assertEqual(data["data"].materialize(), torch.tensor([[40., -.875]]).numpy().tobytes())
        before = self.policy.admissions.count("authenticated prefix adoption metadata")
        original_iterdir = Path.iterdir
        def no_index_listing(path):
            self.assertNotEqual(path, root.parent, "known key must not scan index names")
            return original_iterdir(path)
        with patch.object(Path, "iterdir", no_index_listing):
            self.metadata(window, consume)
            self.metadata(window, consume)
        new_bank = self.brain.__dict__[D._SLOT]
        self.assertEqual(self.policy.admissions.count("authenticated prefix adoption metadata") - before, 1)
        self.assertEqual(new_bank.entries[key].store.root, root)
        self.assertEqual(new_bank.busy, 0)

    def test_signed_read_spans_fit_the_unchanged_metadata_budget_on_live_and_cold_reads(self):
        _bank, _worker = self.empty_signed_bank()
        for case, (size, expected_span) in enumerate(((64 << 10, 8192), (4 << 20, 32768), (16 << 20, 131072))):
            with self.subTest(size=size):
                window = self.window_at(8) + case * 64
                data = bytes(range(256)) * (size // 256)
                expected = hashlib.sha256(data).digest()

                def write(ops):
                    group, cut, digest = self.keys(ops)[8]
                    self.assertTrue(D.put_pure_record(ops, group, cut, digest, {"leaf": data},
                        compute_ns=1_000_000_000_000, setup_ns=0, validate_source=ops.unchanged))
                    return group, cut, digest

                key = self.metadata(window, write)
                entry = self.brain.__dict__[D._SLOT].entries[key]
                self.assertTrue(entry.persisted)
                pointer, root, owned = entry.pointer, entry.store.root, entry.store
                auth_bytes = (root / "AUTH.json").read_bytes()
                manifest_bytes = (root / pointer.generation / "manifest.json").read_bytes()

                def consume(ops, *, late_change=False):
                    read = D.get_pure_record(ops, *key)
                    self.assertIsNotNone(read)
                    store = read.disk.store
                    self.assertEqual(store.chunk_bytes, expected_span)
                    self.assertEqual(store.metadata_budget_bytes, 32768)
                    self.assertLessEqual(len(manifest_bytes) + 192 * ((size + expected_span - 1) // expected_span), 32768)
                    def check_blob():
                        with read as record:
                            blob = record["leaf"]
                            digest = hashlib.sha256()
                            for page in blob.iter_chunks():
                                self.assertLessEqual(len(page), expected_span)
                                digest.update(page)
                            self.assertEqual(digest.digest(), expected)
                            if late_change: store.chunk_bytes *= 2
                    if late_change:
                        try:
                            with self.assertRaisesRegex(ValueError, "signed derived epoch/source changed"):
                                check_blob()
                        finally:
                            store.chunk_bytes = expected_span
                    else: check_blob()
                    self.assertEqual(ops.brain.__dict__[D._SLOT].busy, 0)
                    return store

                self.assertIs(self.metadata(window, consume), owned)
                D.retire_persistent_prefixes(self.brain)
                if size == 4 << 20:
                    signed = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
                    attach = signed._attach_custody
                    def drift(ops, store, guard):
                        attach(ops, store, guard)
                        store.chunk_bytes *= 2
                    with patch.object(signed, "_attach_custody", drift):
                        self.assertIsNone(self.metadata(window, lambda ops: D.get_pure_record(ops, *key)))
                self.assertIsNot(self.metadata(window, consume), owned)
                if size == 4 << 20:
                    self.metadata(window, lambda ops: consume(ops, late_change=True))
                    new_bank = self.brain.__dict__[D._SLOT]
                    current = new_bank.entries[key]
                    store = current.store
                    reserve = store.reserve
                    pressure = B.C.Pause("temporary signed verification buffer capacity", {})

                    def refuse(amount, purpose):
                        if purpose == "Ultra closed blob verification": raise pressure
                        return reserve(amount, purpose)

                    with patch.object(store, "reserve", refuse):
                        self.assertIsNone(self.metadata(window, lambda ops: D.get_pure_record(ops, *key)))
                    self.assertIs(new_bank.entries[key], current)
                    self.assertIs(current.store, store)
                    self.assertEqual(new_bank.busy, 0)
                    self.assertIs(self.metadata(window, consume), store)

                    def change_configuration_after_grant(amount, purpose):
                        lease = reserve(amount, purpose)
                        if purpose == "Ultra closed blob verification": store.chunk_bytes = 8192
                        return lease

                    with patch.object(store, "reserve", change_configuration_after_grant), \
                            patch.object(store, "_verify_blob", wraps=store._verify_blob) as verify:
                        self.assertIsNone(self.metadata(window, lambda ops: D.get_pure_record(ops, *key)))
                    verify.assert_not_called()
                    self.assertEqual(new_bank.busy, 0)
                    self.assertIsNot(self.metadata(window, consume), store)
                self.assertEqual((root / "AUTH.json").read_bytes(), auth_bytes)
                self.assertEqual((root / pointer.generation / "manifest.json").read_bytes(), manifest_bytes)

    def test_known_key_miss_never_borrows_a_decoy_or_masks_metadata_stop(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(40)
        own = self.save(window, 40)
        signed = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
        other = own[0], own[1], D._sha(("unrelated cut", own[2]))
        own_leaf = bank.entries[own].store.root
        decoy = own_leaf.parent / signed._leaf_name(other)
        probe = lambda ops: D.get_pure_record(ops, *other)
        with patch.object(Path, "iterdir", side_effect=AssertionError("known miss must not scan index names")), \
                patch.object(D, "persistent_cache_binding", side_effect=AssertionError("absent exact key cannot borrow")):
            self.assertIsNone(self.metadata(window, probe))
            decoy.symlink_to(own_leaf, target_is_directory=True)
            self.assertIsNone(self.metadata(window, probe))
            stop = InterruptedError("exact borrow metadata Stop")
            original = Path.lstat
            def stop_leaf(path, *args, **kwargs):
                if path == decoy: raise stop
                return original(path, *args, **kwargs)
            with patch.object(Path, "lstat", stop_leaf), self.assertRaises(InterruptedError) as caught:
                self.metadata(window, probe)
            self.assertIs(caught.exception, stop)
        self.assertTrue(decoy.is_symlink())
        self.assertEqual((tuple(bank.entries), bank.busy), ((own,), 0))

    def test_signed_reopen_chooses_exact_shorter_name_without_opening_unrelated_longer(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(40)
        shorter = self.save(window, 32)
        other = window.clone(); other[:, 32:] += 100
        longer = self.save(other, 40)
        roots = tuple(bank.entries[key].store.root for key in (shorter, longer))
        for key in (shorter, longer):
            self.assertTrue(bank.entries[key].persisted)
            self.assertEqual(bank.retire_entry(key), 1)
        self.assertTrue(all(root.is_dir() for root in roots))
        self.assertFalse(bank.entries)
        before = self.policy.admissions.count("authenticated prefix adoption metadata")
        self.restore(window, cut=32)
        self.assertEqual(self.policy.admissions.count("authenticated prefix adoption metadata") - before, 1)
        self.assertEqual(tuple(bank.entries), (shorter,))
        self.assertTrue(bank.entries[shorter].persisted)
        self.assertEqual(bank.entries[shorter].store.root, roots[0])
        self.assertTrue(roots[1].is_dir())

    def test_exact_leaf_symlink_and_regular_file_are_not_candidates(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(40)
        shorter = self.save(window, 32)
        signed = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
        path_at = lambda cut: self.metadata(window, lambda ops: signed._path(ops, self.keys(ops)[cut]))
        symlink, regular = path_at(36), path_at(40)
        symlink.symlink_to(bank.entries[shorter].store.root, target_is_directory=True)
        regular.write_bytes(b"not an authenticated directory")
        before = self.policy.admissions.count("authenticated prefix adoption metadata")
        self.restore(window, cut=32)
        self.assertEqual(self.policy.admissions.count("authenticated prefix adoption metadata"), before)
        self.assertTrue(symlink.is_symlink()); self.assertTrue(regular.is_file())

    def test_exact_name_still_needs_auth_and_ordinary_failure_does_not_reopen_shorter(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(40)
        shorter = self.save(window, 32)
        signed = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
        longer = self.metadata(window, lambda ops: signed._path(ops, self.keys(ops)[40]))
        longer.mkdir(); (longer / "AUTH.json").write_bytes(b"{}")
        before = self.policy.admissions.count("authenticated prefix adoption metadata")
        self.assertIsNone(self.metadata(window, D.restore_persistent_prefix))
        self.assertEqual(self.policy.admissions.count("authenticated prefix adoption metadata") - before, 1)
        self.assertEqual(tuple(bank.entries), (shorter,))
        self.assertEqual(bank.busy, 0)
        self.assertTrue(longer.is_dir())  # No ownership/deletion from a hint.

    def test_refused_exact_cut_skips_leaf_work_and_next_cut_still_decodes(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(40)
        self.save(window, 32)
        signed = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
        def refuse(ops):
            key = self.keys(ops)[40]
            self.assertFalse(D.put_pure_record(ops, *key, {"discard": b"slow"}, compute_ns=1,
                setup_ns=1, validate_source=ops.unchanged))
            return key, signed._path(ops, key)
        key, leaf = self.metadata(window, refuse)
        self.assertEqual(bank.refused, key)
        original = Path.lstat
        def lstat(path, *args, **kwargs):
            self.assertNotEqual(path, leaf, "refused cut should not probe its exact leaf")
            return original(path, *args, **kwargs)
        with patch.object(Path, "lstat", lstat): self.restore(window, cut=32)
        # A slower result for one prompt is not a verdict about unrelated
        # tokens on the same source and at the same completed chunk cut.
        other = window.clone(); other[:, 32:] += 100
        compatible = self.save(other, 40)
        self.assertEqual(compatible[:2], key[:2])
        self.assertNotEqual(compatible[2], key[2])
        self.assertTrue(bank.entries[compatible].persisted)
        self.assertEqual(bank.retire_entry(compatible), 1)
        self.restore(other, cut=40)  # Reopen the exact signed record from disk.

    def test_exact_leaf_discovery_stop_propagates_without_retiring_shorter_or_opening_store(self):
        bank, _worker = self.empty_signed_bank()
        window = self.window_at(40)
        shorter = self.save(window, 32)
        signed = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
        longer = self.metadata(window, lambda ops: signed._path(ops, self.keys(ops)[40]))
        actual_stop = InterruptedError("cache directory metadata Stop")
        original = Path.lstat
        def lstat(path, *args, **kwargs):
            if path == longer: raise actual_stop
            return original(path, *args, **kwargs)
        before = self.policy.admissions.count("authenticated prefix adoption metadata")
        hold = bank.entries[shorter]
        with patch.object(Path, "lstat", lstat), self.assertRaises(InterruptedError) as caught:
            self.metadata(window, D.restore_persistent_prefix)
        self.assertIs(caught.exception, actual_stop)
        self.assertEqual(self.policy.admissions.count("authenticated prefix adoption metadata"), before)
        self.assertEqual(tuple(bank.entries), (shorter,))
        self.assertIs(bank.entries[shorter], hold)
        self.assertEqual(bank.busy, 0)


class DurablePrefixSourceCases(unittest.TestCase):
    def test_shared_page_record_definitions_do_not_load_neural_runtime(self):
        root = Path(__file__).resolve().parents[2] / "engine"
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c",
            "import sys, types; package = types.ModuleType('omni_core'); "
            "package.__path__ = [sys.argv[1] + '/omni_core']; sys.modules['omni_core'] = package; "
            "from omni_core import working_page_records; "
            "assert 'torch' not in sys.modules; "
            "assert not any(key.startswith('omni_core.ultra_') for key in sys.modules)", str(root)],
            capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_real_forward_has_source_coordinates_and_resumes_the_exact_existing_cut(self):
        root = Path(__file__).resolve().parents[2] / "engine/omni_core"
        source = (root / "model.py").read_text()
        self.assertIn("start = reused_prefix.length if reused_prefix is not None", source)
        self.assertIn("prefix_coordinates=(window_start, exact_count,", source)
        self.assertIn("prefix_coordinates=original.prefix_coordinates", (root / "best_work_wave.py").read_text())
        self.assertIn("retire_exact_prefixes(self)", (root / "brain.py").read_text())
        cache = (root / "persistent_prefix_reuse.py").read_text()
        self.assertNotIn("current_pointer(", cache)
        self.assertNotIn("_apply_experts(", cache)
        self.assertNotIn(".commit_generation_result(", cache)

    def test_interrupted_erase_keeps_same_custody_and_stops_before_later_leaf(self):
        from tempfile import TemporaryDirectory
        from . import test_persistent_cache_auth  # Actual private helper import path only.
        signed = importlib.import_module(B.PACKAGE + ".authenticated_prefix_index")
        with TemporaryDirectory(prefix="pure-prefix-stop-fixture-") as directory:
            engine = Path(directory).resolve() / "engine"
            root = engine / "state" / "pure-prefix-cache"; root.mkdir(parents=True)
            first = root / ("p-1-" + "a" * 64); first.mkdir()
            second = root / ("p-2-" + "b" * 64); second.mkdir()
            brain = SimpleNamespace(engine_path=engine, resource_policy=object())
            calls = []
            class Handle:
                charged, stopped = True, True
                def discard_ephemeral(self):
                    calls.append("first")
                    if self.stopped: raise InterruptedError("actual cleanup stop")
                    self.charged = False
                def close(self): calls.append("closed")
            handle = Handle()
            def opened(_ops, name):
                if name == first.name: return handle
                calls.append("later-leaf"); return None
            with patch.object(Path, "iterdir", return_value=iter((first, second))), \
                    patch.object(signed, "open_cleanup_index", opened):
                with self.assertRaisesRegex(InterruptedError, "actual cleanup stop"):
                    D.erase_persistent_prefixes(brain)
            self.assertEqual(calls, ["first"]); self.assertTrue(handle.charged)
            self.assertEqual(len(brain._exact_prefix_retirements), 1)
            owner = brain._exact_prefix_retirements[0]
            self.assertIs(owner.handle, handle)
            handle.stopped = False; owner.close()
            self.assertFalse(handle.charged); self.assertIsNone(owner.handle)
            self.assertEqual(calls, ["first", "first", "closed"])


def enable_typed_persistence(case, package):
    disk = importlib.import_module(package + ".persistent_prefix_reuse")
    pause = importlib.import_module(package + ".offload").NeuralStateResourcePause
    case.brain.brain_id = "inert:typed-prefix-owner"
    case.brain.config = SimpleNamespace(disk_state_offload=True, device_resource_settings=None)
    case.brain._live_paging_cache_directory = Path(case.directory.name).resolve() / ("b" * 32)
    case.brain._live_paging_cache_directory.mkdir()
    def ram(size, label):
        case.assertLessEqual(size, 2 * 1024 * 1024)
        case.clock.advance(case.policy.costs.get(label, 0)); case.policy.admissions.append(label)
        if case.policy.reject and case.policy.reject in label: raise pause("inert typed RAM admission", {})
        lease = B.C.Lease(case.policy, size); case.policy.leases.append(lease); return lease
    class Spill:
        def bind_path(self, path): self.path = path
        def commit(self, _allocated=None, *, path, promised_bytes=None): self.path = path
        def release(self): pass
        def backing_closed(self): pass
    case.policy.reserve_ram, case.policy.reserve_spill = ram, lambda *_args: Spill()
    case.addCleanup(disk.retire_persistent_prefixes, case.brain)
    return disk


class StandardDurableFeatureCases(unittest.TestCase):
    cleanup_prefix = F.StandardFeatureBankCases.cleanup_prefix
    consume = F.StandardFeatureBankCases.consume
    def setUp(self):
        F.StandardFeatureBankCases.setUp(self)
        self.D = enable_typed_persistence(self, self.S.PACKAGE)
    def prepare(self, length, branch):
        frame = self.I.GenerationInvocation((name, node) for name, node in self.decoder.named_modules()
            if isinstance(node, self.I.GenerationMetadataOwner)); self.frames.append(frame)
        tokens = torch.tensor([[1, 3, 4, 5] * ((length + 3) // 4)], dtype=torch.long)[:, :length]
        with frame.activate(), torch.no_grad():
            frame.standard_best_pick_binding = self.G.StandardBestPickBinding(self.decoder, branch)
            activity = self.G.invocation_activity(self.decoder)
            activity.prepare(tokens, generated_length=length, window_start=0)
            request = self.R.NativeForwardRequest(self.decoder, tokens, None, None, use_cache=True, prefix_coordinates=(0, 0, None))
        self.requests.append(request); return request, activity
    def execute(self, request):
        unused, _activity = self.prepare(request.window.shape[1], "unused-owner")
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (request, unused)): request.run(lambda: False)
            self.assertIsNone(request.error)
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock):
            self.C.request_prefix_reuse(run)(self.brain)
    def test_durable_standard_prefix_replays_current_trial_then_computes_the_original_tail(self):
        reference, reference_activity = self.prepare(36, "reference"); reference.run(lambda: False)
        expected, expected_state = self.consume(reference, reference_activity)
        first, activity = self.prepare(32, "first"); self.execute(first); self.consume(first, activity)
        self.assertEqual(len(self.brain.__dict__[self.D._SLOT].entries), 1)
        current, activity = self.prepare(36, "current")
        before = self.decoder.embedding.calls
        self.execute(current)
        actual, state = self.consume(current, activity)
        self.assertEqual(self.decoder.embedding.calls - before, 1)
        self.assertEqual(activity.history.source_frontier, 36)
        self.assertTrue(torch.equal(expected, actual))
        for name in ("activity", "recentInput", "branches"): self.assertTrue(torch.equal(expected_state[name], state[name]))
    def test_standard_intermediate_cut_remains_pure_and_new_tail_runs_current_history(self):
        first, activity = self.prepare(64, "first"); self.execute(first); self.consume(first, activity)
        self.assertIn(32, {key[1] for key in self.brain.__dict__[self.D._SLOT].entries})
        current, activity = self.prepare(36, "current")
        reference, reference_activity = self.prepare(36, "reference"); reference.run(lambda: False)
        expected, expected_state = self.consume(reference, reference_activity)
        before = self.decoder.embedding.calls; self.execute(current)
        actual, state = self.consume(current, activity)
        self.assertEqual(self.decoder.embedding.calls - before, 1); self.assertEqual(activity.history.source_frontier, 36)
        self.assertTrue(torch.equal(expected, actual))
        for name in ("activity", "recentInput", "branches"): self.assertTrue(torch.equal(expected_state[name], state[name]))


class UltraDurableFeatureCases(unittest.TestCase):
    cleanup_prefix = F.UltraFeatureBankCases.cleanup_prefix
    consume = F.UltraFeatureBankCases.consume
    def setUp(self):
        F.UltraFeatureBankCases.setUp(self)
        self.D = enable_typed_persistence(self, self.U.PACKAGE)
    def prepare(self, length, branch):
        frame = self.Rfixture.frame(self.decoder); self.frames.append(frame)
        tokens = torch.tensor([[1, 3, 4, 5] * ((length + 3) // 4)], dtype=torch.long)[:, :length]
        with frame.activate(), torch.no_grad():
            activity = self.G.UltraGenerationActivity(self.decoder, invocation_id="typed:durable-source", branch_id=branch)
            frame.state_for(self.decoder)[self.G.ACTIVITY_FIELD] = activity
            activity.prepare(tokens, generated_length=length, window_start=0)
            request = self.Request(self.decoder, tokens, None, None, use_cache=True, prefix_coordinates=(0, 0, None))
        self.requests.append(request); return request, activity
    def execute(self, request):
        unused, _activity = self.prepare(request.window.shape[1], "unused-owner")
        def run(_brain):
            with self.C.native_prefix_wave(self.brain, (request, unused)): request.run(lambda: False)
            self.assertIsNone(request.error)
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("tiny-known-pure-test-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock):
            self.C.request_prefix_reuse(run)(self.brain)
    def test_durable_ultra_prefix_runs_every_current_cortical_step_with_exact_feedback_and_tail(self):
        reference, reference_activity = self.prepare(36, "reference"); reference.run(lambda: False)
        expected, expected_state, _frontier = self.consume(reference, reference_activity)
        first, activity = self.prepare(32, "first"); self.execute(first); self.consume(first, activity)
        self.assertEqual(len(self.brain.__dict__[self.D._SLOT].entries), 1)
        current, activity = self.prepare(36, "current")
        before = self.decoder.embedding.calls
        self.execute(current)
        actual, state, frontier = self.consume(current, activity)
        self.assertEqual(self.decoder.embedding.calls - before, 1); self.assertEqual(frontier, 36)
        self.assertTrue(torch.equal(expected, actual))
        for role in self.U.X.CORTICAL_ROLES:
            for name in expected_state[role]: self.assertTrue(torch.equal(expected_state[role][name], state[role][name]))
        self.assertIn(36, {key[1] for key in self.brain.__dict__[self.D._SLOT].entries})
    def test_ultra_intermediate_cut_inside_a_longer_prompt_keeps_current_cortical_authority(self):
        first, activity = self.prepare(64, "first"); self.execute(first); self.consume(first, activity)
        self.assertIn(32, {key[1] for key in self.brain.__dict__[self.D._SLOT].entries})
        current, activity = self.prepare(36, "current")
        reference, reference_activity = self.prepare(36, "reference"); reference.run(lambda: False)
        expected, expected_state, _frontier = self.consume(reference, reference_activity)
        before = self.decoder.embedding.calls; self.execute(current)
        actual, state, frontier = self.consume(current, activity)
        self.assertEqual(self.decoder.embedding.calls - before, 1); self.assertEqual(frontier, 36)
        self.assertTrue(torch.equal(expected, actual))
        for role in self.U.X.CORTICAL_ROLES:
            for name in expected_state[role]: self.assertTrue(torch.equal(expected_state[role][name], state[role][name]))
    def test_durable_feature_materialization_refusal_keeps_ordinary_current_trial(self):
        first, activity = self.prepare(32, "first"); self.execute(first); self.consume(first, activity)
        current, activity = self.prepare(36, "current")
        reference, reference_activity = self.prepare(36, "reference"); reference.run(lambda: False)
        expected, expected_state, _frontier = self.consume(reference, reference_activity)
        before = self.decoder.embedding.calls
        self.policy.reject = "pure prefix complete CPU feature materialization"
        try: self.execute(current)
        finally: self.policy.reject = None
        actual, state, frontier = self.consume(current, activity)
        self.assertEqual(self.decoder.embedding.calls - before, 9); self.assertEqual(frontier, 36)
        self.assertTrue(torch.equal(expected, actual))
        for role in self.U.X.CORTICAL_ROLES:
            for name in expected_state[role]: self.assertTrue(torch.equal(expected_state[role][name], state[role][name]))


if __name__ == "__main__": unittest.main()
