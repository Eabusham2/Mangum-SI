"""Tiny real MPS pure-prefix/typed-state components, never a full brain.

Synthetic host-clock fixtures exercise accepted cost decisions; they are not
hardware speed claims. GPU completion markers and all tensor arithmetic/byte
transfers still execute on the actual device under existing RCC custody.
"""
from __future__ import annotations

import ast
from contextlib import ExitStack, nullcontext
import gc
import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
import threading
from unittest.mock import patch

import torch

from . import test_standard_regional_mps as STANDARD
from . import test_ultra_device_activity as ULTRA
from . import test_prefix_feature_bank as FIX
from . import test_exact_prefix_reuse as RAW


def operators(module, paging, clock):
    E, W, B = FIX._operator_types(module, paging, clock)
    class Workspace(W):
        def _save(self, total, count):
            # new_tensor(list) can allocate before the closed device factory;
            # use ordinary admitted Tensor ops for this fixture's GPU scalar.
            mass = torch.ones((1,), dtype=total.dtype, device=total.device) * count
            return module._WorkspaceInferenceChunk(paging.SavedActivityTensor(self.pager, total),
                paging.SavedActivityTensor(self.pager, mass), paging.SavedActivityTensor(self.pager, total))
        def causal_summaries(self, hidden, *, _inference_cache):
            sums = hidden.cumsum(1)
            _inference_cache.append(self._save(sums[:, -1:], hidden.shape[1]))
            return sums / torch.arange(1, hidden.shape[1] + 1, dtype=hidden.dtype, device=hidden.device).reshape(1, -1, 1)
        def causal_step(self, hidden, cache):
            previous = cache[0]
            total, count = previous.queries.restore(hidden.device), int(previous.mass.restore(torch.device("cpu")).item())
            sums = hidden.cumsum(1) + total
            cache[0] = self._save(sums[:, -1:], count + hidden.shape[1]); previous.close()
            return sums / torch.arange(count + 1, count + hidden.shape[1] + 1,
                dtype=hidden.dtype, device=hidden.device).reshape(1, -1, 1)
    common = importlib.import_module(module.__name__.rsplit(".", 1)[0] + ".exact_prefix_reuse")
    common._register_canonical_pure(Workspace)
    return E, Workspace, B


class _Staged:
    def assert_tree_equal(self, left, right):
        if type(left) is torch.Tensor:
            self.assertIs(type(right), torch.Tensor)
            self.assertTrue(torch.equal(left.cpu(), right.cpu()))
        elif type(left) is dict:
            self.assertEqual(set(left), set(right))
            for key in left: self.assert_tree_equal(left[key], right[key])
        elif type(left) in (tuple, list):
            self.assertIs(type(right), type(left)); self.assertEqual(len(left), len(right))
            for a, b in zip(left, right): self.assert_tree_equal(a, b)
        else: self.assertEqual(left, right)
    def setup_prefix(self, package):
        self.C = importlib.import_module(package + ".exact_prefix_reuse")
        self.F = importlib.import_module(package + ".prefix_feature_bank")
        self.M = importlib.import_module(package + ".mps_prefix_feature_bank")
        self.I = importlib.import_module(package + ".generation_invocation")
        self.R = importlib.import_module(package + ".generation_forward")
        self.brain = SimpleNamespace(decoder=self.decoder, resource_policy=self.policy, device=torch.device("mps"))
        self.requests, self.frames, self.caches = [], [], []
        self.addCleanup(self.close_prefix)
    def close_prefix(self):
        self.C.retire_exact_prefixes(self.brain)
        for request in self.requests: request.close()
        for cache in self.caches: cache.close()
        for frame in self.frames: frame.close_ultra_activity()
        self.requests.clear(); self.caches.clear(); self.frames.clear()
        self.window = None
        self.decoder = None; self.brain.decoder = None
        gc.collect(); torch.mps.synchronize()
        importlib.import_module(self.C.__package__ + ".generation_history").retry_generation_history_cleanup()
    def prepare(self):
        frame = self.I.GenerationInvocation((name, node) for name, node in self.decoder.named_modules()
            if isinstance(node, self.I.GenerationMetadataOwner)); self.frames.append(frame)
        with self.activity_scope(), frame.activate(), torch.no_grad():
            if self.mode == "standard":
                activity = self.G.invocation_activity(self.decoder)
            else:
                activity = self.G.UltraGenerationActivity(self.decoder, invocation_id="MPS:exact-prefix-component")
                frame.state_for(self.decoder)[self.G.ACTIVITY_FIELD] = activity
            activity.prepare(self.window, generated_length=int(self.window.shape[1]), window_start=0)
            request = self.R.NativeForwardRequest(self.decoder, self.window, None, None, use_cache=True)
        self.requests.append(request)
        return request, activity
    def state(self, activity):
        if self.mode == "standard": return activity.history._root.state.record(), activity.history.source_frontier
        session = activity.sessions[self.region_owner.owner_id]
        return {role: {name: value.cpu().clone() for name, value in values.items()}
            for role, values in session.cursor.states.items()}, session.frontier
    def consume(self, request, activity):
        with self.activity_scope(), request.invocation.activate(), torch.no_grad():
            logits, cache, state = request.take(); self.caches.append(cache)
            self.G.commit_generation_result(state)
            self.assertEqual(logits.device.type, "mps"); self.assertEqual(state.device.type, "mps")
            return logits.cpu(), state.cpu(), self.state(activity)
    def exercise(self, *, expect_reuse=True):
        baseline, prior = self.prepare()
        with self.activity_scope(): baseline.run(lambda: False)
        if baseline.error is not None: raise baseline.error
        expected = self.consume(baseline, prior)
        left, a = self.prepare(); right, b = self.prepare()
        observed = {}
        def run(_brain):
            with self.activity_scope(), self.C.native_prefix_wave(self.brain, (left, right)):
                left.run(lambda: False); self.assertIsNone(left.error)
                self.assertIs(type(self.C._REQUEST.get().entry), self.M.MpsFeatureEntry if expect_reuse else type(None),
                    self.C._REQUEST.get().last_timing)
                before = self.decoder.embedding.calls
                right.run(lambda: False); self.assertIsNone(right.error)
                observed.update(hits=self.C._REQUEST.get().hits, skipped=self.decoder.embedding.calls == before)
        with patch.object(self.F, "_prefix_controls", lambda _decoder: ("inert-known-MPS-operators",)), \
                patch.object(self.C, "_clock_ns", self.clock), \
                patch.object(self.M, "worker_queue_proof", return_value=("isolated-component-timing-election-only",
                    os.getpid(), threading.get_ident())):
            # Only performance election is isolated here; all native input,
            # frame/trial, byte-proof, current device and RCC custody remains
            # real. This is not a positive production-Worker timing claim.
            self.C.request_prefix_reuse(run)(self.brain)
        self.assertEqual(observed, dict(hits=int(expect_reuse), skipped=expect_reuse))
        actual = self.consume(right, b); self.consume(left, a)
        self.assertTrue(torch.equal(expected[0], actual[0])); self.assertTrue(torch.equal(expected[1], actual[1]))
        self.assertEqual((expected[2][1], actual[2][1]), (self.window.shape[1], self.window.shape[1]))
        self.assert_tree_equal(expected[2][0], actual[2][0])
        self.assertIsNone(self.C._REQUEST.get())


class MpsMarkerCustodyCases(unittest.TestCase):
    def setUp(self): self.M = importlib.import_module(STANDARD.P + ".mps_prefix_feature_bank")
    def marker(self):
        class Lease:
            pending, attempts, fail = True, 0, True
            def release(owner):
                owner.attempts += 1
                if owner.fail: raise OSError("lost marker release ACK")
                owner.pending = False
        marker = object.__new__(self.M._Markers)
        marker.lease = Lease()
        marker.start, marker.end = object.__new__(self.M._EVENT), object.__new__(self.M._EVENT)
        marker.start._Event__eventId = marker.end._Event__eventId = 0
        return marker
    def test_lost_release_ack_retains_same_actual_lease_until_retry_acknowledges(self):
        marker = self.marker(); lease = marker.lease
        with patch.object(self.M, "_SYNC", lambda: None):
            with self.assertRaisesRegex(OSError, "release ACK"): marker.close()
            self.assertIs(marker.lease, lease); self.assertTrue(lease.pending)
            self.assertEqual(lease.attempts, 1)
            lease.fail = False; marker.close()
        self.assertIsNone(marker.lease); self.assertFalse(lease.pending)
        self.assertEqual(lease.attempts, 2)
    def test_interrupted_completion_retains_both_markers_and_unreleased_custody(self):
        marker = self.marker(); start, end, lease = marker.start, marker.end, marker.lease
        with patch.object(self.M, "_SYNC", side_effect=InterruptedError("stopped marker completion")):
            with self.assertRaisesRegex(InterruptedError, "completion"): marker.close()
        self.assertIs(marker.start, start); self.assertIs(marker.end, end)
        self.assertIs(marker.lease, lease); self.assertEqual(lease.attempts, 0)
        lease.fail = False
        with patch.object(self.M, "_SYNC", lambda: None): marker.close()
        self.assertIsNone(marker.lease)
    def test_closed_marker_cannot_reopen_without_new_admission(self):
        marker = self.marker(); marker.lease.fail = False
        with patch.object(self.M, "_SYNC", lambda: None): marker.close()
        marker.active = False
        with self.assertRaisesRegex(ValueError, "reopened"): marker.begin()
    def test_missing_owner_proof_does_not_record_any_event(self):
        marker = self.marker()
        marker.start = marker.end = None
        marker.active, marker.retiring = False, False
        calls = []
        marker.owner_check = lambda: calls.append("checked") or False
        with patch.object(self.M, "_timing_law", return_value=True):
            self.assertFalse(marker.begin())
        self.assertEqual(calls, ["checked"]); self.assertIsNone(marker.start); self.assertIsNone(marker.end)
        marker.lease.fail = False
        with patch.object(self.M, "_SYNC", lambda: None): marker.close()


class MpsQueueAuthorityCases(unittest.TestCase):
    def setUp(self):
        self.M = importlib.import_module(STANDARD.P + ".mps_prefix_feature_bank")
    def test_direct_library_serialized_fields_and_unknown_worker_cannot_issue_queue_authority(self):
        self.assertIsNone(self.M.worker_queue_proof(SimpleNamespace()))
        self.assertIsNone(self.M.worker_queue_proof(SimpleNamespace(_native_search_private_flags={
            "worker": "serialized", "exclusive": True, "requestId": "forged"})))
        control = importlib.import_module(STANDARD.P + ".best_work_controls")
        class UnknownWorker: pass
        worker, brain = UnknownWorker(), SimpleNamespace(brain_id="component")
        session = SimpleNamespace(brain_id="component", stream_id="turn", request_id="rpc", claimed=True,
            requested=threading.Event(), suspension_requested=threading.Event())
        sessions = {(brain.brain_id, "turn"): session}
        flags = control.bind_best_work_controls(brain, "rpc", "turn", sessions=sessions,
            key=(brain.brain_id, "turn"), session=session, cancellation=threading.Event(), worker=worker)
        self.assertTrue(flags.current())
        self.assertIsNone(self.M.worker_queue_proof(brain))
    def test_third_party_activation_taints_only_timing_even_after_scoped_cleanup(self):
        backend = importlib.import_module(STANDARD.P + ".trusted_backend_extensions")
        worker = SimpleNamespace(brains={}, _mps_unaccountable_native_submitters=False)
        source = "def activate(ctx):\n    pass\n"
        descriptor = dict(pluginId="component", moduleId="native", contentSha256="a" * 64,
            sourceSha256="b" * 64, language="python", source=source, settings={})
        scope = backend._BackendRequestScope(worker, "chat", {}, "rpc",
            dict(brainId="component", descriptors=[descriptor]), "c" * 64)
        try:
            scope.activate()
            self.assertTrue(worker._mps_unaccountable_native_submitters)
        finally: scope.close()
        self.assertTrue(worker._mps_unaccountable_native_submitters)
    def test_canonical_packed_kernel_loading_does_not_set_third_party_taint(self):
        directory = Path(self.M.__file__).parent
        for name in ("packed_native_kernel.py", "ultra_device_projection.py"):
            tree = ast.parse((directory / name).read_text())
            writes = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store) and node.attr == "_mps_unaccountable_native_submitters"]
            self.assertEqual(writes, [])
    def test_unknown_event_implementation_build_keeps_ordinary_path(self):
        with patch.object(torch.version, "git_version", "unqualified-runtime"):
            self.assertFalse(self.M._timing_law())
    def test_unknown_same_thread_profile_cannot_issue_gpu_timing_authority(self):
        class Opaque:
            def __getattribute__(self, name):
                raise AssertionError("profiled eligibility must not inspect an opaque caller")
        previous = sys.getprofile()
        try:
            sys.setprofile(lambda *_args: None)
            self.assertIsNone(self.M.worker_queue_proof(Opaque()))
        finally: sys.setprofile(previous)
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_local_marker_and_sdk_event_monitoring_declines_without_running_gpu_work(self):
        from .test_execution_instrumentation import monitored
        class Opaque:
            def __getattribute__(self, name):
                raise AssertionError("instrumented timing must not inspect an opaque worker caller")
        for code in (self.M._Markers.finish.__code__, self.M._EVENT.elapsed_time.__code__):
            with self.subTest(code=code.co_qualname):
                with monitored(code, sys.monitoring.events.LINE, lambda *_args: None) as (m, tool):
                    m.set_local_events(tool, code, m.events.LINE)
                    m.free_tool_id(tool)
                    self.assertIsNone(m.get_tool(tool))
                    self.assertIsNone(self.M.worker_queue_proof(Opaque()))
    def test_worker_definition_and_flags_bind_the_actual_original_serial_dispatch(self):
        engine = Path(self.M.__file__).parents[1]
        worker = ast.parse((engine / "worker.py").read_text())
        calls = [node for node in ast.walk(worker) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "bind_best_work_controls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(next(item.value.id for item in calls[0].keywords if item.arg == "worker"), "self")
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "_register_mps_worker_provenance" for node in ast.walk(worker)))
        transport = ast.parse((engine / "worker_transport.py").read_text())
        serve = next(node for node in transport.body if isinstance(node, ast.FunctionDef) and node.name == "serve_worker_stdio")
        dispatch = next(node for node in serve.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch")
        self.assertTrue(any(isinstance(node, ast.Attribute) and node.attr == "dispatch_control" for node in ast.walk(dispatch)))
        loops = [node for node in serve.body if isinstance(node, ast.Try)]
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "dispatch" for block in loops for node in ast.walk(block)))


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class StandardMpsPrefixCases(_Staged, unittest.TestCase):
    retire = staticmethod(STANDARD.StandardRegionalMpsCases.retire)
    decoder_shell = STANDARD.fixture.StandardRegionalCases.decoder_shell
    def setUp(self):
        STANDARD.StandardRegionalMpsCases.setUp(self)
        self.mode, self.G = "standard", STANDARD.G
        self.clock = RAW.Clock()
        self.decoder = STANDARD.StandardRegionalMpsCases.decoder(self)
        E, W, B = operators(STANDARD.N, STANDARD.W, self.clock)
        self.decoder.embedding, self.decoder.global_workspace = E(2, torch.float32), W(self.pager)
        self.decoder.blocks = torch.nn.ModuleList([B(self.pager)])
        self.decoder.working_attention_pager = self.pager
        self.decoder.config.max_seq_len, self.decoder.config.d_ff, self.decoder.config.vocab_size = 64, 4, 8
        self.decoder.eval()
        self.window = torch.tensor([[1, 3, 4, 5] * 8], dtype=torch.long, device="mps")
        self.setup_prefix(STANDARD.P)
    def activity_scope(self): return nullcontext()
    def test_actual_staged_mps_standard_reuses_pure_values_and_runs_current_regional_trial(self):
        # The ordinary Standard MPS tests assert no CPU arithmetic using a
        # replaced native loader. That replacement must make a pure-prefix
        # proof decline, even if the fixture would never execute its calls.
        # Exercise positive reuse with the original helper bindings intact.
        self.exercise()
    def test_replaced_cpu_native_loader_preserves_mps_results_but_blocks_prefix_proof(self):
        with STANDARD.StandardRegionalMpsCases.forbid_cpu_arithmetic():
            self.exercise(expect_reuse=False)
    def test_changed_placement_helper_preserves_mps_results_but_blocks_prefix_proof(self):
        topology = importlib.import_module(STANDARD.P + ".optional_native_execution")
        original = topology.attach_native_compute_capability
        def changed(*args, **kwargs): return original(*args, **kwargs)
        with patch.object(topology, "attach_native_compute_capability", changed):
            self.exercise(expect_reuse=False)
    def test_replaced_placement_module_cannot_reuse_original_function_aliases(self):
        original = importlib.import_module(STANDARD.P + ".optional_native_execution")
        replacement = ModuleType(original.__name__)
        replacement.__dict__.update(vars(original))
        self.assertTrue(self.M._placement_helpers_current())
        with patch.dict(sys.modules, {original.__name__: replacement}):
            self.assertFalse(self.M._placement_helpers_current())
        self.assertTrue(self.M._placement_helpers_current())
    def test_native_completed_reference_drains_work_and_retains_bounded_marker_lease(self):
        marker = self.M._Markers(self.policy)
        try:
            marker.begin()
            value = self.window.to(torch.float32).sin()
            compute, overhead = marker.finish()
            self.assertTrue(marker.completed)
            self.assertGreater(compute, 0); self.assertGreaterEqual(overhead, 0)
            self.assertEqual(value.device.type, "mps")
        finally: marker.close()
        self.assertIsNone(marker.lease)

    def _verify_copy_owns_destination_on_failure(self, *, upload):
        ops = object.__new__(self.M.MpsPrefixOps)
        ops.policy, ops.mode, ops.reader = self.policy, "standard", self.owner._source_reader
        ops.window, ops.cue = self.window, None
        source = torch.arange(32, dtype=torch.float32, device="cpu" if upload else "mps")
        target = "mps" if upload else "cpu"
        original_reserve, original_to = self.policy.reserve_ram, torch.Tensor.to
        label = "MPS pure prefix retained unified storage" if upload else "MPS pure prefix host-byte snapshot"
        stop = InterruptedError("prefix host accounting Stop")
        held, leases, releases = [], [], []
        history = importlib.import_module(STANDARD.P + ".generation_history")

        def copy(tensor, *args, **kwargs):
            result = original_to(tensor, *args, **kwargs)
            if (tensor.untyped_storage()._cdata == source.untyped_storage()._cdata and
                    result.device.type == target and kwargs.get("copy") is True):
                held.append(result.detach()[1:])
            return result

        def reserve(amount, purpose):
            lease = original_reserve(amount, purpose)
            if purpose == label:
                original_mark, original_release = lease.mark_allocated, lease.release
                leases.append((lease, original_release))
                def mark(size):
                    if not upload: raise stop
                    original_mark(size)
                    # The inner read starts after this mutation. Only the
                    # actual outer source fence sees the version change.
                    torch.autograd.graph.increment_version(source)
                def release():
                    releases.append(lease)
                    return original_release()
                lease.mark_allocated, lease.release = mark, release
            return lease

        try:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                    patch.object(torch.Tensor, "to", new=copy):
                if upload:
                    with self.assertRaisesRegex(ValueError, "selected source closure changed") as caught:
                        ops.to_device(source)
                else:
                    with self.assertRaises(InterruptedError) as caught:
                        ops.copy_tensor(source)
                    self.assertIs(caught.exception, stop)
            self.assertEqual(len(held), 1)
            self.assertTrue(torch.equal(held[0].cpu(), source.cpu()[1:]))
            [(lease, _release)] = leases
            history.retry_generation_history_cleanup()
            self.assertEqual(releases, [])
            self.assertIs(caught.exception.prefix_copy_retirement_owner.lease, lease)
            held.clear(); self.retire()
            self.assertEqual(releases, [lease])
            self.assertIsNone(caught.exception.prefix_copy_retirement_owner.lease)
        finally:
            held.clear()
            for lease, release in leases:
                lease.release = release
                lease.release()
            self.retire()

    def test_mps_host_snapshot_stop_does_not_credit_a_retained_view(self):
        self._verify_copy_owns_destination_on_failure(upload=False)

    def test_standard_device_upload_late_source_fence_does_not_lose_its_reservation(self):
        self._verify_copy_owns_destination_on_failure(upload=True)

    def _verify_materialization_retires_every_upload_on_failure(self, *, stop_second):
        ops = object.__new__(self.M.MpsPrefixOps)
        ops.policy, ops.mode, ops.reader = self.policy, "standard", self.owner._source_reader
        ops.window, ops.cue, ops.pager, ops.source = self.window, None, self.pager, (None, 4)
        bank = self.M.MpsFeatureBank(ops, 4)
        self.addCleanup(bank.close)
        value = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
        self.M.base.FeatureBank.append(bank, 0, value, value + 1, None)
        original_reserve = self.policy.reserve_ram
        original_close = self.M.base.MaterializedFeatures.close
        refusal = OSError("CPU prefix copy retirement did not complete")
        stop = InterruptedError("second prefix upload Stop")
        leases, released = [], []

        def close_cpu(features):
            original_close(features)
            raise refusal

        def reserve(amount, label):
            if stop_second and len(leases) == 1 and label == "MPS pure prefix retained unified storage": raise stop
            lease = original_reserve(amount, label)
            if label == "MPS pure prefix retained unified storage":
                release = lease.release
                leases.append((lease, release))
                def track():
                    released.append(lease)
                    return release()
                lease.release = track
            return lease

        try:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                    patch.object(self.M.base.MaterializedFeatures, "close", new=close_cpu):
                with self.assertRaises(InterruptedError if stop_second else OSError) as caught:
                    bank.materialize(ops=ops)
            self.assertIs(caught.exception, stop if stop_second else refusal)
            if stop_second: self.assertIs(stop.cleanup_error, refusal)
            self.assertEqual(len(leases), 1 if stop_second else 2)
            self.retire()
            self.assertCountEqual(released, [lease for lease, _release in leases])
            self.assertTrue(bank.complete())
        finally:
            for lease, release in leases:
                lease.release = release
                lease.release()
            self.retire()

    def test_mps_materialization_keeps_stop_and_settles_prior_upload_after_cpu_close_failure(self):
        self._verify_materialization_retires_every_upload_on_failure(stop_second=True)

    def test_mps_materialization_discards_all_uploads_if_cpu_close_refuses_return(self):
        self._verify_materialization_retires_every_upload_on_failure(stop_second=False)


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class UltraMpsPrefixCases(_Staged, unittest.TestCase):
    main_grant = ULTRA.CortexCases.main_grant
    cleanup = ULTRA.CortexCases.cleanup
    region = ULTRA.CortexCases.region
    def setUp(self):
        ULTRA.CortexCases.setUp(self); self.main_grant()
        package = ULTRA.fixture.PACKAGE
        self.mode, self.G = "ultra", importlib.import_module(package + ".ultra_native_cortical_runtime")
        N = importlib.import_module(package + ".model")
        P = importlib.import_module(package + ".working_attention_paging")
        self.policy.device_resources.settings["allowStorageSpill"] = True
        self.policy.configure_shared_resources(owner_id="brain-device", storage_pool_bytes=32 * 1024 * 1024)
        self.policy._adaptive_disk_reserve = lambda _total: 1024 * 1024 * 1024
        self.pager = P.WorkingAttentionPager(self.directory / "prefix-pages", resource_policy=self.policy,
            resident_budget_bytes=65536, scratch_budget_bytes=1024 * 1024, device_tile_budget_bytes=1024 * 1024,
            compute_device=torch.device("mps"))
        self.addCleanup(self.pager.close)
        self.clock = RAW.Clock()
        self.region_owner = self.region("MPS:prefix-cortex", resources=self.binding.hooks())
        value = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(value)
        value.config = SimpleNamespace(max_seq_len=64, d_model=2, d_ff=4, vocab_size=8, n_layers=1, gradient_checkpointing=False)
        value.native_core_pager, value.working_attention_pager = None, self.pager
        E, W, B = operators(N, P, self.clock)
        value.embedding, value.global_workspace = E(2, torch.float32), W(self.pager)
        class Scalar(torch.nn.Module):
            def __init__(self, number): super().__init__(); self.value = number
            def forward(self): return self.value
        class Head(torch.nn.Module):
            def forward(self, hidden):
                return hidden.sum(-1, keepdim=True) * torch.arange(8, dtype=hidden.dtype, device=hidden.device)
        C = importlib.import_module(package + ".exact_prefix_reuse")
        C._register_canonical_pure(Scalar, Head)
        value.workspace_strength, value.memory_strength = Scalar(.125), Scalar(.25)
        value.memory_projection, value.final_norm = torch.nn.Identity(), torch.nn.Identity()
        value.language_head, value.action_policy = Head(), torch.nn.Identity()
        value.blocks = torch.nn.ModuleList([B(self.pager)])
        value.experts, value.expert_prototypes = torch.nn.ModuleList(), torch.nn.ModuleList()
        value._ultra_cortical_region = self.region_owner
        value.__dict__[ULTRA.X.OWNER_REGISTRY] = self.region_owner.projection_owners
        value.__dict__[ULTRA.X.CORTICAL_REGISTRY] = (self.region_owner.control_owner,)
        value.eval(); self.decoder = value
        with self.activity_scope():
            self.window = self.controller.from_cpu(torch.tensor([[1, 3, 4, 5]], dtype=torch.long),
                device="mps", purpose="MPS prefix fixture original token source")
        self.setup_prefix(package)
    def activity_scope(self): return ULTRA.A.UltraDeviceActivity(self.controller)
    def test_actual_owned_mps_ultra_keeps_every_current_cortical_state_and_no_cpu_projection(self):
        with ExitStack() as forbidden:
            for owner in self.region_owner.projection_owners:
                forbidden.enter_context(patch.object(owner.executor, "forward", side_effect=AssertionError("CPU neural fallback forbidden")))
            self.exercise()


if __name__ == "__main__": unittest.main()
