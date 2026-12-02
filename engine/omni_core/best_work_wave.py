"""Full-operation equality/timing gate for joined CPU and same-home GPU waves.

Qualification runs only at an actual user search frontier. Trials fork bounded
activity, never learned weights. A request-local schedule may be inferred for
the same declared paging/tile range; outputs and sampling draws are never reused.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import os
from time import perf_counter_ns

import torch

from .acceleration import acceleration_enabled
from .best_work_parallel import execute_admitted_forward_wave, joined_forward_width, qualified_cuda_home, requires_serial_standard_fence
from .cached_activity_snapshot import CacheFork
from .generation_forward import NativeForwardRequest
from .exact_prefix_reuse import basic_prefix_wave
from .generation_invocation import GenerationInvocation, close_generation_snapshot
from .native_core_paging import suppress_router_transmission_observation
from .whole_path_execution import WholePathRecorder, digest, select_whole_path_candidate


STAGES = ("admitted-complete-activity-forks", "complete-connected-decoder-wave",
    "joined-full-output-and-invocation-proof", "private-activity-release")


def _serial(requests, cancelled, reason, *, forward_scope=None):
    for request in requests:
        if forward_scope is None:
            request.run(cancelled)
        else:
            with forward_scope(request):
                request.run(cancelled)
        if request.error is not None: raise request.error
    return {"concurrency": "serial-" + reason, "peakConcurrentTasks": 1,
        "waves": len(requests), "ownerSerializedActivity": True,
        "candidateHostEffects": 0, "speedupVerified": False}


def _accelerator_join_observers_clear():
    from .exact_prefix_reuse import _autocast_active, _modes_clear
    from .execution_instrumentation import python_callbacks_clear
    from .standard_metal_decode_boundary import _audit_delivery_clear
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    return (ordinary_native_observers_qualified() and python_callbacks_clear((), include_future_threads=True)
        and _audit_delivery_clear() and _modes_clear() and not _autocast_active() and not torch.autograd._profiler_enabled())


class BestWorkWaveExecutor:
    """One live search's bounded derived schedule; no durable qualification."""
    def __init__(self, brain, *, flags, cancelled):
        self.brain, self.flags, self.cancelled = brain, flags, cancelled
        self.reusable = None
        self.closed = False
        self.lease = None
        self.proof = None

    def close(self):
        if not self.closed:
            self.reusable = None
            if self.proof is not None:
                self.proof[1].retire_observation()
                self.proof = None
            if self.lease is not None: self.lease.release()
            self.closed = True

    def _metadata(self, ops, value):
        if isinstance(value, torch.Tensor): return {"tensor": ops._hash_tensor(value)}
        if type(value).__name__ == "StandardGenerationActivity":
            from .standard_regional_generation import StandardGenerationActivity
            if type(value) is StandardGenerationActivity:
                signature = value.proof_signature()
                result = self._metadata(ops, value.proof_record())
                if value.proof_signature() != signature:
                    raise RuntimeError("Standard private wave activity changed during its exact proof")
                return result
        if type(value) is dict: return {key: self._metadata(ops, item) for key, item in value.items()}
        if type(value) in (tuple, list): return [self._metadata(ops, item) for item in value]
        if value is None or type(value) in (str, bool, int, float): return value
        raise ValueError("opaque invocation activity cannot qualify a decoder wave")

    def _contract(self, ops, requests):
        rows = []
        for request in requests:
            if request.error is not None: raise request.error
            logits, cache, state = request.result
            rows.append([ops._hash_tensor(logits), None if cache is None else ops.cache_sha(cache),
                ops._hash_tensor(state), self._metadata(ops, request.invocation.metadata_view())])
        return digest(rows)

    @staticmethod
    def _live_transmissions(closure):
        return any(getattr(region.router.synapses, "_native_transmission_observer", None) is not None
            for _key, region in closure["regions"])

    def _forks(self, ops, requests, lifetime):
        result = []
        for original in requests:
            fork = ops._fork(original.cache, str(self.brain.device)) if original.cache is not None else CacheFork()
            lifetime.callback(fork.close)
            snapshot = original.invocation.snapshot()
            try:
                frame = GenerationInvocation(((original.invocation.names[key], owner)
                    for key, owner in original.invocation.owners.items()), restored=snapshot)
                lifetime.callback(frame.close_ultra_activity)
            finally: close_generation_snapshot(snapshot)
            frame.inherit_best_work_branch_from(original.invocation, original.decoder)
            with frame.activate():
                request = NativeForwardRequest(original.decoder, original.window, original.cue, fork.cache,
                    use_cache=original.use_cache, layer_loop=original.layer_loop,
                    prefix_coordinates=original.prefix_coordinates)
            lifetime.callback(request.close)
            result.append(request)
        return result

    def __call__(self, requests):
        return self._execute(tuple(requests), compare_prefix=False)

    def qualify_prefix_data(self, requests):
        """Explicit internal comparison; ordinary Best Work does not pay for it.

        This consumes the actual ready wave exactly once after eligibility and
        proof. It is not enabled on the ordinary worker path until a complete
        operation benchmark shows a win including the qualification cost.
        """
        from .exact_prefix_reuse import isolated_best_work_prefix_scope
        requests = tuple(requests)
        if not acceleration_enabled():
            return self._execute(requests, compare_prefix=False)
        with isolated_best_work_prefix_scope(self.brain) as isolated:
            return self._execute(requests, compare_prefix=isolated is not None)

    def _prefix_cohorts(self, requests):
        from .best_work_prefix_cohorts import ordered_fresh_standard_prefix_cohorts
        groups = ordered_fresh_standard_prefix_cohorts(requests, self.brain.decoder, stopped=self.cancelled)
        if groups is None: return ()
        # The existing bank holds one prefix. Do not reorder A,B,A or evict
        # another matching group's bank just to claim a duplicate lookup.
        # Use one contiguous run; the remaining branches stay in order.
        runs = []
        for indices in groups:
            run = []
            for index in indices:
                if run and index != run[-1] + 1:
                    if len(run) >= 2: runs.append(tuple(run))
                    run = []
                run.append(index)
            if len(run) >= 2: runs.append(tuple(run))
        return (max(runs, key=lambda run: (len(run), -run[0])), groups) if runs else ()

    def _run_prefix_data(self, requests, expected, scope):
        from .exact_prefix_reuse import _REQUEST, best_work_prefix_trial_active, native_prefix_wave
        if (scope is None or scope.closed or not expected or _REQUEST.get() is not scope
                or not best_work_prefix_trial_active() or self._prefix_cohorts(tuple(requests)) != expected):
            return _serial(requests, self.cancelled, "prefix-data-not-admitted")
        run, _groups = expected
        selected = tuple(requests[index] for index in run)
        before = scope.hits
        with native_prefix_wave(self.brain, selected):
            observed = _serial(requests, self.cancelled, "ordered-prefix-data")
        return {**observed, "prefixDataHits": scope.hits - before}

    def _prefill_pair(self, requests):
        if len(requests) != 2 or type(self.flags).__name__ != "BestWorkControlFlags": return False
        from .best_work_controls import BestWorkControlFlags
        from .standard_regional_generation import ACTIVITY_FIELD, StandardGenerationActivity
        from .staged_readout import _graph_signature
        first, second = requests
        if (type(self.flags) is not BestWorkControlFlags or not self.flags.current()
                or any(type(request) is not NativeForwardRequest or request.running or request.done or request.closed
                    or not request.use_cache or request.window.device.type != "cpu" for request in requests)
                or first.decoder is not second.decoder or first.invocation is second.invocation
                or first.cache is not None or second.cache is None or first.layer_loop is not None
                or first.window.shape[1] <= first.decoder._prefill_block_tokens(first.window.shape[0])):
            return False
        a, b = (request.invocation.state_for(request.decoder).get(ACTIVITY_FIELD) for request in requests)
        return (type(a) is StandardGenerationActivity and type(b) is StandardGenerationActivity and a is not b
            and not a.closed and not b.closed and a.source is not None and b.source is not None
            and a.pending is None and a.history._root is None and a.cycle == 0
            and a.source.window is first.window and a.source.cue is first.cue
            and b.pending is None and b.source.window is second.window and b.source.cue is second.cue
            and not a.source.window_start and not a.source.exact_count and _graph_signature(first.decoder) is not None)

    def _run_prefill_decode(self, requests):
        """One FCFS prompt cut, one ready private decode, then the same fill."""
        from .measured_cooperative_search import candidate_capacity_denied
        from .offload import NeuralStateResourcePause
        from .standard_regional_generation import _OwnedStandardPrefill
        if not self._prefill_pair(requests):
            return _serial(requests, self.cancelled, "owned-prefill-not-admitted")
        # Keep the paused producer and its pages charged while another real
        # private lane runs. No overlapping Torch mode or caller effect.
        pager = self.brain.working_attention_pager
        try:
            lease = self.brain.resource_policy.reserve_ram(65536 + int(pager.device_tile_budget_bytes),
                "Best Work owned prefill plus one independent decode segment")
        except NeuralStateResourcePause as error:
            if candidate_capacity_denied(error):
                return _serial(requests, self.cancelled, "owned-prefill-resource-fallback")
            raise
        first, second = requests
        with lease, suppress_router_transmission_observation():
            if not self._prefill_pair(requests):
                return _serial(requests, self.cancelled, "owned-prefill-changed-at-admission")
            with first.invocation.activate():
                prefill = _OwnedStandardPrefill(first, self.flags)
            try:
                with first.invocation.activate():
                    if prefill.advance() is None: raise RuntimeError("owned prefill lost its real first cut")
                second.run(self.flags.computation_stopped)
                if second.error is not None: raise second.error
                with first.invocation.activate():
                    cuts = 1
                    while prefill.advance() is not None: cuts += 1
                    prefill.finish()
            except BaseException as error:
                prefill._close_after_error(error)
                raise
        return {"concurrency": "same-thread-owned-prefill-decode", "peakConcurrentTasks": 1,
            "waves": 2, "ownedPrefillCuts": cuts, "ownerSerializedActivity": True,
            "candidateHostEffects": 0, "speedupVerified": False}

    def _execute(self, requests, *, compare_prefix):
        requests = tuple(requests)
        if self.closed: raise RuntimeError("Best Work wave owner is closed")
        brain, flags = self.brain, self.flags
        if flags is not None and (not flags.current() or flags.brain is not brain):
            raise RuntimeError("Best Work request flags are retired or belong to another brain")
        if any(request.decoder is not brain.decoder for request in requests):
            raise RuntimeError("Best Work forward belongs to a different native decoder")
        # Keep the existing Best Work branch set and owner-ordered sampling.
        # Off changes only scheduling: no private comparison or prefix reuse.
        if not acceleration_enabled():
            if flags is not None and flags.events[2].is_set():
                return {"concurrency": "serial-deferred-for-suspension", "suspended": True,
                    "peakConcurrentTasks": 0, "candidateHostEffects": 0, "speedupVerified": False}
            return _serial(requests, self.cancelled, "acceleration-off")
        from .basic_generation import basic_generation_domain
        basic = basic_generation_domain(brain.decoder)
        if basic is not None:
            # Suspend may arrive after the round stages these ready requests.
            if flags is not None and flags.events[2].is_set():
                return {"concurrency": "serial-deferred-for-suspension", "suspended": True,
                    "peakConcurrentTasks": 0, "candidateHostEffects": 0, "speedupVerified": False}
            # Each branch keeps its actual independent cache/invocation/RNG.
            # The shared Basic owner Sources are exclusive and host-issued;
            # serializing forwards does not remove or cap search branches.
            with basic_prefix_wave(brain, requests):
                if flags is not None and getattr(brain.resource_policy, "_cooperative_basic_projection_auto", False) is True:
                    from .basic_measured_projection import warm_basic_best_work_scope
                    return _serial(requests, self.cancelled, "basic-original-owner-lane",
                        forward_scope=lambda request: warm_basic_best_work_scope(brain, basic, request, flags))
                return _serial(requests, self.cancelled, "basic-original-owner-lane")
        device = str(brain.device)
        if device == "mps:0": device = "mps"
        metal = device == "mps"
        cuda = device.startswith("cuda:") and device[5:].isascii() and device[5:].isdigit()
        gpu = metal or cuda
        def matches_device(value):
            if cuda: return str(value.device) == device
            return value.device.type == device
        if (not requests or len(requests) < 2 or flags is None or not (device == "cpu" or gpu)
                or (gpu and not _accelerator_join_observers_clear()) or (metal and not torch.backends.mps.is_available())
                or any(not matches_device(request.window) or (gpu and request.cue is not None
                    and not matches_device(request.cue)) for request in requests)
                or getattr(getattr(brain, "_regional_execution", None), "active", False)):
            return _serial(requests, self.cancelled, "unsupported-owner-or-device")
        cuda_home = qualified_cuda_home(brain, device) if cuda else None
        if cuda and cuda_home is None:
            return _serial(requests, self.cancelled, "unsupported-owner-or-device")
        compare_prefix = compare_prefix and not gpu
        def pause_requested():
            return bool(flags.events[2].is_set())
        deferred = {"concurrency": "joined-qualification-deferred-for-suspension", "suspended": True,
            "peakConcurrentTasks": 0, "candidateHostEffects": 0, "speedupVerified": False}
        from .standard_connected_runtime import connected_standard_routes
        if (hasattr(brain.decoder, "_ultra_native_cortical_registry")
                or connected_standard_routes(brain.decoder)
                or any(vars(request.invocation).get("ultra_working_source") is not None for request in requests)):
            # These typed activity owners need a complete equality codec
            # before a private timing fork may borrow their live frontier.
            if pause_requested(): return deferred
            return _serial(requests, self.cancelled, "typed-activity-proof-unavailable")
        if any(pool.get("executionDevice", "cpu") != "cpu" for pool in
                getattr(brain.working_attention_pager, "_retained_context_pools", ())):
            # This schedule has no accelerator transfer-completion/resource
            # qualification. Keep such paging intact on its ordinary owner.
            return _serial(requests, self.cancelled, "accelerator-backed-context")
        joined_safe = not requires_serial_standard_fence(brain.decoder)
        if not joined_safe and not compare_prefix:
            if pause_requested(): return deferred
            return _serial(requests, self.cancelled, "standard-source-fence")
        try:
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        except OSError:
            cpus = 1
        cpu_slots = cpus // max(1, torch.get_num_threads()) if not gpu else 1
        width = joined_forward_width(len(requests), device="cuda" if cuda else device, cpu_slots=cpu_slots,
            private_cuda=cuda_home is not None and cuda_home[3] == 0)
        if width < 2 and joined_safe: return _serial(requests, self.cancelled, "cpu-width-fallback")
        from .offload import NeuralStateResourcePause
        from .execution_compatibility import capture_execution_compatibility
        from .regional_execution import topology_identity
        mini = vars(brain.decoder).get("mini_memory") is not None
        if self.lease is None:
            try:
                self.lease = brain.resource_policy.reserve_ram(262144, "Best Work exact wave proof and schedule metadata")
            except NeuralStateResourcePause:
                return _serial(requests, self.cancelled, "qualification-metadata-admission")
        if self.proof is None:
            # These constructors only hold weak owner references/counters.
            # Do not create/arm/bind a global Auto controller or any model.
            if mini:
                from .mini_best_work_wave import MiniBestWorkHost, MiniBestWorkOps
                host = MiniBestWorkHost(brain)
                ops = MiniBestWorkOps(brain, host)
            else:
                from .decoder_execution_native import NativeDecoderExecutionOps
                from .cached_whole_operation_native import NativeCachedWholeOperationOps
                host = NativeDecoderExecutionOps(brain)
                ops = NativeCachedWholeOperationOps(brain, host)
            self.proof = host, ops, WholePathRecorder(), flags.request_id + ":" + flags.turn_id
        proof = self.proof
        host, ops, recorder, owner_session = proof
        resource_owner = brain.resource_policy
        cuda_lanes = None
        if mini:
            host.cuda_lanes = None
        def rng_state():
            result = {"cpu": ops._hash_tensor(torch.get_rng_state())}
            if metal: result[device] = ops._hash_tensor(torch.mps.get_rng_state())
            elif cuda: result[device] = ops._hash_tensor(torch.cuda.get_rng_state(device))
            elif cuda_lanes is not None:
                for name in cuda_lanes.devices:
                    result[name] = ops._hash_tensor(torch.cuda.get_rng_state(name))
            return result
        def observed_serial():
            self.reusable = None
            if pause_requested(): return deferred
            return _serial(requests, self.cancelled, "router-transmission-observer")
        # This preparation is read-only. Unknown extension owners, capacity or
        # unsupported recall identity retain the ordinary path before dispatch.
        try:
            closure = ops._closure()
            if mini and not ops.ready(closure, requests):
                if pause_requested(): return deferred
                return _serial(requests, self.cancelled, "mini-unprepared-frontier")
            live_transmissions = self._live_transmissions(closure)
        except (ValueError, RuntimeError, AttributeError, NeuralStateResourcePause):
            self.reusable = None
            return _serial(requests, self.cancelled, "unqualified-frontier")
        if live_transmissions: return observed_serial()
        if mini and joined_safe and not compare_prefix and _accelerator_join_observers_clear():
            from .mini_connected_cuda_cohort import prepare_mini_best_work_cuda_lanes
            try:
                cuda_lanes = prepare_mini_best_work_cuda_lanes(brain.decoder, closure)
            except InterruptedError:
                raise
            except (ValueError, RuntimeError, OSError, AttributeError):
                cuda_lanes = None
            host.cuda_lanes = cuda_lanes
        def projected_wave(ready):
            return execute_admitted_forward_wave(ready, policy=brain.resource_policy, cancelled=self.cancelled,
                                                 branch_projection=cuda_lanes)
        topology_now = host.topology_sha if mini else lambda: digest(topology_identity(brain._regional_topology()))
        try:
            scope = ops._scope(closure)
            source = ops._state(closure, scope, owner_session)
            code = capture_execution_compatibility(brain.device)["sha256"]
            budget = digest(host._budgets())
            topology = topology_now()
            policy = brain._regional_policy_sha()
            geometry = []
            for request in requests:
                layout = ops._layout(request.window, request.cache) if request.use_cache and request.cache is not None else {
                    "fullPrefix": list(request.window.shape), "useCache": request.use_cache}
                geometry.append({"layout": layout, "cueShape": None if request.cue is None else list(request.cue.shape),
                    "windowDtype": str(request.window.dtype), "cueDtype": None if request.cue is None else str(request.cue.dtype),
                    "layerLoop": request.layer_loop})
            reusable_key = digest([code, source, budget, topology, policy, geometry, device, cuda_home, width, torch.get_num_threads()])
        except (ValueError, RuntimeError, AttributeError, NeuralStateResourcePause):
            self.reusable = None
            return _serial(requests, self.cancelled, "unqualified-frontier")
        def state_now(): return ops._state(closure, scope, owner_session)
        def unchanged():
            if (self.closed or self.cancelled() or not flags.current()
                    or self.proof is not proof or flags.brain is not brain or brain.resource_policy is not resource_owner
                    or state_now() != source or digest(host._budgets()) != budget
                    or brain._regional_policy_sha() != policy
                    or topology_now() != topology
                    or (gpu and not _accelerator_join_observers_clear())
                    or (cuda and qualified_cuda_home(brain, device) != cuda_home)
                    or capture_execution_compatibility(brain.device)["sha256"] != code):
                raise RuntimeError("Best Work complete wave source/policy/runtime changed")
            for request in requests:
                if request.decoder is not brain.decoder or not request.owner_unchanged():
                    raise RuntimeError("Best Work exact wave lost its input/cache owner")
        with brain.working_attention_pager.activate(self.cancelled):
            if pause_requested(): return deferred
            if self._live_transmissions(closure): return observed_serial()
            try: prefix = self._prefix_cohorts(requests) if compare_prefix else ()
            except NeuralStateResourcePause: prefix = ()
            interleave = compare_prefix and not joined_safe and self._prefill_pair(requests)
            if not joined_safe and not prefix and not interleave:
                if pause_requested(): return deferred
                return _serial(requests, self.cancelled, "standard-source-fence")
            if prefix:
                reusable_key = digest([reusable_key, joined_safe, prefix,
                    [request.prefix_coordinates for request in requests],
                    [[ops._hash_tensor(request.window), ops._hash_tensor(request.cue)] for request in requests]])
            if interleave: reusable_key = digest([reusable_key, "owned-prefill-decode"])
            if pause_requested(): return deferred
            if self._live_transmissions(closure): return observed_serial()
            if self.reusable is not None and self.reusable[0] == reusable_key:
                unchanged()
                selected = self.reusable[1]
                rng_before = rng_state()
                inputs_before = digest([[ops._hash_tensor(request.window), ops._hash_tensor(request.cue)] for request in requests])
                if self._live_transmissions(closure): return observed_serial()
                if selected == "serial-prefix-data":
                    from .exact_prefix_reuse import isolated_best_work_prefix_scope
                    with isolated_best_work_prefix_scope(brain) as isolated:
                        observed = self._run_prefix_data(requests, prefix, isolated)
                elif selected == "owned-prefill-decode":
                    observed = self._run_prefill_decode(requests)
                elif selected == "mini-cuda-lanes":
                    observed = projected_wave(requests)
                else:
                    observed = (execute_admitted_forward_wave(requests, policy=brain.resource_policy, cancelled=self.cancelled)
                        if selected is True else _serial(requests, self.cancelled, "qualified-wave-not-faster"))
                unchanged()
                if (rng_state() != rng_before
                        or digest([[ops._hash_tensor(request.window), ops._hash_tensor(request.cue)] for request in requests]) != inputs_before):
                    raise RuntimeError("inferred decoder wave changed actual input or process sampling RNG")
                return {**observed, "qualification": "inferred-schedule-same-declared-range-new-values",
                    "freshEqualityMeasured": False, "wholeSearchSpeedMeasured": False,
                    **({"concurrentRejection": self.reusable[2]} if len(self.reusable) > 2 else {})}
            def frontier():
                return digest([[ops._hash_tensor(request.window), ops._hash_tensor(request.cue),
                    None if request.cache is None else ops.cache_sha(request.cache),
                    self._metadata(ops, request.invocation.metadata_view())] for request in requests])
            window_state = frontier()
            rng = rng_state()
            input_state = digest([[ops._hash_tensor(request.window), ops._hash_tensor(request.cue)] for request in requests])
            identity = {"ownerId": brain.brain_id, "ownerSessionId": owner_session,
                "workKind": "complete-private-connected-decoder-wave", "stageCoverage": list(STAGES),
                "workloadSha256": window_state, "geometrySha256": digest(geometry),
                "samplingContractSha256": digest({"draws": 0, "deviceRng": rng, "code": code,
                    "returns": ["all-logits", "all-cache-activity", "all-invocation-state"], "width": width}),
                "policySha256": policy, "topologySha256": topology, "budgetSha256": budget,
                "cache": {"heat": "warm", "backendInitialization": "warm", "logicalStateSha256": window_state},
                "nativeState": source}
            modes = (("serial",) + (("joined",) if joined_safe else ()) + (("serial-prefix-data",) if prefix else ())
                + (("owned-prefill-decode",) if interleave else ()) + (("mini-cuda-lanes",) if cuda_lanes is not None else ()))
            prefix_index = modes.index("serial-prefix-data") if prefix else None
            # The CUDA route changes only the current home's submission
            # schedule. It cannot grant another device or new fallback rights.
            backend_mode = ("native-metal" if metal else "cuda-home-private-streams" if cuda and cuda_home[3] == 0
                else "cuda-home-owner-stream" if cuda else "native-cpu")
            candidates = [{"planSha256": digest([reusable_key, mode]),
                "backendMode": "mini-regional-cuda-wave" if mode == "mini-cuda-lanes" else backend_mode,
                "asyncDevices": list(cuda_lanes.devices) if mode == "mini-cuda-lanes" else [device] if gpu else [],
                "supported": True, "fallbackAcknowledged": False} for mode in modes]
            receipts, expected = [], None
            complete_cost = {mode: [] for mode in modes} if prefix or interleave or gpu or cuda_lanes is not None else None
            # Existing conservative three-sample nonoverlapping latency gate;
            # rotate the third plan when present, keeping the first serial
            # observation as the exact reference.
            rejected_cuda = False
            for sample in range(3):
                order = ((0, 1, 2), (1, 2, 0), (2, 0, 1))[sample] if len(modes) == 3 else (
                    (0, 1) if sample % 2 == 0 else (1, 0))
                for index in order:
                    unchanged()
                    mode, environment = modes[index], nullcontext()
                    if mode == "mini-cuda-lanes" and rejected_cuda:
                        continue
                    if prefix:
                        from .exact_prefix_reuse import isolated_best_work_prefix_scope
                        environment = isolated_best_work_prefix_scope(brain)
                    outside_started = perf_counter_ns() if complete_cost is not None else 0
                    mismatch = False
                    receipt = None
                    try:
                        with environment as private:
                            with host.observation_resources({**candidates[index], "executionDevice": device}, budget) as resources:
                                observer = recorder.begin(identity, candidates[index], synchronize=host.synchronize,
                                    counters=host.counters, resources=resources)
                                with ExitStack() as activity:
                                    trials = self._forks(ops, requests, activity)
                                    observer.stage_completed(STAGES[0])
                                    # A late live observer must not consume
                                    # unpublished events from any trial.
                                    with suppress_router_transmission_observation():
                                        if mode == "serial-prefix-data":
                                            observed = self._run_prefix_data(trials, prefix, private)
                                        elif mode == "joined":
                                            observed = execute_admitted_forward_wave(trials,
                                                policy=brain.resource_policy, cancelled=self.cancelled)
                                        elif mode == "owned-prefill-decode":
                                            observed = self._run_prefill_decode(trials)
                                        elif mode == "mini-cuda-lanes":
                                            observed = projected_wave(trials)
                                        else:
                                            observed = _serial(trials, self.cancelled, "reference")
                                    observer.stage_completed(STAGES[1])
                                    contract = self._contract(ops, trials)
                                    mismatch = expected is not None and expected != contract
                                    if expected is None: expected = contract
                                    if rng_state() != rng:
                                        raise RuntimeError("pure decoder wave changed process sampling RNG")
                                    observer.stage_completed(STAGES[2])
                                if private is not None: private.close()
                                observer.stage_completed(STAGES[3])
                                unchanged()
                                receipt = observer.finish(native_state_after=state_now(), output_contract_sha256=contract,
                                    status="failed" if mismatch else "completed", error="complete-wave-equality" if mismatch else None)
                                ineligible = None
                                if mode == "joined" and observed.get("parallelWaves", 0) == 0:
                                    ineligible = "joined-wave-resource-fallback"
                                if mode == "serial-prefix-data" and observed.get("prefixDataHits", 0) == 0:
                                    ineligible = "no-exact-prefix-data-hit"
                                if mode == "owned-prefill-decode" and observed.get("ownedPrefillCuts", 0) <= 1:
                                    ineligible = "no-owned-prefill-decode-cut"
                                if mode == "mini-cuda-lanes" and observed.get("projectedWaves", 0) == 0:
                                    ineligible = "no-concurrent-regional-cuda-projections"
                                if ineligible is not None:
                                    receipt["eligible"] = False
                                    receipt["ineligibleReasons"].append(ineligible)
                                    receipt["receiptSha256"] = digest({key: value for key, value in receipt.items() if key != "receiptSha256"})
                                if complete_cost is not None and receipt["eligible"]:
                                    # Appended after the observation admission
                                    # and the isolated context both unwind.
                                    measure_complete = True
                                else:
                                    measure_complete = False
                    except NeuralStateResourcePause as error:
                        # A refused optional prefix calibration never starts
                        # or retries a live forward; keep the other receipts.
                        if mode not in ("serial-prefix-data", "owned-prefill-decode", "mini-cuda-lanes"): raise
                        if mode == "mini-cuda-lanes" and getattr(error, "retirement_owner", None) is not None: raise
                        unchanged()
                        measure_complete = False
                        receipt = None
                    except (ValueError, RuntimeError, OSError) as error:
                        if (mode != "mini-cuda-lanes" or isinstance(error, InterruptedError)
                                or getattr(error, "retirement_owner", None) is not None
                                or getattr(error, "cleanup_error", None) is not None):
                            raise
                        unchanged()
                        measure_complete = False
                        receipt = None
                        rejected_cuda = True
                    if receipt is not None: receipts.append(receipt)
                    if complete_cost is not None and measure_complete:
                        complete_cost[mode].append(perf_counter_ns() - outside_started)
                    if frontier() != window_state or rng_state() != rng:
                        raise RuntimeError("private wave trial mutated its actual input/cache/invocation frontier or process RNG")
                    if pause_requested(): return deferred
                    if self._live_transmissions(closure): return observed_serial()
                    if mismatch:
                        if mode == "mini-cuda-lanes":
                            rejected_cuda = True
                            continue  # Keep comparing the two independent CPU schedules.
                        # An isolated optimization disagreement is not a
                        # failed ordinary reply. Only after proving untouched
                        # actual source/frontier/RNG may its original requests
                        # execute once on their serial reference path.
                        unchanged()
                        observed = _serial(requests, self.cancelled, "concurrent-equality-rejected")
                        if (rng_state() != rng
                                or digest([[ops._hash_tensor(request.window), ops._hash_tensor(request.cue)] for request in requests]) != input_state):
                            raise RuntimeError("serial reference changed actual input or process sampling RNG")
                        unchanged()
                        self.reusable = (reusable_key, False, "isolated-complete-wave-equality-mismatch")
                        return {**observed, "qualification": "concurrent-equality-rejected-serial-reference-retained",
                            "freshEqualityMeasured": False, "concurrentEqualityRejected": True,
                            "wholeSearchSpeedMeasured": False}
            issued = {id(receipt): receipt for receipt in receipts}
            proposal = select_whole_path_candidate(receipts, identity=identity, current_candidate=candidates[0],
                verify_receipt=lambda receipt: issued.get(id(receipt)) is receipt)
            if gpu and proposal["proposedCandidate"] == candidates[1]:
                costs, control = complete_cost["joined"], complete_cost["serial"]
                if len(costs) != 3 or len(control) != 3 or min(costs) <= 0 or max(costs) >= min(control):
                    proposal = select_whole_path_candidate((receipt for receipt in receipts if receipt["candidate"] == candidates[0]),
                        identity=identity, current_candidate=candidates[0], verify_receipt=lambda receipt: issued.get(id(receipt)) is receipt)
            if prefix_index is not None and proposal["proposedCandidate"] == candidates[prefix_index]:
                costs = complete_cost["serial-prefix-data"]
                controls = [complete_cost[mode] for mode in ("serial", "joined") if len(complete_cost.get(mode, ())) >= 3]
                if (len(costs) != 3 or len(complete_cost["serial"]) != 3 or min(costs) <= 0
                        or any(min(control) <= 0 or max(costs) >= min(control) for control in controls)):
                    proposal = select_whole_path_candidate((receipt for receipt in receipts if receipt["candidate"] != candidates[prefix_index]),
                        identity=identity, current_candidate=candidates[0], verify_receipt=lambda receipt: issued.get(id(receipt)) is receipt)
            if interleave and proposal["proposedCandidate"] == candidates[modes.index("owned-prefill-decode")]:
                costs, control = complete_cost["owned-prefill-decode"], complete_cost["serial"]
                if len(costs) != 3 or len(control) != 3 or min(costs) <= 0 or max(costs) >= min(control):
                    proposal = select_whole_path_candidate((receipt for receipt in receipts
                        if receipt["candidate"] != candidates[modes.index("owned-prefill-decode")]),
                        identity=identity, current_candidate=candidates[0], verify_receipt=lambda receipt: issued.get(id(receipt)) is receipt)
            if cuda_lanes is not None and proposal["proposedCandidate"] == candidates[modes.index("mini-cuda-lanes")]:
                costs = complete_cost["mini-cuda-lanes"]
                controls = [complete_cost["serial"]] + ([complete_cost["joined"]] if len(complete_cost["joined"]) == 3 else [])
                if (len(costs) != 3 or min(costs) <= 0
                        or any(len(control) != 3 or min(control) <= 0 or max(costs) >= min(control) for control in controls)):
                    proposal = select_whole_path_candidate((receipt for receipt in receipts
                        if receipt["candidate"] != candidates[modes.index("mini-cuda-lanes")]),
                        identity=identity, current_candidate=candidates[0], verify_receipt=lambda receipt: issued.get(id(receipt)) is receipt)
            proposed = proposal["proposedCandidate"]
            mode = modes[candidates.index(proposed)]
            selected = False if mode == "serial" else True if mode == "joined" else mode
            unchanged()
            if pause_requested(): return deferred
            if self._live_transmissions(closure): return observed_serial()
            # Adoption chooses only this execution schedule. It neither
            # changes manual routes nor replaces learned state or any device.
            if selected == "serial-prefix-data":
                from .exact_prefix_reuse import isolated_best_work_prefix_scope
                with isolated_best_work_prefix_scope(brain) as private:
                    observed = self._run_prefix_data(requests, prefix, private)
            elif selected == "owned-prefill-decode":
                observed = self._run_prefill_decode(requests)
            elif selected == "mini-cuda-lanes":
                observed = projected_wave(requests)
            else:
                observed = (execute_admitted_forward_wave(requests, policy=brain.resource_policy, cancelled=self.cancelled)
                    if selected is True else _serial(requests, self.cancelled, "qualified-wave-not-faster"))
            if (self._contract(ops, requests) != expected or rng_state() != rng
                    or digest([[ops._hash_tensor(request.window), ops._hash_tensor(request.cue)] for request in requests]) != input_state):
                raise RuntimeError("actual Best Work consumer diverged from its complete decoder wave proof")
            unchanged()
            self.reusable = (reusable_key, selected)
            speedup = (observed.get("prefixDataHits", 0) if selected == "serial-prefix-data" else
                observed.get("parallelWaves", 0) if selected is True else
                observed.get("projectedWaves", 0) if selected == "mini-cuda-lanes" else
                observed.get("ownedPrefillCuts", 0) if selected == "owned-prefill-decode" else 0)
            return {**observed, "qualification": "exact-complete-decoder-wave-equality-and-timing",
                "freshEqualityMeasured": True, "speedupVerified": speedup > 0,
                "wholeSearchSpeedMeasured": False, "selectionReason": proposal["reason"],
                "referenceEvidence": proposal["baselineEvidence"], "concurrentEvidence": proposal["candidateEvidence"]}
