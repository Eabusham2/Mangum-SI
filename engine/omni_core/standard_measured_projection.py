"""Same packed Standard operations, measured across eligible native devices.

This is operation placement, not architecture/owner migration. Home outputs
keep the caller's device and dtype; transfer and assembly are part of each
candidate. Only sealed built-in pure operators may be sampled.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextvars import copy_context
import hashlib
import json
import threading
import weakref

import torch

from .cooperative_projection import (_Controller, _GpuRunner, _OptionalRunner, _GraphRunner,
    _CpuFastPlan, _check, _physical, _projection_interface, _optional_identity, _sync, _device, _OPTIONAL,
    cpu_row_contract, cpu_row_current, cpu_row_variants)
from .measured_cooperative_search import MeasuredCooperativeSearch, CandidateUnavailable, candidate_capacity_denied
from .operation_auto_registry import PRIVATE_OPERATION
from .packed_native_kernel import is_original_standard_operator


_FITTED_GRAPH_BINDING = "standard16-graph-receipt"


def _fitted_graph_receipt(policy, runner):
    from .graph_npu import GraphNpuUnavailable, get_graph_npu_runtime
    device = runner.row["executionDevice"]
    try:
        runtime = get_graph_npu_runtime(device, policy=policy)
        receipt = runtime.require()
    except GraphNpuUnavailable:
        return None
    if (receipt.execution_device != device or receipt.runtime != runner.row.get("projectionRuntime")
            or receipt.exact_integer_digits is not True or receipt.operations != ("standard16-i8-forward",)):
        return None
    return (weakref.ref(runtime), receipt, id(receipt))


def _same_result(value, reference):
    if value.dtype != reference.dtype or value.shape != reference.shape:
        return False
    if value.is_floating_point():
        return torch.equal(value.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8))
    return torch.equal(value, reference)


def _float_math(activity, signs, states, width, rows, *, transpose, accumulator, cancelled):
    """Ordered scalar reduction, decoding only an integer coefficient vector."""
    output_width = width if transpose else rows
    result = torch.zeros((activity.shape[0], output_width), dtype=accumulator, device=activity.device)
    if transpose:
        for column in range(width):
            if column % 16 == 0:
                _check(cancelled)
            codes = (signs[:, column // 4].to(torch.int32) >> ((column % 4) * 2)) & 3
            if bool((codes == 3).any().item()):
                raise ValueError("reserved packed Standard sign")
            coefficients = (codes - 1) * (1 if states is None else (states[:, column].to(torch.int32) & 15) + 1)
            for row in range(rows):
                if row % 16 == 0:
                    _check(cancelled)
                result[:, column].add_(activity[:, row].to(accumulator) * coefficients[row].to(accumulator))
    else:
        for column in range(width):
            if column % 16 == 0:
                _check(cancelled)
            codes = (signs[:, column // 4].to(torch.int32) >> ((column % 4) * 2)) & 3
            if bool((codes == 3).any().item()):
                raise ValueError("reserved packed Standard sign")
            coefficients = (codes - 1) * (1 if states is None else (states[:, column].to(torch.int32) & 15) + 1)
            result.add_(activity[:, column:column + 1].to(accumulator) * coefficients.to(accumulator).unsqueeze(0))
    _check(cancelled)
    if accumulator == torch.float64 and activity.dtype in {torch.float16, torch.bfloat16}:
        result = result.to(torch.float32)
    return result.to(dtype=activity.dtype)


class _FloatingRunner(_GpuRunner):
    def project(self, activity, signs, states, width, rows, *, transpose, accumulator, cancelled):
        if self.device == "mps" and accumulator == torch.float64:
            raise CandidateUnavailable("Metal cannot preserve the original FP64 reduction law")
        if self.device.startswith("npu:"):
            import os
            if os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE") != "1":
                raise CandidateUnavailable("NPU native CPU fallback must be disabled")
        amount = activity.numel() * activity.element_size() + signs.numel() + (0 if states is None else states.numel())
        amount += activity.shape[0] * (width if transpose else rows) * 24 + 2 * 1024 * 1024
        def compute(window):
            from .optional_packed_kernels import _optional_native_dispatch
            with _optional_native_dispatch(self.device, strict_composites=True):
                incoming = window.keep(activity.to(self.device, copy=True))
                packed = window.keep(signs.to(self.device, copy=True))
                strength = None if states is None else window.keep(states.to(self.device, copy=True))
                value = window.keep(_float_math(incoming, packed, strength, width, rows,
                    transpose=transpose, accumulator=accumulator, cancelled=cancelled))
                result = torch.empty(value.shape, dtype=value.dtype, device="cpu")
                result.copy_(value)
                _sync(self.device)
                _check(cancelled)
                return result
        try:
            return self.run_owned(amount, compute, cleanup_files=(__file__,))
        except RuntimeError as error:
            if getattr(error, "retirement_owner", None) is not None:
                raise
            if getattr(error, "cooperative_projection_capacity_denied", False):
                raise CandidateUnavailable("current device allocation cannot admit the trial") from error
            raise


class _StandardSearch:
    def __init__(self, policy):
        self.policy = policy
        self.controller = _Controller(policy)
        self.search = MeasuredCooperativeSearch(reserve_ram=policy.reserve_ram)
        self.floating, self.float_proofs = {}, set()
        self.lock, self.executor, self.closed = threading.RLock(), None, False
        self.closing, self.hint_owners = False, weakref.WeakSet()
        self.last = None

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closing = True
            for owner in tuple(self.hint_owners):
                hint = owner.__dict__.get("_cooperative_cpu_projection")
                if hint is not None and hint.get("measured_search") is self.search:
                    owner.__dict__.pop("_cooperative_cpu_projection", None)
            self.hint_owners.clear()
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
                self.executor = None
            self.controller.close()
            for runner in self.floating.values():
                runner.close()
            self.search.close()
            self.closed = True

    def _return_home(self, value, home, pager):
        if value.device == home:
            return value
        if home.type != "cpu":
            amount = value.numel() * value.element_size()
            admission = getattr(pager, "reserve_admission", None)
            if callable(admission):
                admission(amount, home)
            self.policy.require_device(str(home), amount, "measured packed result return to original home")
        return value.to(device=home)

    def _cpu_hint(self, owner, pager, function, activity, width, rows, transpose, key, cadence,
                  *, cpu_only_leaf=False):
        hint = _CpuFastPlan(policy=self.policy, settings=self.policy.device_resources.settings, pager=pager,
            geometry=(activity.shape[0], width, rows), function=function, code=function.__code__,
            dtype=activity.dtype, transpose=transpose, uses=0, cadence=cadence,
            measured_search=self.search, measured_key=key, cpu_row_workers=1,
            cpu_row_allowance=(torch.get_num_threads() if activity.dtype == torch.int8 and not transpose else None))
        if cpu_only_leaf:
            hint["cpu_only_leaf"] = True
        try:
            self.hint_owners.add(owner)
        except TypeError:
            return
        owner.__dict__["_cooperative_cpu_projection"] = hint
        self.policy._cooperative_cpu_winners = True

    def _fitted_gpu(self, key):
        """Inspect an existing exact winner without registering or fitting a route."""
        from .cooperative_projection import _GpuReceipt, _KEY
        from .regional_execution import RegionalExecutionConsumer
        manager = self.policy.device_resources
        if (self.closed or self.closing or self.search.closed or manager is None
                or getattr(self.policy, "_cooperative_projection_auto", False) is not True
                or (manager.settings.get("regionalExecution") or {}).get("enabled")):
            return None
        provider = getattr(manager, "regional_execution_provider", None)
        if provider is not None and (getattr(provider, "__func__", None) is not RegionalExecutionConsumer.status
                or type(provider.__self__) is not RegionalExecutionConsumer or provider.__self__.active):
            return None
        state = self.search.states.get(key)
        # This private leaf only replays paid Torch/graph routes. Do not
        # substitute Torch for a public full-window native variant.
        if state is None or state["uses"] >= state["cadence"] or state.get("nativeWindowVariants"):
            return None
        committed = state["committed"]
        if committed is None:
            return None
        plan, axis = committed
        if (len(plan) != 1 or axis not in {"samples", "rows"}
                or plan[0][1:] != (0, key[5] if axis == "samples" else key[7])):
            return None
        device = plan[0][0]
        runner = self.controller.runners.get(device)
        optional = type(runner) is _OptionalRunner
        graph = type(runner) is _GraphRunner
        if graph:
            if (runner.policy is not self.policy or runner.row.get("projectionOnly") is not True
                    or runner.row.get("executionDevice") != device or not _projection_interface(runner.row)
                    or key[4] != "cpu" or key[8:10] != (str(torch.int8), False)):
                return None
        elif (not (optional and runner.row.get("backend") in _OPTIONAL
                 or type(runner) is _GpuRunner and (device == "mps" or device.startswith("cuda:")))
                or runner.closed or runner.pending or runner._execution_mode != "torch"
                or type(runner.receipt) is not _GpuReceipt or runner.receipt.key is not _KEY):
            return None
        try:
            binding, rows = self.controller._identity(manager, remember=False)
        except InterruptedError:
            raise
        except RuntimeError:
            return None  # No current reviewed topology to replay.
        receipt_identity = (binding, key[3])
        if optional: receipt_identity = (receipt_identity, _optional_identity(runner.row))
        if (state["binding"][:2] != (binding, key[1])
                or not any(row["executionDevice"] == device and _physical(row) == _physical(runner.row) for row in rows)):
            return None
        if graph:
            suffix = state["binding"][-1]
            receipt = _fitted_graph_receipt(self.policy, runner)
            if (receipt is None or type(suffix) is not tuple or len(suffix) != 2
                    or suffix[0] != _FITTED_GRAPH_BINDING or dict(suffix[1]).get(device) != receipt):
                return None
            return state, runner, (id(state), id(runner), state["binding"], committed, receipt, "graph-npu")
        if runner.receipt.identity != receipt_identity:
            return None
        return state, runner, (id(state), id(runner), state["binding"], committed, receipt_identity, "torch")

    def fitted_gpu_current(self, key, identity):
        with self.lock, self.search.lock:
            fitted = self._fitted_gpu(key)
            return fitted is not None and fitted[2] == identity

    def replay_fitted_gpu(self, scope, function, activity, signs, states, width, rows, owner, pager):
        """Same paid full-shape GPU handoff as the selected public route."""
        from .fitted_standard_projection import FittedGpuLeaf
        from .graph_npu import GraphNpuUnavailable
        from .graph_npu_projection import _projection_cancelled
        from .regional_execution import _ACTIVE_REGIONAL
        if (not is_original_standard_operator(function) or torch.is_grad_enabled() or activity.is_inference()
                or signs.is_inference() or states is not None and states.is_inference()
                or activity.device.type != "cpu" or activity.dtype != torch.int8 or activity.ndim != 2
                or activity.shape[-1] != width or not activity.is_contiguous() or signs.dtype != torch.uint8
                or signs.device != activity.device or tuple(signs.shape) != (rows, (width + 3) // 4)
                or not signs.is_contiguous() or states is not None and (states.dtype != torch.uint8
                    or states.device != activity.device or tuple(states.shape) != (rows, width) or not states.is_contiguous())
                or _ACTIVE_REGIONAL.get() is not None):
            return None
        key = (id(owner), id(pager), id(function), id(function.__code__), "cpu",
               activity.shape[0], width, rows, str(torch.int8), False, str(torch.float64))
        with self.lock, self.search.lock, self.controller.cpu_operation():
            fitted = self._fitted_gpu(key)
            if fitted is None:
                return None
            state, runner, fingerprint = fitted
            contract = cpu_row_contract(function, activity, signs, states, width, rows)
            binding = state["binding"]
            if (type(binding[-1]) is tuple and len(binding[-1]) == 2 and binding[-1][0] == _FITTED_GRAPH_BINDING):
                binding = binding[:-1]
            if len(binding) != 2:
                if contract is None:
                    return None
                sign_source = contract["source"][1]
                if binding[2:] != (contract["identity"], sign_source[1], sign_source[3]):
                    return None
            leaf = FittedGpuLeaf(weakref.ref(self), key, fingerprint)
            if not scope.can_run(leaf):
                return None
            policy_stop = _projection_cancelled(self.policy)
            def stopped(): return scope.stopped() or policy_stop()
            def source(): return (getattr(pager, "mutation_revision", None), activity._version, signs._version,
                                   None if states is None else states._version)
            original = source()
            host_bytes = activity.numel() + signs.numel() + (0 if states is None else states.numel())
            host_bytes += activity.shape[0] * rows * 8 * 4 + 2 * 65536
            try:
                _check(stopped)
                with self.policy.reserve_ram(host_bytes, "measured packed input staging and joined output"):
                    a, s = activity.to("cpu").contiguous(), signs.to("cpu").contiguous()
                    t = None if states is None else states.to("cpu").contiguous()
                    output = torch.empty((activity.shape[0], rows), dtype=torch.int64)
                    settings = {"fitted_graph": fingerprint[-2]} if fingerprint[-1] == "graph-npu" else {"implementation": "torch"}
                    output.copy_(runner.execute(function, a, s, t, width, rows, stopped, **settings))
                    _check(stopped)
                    result = self._return_home(output, activity.device, pager)
                if source() != original or not self.fitted_gpu_current(key, fingerprint):
                    scope.missed = True
                    return None
                _check(stopped)
            except (RuntimeError, MemoryError) as error:
                if (getattr(error, "retirement_owner", None) is not None
                        or not (isinstance(error, GraphNpuUnavailable) or candidate_capacity_denied(error))):
                    raise
                scope.missed = True
                return None
            scope.completed.append(leaf)
            return result

    def execute(self, function, activity, signs, states, width, rows, owner, *, transpose, cancelled):
        with self.lock, self.controller.cpu_operation():
            if self.closed or self.closing:
                raise RuntimeError("Standard operation search has been retired")
            pager = getattr(owner, "_native_core_pager", None) or getattr(owner, "_router_state_pager", None)
            home, name = activity.device, _device(activity.device)
            integer = activity.dtype == torch.int8 and not transpose
            accumulator = torch.float64 if home.type == "cpu" or activity.dtype == torch.float64 else torch.float32
            binding, candidates = self.controller._identity(self.policy.device_resources)
            signature = (getattr(pager, "mutation_revision", None), signs._version,
                         None if states is None else states._version)
            def current():
                return signature == (getattr(pager, "mutation_revision", None), signs._version,
                    None if states is None else states._version) and self.controller._identity(self.policy.device_resources)[0] == binding
            key = (id(owner), id(pager), id(function), id(function.__code__), name,
                   activity.shape[0], width, rows, str(activity.dtype), transpose, str(accumulator))
            cpu_choice = next((choice for choice in self.policy.device_resources.settings.get("allocations", ())
                               if choice.get("deviceId") == "ram:system"), None)
            cpu_enabled = cpu_choice is None or cpu_choice.get("enabled") is True
            cpu_contract = (cpu_row_contract(function, activity, signs, states, width, rows)
                if integer and name == "cpu" and cpu_enabled else None)
            if cpu_contract is not None:
                prior_current = current
                def current():
                    return prior_current() and cpu_row_current(cpu_contract, function, activity, signs, states)
            names, unavailable = ([name] if name == "cpu" or not cpu_enabled else ["cpu", name]), []
            graph_receipts = {}
            for row in candidates:
                target = row["executionDevice"]
                if row.get("projectionOnly") and not integer:
                    unavailable.append((target, "graph runtime exposes exact integer projections only"))
                    continue
                try:
                    if integer:
                        runner = self.controller.runners.get(target)
                        if runner is None or _physical(runner.row) != _physical(row):
                            if runner is not None:
                                runner.close()
                            cls = _GraphRunner if row.get("projectionOnly") else _OptionalRunner if row["backend"] in _OPTIONAL else _GpuRunner
                            runner = self.controller.runners[target] = cls(self.policy, row)
                        runner.qualify(function, (binding, id(function.__code__)), cancelled)
                        if type(runner) is _GraphRunner:
                            receipt = _fitted_graph_receipt(self.policy, runner)
                            if receipt is None:
                                raise CandidateUnavailable("integrated NPU has no current exact receipt")
                            graph_receipts[target] = receipt
                    else:
                        if target == "mps" and accumulator == torch.float64:
                            raise CandidateUnavailable("Metal has no FP64 arithmetic for this operation law")
                        runner = self.floating.get(target)
                        if runner is None or _physical(runner.row) != _physical(row):
                            if runner is not None:
                                runner.close()
                            runner = self.floating[target] = _FloatingRunner(self.policy, row)
                        proof = (binding, target, _optional_identity(row), transpose, str(accumulator), str(activity.dtype))
                        if proof not in self.float_proofs:
                            magnitude = 2048. if activity.dtype == torch.float16 else 8388608.
                            a = torch.tensor([[1., -2., .125, magnitude, -magnitude, 0., 3., 1., -1.]], dtype=activity.dtype)
                            s = torch.tensor([[0x64, 0x49, 0x51], [0x56, 0x61, 0x51]], dtype=torch.uint8)
                            t = torch.arange(18, dtype=torch.uint8).reshape(2, 9)
                            if transpose:
                                a = a[:, :2].contiguous()
                            expected = _float_math(a, s, t, 9, 2, transpose=transpose, accumulator=accumulator, cancelled=cancelled)
                            if accumulator == torch.float64:
                                expected = function(a, s, t, 9, 2, validate_reserved=False)
                            value = runner.project(a, s, t, 9, 2, transpose=transpose, accumulator=accumulator, cancelled=cancelled)
                            if not _same_result(value, expected):
                                raise CandidateUnavailable("native operation failed its ordered precision contract")
                            if activity.dtype == torch.float64 and not transpose:
                                edge_a = torch.tensor([[-15., 1. + 2. ** -52]], dtype=torch.float64)
                                edge_s = torch.tensor([[0x5a]], dtype=torch.uint8)
                                edge_t = torch.tensor([[0, 14]], dtype=torch.uint8)
                                expected_edge = function(edge_a, edge_s, edge_t, 2, 1, validate_reserved=False)
                                actual_edge = runner.project(edge_a, edge_s, edge_t, 2, 1, transpose=False,
                                    accumulator=accumulator, cancelled=cancelled)
                                if not _same_result(actual_edge, expected_edge):
                                    raise CandidateUnavailable("native operation differs from the actual CPU ABI contraction law")
                            self.float_proofs.add(proof)
                    if target not in names:
                        names.append(target)
                except InterruptedError:
                    raise
                except (RuntimeError, ValueError, NotImplementedError) as error:
                    if getattr(error, "retirement_owner", None) is not None:
                        raise
                    unavailable.append((target, str(error)))
            if names == [name] and cpu_contract is None:
                # No alternate arithmetic law is available. Do not benchmark
                # the same original operation three times or serialize its
                # normal execution behind optional search metadata.
                # A literal CPU-only scope with no pool to retire cannot
                # change placement through a release callback. Recheck its
                # packed source and settings without rediscovering hardware.
                plain_cpu_settings = None
                if name == "cpu" and not candidates and self.controller._executor_lease is None:
                    plain_cpu_settings = (binding[2] if type(binding) is tuple and len(binding) == 4
                        and type(binding[2]) is str else json.dumps(
                            self.policy.device_resources.settings, sort_keys=True, separators=(",", ":")))
                # Only ordinary Torch activations expose this known version
                # law. Inference tensors and custom adapters stay compatible.
                activity_revision = (activity._version
                    if type(activity) is torch.Tensor and not activity.is_inference() else None)

                def require_current_incumbent():
                    _check(cancelled)
                    if plain_cpu_settings is None:
                        valid = self.controller._identity(self.policy.device_resources)[0] == binding
                    else:
                        valid = (json.dumps(self.policy.device_resources.settings, sort_keys=True,
                                            separators=(",", ":")) == plain_cpu_settings)
                    # The fresh device binding can itself invoke the original
                    # resource callbacks. Check all operand versions after it.
                    _check(cancelled)
                    if (not valid or signature != (getattr(pager, "mutation_revision", None), signs._version,
                            None if states is None else states._version)
                            or (activity_revision is not None and activity._version != activity_revision)):
                        raise RuntimeError("measured cooperative source binding changed")

                self.controller.retire_unused_cpu_pool(((name, 0, rows),))
                require_current_incumbent()
                value = function(activity, signs, states, width, rows, validate_reserved=False)
                try:
                    require_current_incumbent()
                except BaseException:
                    value = None
                    raise
                self.last = {"selectionScope": "incumbent-only-no-compatible-alternative", "complete": True,
                    "selectedDevices": [name], "eligibleDevices": [name], "homeDevice": name,
                    "unavailableCandidates": unavailable, "answersCached": False,
                    "wholeBrainSpeedMeasured": False, "precisionChanged": False, "recalibrationCalls": 256}
                if name == "cpu":
                    self._cpu_hint(owner, pager, function, activity, width, rows, transpose, key, 256,
                        cpu_only_leaf=integer and cpu_enabled and plain_cpu_settings is not None)
                return value
            output_width = width if transpose else rows
            output_dtype = torch.int64 if integer else activity.dtype
            native_variants, native_declined = {}, set()
            qualifier, qualifier_lease, qualifier_outputs = None, None, 0
            qualifier_bytes = activity.shape[0] * rows * 8 * 2
            def begin_qualification():
                nonlocal qualifier, qualifier_lease
                from .generation_history import _HistoryPromise, retry_generation_history_cleanup
                retry_generation_history_cleanup()
                pending = _HistoryPromise(None)  # Metadata failure cannot orphan an issued lease.
                lease = self.policy.reserve_ram(qualifier_bytes, "CPU row qualification retained outputs")
                if lease is None: raise CandidateUnavailable("CPU qualifier outputs have no current RAM promise")
                pending.lease = lease
                qualifier_lease, qualifier = lease, pending
            def run(plan, axis, stop):
                nonlocal qualifier_outputs
                _check(stop)
                if len(plan) == 1 and plan[0][0] == name:
                    result = function(activity, signs, states, width, rows, validate_reserved=False)
                    if qualifier is not None:
                        qualifier.bind(result)
                        qualifier_outputs += 1
                        if qualifier_outputs == 3:
                            # Here ref + previous loop value + this filled
                            # direct result really coexist (3Q). Only the NEW
                            # extra2Q is marked; no estimate/preflight earns
                            # credit before a later verified family RSS sample.
                            mark = getattr(qualifier_lease, "mark_allocated", None)
                            if callable(mark): mark(qualifier_bytes)
                    return result
                if cpu_contract is not None and sum(target == "cpu" for target, _first, _end in plan) > 1:
                    with self.controller.lock:
                        self.controller._dispatch_binding = binding
                        return self.controller._run(plan, axis, function, activity, signs, states,
                            width, rows, stop, cpu_contract=cpu_contract)
                host_bytes = activity.numel() * activity.element_size() + signs.numel() + (0 if states is None else states.numel())
                host_bytes += activity.shape[0] * output_width * 8 * (len(plan) + 3) + 65536 * (len(plan) + 1)
                with self.policy.reserve_ram(host_bytes, "measured packed input staging and joined output"):
                    a = activity.to("cpu").contiguous()
                    s = signs.to("cpu").contiguous()
                    t = None if states is None else states.to("cpu").contiguous()
                    output = (torch.zeros if axis == "reduction" else torch.empty)((activity.shape[0], output_width), dtype=output_dtype)
                    stopping = threading.Event()
                    def stopped():
                        return stopping.is_set() or stop()
                    stopped.wait = stopping.wait
                    def piece(part):
                        target, first, end = part
                        local_a, local_s, local_t, local_width, local_rows = a, s, t, width, rows
                        if axis == "samples":
                            local_a = a[first:end].contiguous()
                        elif axis == "rows":
                            local_s = s[first:end].contiguous()
                            local_t = None if t is None else t[first:end].contiguous()
                            local_rows = end - first
                        else:
                            c0, c1 = first * 4, min(width, end * 4)
                            local_s = s[:, first:end].contiguous()
                            local_t = None if t is None else t[:, c0:c1].contiguous()
                            local_width = c1 - c0
                            if not transpose:
                                local_a = a[:, c0:c1].contiguous()
                        with torch.no_grad():
                            _check(stopped)
                            if target == "cpu":
                                value = (function(local_a, local_s, local_t, local_width, local_rows, validate_reserved=False)
                                    if integer or accumulator == torch.float64 else _float_math(local_a, local_s, local_t,
                                        local_width, local_rows, transpose=transpose, accumulator=accumulator, cancelled=stopped))
                            elif integer:
                                runner = self.controller.runners[target]
                                if target in graph_receipts:
                                    from .graph_npu import GraphNpuUnavailable
                                    try:
                                        value = runner.execute(function, local_a, local_s, local_t, local_width,
                                            local_rows, stopped, fitted_graph=graph_receipts[target])
                                    except GraphNpuUnavailable as error:
                                        if getattr(error, "retirement_owner", None) is not None: raise
                                        raise CandidateUnavailable("integrated NPU lost its exact fitted receipt") from error
                                elif (len(plan) == 1 and local_width == width and local_rows == rows
                                        and local_a.shape[0] == activity.shape[0]
                                        and (implementation := native_variants.get(target, "torch")) != "torch"):
                                    if target in native_declined:
                                        raise CandidateUnavailable("Standard native variant already declined this operation")
                                    try:
                                        value = runner.execute_standard_native_variant(function, local_a, local_s, local_t,
                                            local_width, local_rows, stopped, implementation=implementation)
                                    except CandidateUnavailable:
                                        native_declined.add(target)
                                        raise  # A Torch fallback is not the timed native route.
                                else:
                                    value = runner.execute(function, local_a, local_s, local_t, local_width, local_rows, stopped)
                            else:
                                value = self.floating[target].project(local_a, local_s, local_t, local_width, local_rows,
                                    transpose=transpose, accumulator=accumulator, cancelled=stopped)
                            _check(stopped)
                            expected_width = local_width if transpose else local_rows
                            if (value.device.type != "cpu" or value.dtype != output_dtype
                                    or tuple(value.shape) != (local_a.shape[0], expected_width)):
                                raise CandidateUnavailable("native shard changed the original output encoding")
                            return value
                    if len(plan) == 1:
                        results = [piece(plan[0])]
                    else:
                        if self.executor is None or self.executor._max_workers < len(plan):
                            if self.executor is not None:
                                self.executor.shutdown(wait=True)
                            self.executor = ThreadPoolExecutor(max_workers=len(names), thread_name_prefix="omni-standard-routing")
                        futures = []
                        try:
                            for part in plan:
                                futures.append(self.executor.submit(copy_context().run, piece, part))
                            pending = set(futures)
                            while pending:
                                done, pending = wait(pending, timeout=.016, return_when=FIRST_COMPLETED)
                                for future in done:
                                    future.result()
                                _check(stop)
                            results = [future.result() for future in futures]
                        except BaseException:
                            stopping.set()
                            for future in futures:
                                future.cancel()
                            wait(futures)
                            raise
                    for part, value in zip(plan, results):
                        _target, first, end = part
                        if axis == "samples":
                            output[first:end].copy_(value)
                        elif axis == "rows":
                            output[:, first:end].copy_(value)
                        elif axis == "columns":
                            output[:, first * 4:min(width, end * 4)].copy_(value)
                        else:
                            output.add_(value)
                    _check(stop)
                    return self._return_home(output, home, pager)
            extents = {"samples": activity.shape[0], **({"columns": (width + 3) // 4} if transpose else {"rows": rows})}
            if integer:
                extents["reduction"] = (width + 3) // 4
            def admitted_run(plan, axis, stop):
                try:
                    return run(plan, axis, stop)
                except (RuntimeError, MemoryError) as error:
                    if candidate_capacity_denied(error):
                        raise CandidateUnavailable("current allocation cannot admit this candidate") from error
                    raise
            def matches(value, reference):
                if value.device.type == reference.device.type == "cpu":
                    return _same_result(value, reference)
                amount = value.numel() * value.element_size() + reference.numel() * reference.element_size()
                try:
                    with self.policy.reserve_ram(amount, "measured packed result validation readback"):
                        return _same_result(value.to("cpu"), reference.to("cpu"))
                except (RuntimeError, MemoryError) as error:
                    if candidate_capacity_denied(error):
                        raise CandidateUnavailable("validation readback does not fit this trial") from error
                    raise
            thread_binding = None if cpu_contract is None else cpu_contract["identity"]
            search_binding = (binding, id(pager))
            defer_retune_from = None
            if cpu_contract is not None:
                # Neutral and nonneutral signs can make the same shape's
                # fastest CPU plan very different. Use the sign backing and
                # version already read by the worker proof, never input view
                # identity or another scan of the learned bytes.
                sign_source = cpu_contract["source"][1]
                search_binding += (thread_binding, sign_source[1], sign_source[3])
                prior = self.search.states.get(key)
                old = None if prior is None else prior["binding"]
                if (type(old) is tuple and old != search_binding and old[:-2] == search_binding[:-2]):
                    defer_retune_from = old
            native_candidates = ()
            if integer and name == "cpu":
                native_candidates = tuple((target, runner, implementation) for target in names if target != name
                    and type(runner := self.controller.runners.get(target)) is _GpuRunner
                    and (implementation := runner.standard_native_variant()) is not None)
            native_proof = None
            if native_candidates:
                native_proof = (search_binding, signature, tuple((target, implementation, id(runner.receipt))
                    for target, runner, implementation in native_candidates))
                prior = self.search.states.get(key) or {}
                if prior.get("nativeWindowProof") == native_proof and prior["uses"] < prior["cadence"]:
                    native_variants.update(prior["nativeWindowVariants"])
                else:
                    for target, runner, implementation in native_candidates:
                        selected = runner.measure_standard_native_variant(function, activity, signs, states,
                            width, rows, cancelled, current, implementation=implementation)
                        if selected != "torch":
                            native_variants[target] = selected
                if native_variants:
                    search_binding += (tuple(native_variants.items()),)
                    defer_retune_from = None  # Another same-device implementation is a new qualification.
            if graph_receipts:
                search_binding += ((_FITTED_GRAPH_BINDING, tuple(sorted(graph_receipts.items()))),)
                defer_retune_from = None  # A replaced session needs its own exact timing.
            operation_stop = None
            try:
                value = self.search.execute(key=key, binding=search_binding, names=names, incumbent=name,
                    extents=extents, run=admitted_run, matches=matches, cancelled=cancelled, validate=current,
                    synchronize=lambda: _sync(name) if name != "cpu" else None,
                    plan_variants=None if cpu_contract is None else lambda plan, axis: cpu_row_variants(plan, axis, rows, cpu_contract),
                    begin_qualification=None if cpu_contract is None else begin_qualification,
                    defer_retune_from=defer_retune_from)
            except InterruptedError as error:
                operation_stop = error
                raise
            finally:
                if qualifier is not None:
                    try:
                        qualifier.close()
                    except BaseException as cleanup:
                        if operation_stop is None: raise
                        # The promise owns the retry. Keep the original Stop
                        # as the primary outcome of the interrupted operation.
                        try:
                            operation_stop.cleanup_error = cleanup
                            operation_stop.cleanup_retirement_owner = getattr(cleanup, "retirement_owner", qualifier)
                        except BaseException:
                            pass
            state = self.search.states.get(key)
            if state is not None and native_proof is not None:
                state["nativeWindowProof"] = None if native_declined else native_proof
                state["nativeWindowVariants"] = dict(native_variants)
            status = {**self.search.status(key), "operation": function.__name__, "homeDevice": name,
                      "numericalLaw": "signed64-exact" if integer else str(accumulator) + "-ordered-reduction",
                      "unavailableCandidates": unavailable}
            scope = status["selectionScope"]
            recheck = scope == "incumbent-retune-deferred" or (
                cpu_contract is not None and self.controller._executor_lease is not None and scope in (
                    "incumbent-metadata-admission-deferred", "incumbent-qualification-output-admission-deferred"))
            if not recheck:
                self.last = status
            if cpu_contract is not None:
                plan = status["partitions"]
                self.controller.retire_unused_cpu_pool(plan)
                status["cpuRowWorkers"] = sum(target == "cpu" for target, _first, _end in plan)
                status["cpuThreadPlanSha256"] = hashlib.sha256(json.dumps(
                    (thread_binding, status["partitionAxis"], plan), separators=(",", ":")).encode()).hexdigest()
            if recheck:
                # Releasing prior workers' real stack reservation can invoke
                # callbacks after the search's otherwise-checked return.
                if cancelled(): raise InterruptedError("measured cooperative search cancelled")
                if not current(): raise RuntimeError("measured cooperative source binding changed")
                self.last = status
            if (name == "cpu" and self.last["selectedDevices"] == ["cpu"]
                    and self.last["selectionScope"] != "incumbent-retune-deferred"
                    and (cpu_contract is None or self.last["cpuRowWorkers"] == 1)):
                self._cpu_hint(owner, pager, function, activity, width, rows, transpose, key, self.last["recalibrationCalls"])
            else:
                hint = owner.__dict__.get("_cooperative_cpu_projection")
                if hint is not None and hint.get("measured_search") is self.search:
                    owner.__dict__.pop("_cooperative_cpu_projection", None)
            return value


def maybe_standard_measured_projection(function, activity, signs, states, width, rows, owner, *, transpose=False):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled() or PRIVATE_OPERATION.get() or owner is None or not is_original_standard_operator(function):
        return None
    from .trusted_backend_extensions import current_backend_fingerprint
    if current_backend_fingerprint() is not None:
        return None
    pager = getattr(owner, "_native_core_pager", None) or getattr(owner, "_router_state_pager", None)
    policy = getattr(pager, "shared_resource_policy", None) or getattr(pager, "resource_policy", None)
    manager = getattr(policy, "device_resources", None)
    if manager is None or getattr(policy, "_cooperative_projection_auto", False) is not True:
        return None
    from .regional_execution import _ACTIVE_REGIONAL
    if _ACTIVE_REGIONAL.get() is not None or (manager.settings.get("regionalExecution") or {}).get("enabled"):
        return None
    provider = getattr(manager, "regional_execution_provider", None)
    if callable(provider) and provider().get("active"):
        return None
    if activity.ndim != 2 or not activity.shape[0] or not rows or not width:
        return None
    if activity.dtype not in {torch.int8, torch.float16, torch.bfloat16, torch.float32, torch.float64}:
        return None
    if (not activity.is_contiguous() or signs.dtype != torch.uint8 or signs.device != activity.device
            or tuple(signs.shape) != (rows, (width + 3) // 4) or not signs.is_contiguous()
            or activity.shape[1] != (rows if transpose else width)):
        return None
    if states is not None and (states.dtype != torch.uint8 or states.device != activity.device
            or tuple(states.shape) != (rows, width) or not states.is_contiguous()):
        return None
    hint = owner.__dict__.get("_cooperative_cpu_projection")
    matching_hint = (activity.device.type == "cpu" and hint is not None and hint.get("measured_search") is not None
            and hint.get("cpu_row_workers", 1) == 1
            and (hint.get("cpu_row_allowance") is None or hint["cpu_row_allowance"] == torch.get_num_threads())
            and hint["policy"] is policy and hint["settings"] is manager.settings and hint["pager"] is pager
            and hint["geometry"] == (activity.shape[0], width, rows) and hint["function"] is function
            and hint["code"] is function.__code__ and hint.get("dtype", torch.int8) == activity.dtype
            and hint.get("transpose", False) == transpose)
    if matching_hint and hint["uses"] < hint["cadence"]:
        hint["uses"] += 1
        return function(activity, signs, states, width, rows, validate_reserved=False)
    if matching_hint:
        state = hint["measured_search"].states.get(hint["measured_key"])
        if state is not None:
            state["uses"] = state["cadence"]
    from .graph_npu_projection import _projection_cancelled
    adapter = policy.__dict__.get("_standard_measured_projection")
    if adapter is None or adapter.closed:
        adapter = _StandardSearch(policy)
        policy.__dict__["_standard_measured_projection"] = adapter
    return adapter.execute(function, activity, signs, states, width, rows, owner,
                           transpose=transpose, cancelled=_projection_cancelled(policy))
