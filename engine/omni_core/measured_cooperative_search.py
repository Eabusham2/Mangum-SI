"""Owner-scoped measured routing for opaque, resource-owned operations.

Only plans/timings are retained. The adapter owns learned bytes, native
qualification, numerical law, grants, transfers and result lifetime. This
module never changes a brain's placement, precision, geometry or allocation.
"""
from __future__ import annotations

from contextlib import contextmanager
from math import comb
import statistics
import threading
import time

from .cooperative_projection_plans import group_batch


class CandidateUnavailable(RuntimeError):
    """An adapter-confirmed unsuitable trial, after successful cleanup."""


class LiveCpuUnavailable(CandidateUnavailable):
    """The live CPU adapter proved it did not write and retired its grants."""


class _CandidateSlow(InterruptedError):
    pass


class _SearchYield(Exception):
    pass


class _CpuSliceDeferred(Exception):
    pass


def candidate_capacity_denied(error):
    """Only known, pre-publication capacity denials; never uncertain cleanup."""
    if (getattr(error, "retirement_owner", None) is not None
            or getattr(error, "device_reservation_retirement_owner", None) is not None):
        return False
    if isinstance(error, MemoryError) or getattr(error, "cooperative_projection_capacity_denied", False):
        return True
    if getattr(error, "status", {}).get("memoryPressure") is True:
        return True
    from .shared_resource_ledger import SharedQuotaPause
    cause = error if isinstance(error, SharedQuotaPause) else getattr(error, "__cause__", None)
    return isinstance(cause, SharedQuotaPause) and str(cause) in {
        "atomic per-owner RAM reservation exceeds selected ceiling",
        "atomic global RAM reservation exceeds selected app ceiling",
        "atomic shared RAM reservation exceeds selected ceiling",
    }


def partitions(names, extent, rates=None):
    if extent < len(names):
        return ()
    weights = [1.] * len(names) if rates is None else [max(1e-30, rates[name]) for name in names]
    counts = [1 + int((extent - len(names)) * weight / sum(weights)) for weight in weights]
    for index in range(extent - sum(counts)):
        counts[index % len(names)] += 1
    return _plan(names, counts)


def _plan(names, counts):
    start, result = 0, []
    for name, count in zip(names, counts):
        result.append((name, start, start + count))
        start += count
    return tuple(result)


def _composition(extent, count, rank):
    """Positive integer compositions via binary-unranked separator choices."""
    positions, start, remaining = [], 1, count - 1
    while remaining:
        lo, hi = start, extent - remaining
        initial = comb(extent - start, remaining)
        while lo < hi:
            middle = (lo + hi + 1) // 2
            before = initial - comb(extent - middle, remaining)
            if before <= rank:
                lo = middle
            else:
                hi = middle - 1
        rank -= initial - comb(extent - lo, remaining)
        positions.append(lo)
        start, remaining = lo + 1, remaining - 1
    boundaries = (0, *positions, extent)
    return tuple(right - left for left, right in zip(boundaries, boundaries[1:]))


def _counts(plan):
    return tuple(end - start for _name, start, end in plan)


class MeasuredCooperativeSearch:
    def __init__(self, *, reserve_ram, clock_ns=time.perf_counter_ns):
        self.reserve_ram, self.clock_ns = reserve_ram, clock_ns
        self.lock, self.states = threading.RLock(), {}
        self.last, self.closed = None, False
        self._operating = False
        self._cpu_joint_keys = {}  # At most the two actual phases of this owner.

    @contextmanager
    def _operation_scope(self):
        # The RLock still permits status reads and serializes callers on
        # different threads. A callback on its current thread cannot create
        # or retire another state before this owner's operation settles.
        if self._operating:
            raise RuntimeError("measured cooperative search cannot be reentered")
        self._operating = True
        try:
            yield
        finally:
            self._operating = False

    def _retire(self, key):
        state = self.states[key]
        while state["leases"]:
            state["leases"][0].release()
            state["leases"].pop(0)
        del self.states[key]
        for axis, paired in tuple(self._cpu_joint_keys.items()):
            if paired[1] == key: del self._cpu_joint_keys[axis]

    def close(self):
        with self.lock, self._operation_scope():
            for key in tuple(self.states):
                self._retire(key)
            self.closed = True

    def _restart_sweep(self, state):
        # Retire each exact group's admitted metadata only after its ACK;
        # retain the committed winner while a fresh bounded sweep starts.
        while state["groups"]:
            state["leases"][-1].release()
            state["leases"].pop()
            state["groups"].pop()
        state.update(groupCursor=None, groupsComplete=len(state["names"]) < 2,
                     groupIndex=0, discover=True, singles=0, complete=False, pending=None,
                     cpuVariantIndex=0, pendingVariant=-1, pendingVariantPool=None)

    def status(self, key=None):
        with self.lock:
            state = self.states.get(key) if key is not None else None
            return dict(state["status"]) if state is not None else dict(self.last or {})

    def _deliver_unadmitted_incumbent(self, status, run, cancelled, validate):
        # The refusing admission (and, if present, retiring its routing
        # metadata) ran real callbacks after the entry check. Do not run or
        # publish a serial hint/output against that now-stale binding.
        if cancelled(): raise InterruptedError("measured cooperative search cancelled")
        if not validate(): raise RuntimeError("measured cooperative source binding changed")
        result = run(status["partitions"], status["partitionAxis"], cancelled)
        if cancelled(): raise InterruptedError("measured cooperative search cancelled")
        if not validate(): raise RuntimeError("measured cooperative source binding changed")
        self.last = status
        return result

    def execute_cpu_sliced(self, *, key, binding, axis, extent, variants, run_live, run_trial, matches,
                           matches_live, begin_qualification, cancelled, validate, extra_budget_ns=50_000_000,
                           joint_binding=None, reuse_only=False):
        """One live result and at most one current-input CPU bracket per call.

        Only completed timing triples survive. The live serial result is the
        left A; B and the right A use private admitted buffers. A winner is
        only used on later requests. The deadline is soft between atomic
        native calls, not a cancellation or output budget.

        Reuse-only callers can consume a current, completed worker plan
        without advancing the search. None leaves the stock call to them.
        """
        if (axis not in ("rows", "samples") or type(extent) is not int or extent < 1
                or type(variants) is not tuple or not 1 <= len(variants) <= 2
                or type(extra_budget_ns) is not int or extra_budget_ns < 1):
            raise ValueError("invalid sliced CPU qualification bounds")
        baseline = (("cpu", 0, extent),)
        plans = tuple(plan for plan, plan_axis in variants if plan_axis == axis)
        for plan in plans:
            if (type(plan) is not tuple or len(plan) not in (2, 4) or plan[0][1] != 0
                    or plan[-1][2] != extent or any(piece[0] != "cpu" or piece[1] >= piece[2] for piece in plan)
                    or any(left[2] != right[1] for left, right in zip(plan, plan[1:]))):
                raise ValueError("invalid sliced CPU plan geometry")
        if len(plans) != len(variants) or len(set(plans)) != len(plans):
            raise ValueError("invalid sliced CPU plan family")
        stamp = ("cpu-sliced-v1", binding, axis, extent, plans, extra_budget_ns, joint_binding)

        def current():
            if cancelled(): raise InterruptedError("measured cooperative search cancelled")
            if not validate(): raise RuntimeError("measured cooperative source binding changed")

        def measured(call, plan):
            current()
            start = self.clock_ns()
            value = call(plan, axis, cancelled)
            elapsed = max(1, self.clock_ns() - start)
            current()
            return value, elapsed

        def try_live(plan):
            # A declined attempt's traceback must not own the later
            # ordinary result or its resource grant.
            try:
                return measured(run_live, plan)
            except LiveCpuUnavailable as decline:
                if plan == baseline: raise
                decline.__traceback__ = None
                return None

        def reset(state):
            state.update(plan=baseline, complete=False, uses=0, bestNs=None, incumbentNs=None,
                cpuVariantIndex=0, tested=0, rejected=0, workerRegressionStreak=0, cadence=256)
            state["cpuSlice"] = {"observed": False, "warmed": False, "rows": (), "rank": None, "baseNs": None,
                "deferrals": 0, "cooldown": 0, "brackets": 0}
            return state["cpuSlice"]

        def paired_cost(state, *, remember=True):
            if joint_binding is None or not state["complete"] or state["cpuSlice"]["baseNs"] is None:
                return None
            if remember:
                self._cpu_joint_keys[axis] = joint_binding, key
            other = "samples" if axis == "rows" else "rows"
            record = self._cpu_joint_keys.get(other)
            sibling = None if record is None or record[0] != joint_binding else self.states.get(record[1])
            if sibling is None or not sibling["complete"] or sibling["cpuSlice"]["baseNs"] is None:
                return None
            prefill, decode = (state, sibling) if axis == "samples" else (sibling, state)

            def times(phase):
                if len(phase["plan"]) == 1:
                    return phase["cpuSlice"]["baseNs"], phase["cpuSlice"]["baseNs"]
                return phase["incumbentNs"], phase["bestNs"]

            ap, bp = times(prefill)
            ad, bd = times(decode)
            # Smart AI Studio's geometric-mean throughput rule, on completed
            # native A/B/A brackets. Compare the squared ratio in integers.
            # A resumed or unpaired phase cannot borrow another source's result.
            return {"prefillNanoseconds": (ap, bp), "decodeNanoseconds": (ad, bd),
                "adopted": (bp * 100 <= ap * 102 and bd * 100 <= ad * 102
                    and ap * ad * 10000 > bp * bd * 10609)}

        def report(state, scope, actual, trial_count):
            slice_state = state["cpuSlice"]
            joint = paired_cost(state)
            selected = baseline if joint is not None and not joint["adopted"] else state["plan"]
            status = {"selectionScope": scope, "complete": state["complete"], "eligibleDevices": ["cpu"],
                "selectedDevices": ["cpu"], "partitionAxis": axis, "partitions": selected,
                "currentCpuPartitions": actual, "measuredIncumbentNs": state["incumbentNs"],
                "measuredSelectedNs": (state["incumbentNs"] if joint is not None and not joint["adopted"]
                    else state["bestNs"]), "testedPlans": state["tested"],
                "rejectedPlans": state["rejected"], "cpuWorkerVariantsVisited": state["cpuVariantIndex"],
                "cpuWorkerVariantsTotal": len(plans), "cpuWorkerBrackets": slice_state["brackets"],
                "optionalCallsThisRequest": trial_count, "recalibrationCalls": state["cadence"],
                "answersCached": False, "wholeBrainSpeedMeasured": False, "precisionChanged": False}
            if joint is not None: status["cpuJointCost"] = joint
            state["status"], self.last = status, status

        with self.lock, self._operation_scope():
            if self.closed:
                raise RuntimeError("measured cooperative search is closed")
            current()
            state = self.states.get(key)
            if reuse_only:
                if (state is None or state["binding"] != stamp or not state["complete"]
                        or state["uses"] >= state["cadence"] or state["plan"] not in plans):
                    return None
                joint = paired_cost(state, remember=False)
                if joint is not None and not joint["adopted"]:
                    return None
                current()
                try:
                    result = run_live(state["plan"], axis, cancelled)
                except LiveCpuUnavailable as decline:
                    decline.__traceback__ = None
                    current()
                    return None
                current()
                return result
            if state is not None and state["binding"] != stamp:
                self._retire(key)
                current()
                state = None
            if state is None:
                try:
                    state = self._new_state(stamp, ("cpu",), ((axis, extent),), "cpu")
                except (RuntimeError, MemoryError) as error:
                    if not candidate_capacity_denied(error): raise
                    status = {"selectionScope": "incumbent-metadata-admission-deferred", "complete": False,
                        "selectedDevices": ["cpu"], "partitions": baseline, "partitionAxis": axis,
                        "optionalCallsThisRequest": 0, "answersCached": False}
                    return self._deliver_unadmitted_incumbent(status, run_live, cancelled, validate)
                self.states[key] = state
                reset(state)
            if state["complete"] and state["uses"] >= state["cadence"]:
                reset(state)
            slice_state = state["cpuSlice"]
            joint = paired_cost(state)
            actual = state["plan"] if state["complete"] and (joint is None or joint["adopted"]) else baseline
            live_result = try_live(actual)
            if live_result is None:
                # The adapter may decline a live candidate only before
                # writing the admitted output and after retiring its grant.
                live, _ = measured(run_live, baseline)
                state.update(plan=baseline, bestNs=state["incumbentNs"], uses=0, cadence=32)
                report(state, "cpu-sliced-live-fallback", baseline, 0)
                return live
            live, left = live_result

            if state["complete"]:
                state["uses"] += 1
                if actual != baseline:
                    losing = left * 100 >= state["incumbentNs"] * 97
                    state["workerRegressionStreak"] = state["workerRegressionStreak"] + 1 if losing else 0
                    if state["workerRegressionStreak"] >= 2:
                        state.update(plan=baseline, bestNs=state["incumbentNs"], uses=0, cadence=32)
                report(state, "best-measured-cpu-slices", actual, 0)
                return live
            if not slice_state["observed"]:
                slice_state["observed"] = True
                report(state, "cpu-sliced-incumbent-first-call", actual, 0)
                return live
            if slice_state["cooldown"]:
                slice_state["cooldown"] -= 1
                report(state, "cpu-sliced-deferred", actual, 0)
                return live

            def advance(won):
                state["tested"] += 1
                state["rejected"] += int(not won)
                state["cpuVariantIndex"] += 1
                slice_state.update(warmed=False, rows=(), deferrals=0)
                state["complete"] = state["cpuVariantIndex"] == len(plans)

            plan = plans[state["cpuVariantIndex"]]
            started, trial_count = self.clock_ns(), 0
            try:
                begin_qualification()
                current()
                if self.clock_ns() - started >= extra_budget_ns:
                    raise _CpuSliceDeferred
                trial_count += 1
                candidate, middle = measured(run_trial, plan)
                if not slice_state["warmed"]:
                    equal = matches_live(live, candidate)
                    current()
                    if equal:
                        slice_state["warmed"], slice_state["deferrals"] = True, 0
                    else:
                        advance(False)
                    report(state, "cpu-sliced-warmup", actual, trial_count)
                    return live
                if self.clock_ns() - started >= extra_budget_ns:
                    raise _CpuSliceDeferred
                trial_count += 1
                control, right = measured(run_trial, baseline)
                equal = matches_live(live, control) and matches(candidate, control)
                current()
                if not equal:
                    advance(False)
                else:
                    rows = slice_state["rows"] + ((left, middle, right),)
                    slice_state.update(rows=rows, deferrals=0, brackets=slice_state["brackets"] + 1)
                    if len(rows) == 3:
                        controls = sorted(value for a, _b, c in rows for value in (a, c))
                        fastest, slowest = controls[0], controls[-1]
                        slice_state["baseNs"] = (controls[2] + controls[3]) // 2
                        margin = max(300, ((slowest - fastest) * 20000 + fastest - 1) // fastest)
                        won = max(b for _a, b, _c in rows) * 10000 < fastest * (10000 - margin)
                        if won:
                            ratio = sorted(b * 1_000_000_000 // min(a, c) for a, b, c in rows)[1]
                            if slice_state["rank"] is None or ratio < slice_state["rank"]:
                                slice_state["rank"] = ratio
                                state.update(plan=plan, bestNs=sorted(b for _a, b, _c in rows)[1],
                                    incumbentNs=(controls[2] + controls[3]) // 2)
                        advance(won)
                report(state, "cpu-sliced-bracket", actual, trial_count)
            except (_CpuSliceDeferred, CandidateUnavailable) as decline:
                # These are owned, handled deferrals, not an application
                # Stop or a hard cleanup failure. Do not let a retained
                # notification indirectly own this call's output buffers.
                decline.__traceback__ = None
                current()
                # No timing from a partial bracket or refusals earns a win.
                # Bound repeated pressure/deadline misses on this footprint.
                slice_state["deferrals"] += 1
                if slice_state["deferrals"] >= 2:
                    advance(False)
                else:
                    slice_state["cooldown"] = 4
                report(state, "cpu-sliced-deferred", actual, trial_count)
            return live

    def _new_state(self, binding, names, axes, incumbent):
        lease = self.reserve_ram(65536 + len(names) * 512, "measured cooperative routing metadata")
        axis, extent = axes[0]
        return {"binding": binding, "names": names, "axes": axes, "incumbent": incumbent,
                "leases": [lease], "groups": [], "groupCursor": None, "groupsComplete": len(names) < 2,
                "groupIndex": 0, "discover": True, "singles": 0, "rates": {},
                "plan": ((incumbent, 0, extent),), "axis": axis, "bestNs": None,
                "uses": 0, "complete": False, "cadence": 4, "tested": 0, "rejected": 0,
                "pending": None, "committed": None, "status": {}, "cpuVariantIndex": 0,
                "pendingVariant": -1, "pendingVariantPool": None}

    def _next_group(self, state):
        """Discover and refine fairly; a huge ratio space cannot hide groups."""
        groups = state["groups"]
        discover = not state["groupsComplete"] and (state["discover"] or not groups)
        state["discover"] = not state["discover"]
        if discover:
            batch = group_batch(state["names"], state["groupCursor"], limit=1,
                                max_size=max(extent for _axis, extent in state["axes"]))
            if not batch.groups:
                state["groupsComplete"] = batch.complete
            else:
                group = batch.groups[0]
                axes = [{"name": axis, "extent": extent, "next": 0, "rank": 0, "done": False}
                        for axis, extent in state["axes"] if extent >= len(group)]
                current = {"names": group, "axes": axes, "axisIndex": 0}
                if axes:
                    lease = self.reserve_ram(1024 + len(group) * 128 + len(axes) * 256,
                                             "incremental cooperative partition search")
                    state["leases"].append(lease)
                    groups.append(current)
                state["groupCursor"] = batch.cursors[0]
                state["groupsComplete"] = batch.cursors[0] is None
                return current
        for _ in groups:
            index = state["groupIndex"] % len(groups)
            state["groupIndex"] = (index + 1) % len(groups)
            current = groups[index]
            if any(not axis["done"] for axis in current["axes"]):
                return current
        return None

    def _next_plan(self, state):
        names, axes = state["names"], state["axes"]
        while state["singles"] < len(names):
            name = names[state["singles"]]
            state["singles"] += 1
            if name != state["incumbent"]:
                return ((name, 0, axes[0][1]),), axes[0][0], True
        # Each group gets a bounded unit of attention before the next group.
        # Ratios first test equal/rate allocations, then local multiscale
        # refinements and finally EVERY positive integer allocation lazily.
        for _step in range(64):
            group = self._next_group(state)
            if group is None:
                if state["groupsComplete"]:
                    state["complete"] = True
                    return None
                continue
            n = len(group["names"])
            for _ in group["axes"]:
                index = group["axisIndex"]
                group["axisIndex"] = (index + 1) % len(group["axes"])
                axis = group["axes"][index]
                if axis["done"]:
                    continue
                extent = axis["extent"]
                equal = partitions(group["names"], extent)
                weighted = partitions(group["names"], extent, state["rates"])
                step = axis["next"]
                axis["next"] += 1
                if step < 2:
                    value = equal if step == 0 else weighted
                    if step == 1 and value == equal:
                        continue
                    return value, axis["name"], False
                pairs = n * (n - 1)
                local_steps = pairs * max(1, extent.bit_length())
                if step < local_steps + 2:
                    level, pair = divmod(step - 2, pairs)
                    donor, receiver = divmod(pair, n - 1)
                    receiver += receiver >= donor
                    base = state["plan"] if (state["axis"] == axis["name"]
                        and tuple(piece[0] for piece in state["plan"]) == group["names"]) else weighted
                    counts = list(_counts(base))
                    delta = max(1, extent >> (level + 2))
                    if counts[donor] <= delta:
                        continue
                    counts[donor] -= delta
                    counts[receiver] += delta
                    return _plan(group["names"], counts), axis["name"], False
                maximum = comb(extent - 1, n - 1)
                while axis["rank"] < maximum:
                    counts = _composition(extent, n, axis["rank"])
                    axis["rank"] += 1
                    value = _plan(group["names"], counts)
                    if value != equal and value != weighted:
                        return value, axis["name"], False
                axis["done"] = True
        raise _SearchYield()

    def execute(self, *, key, binding, names, incumbent, extents, run, matches, cancelled=lambda: False,
                validate=lambda: True, recalibrate=False, synchronize=lambda: None, plan_variants=None,
                begin_qualification=None, defer_retune_from=None):
        names = tuple(names)
        axes = tuple((axis, extent) for axis, extent in extents.items() if type(extent) is int and extent > 0)
        if not axes or incumbent not in names or len(set(names)) != len(names):
            raise ValueError("measured routing needs a valid incumbent, unique devices and positive axes")
        with self.lock, self._operation_scope():
            if self.closed:
                raise RuntimeError("measured cooperative search is closed")
            if cancelled():
                raise InterruptedError("measured cooperative search cancelled")
            if not validate():
                raise RuntimeError("measured cooperative source binding changed")
            state = self.states.get(key)
            deferred = False
            if state is not None and (state["binding"], state["names"], state["axes"], state["incumbent"]) != (binding, names, axes, incumbent):
                deferred = (defer_retune_from is not None and state["binding"] is defer_retune_from
                            and (state["names"], state["axes"], state["incumbent"]) == (names, axes, incumbent))
                self._retire(key)
                state = None
            if state is None:
                try:
                    state = self._new_state(binding, names, axes, incumbent)
                except (RuntimeError, MemoryError) as error:
                    if not candidate_capacity_denied(error):
                        raise
                    status = {"selectionScope": "incumbent-metadata-admission-deferred", "complete": False,
                                 "selectedDevices": [incumbent], "partitionAxis": axes[0][0],
                                 "partitions": ((incumbent, 0, axes[0][1]),), "recalibrationCalls": 4,
                                 "answersCached": False, "wholeBrainSpeedMeasured": False,
                                 "precisionChanged": False, "calibrationAdmissionDeferred": True}
                    return self._deliver_unadmitted_incumbent(status, run, cancelled, validate)
                self.states[key] = state
            if deferred:
                # The old timing cannot run. Serve this changed workload via
                # its original operation once, without immediately paying for
                # parallel probes. A second unchanged call can qualify again.
                axis, extent = axes[0]
                plan = ((incumbent, 0, extent),)
                if cancelled(): raise InterruptedError("measured cooperative search cancelled")
                if not validate(): raise RuntimeError("measured cooperative source binding changed")
                value = run(plan, axis, cancelled)
                if cancelled(): raise InterruptedError("measured cooperative search cancelled")
                if not validate(): raise RuntimeError("measured cooperative source binding changed")
                state["status"] = self.last = {"selectionScope": "incumbent-retune-deferred", "complete": False,
                    "selectedDevices": [incumbent], "eligibleDevices": list(names),
                    "partitionAxis": axis, "partitions": plan, "recalibrationCalls": 1,
                    "answersCached": False, "wholeBrainSpeedMeasured": False, "precisionChanged": False}
                return value
            cached_unavailable = False
            if not recalibrate and state["uses"] < state["cadence"] and state["committed"] is not None:
                plan, axis = state["committed"]
                guard_cpu_rows = (plan_variants is not None and sum(piece[0] == "cpu" for piece in plan) > 1)
                runtime_start = self.clock_ns() if guard_cpu_rows else None
                try:
                    result = run(plan, axis, cancelled)
                except CandidateUnavailable:
                    # Auto may reconsider a confirmed unsuitable route only
                    # after its adapter has completed cleanup. Stale grants,
                    # source changes, cancellation and unknown ACKs stay hard.
                    cached_unavailable = True
                    state["rejected"] += 1
                else:
                    # Like qualification, sample the operation time before
                    # its delivery check. The clock itself is injectable.
                    duration = max(1, self.clock_ns() - runtime_start) if guard_cpu_rows else None
                    valid = bool(validate())
                    if cancelled():
                        raise InterruptedError("measured cooperative search cancelled")
                    if not valid:
                        raise RuntimeError("measured cooperative source binding changed")
                    state["uses"] += 1
                    if guard_cpu_rows:
                        baseline = state["incumbentNs"]
                        state["workerRegressionStreak"] = (state.get("workerRegressionStreak", 0) + 1
                            if duration * 100 >= baseline * 97 else 0)
                        if state["workerRegressionStreak"] >= 2:
                            # No replay: the already produced current output
                            # is exact. Only subsequent operations revert, so
                            # changed CPU/RCC contention cannot hold a stale
                            # merely geometric performance hint indefinitely.
                            ordinary = ((incumbent, 0, axes[0][1]),), axes[0][0]
                            state["committed"], state["plan"], state["axis"] = ordinary, ordinary[0], ordinary[1]
                            state["bestNs"] = baseline
                            status = {**state["status"], "selectedDevices": [incumbent],
                                "partitionAxis": ordinary[1], "partitions": ordinary[0],
                                "measuredSelectedNs": baseline, "runtimeRegressionFallback": True,
                                "observedCPUWorkerNs": duration}
                            state["status"], self.last = status, status
                    return result
            state["uses"] = 0
            if state["complete"]:
                self._restart_sweep(state)
            baseline_plan, baseline_axis = ((incumbent, 0, axes[0][1]),), axes[0][0]

            def check_delivery():
                if cancelled(): raise InterruptedError("measured cooperative search cancelled")
                if not validate(): raise RuntimeError("measured cooperative source binding changed")

            def retain_original(reason):
                # Discard suspect timing evidence, not the first current
                # incumbent output. No second delivery or cached answer.
                self._retire(key)
                check_delivery()
                self.last = {"selectionScope": reason, "complete": False,
                    "selectedDevices": [incumbent], "partitionAxis": baseline_axis,
                    "partitions": baseline_plan, "recalibrationCalls": 4, "answersCached": False,
                    "wholeBrainSpeedMeasured": False, "precisionChanged": False}
                return reference

            if begin_qualification is not None:
                try: begin_qualification()
                except (CandidateUnavailable, RuntimeError, MemoryError) as error:
                    if not isinstance(error, CandidateUnavailable) and not candidate_capacity_denied(error): raise
                    self._retire(key)
                    status = {"selectionScope": "incumbent-qualification-output-admission-deferred", "complete": False,
                        "selectedDevices": [incumbent], "partitionAxis": baseline_axis, "partitions": baseline_plan,
                        "recalibrationCalls": 256, "answersCached": False, "wholeBrainSpeedMeasured": False,
                        "precisionChanged": False, "qualificationOutputAdmissionDeferred": True}
                    return self._deliver_unadmitted_incumbent(status, run, cancelled, validate)
            times, reference = [], None
            for sample in range(3):
                start = self.clock_ns()
                value = run(baseline_plan, baseline_axis, cancelled)
                synchronize()
                times.append(max(1, self.clock_ns() - start))
                check_delivery()
                if sample == 0:
                    reference = value
                else:
                    try: equal = matches(value, reference)
                    except CandidateUnavailable: equal = False
                    check_delivery()  # Match/readback may itself admit memory.
                    if not equal: return retain_original("incumbent-control-mismatch")
            baseline_ns = statistics.median(times)
            state["incumbentNs"], state["workerRegressionStreak"] = baseline_ns, 0
            state["rates"][incumbent] = 1. / baseline_ns
            # Recheck the current winner on current inputs. Its validation is
            # not an old-output/old-parameter proof; no outputs are cached.
            previous = state["committed"] or (baseline_plan, baseline_axis)
            previous_ns = state["bestNs"]
            state["plan"], state["axis"], state["bestNs"] = baseline_plan, baseline_axis, baseline_ns
            started, tested_now, worker_warmups, worker_setup_ns = self.clock_ns(), 0, 0, 0

            def trial(plan, axis, singleton=False, *, controlled=False):
                nonlocal tested_now, worker_warmups, worker_setup_ns
                samples, controls, finished = [], [], False
                def control():
                    start = self.clock_ns()
                    value = run(baseline_plan, baseline_axis, cancelled)
                    synchronize()
                    elapsed = max(1, self.clock_ns() - start)
                    if not validate(): raise RuntimeError("measured cooperative source binding changed")
                    if not matches(value, reference):
                        raise CandidateUnavailable("CPU thread control changed the current numerical law")
                    controls.append(elapsed)
                try:
                    if controlled:
                        # Explicitly excluded cold-worker warmup, like the
                        # existing native calibration schedule. Its real RAM
                        # admission/initialization remains charged and reported;
                        # every measured round still includes ordinary per-call
                        # ledger, source checks, dispatch, assembly and cleanup.
                        warm_started = self.clock_ns()
                        def warm_stop():
                            if cancelled(): raise InterruptedError("measured cooperative search cancelled")
                            if self.clock_ns() - warm_started > max(50_000_000, baseline_ns * 2):
                                raise _CandidateSlow("CPU worker warmup exceeds the optional calibration slice")
                            return False
                        warm = run(plan, axis, warm_stop)
                        synchronize()
                        warm_ns = max(1, self.clock_ns() - warm_started)
                        worker_warmups += 1
                        worker_setup_ns += warm_ns
                        if not validate(): raise RuntimeError("measured cooperative source binding changed")
                        if not matches(warm, reference):
                            raise CandidateUnavailable("CPU worker warmup changed the current numerical law")
                        del warm  # Its checked output is not part of any measured round.
                        # A single CPU prefill can be followed by serial
                        # decode, which retires this pool. Do not authorize
                        # that route on warm brackets alone when the actual
                        # first owned operation already erased its gain.
                        if (baseline_axis == "samples" and incumbent == "cpu"
                                and len(plan) > 1 and all(piece[0] == "cpu" for piece in plan)
                                and warm_ns * 100 >= baseline_ns * 97):
                            raise _CandidateSlow("CPU prefill worker setup erases the measured gain")
                    for _ in range(3):
                        if controlled: control()
                        start = self.clock_ns()
                        def stop():
                            if cancelled():
                                raise InterruptedError("measured cooperative search cancelled")
                            if self.clock_ns() - start > max(2_000_000, state["bestNs"] * 1.25):
                                raise _CandidateSlow("candidate exceeds measured incumbent")
                            return False
                        value = run(plan, axis, stop)
                        synchronize()
                        elapsed = max(1, self.clock_ns() - start)
                        if not validate():
                            raise RuntimeError("measured cooperative source binding changed")
                        if not matches(value, reference):
                            raise CandidateUnavailable("candidate violates the original numerical law")
                        samples.append(elapsed)
                        if controlled:
                            del value  # Checked trial storage is not a control dependency.
                            control()
                except (_CandidateSlow, CandidateUnavailable):
                    finished = True
                    state["rejected"] += 1
                    if singleton:
                        state["rates"][plan[0][0]] = 1. / (baseline_ns * 4)
                    return
                finally:
                    if finished:
                        state["tested"] += 1
                        tested_now += 1
                state["tested"] += 1
                tested_now += 1
                median = statistics.median(samples)
                if controlled:
                    # Same range-dominance/3%-plus-twice-noise margin used by
                    # native whole-path A/B/A qualification. Float reassociation
                    # is never admitted by a thread-count timing result.
                    fastest, slowest = min(controls), max(controls)
                    margin = max(300, ((slowest - fastest) * 20000 + fastest - 1) // fastest)
                    if max(samples) * 10000 >= fastest * (10000 - margin):
                        state["rejected"] += 1
                        return
                if singleton:
                    state["rates"][plan[0][0]] = 1. / median
                if median < state["bestNs"]:
                    state["plan"], state["axis"], state["bestNs"] = plan, axis, median

            def variants(plan, axis):
                result = () if plan_variants is None else plan_variants(plan, axis)
                # Only the original CPU prompt route can test both aligned
                # sample and output-row partitions at each worker count.
                limit = 4 if axis == baseline_axis == "samples" and plan == baseline_plan and incumbent == "cpu" else 2
                if type(result) is not tuple or len(result) > limit:
                    raise ValueError("per-call execution variants exceed their bounded declared pool")
                return result
            baseline_variants = variants(baseline_plan, baseline_axis)
            finished_variants = baseline_variants[:state["cpuVariantIndex"]]
            pending = state["pending"]
            if pending is not None and state["pendingVariant"] >= 0:
                finished_variants += (pending[:2], *(state["pendingVariantPool"] or ())[:state["pendingVariant"]])
            if (not cached_unavailable and previous in finished_variants and previous_ns is not None
                    and previous_ns * 100 < baseline_ns * 97):
                # A completed, same-binding integer route remains only a
                # performance hint while the NEXT bounded family resumes.
                # Execute current input afresh; never retain its old answer or
                # restart already completed controls to advance another plan.
                state["plan"], state["axis"], state["bestNs"] = previous[0], previous[1], previous_ns
            if (not cached_unavailable and previous != (baseline_plan, baseline_axis)
                    and previous not in baseline_variants and previous not in finished_variants):
                trial(*previous, controlled=plan_variants is not None
                    and sum(piece[0] == "cpu" for piece in previous[0]) > 1)
            while state["cpuVariantIndex"] < len(baseline_variants):
                if tested_now and self.clock_ns() - started >= 50_000_000: break
                plan, axis = baseline_variants[state["cpuVariantIndex"]]
                trial(plan, axis, controlled=True)
                state["cpuVariantIndex"] += 1
            baseline_complete = state["cpuVariantIndex"] == len(baseline_variants)
            if len(names) == 1 and baseline_complete and state["pending"] is None:
                # All declared per-call variants have finished. There are no
                # other singleton/device groups left, even when the measured
                # A/B/A controls consumed this pass's optional time budget.
                state["singles"], state["complete"] = 1, True
            # These limits bound calibration only, not user/model work. All
            # pending candidates retain resumable cursors with no model caps.
            while baseline_complete and not state["complete"] and tested_now < 16 and (tested_now == 0 or self.clock_ns() - started < 50_000_000):
                try:
                    candidate = state["pending"] or self._next_plan(state)
                except _SearchYield:
                    break
                except (RuntimeError, MemoryError) as error:
                    if not candidate_capacity_denied(error):
                        raise
                    break
                if candidate is None:
                    break
                if state["pending"] is None:
                    state["pending"], state["pendingVariant"], state["pendingVariantPool"] = candidate, -1, None
                if state["pendingVariantPool"] is None:
                    state["pendingVariantPool"] = variants(*candidate[:2])
                if state["pendingVariant"] < 0:
                    trial(*candidate)
                    state["pendingVariant"] = 0
                pool = state["pendingVariantPool"]
                while state["pendingVariant"] < len(pool):
                    if tested_now >= 16 or self.clock_ns() - started >= 50_000_000: break
                    plan, axis = pool[state["pendingVariant"]]
                    trial(plan, axis, controlled=True)
                    state["pendingVariant"] += 1
                if state["pendingVariant"] < len(pool): break
                state["pending"], state["pendingVariant"], state["pendingVariantPool"] = None, -1, None
            check_delivery()
            result = reference
            if (state["plan"], state["axis"]) != (baseline_plan, baseline_axis):
                # This is a new execution, not a sample already checked in
                # trial(). Don't arm its plan before its actual return value.
                state["committed"] = None
                try:
                    result = run(state["plan"], state["axis"], cancelled)
                    check_delivery()
                    equal = matches(result, reference)
                except CandidateUnavailable:
                    equal = False
                check_delivery()
                if not equal: return retain_original("final-candidate-rejected")
            state["committed"] = (state["plan"], state["axis"])
            state["cadence"] = min(4096, max(256, state["cadence"] * 2)) if state["complete"] else 4
            status = {"selectionScope": "best-measured-partitions" if state["complete"] else "best-measured-so-far",
                      "complete": state["complete"], "eligibleDevices": list(names),
                      "mixedSearchComplete": state["groupsComplete"],
                      "mixedGroupsVisited": len(state["groups"]),
                      "mixedGroupsTotal": sum(comb(len(names), size) for size in range(2, min(len(names), max(value for _axis, value in axes)) + 1)),
                      "selectedDevices": list(dict.fromkeys(piece[0] for piece in state["plan"])),
                      "partitionAxis": state["axis"], "partitions": state["plan"],
                      "measuredIncumbentNs": baseline_ns, "measuredSelectedNs": state["bestNs"],
                      "testedPlans": state["tested"], "rejectedPlans": state["rejected"],
                      "recalibrationCalls": state["cadence"], "answersCached": False,
                      "wholeBrainSpeedMeasured": False, "precisionChanged": False}
            if plan_variants is not None:
                status["cpuWorkerWarmups"], status["cpuWorkerSetupNanoseconds"] = worker_warmups, worker_setup_ns
                status["cpuWorkerVariantsVisited"] = state["cpuVariantIndex"]
                status["cpuWorkerVariantsTotal"] = len(baseline_variants)
            status["cachedRouteUnavailable"] = cached_unavailable
            state["status"], self.last = status, status
            return result


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
