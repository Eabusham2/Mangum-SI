"""Pure routing/ownership fixtures: no model, device or SDK construction."""
import itertools
from math import comb
import unittest
import weakref

from engine.omni_core.measured_cooperative_search import CandidateUnavailable, LiveCpuUnavailable, MeasuredCooperativeSearch, _composition


class Lease:
    def __init__(self):
        self.released = False
    def release(self):
        self.released = True


class SearchTests(unittest.TestCase):
    def setup_search(self):
        self.clock, self.leases = 0, []
        def reserve(*_):
            lease = Lease()
            self.leases.append(lease)
            return lease
        search = MeasuredCooperativeSearch(reserve_ram=reserve, clock_ns=lambda: self.clock)
        self.addCleanup(search.close)
        return search

    def sliced_fixture(self, *, two_plans=True, budget=50):
        search = self.setup_search()
        baseline = (("cpu", 0, 8),)
        plans = ((("cpu", 0, 4), ("cpu", 4, 8)), tuple(("cpu", start, start + 2) for start in range(0, 8, 2)))
        calls, refs, token, faults = [], [], [0], {}
        times = {1: 25, 2: 12, 4: 8}
        class Output:
            def __init__(self, value): self.value = value
        def op(label):
            def run(plan, axis, stop):
                stop()
                kind = (label, len(plan))
                calls.append(kind)
                if kind in faults: raise faults[kind]
                self.clock += times[len(plan)]
                value = Output(token[0])
                refs.append(weakref.ref(value))
                return value
            return run
        def match(a, b): return a.value == b.value
        args = dict(key="basic", binding="exact-sources", axis="samples", extent=8,
            variants=tuple((plan, "samples") for plan in plans[:2 if two_plans else 1]),
            run_live=op("live"), run_trial=op("trial"), matches=match, matches_live=match,
            begin_qualification=lambda: calls.append(("grant", 0)), cancelled=lambda: False,
            validate=lambda: True, extra_budget_ns=budget)
        def execute():
            token[0] += 1
            calls.clear()
            result = search.execute_cpu_sliced(**args)
            self.assertEqual(result.value, token[0])
            del result
            self.assertTrue(all(ref() is None for ref in refs), "timing state must never retain a tensor or result")
            return list(calls)
        return search, args, execute, calls, faults, times

    def test_sliced_cpu_keeps_first_serial_and_earns_each_candidate_on_current_inputs(self):
        search, _, execute, _, _, _ = self.sliced_fixture()
        self.assertEqual(execute(), [("live", 1)])
        self.assertEqual(search.status()["selectionScope"], "cpu-sliced-incumbent-first-call")
        for lanes in (2, 4):
            self.assertEqual(execute(), [("live", 1), ("grant", 0), ("trial", lanes)])
            for _ in range(3):
                self.assertEqual(execute(), [("live", 1), ("grant", 0), ("trial", lanes), ("trial", 1)])
        status = search.status()
        self.assertTrue(status["complete"])
        self.assertEqual((status["cpuWorkerBrackets"], status["testedPlans"]), (6, 2))
        self.assertEqual(len(status["currentCpuPartitions"]), 1)
        self.assertEqual(len(status["partitions"]), 4)
        self.assertEqual(execute(), [("live", 4)])

    def test_sliced_cpu_deadline_discards_incomplete_bracket_and_binding_retires_it(self):
        search, args, execute, _, _, times = self.sliced_fixture(two_plans=False, budget=10)
        self.assertEqual(execute(), [("live", 1)])
        self.assertIn(("trial", 2), execute())  # Untimed warmup may finish past the deadline.
        self.assertEqual(execute(), [("live", 1), ("grant", 0), ("trial", 2)])
        self.assertEqual(search.status()["cpuWorkerBrackets"], 0)
        for _ in range(4): self.assertEqual(execute(), [("live", 1)])
        self.assertEqual(execute(), [("live", 1), ("grant", 0), ("trial", 2)])
        self.assertEqual(search.status()["rejectedPlans"], 1)
        self.assertTrue(search.status()["complete"])
        old = self.leases[0]
        args["binding"] = "learned state changed"
        times[2] = 6
        self.assertEqual(execute(), [("live", 1)])
        self.assertTrue(old.released)
        self.assertEqual(search.status()["testedPlans"], 0)

    def test_sliced_cpu_late_stop_does_not_earn_bracket_or_replay_live_output(self):
        search, args, execute, calls, _, _ = self.sliced_fixture(two_plans=False)
        execute(); execute()
        stop = InterruptedError("exact Stop at the comparison boundary")
        original = args["matches"]
        stop_now = [False]
        def cancelled():
            if stop_now[0]: raise stop
            return False
        def stop_after_match(a, b):
            stop_now[0] = True
            return original(a, b)
        args.update(matches=stop_after_match, cancelled=cancelled)
        with self.assertRaises(InterruptedError) as caught:
            execute()
        self.assertIs(caught.exception, stop)
        self.assertEqual(calls, [("live", 1), ("grant", 0), ("trial", 2), ("trial", 1)])
        self.assertEqual(search.states["basic"]["cpuSlice"]["rows"], ())
        stop.__traceback__ = None
        args.update(matches=original, cancelled=lambda: False)
        execute()
        self.assertEqual(search.status()["cpuWorkerBrackets"], 1)

    def test_sliced_cpu_live_fallback_requires_exact_no_write_failure(self):
        search, _, execute, calls, faults, _ = self.sliced_fixture(two_plans=False)
        for _ in range(5): execute()
        self.assertEqual(execute(), [("live", 2)])
        faults[("live", 2)] = CandidateUnavailable("possibly after writing the output")
        with self.assertRaises(CandidateUnavailable): execute()
        self.assertEqual(calls, [("live", 2)])
        faults[("live", 2)].__traceback__ = None
        faults[("live", 2)] = LiveCpuUnavailable("native proof that nothing was written")
        self.assertEqual(execute(), [("live", 2), ("live", 1)])
        self.assertEqual(search.status()["selectionScope"], "cpu-sliced-live-fallback")

    def test_sliced_cpu_reuse_only_reads_a_current_unexpired_winner(self):
        search, args, execute, calls, faults, _ = self.sliced_fixture(two_plans=False)
        args["joint_binding"] = "owner"

        def reuse(**overrides):
            calls.clear()
            return search.execute_cpu_sliced(**{**args, **overrides, "reuse_only": True})

        self.assertIsNone(reuse())
        self.assertEqual((calls, self.leases, search.states), ([], [], {}))
        execute()
        self.assertIsNone(reuse())
        self.assertEqual(calls, [])
        for _ in range(4): execute()
        # A different exact key was recorded more recently for this phase.
        args["key"] = "other-shape"
        for _ in range(5): execute()
        args["key"] = "basic"
        state = search.states["basic"]
        before = dict(state, cpuSlice=dict(state["cpuSlice"]))
        last, joint = search.status(), dict(search._cpu_joint_keys)
        self.assertEqual(reuse().value, 10)
        self.assertEqual(calls, [("live", 2)])
        self.assertIsNone(reuse(binding="different-source"))
        self.assertEqual(calls, [])
        faults[("live", 2)] = LiveCpuUnavailable("proved no write")
        self.assertIsNone(reuse())
        self.assertEqual(calls, [("live", 2)])
        self.assertEqual((state, search.status(), search._cpu_joint_keys), (before, last, joint))
        self.assertEqual(len(self.leases), 2)
        self.assertFalse(any(lease.released for lease in self.leases))
        state["uses"] = state["cadence"]
        self.assertIsNone(reuse())
        self.assertEqual(calls, [])
        self.assertEqual(state["uses"], state["cadence"])

    def test_sliced_cpu_refuses_a_gain_inside_control_noise(self):
        search, _, execute, _, _, times = self.sliced_fixture(two_plans=False)
        execute(); execute()
        for serial in (25, 30, 35):
            times[1], times[2] = serial, 16
            execute()
        self.assertTrue(search.status()["complete"])
        self.assertEqual(search.status()["rejectedPlans"], 1)
        self.assertEqual(execute(), [("live", 1)])

    def test_cpu_joint_cost_rejects_a_marginal_pair_and_separates_owner_epochs(self):
        search, args, execute, calls, _, times = self.sliced_fixture(two_plans=False, budget=400)
        plan = args["variants"][0][0]
        def phase(axis, epoch):
            args.update(key=axis, axis=axis, variants=((plan, axis),), joint_binding=epoch)
        times.update({1: 100, 2: 96})
        phase("samples", 1)
        for _ in range(5): execute()
        self.assertEqual(execute(), [("live", 2)])  # The existing single-phase tuning is not discarded.
        self.assertNotIn("cpuJointCost", search.status())
        times[2] = 110
        phase("rows", 1)
        for _ in range(5): execute()
        self.assertEqual(search.status()["cpuJointCost"], {"prefillNanoseconds": (100, 96),
            "decodeNanoseconds": (100, 100), "adopted": False})
        times[2] = 96
        phase("samples", 1)
        calls.clear()
        self.assertIsNone(search.execute_cpu_sliced(**args, reuse_only=True))
        self.assertEqual(calls, [])
        self.assertEqual(execute(), [("live", 1)])
        phase("samples", 2)
        self.assertEqual(execute(), [("live", 1)])
        self.assertNotIn("cpuJointCost", search.status())

    def test_sliced_cpu_warm_regression_reverts_only_subsequent_calls(self):
        search, _, execute, _, _, times = self.sliced_fixture(two_plans=False)
        for _ in range(5): execute()
        self.assertEqual(execute(), [("live", 2)])
        times[2] = 30
        self.assertEqual(execute(), [("live", 2)])
        self.assertEqual(execute(), [("live", 2)])
        self.assertEqual(len(search.status()["currentCpuPartitions"]), 2)
        self.assertEqual(len(search.status()["partitions"]), 1)
        self.assertEqual(execute(), [("live", 1)])

    def test_binary_composition_unranking_covers_every_positive_allocation(self):
        for extent in range(2, 13):
            for count in range(2, min(6, extent) + 1):
                actual = {_composition(extent, count, rank) for rank in range(comb(extent - 1, count - 1))}
                expected = {tuple(b - a for a, b in zip((0, *cuts), (*cuts, extent)))
                            for cuts in itertools.combinations(range(1, extent), count - 1)}
                self.assertEqual(actual, expected)

    def test_every_subset_and_integer_ratio_is_eventually_considered(self):
        search = self.setup_search()
        seen = set()
        def run(plan, axis, stop):
            stop()
            seen.add(tuple((name, end - start) for name, start, end in plan))
            self.clock += 100 if len(plan) == 1 else 200
            return 42
        arguments = dict(key="law", binding="owner", names=("cpu", "tpu:0", "npu:0"), incumbent="cpu",
                         extents={"rows": 5}, run=run, matches=lambda a, b: a == b)
        for _ in range(500):
            self.assertEqual(search.execute(**arguments), 42)
            if search.status()["complete"]:
                break
        else:
            self.fail("finite partition space did not finish")
        for size in (1, 2, 3):
            for group in itertools.combinations(arguments["names"], size):
                for rank in range(comb(4, size - 1)):
                    counts = (5,) if size == 1 else _composition(5, size, rank)
                    self.assertIn(tuple(zip(group, counts)), seen)

    def test_nonlinear_optimal_ratio_is_not_limited_to_equal_or_singleton_rate(self):
        search = self.setup_search()
        desired = (("cpu", 0, 3), ("lpu:0", 3, 10))
        def run(plan, axis, stop):
            stop()
            self.clock += 10 if plan == desired else 1000
            return "same exact result"
        arguments = dict(key="shape", binding="grant", names=("cpu", "lpu:0"), incumbent="cpu",
                         extents={"samples": 10}, run=run, matches=lambda a, b: a == b)
        for _ in range(40):
            search.execute(**arguments)
            if search.status()["partitions"] == desired:
                break
        self.assertEqual(search.status()["partitions"], desired)

    def test_gpu_incumbent_competes_with_cpu_and_each_other_device(self):
        for winner in ("cpu", "mps", "xpu:0"):
            with self.subTest(winner=winner):
                search = self.setup_search()
                def run(plan, axis, stop):
                    stop()
                    self.clock += 10 if len(plan) == 1 and plan[0][0] == winner else 1000
                    return 3
                search.execute(key=winner, binding="current home", names=("cpu", "mps", "xpu:0"),
                               incumbent="mps", extents={"samples": 6}, run=run, matches=lambda a, b: a == b)
                self.assertEqual(search.status()["selectedDevices"], [winner])

    def test_cancelled_or_failed_singleton_is_retried_before_advancing(self):
        for error in (InterruptedError, RuntimeError):
            search = self.setup_search()
            fail, calls = [True], []
            def run(plan, axis, stop):
                calls.append(plan)
                if plan[0][0] == "tpu:0" and fail[0]:
                    raise error("fixture interrupted trial")
                stop()
                self.clock += 100
                return 7
            args = dict(key=error.__name__, binding="owner", names=("cpu", "tpu:0", "npu:0"),
                        incumbent="cpu", extents={"rows": 4}, run=run, matches=lambda a, b: a == b)
            with self.assertRaises(error):
                search.execute(**args)
            fail[0] = False
            self.assertEqual(search.execute(**args), 7)
            self.assertGreaterEqual(sum(plan == (("tpu:0", 0, 4),) for plan in calls), 4)
            self.assertIn("tpu:0", search.states[error.__name__]["rates"])

    def test_wrong_numerical_law_is_rejected_without_replacing_original(self):
        search = self.setup_search()
        def run(plan, axis, stop):
            self.clock += 1
            return 8 if all(name == "cpu" for name, _, _ in plan) else 9
        value = search.execute(key="F64", binding="owner", names=("cpu", "mps"), incumbent="cpu",
                               extents={"rows": 3}, run=run, matches=lambda a, b: a == b)
        self.assertEqual(value, 8)
        self.assertEqual(search.status()["selectedDevices"], ["cpu"])
        self.assertGreater(search.status()["rejectedPlans"], 0)

    def test_unstable_incumbent_never_runs_or_retains_an_alternate(self):
        search = self.setup_search()
        calls = []
        original = object()
        def run(plan, axis, stop):
            stop(); calls.append(plan)
            self.clock += 100
            return original if len(calls) == 1 else object()
        output = search.execute(key="unstable", binding="owner", names=("cpu", "npu:0"), incumbent="cpu",
            extents={"rows": 3}, run=run, matches=lambda a, b: a is b)
        self.assertIs(output, original)
        self.assertEqual(calls, [(("cpu", 0, 3),)] * 2)
        self.assertFalse(search.states)
        self.assertTrue(all(lease.released for lease in self.leases))
        self.assertEqual(search.status()["selectionScope"], "incumbent-control-mismatch")

    def test_fresh_winner_delivery_is_checked_before_committing_a_plan(self):
        for fault in ("bytes", "capacity", "source", "stop"):
            with self.subTest(fault=fault):
                search = self.setup_search()
                source, cancelled, completed = [True], [False], []
                stop_check = lambda: cancelled[0]
                def run(plan, axis, stop):
                    stop()
                    alternate = all(name == "npu:0" for name, _, _ in plan)
                    self.clock += 10 if alternate else 1000
                    if alternate and stop is stop_check:
                        completed.append(plan)
                        if fault == "bytes": return 92
                        if fault == "capacity": raise CandidateUnavailable("final placement refused")
                        if fault == "source": source[0] = False
                        if fault == "stop": cancelled[0] = True
                    return 42
                args = dict(key="delivery", binding="owner", names=("cpu", "npu:0"), incumbent="cpu",
                    extents={"rows": 3}, run=run, matches=lambda a, b: a == b,
                    validate=lambda: source[0], cancelled=stop_check)
                if fault == "stop":
                    with self.assertRaises(InterruptedError): search.execute(**args)
                elif fault == "source":
                    with self.assertRaisesRegex(RuntimeError, "source binding changed"): search.execute(**args)
                else:
                    self.assertEqual(search.execute(**args), 42)
                    self.assertFalse(search.states)
                    self.assertEqual(search.status()["selectedDevices"], ["cpu"])
                self.assertEqual(completed, [(("npu:0", 0, 3),)])
                self.assertTrue(not search.states or search.states["delivery"]["committed"] is None)

    def test_cached_route_executes_fresh_values_and_keeps_no_answers(self):
        search = self.setup_search()
        value, calls = [1], []
        def run(plan, axis, stop):
            calls.append(plan)
            self.clock += 100
            return {"current": value[0]}
        args = dict(key="law", binding="owner", names=("cpu", "npu:0"), incumbent="cpu",
                    extents={"rows": 2}, run=run, matches=lambda a, b: a == b)
        search.execute(**args)
        value[0] = 99
        calls.clear()
        self.assertEqual(search.execute(**args), {"current": 99})
        self.assertEqual(len(calls), 1)
        self.assertFalse(search.status()["answersCached"])

    def test_stop_from_final_validation_precedes_a_stale_warm_result(self):
        search = self.setup_search()
        calls, checked = [], []
        stop = InterruptedError("Stop during final validator")

        def run(plan, axis, stop_check):
            calls.append(plan)
            self.clock += 100
            return 3

        args = dict(key="final-check", binding="owner", names=("cpu",), incumbent="cpu",
                    extents={"rows": 2}, run=run, matches=lambda a, b: a == b)
        self.assertEqual(search.execute(**args), 3)
        calls.clear()
        state = search.states["final-check"]
        previous_uses = state["uses"]

        class Invalid:
            def __bool__(self):
                checked.append(True)
                return False

        def cancelled():
            if checked:
                raise stop
            return False

        with self.assertRaises(InterruptedError) as caught:
            search.execute(**args, validate=lambda: Invalid() if calls else True, cancelled=cancelled)
        self.assertIs(caught.exception, stop)
        self.assertEqual(checked, [True])
        self.assertEqual(len(calls), 1)
        self.assertEqual(state["uses"], previous_uses)

    def test_metadata_capacity_pause_does_not_block_original_work(self):
        class Pressure(RuntimeError):
            status = {"memoryPressure": True}
        search = MeasuredCooperativeSearch(reserve_ram=lambda *_: (_ for _ in ()).throw(Pressure()))
        self.addCleanup(search.close)
        calls = []
        result = search.execute(key="shape", binding="owner", names=("cpu", "npu:0"), incumbent="cpu",
            extents={"rows": 3}, run=lambda *args: calls.append(args) or 123, matches=lambda a, b: a == b)
        self.assertEqual(result, 123)
        self.assertEqual(len(calls), 1)
        self.assertFalse(search.states)

    def test_binding_change_releases_old_metadata_and_source_change_is_hard(self):
        search = self.setup_search()
        def run(plan, axis, stop):
            self.clock += 100
            return 3
        args = dict(key="shape", binding="old", names=("cpu",), incumbent="cpu", extents={"rows": 2},
                    run=run, matches=lambda a, b: a == b)
        search.execute(**args)
        old = list(self.leases)
        search.execute(**{**args, "binding": "new"})
        self.assertTrue(all(lease.released for lease in old))
        with self.assertRaisesRegex(RuntimeError, "source binding changed"):
            search.execute(**args, validate=lambda: False)

    def test_deferred_retune_rechecks_the_source_after_retiring_old_timing(self):
        search = self.setup_search()
        current, calls = [True], []
        first, revision = object(), object()
        def run(plan, axis, stop):
            stop(); calls.append(plan)
            self.clock += 100
            return 17
        args = dict(key="sign timing", names=("cpu",), incumbent="cpu", extents={"rows": 8},
            run=run, matches=lambda a, b: a == b, validate=lambda: current[0])
        self.assertEqual(search.execute(**args, binding=first), 17)
        previous = search.states["sign timing"]
        original_release = previous["leases"][0].release
        def release():
            original_release()
            current[0] = False
        previous["leases"][0].release = release
        calls.clear()
        with self.assertRaisesRegex(RuntimeError, "source binding changed"):
            search.execute(**args, binding=revision, defer_retune_from=first)
        self.assertEqual(calls, [])
        self.assertIsNone(search.states["sign timing"]["committed"])

    def test_completed_search_reconsiders_previously_slower_devices(self):
        search = self.setup_search()
        changed = [False]
        def run(plan, axis, stop):
            self.clock += 1 if changed[0] and plan[0][0] == "tpu:0" and len(plan) == 1 else 100
            return 3
        args = dict(key="shape", binding="same hardware", names=("cpu", "npu:0", "tpu:0"), incumbent="cpu",
                    extents={"rows": 2}, run=run, matches=lambda a, b: a == b)
        for _ in range(100):
            search.execute(**args, recalibrate=True)
            if search.status()["complete"]:
                break
        self.assertTrue(search.status()["complete"])
        self.assertEqual(search.status()["selectedDevices"], ["cpu"])
        changed[0] = True
        search.execute(**args, recalibrate=True)
        self.assertEqual(search.status()["selectedDevices"], ["tpu:0"])

    def test_cached_auto_capacity_loss_reconsiders_original_but_stale_authority_stays_hard(self):
        search = self.setup_search()
        available = [True]
        def run(plan, axis, stop):
            if any(name == "npu:0" for name, _, _ in plan) and not available[0]:
                raise CandidateUnavailable("confirmed retired temporary capacity denial")
            self.clock += 10 if len(plan) == 1 and plan[0][0] == "npu:0" else 1000
            return 9
        args = dict(key="same owner", binding="same actual grant", names=("cpu", "npu:0"), incumbent="cpu",
                    extents={"rows": 4}, run=run, matches=lambda a, b: a == b)
        search.execute(**args)
        self.assertEqual(search.status()["selectedDevices"], ["npu:0"])
        available[0] = False
        self.assertEqual(search.execute(**args), 9)
        self.assertEqual(search.status()["selectedDevices"], ["cpu"])
        self.assertTrue(search.status()["cachedRouteUnavailable"])
        def stale(*_args): raise RuntimeError("current Main grant changed")
        with self.assertRaisesRegex(RuntimeError, "Main grant changed"):
            search.execute(**{**args, "run": stale})

    def test_per_call_cpu_row_variants_use_same_selector_and_exact_baseline_brackets(self):
        search = self.setup_search()
        calls = []
        def run(plan, axis, stop):
            stop(); calls.append((len(plan), axis))
            self.clock += {1: 1000, 2: 400, 4: 200}[len(plan)]
            return 37
        variants = ((("cpu", 0, 4), ("cpu", 4, 8)),
                    (("cpu", 0, 2), ("cpu", 2, 4), ("cpu", 4, 6), ("cpu", 6, 8)))
        args = dict(key="owned CPU count", binding=("same actual CPU", (1, 2, 4)), names=("cpu",), incumbent="cpu",
            extents={"rows": 8}, run=run, matches=lambda value, reference: value == reference,
            plan_variants=lambda _plan, _axis: tuple((plan, "rows") for plan in variants))
        self.assertEqual(search.execute(**args), 37)
        self.assertEqual(calls, [(1, "rows")] * 3 + [(2, "rows")]
            + [(1, "rows"), (2, "rows"), (1, "rows")] * 3 + [(4, "rows")]
            + [(1, "rows"), (4, "rows"), (1, "rows")] * 3 + [(4, "rows")])
        self.assertEqual(search.status()["partitions"], variants[1])
        self.assertEqual(search.status()["eligibleDevices"], ["cpu"])
        self.assertEqual(search.status()["cpuWorkerWarmups"], 2)
        calls.clear()
        self.assertEqual(search.execute(**args), 37)
        self.assertEqual(calls, [(4, "rows")])
        self.assertFalse(search.status()["answersCached"])

    def test_cpu_thread_noise_or_nonidentical_output_keeps_the_original_plan(self):
        for defect in ("bits", "drift"):
            search = self.setup_search()
            controls = [0]
            def run(plan, axis, stop):
                stop()
                if len(plan) == 1:
                    controls[0] += 1
                    self.clock += 1000 if controls[0] % 2 else 1200
                    return 7
                self.clock += 800
                return 8 if defect == "bits" else 7
            self.assertEqual(search.execute(key=defect, binding="exact current input", names=("cpu",), incumbent="cpu",
                extents={"rows": 4}, run=run, matches=lambda value, reference: value == reference,
                plan_variants=lambda _plan, _axis: (((("cpu", 0, 2), ("cpu", 2, 4)), "rows"),)), 7)
            self.assertEqual(search.status()["selectedDevices"], ["cpu"])
            self.assertGreater(search.status()["rejectedPlans"], 0)

    def test_finished_cpu_variants_do_not_requalify_every_four_calls_after_long_controls(self):
        search = self.setup_search()
        calls = []
        def run(plan, axis, stop):
            stop(); calls.append(len(plan))
            self.clock += 10_000_000 if len(plan) == 1 else 3_000_000
            return 9
        args = dict(key="long current operation", binding="current CPU row law", names=("cpu",), incumbent="cpu",
            extents={"rows": 4}, run=run, matches=lambda value, reference: value == reference,
            plan_variants=lambda _plan, _axis: (((("cpu", 0, 2), ("cpu", 2, 4)), "rows"),))
        self.assertEqual(search.execute(**args), 9)
        self.assertTrue(search.status()["complete"])
        self.assertGreaterEqual(search.status()["recalibrationCalls"], 256)
        calls.clear()
        for _ in range(12): self.assertEqual(search.execute(**args), 9)
        self.assertEqual(calls, [2] * 12)

    def test_repeated_cpu_worker_slowdown_reverts_future_calls_without_replaying_current_output(self):
        search = self.setup_search()
        calls, slower, payload = [], [False], [37]
        def run(plan, axis, stop):
            stop(); calls.append(len(plan))
            self.clock += (2000 if slower[0] else 400) if len(plan) > 1 else 1000
            return payload[0]
        args = dict(key="runtime CPU contention", binding="same current geometry", names=("cpu",), incumbent="cpu",
            extents={"rows": 4}, run=run, matches=lambda value, reference: value == reference,
            plan_variants=lambda _plan, _axis: (((("cpu", 0, 2), ("cpu", 2, 4)), "rows"),))
        self.assertEqual(search.execute(**args), 37)
        calls.clear(); slower[0], payload[0] = True, 99
        self.assertEqual(search.execute(**args), 99)
        self.assertEqual(search.execute(**args), 99)
        self.assertEqual(calls, [2, 2])
        self.assertTrue(search.status()["runtimeRegressionFallback"])
        self.assertEqual(search.status()["selectedDevices"], ["cpu"])
        calls.clear()
        self.assertEqual(search.execute(**args), 99)
        self.assertEqual(calls, [1])

    def test_cpu_prefill_never_chooses_workers_on_warm_speed_without_first_use_win(self):
        for first_use_cost, expected_workers in ((2500, 1), (400, 2)):
            with self.subTest(first_use_cost=first_use_cost):
                search = self.setup_search()
                worker_calls = []
                plan = (("cpu", 0, 4), ("cpu", 4, 8))

                def run(candidate, _axis, stop):
                    stop()
                    if candidate == plan:
                        self.clock += 100 if worker_calls else first_use_cost
                        worker_calls.append(candidate)
                    else:
                        self.clock += 1000
                    return 37

                value = search.execute(key="cpu first-use cost", binding="fixed", names=("cpu",), incumbent="cpu",
                    extents={"samples": 8}, run=run, matches=lambda result, ref: result == ref,
                    plan_variants=lambda _plan, _axis: ((plan, "samples"),))
                self.assertEqual(value, 37)
                self.assertEqual(len(search.status()["partitions"]), expected_workers)
                if expected_workers == 1:
                    self.assertEqual(len(worker_calls), 1)  # Losing cold route needs no further probes.

    def test_checked_worker_warmup_output_does_not_survive_into_measured_controls(self):
        search = self.setup_search()
        warm, workers, checked_outputs = [None], [0], []
        class Output:
            value = 37
        def run(plan, axis, stop):
            stop()
            if len(plan) == 1:
                if warm[0] is not None: self.assertIsNone(warm[0]())
                self.assertTrue(all(reference() is None for reference in checked_outputs))
                self.clock += 1000
            else:
                workers[0] += 1
                self.clock += 200
            output = Output()
            if len(plan) > 1: checked_outputs.append(weakref.ref(output))
            if len(plan) > 1 and workers[0] == 1: warm[0] = weakref.ref(output)
            return output
        result = search.execute(key="temporary warm output", binding="owned CPU law", names=("cpu",), incumbent="cpu",
            extents={"rows": 4}, run=run, matches=lambda value, reference: value.value == reference.value,
            plan_variants=lambda _plan, _axis: (((("cpu", 0, 2), ("cpu", 2, 4)), "rows"),))
        self.assertEqual(result.value, 37)
        self.assertIsNone(warm[0]())

    def test_expensive_cpu_variants_resume_after_slice_without_restarting_completed_controls(self):
        search = self.setup_search()
        probes, measured, payload = [], [], [37]
        def run(plan, axis, stop):
            stop()
            if stop.__name__ == "warm_stop": probes.append(len(plan))
            if stop.__name__ == "stop": measured.append(len(plan))
            self.clock += {1: 10_000_000, 2: 3_000_000, 4: 1_000_000}[len(plan)]
            return payload[0]
        plans = (((("cpu", 0, 4), ("cpu", 4, 8)), "rows"),
            ((("cpu", 0, 2), ("cpu", 2, 4), ("cpu", 4, 6), ("cpu", 6, 8)), "rows"))
        args = dict(key="bounded two CPU families", binding="current native/budget", names=("cpu",), incumbent="cpu",
            extents={"rows": 8}, run=run, matches=lambda value, reference: value == reference,
            plan_variants=lambda _plan, _axis: plans)
        self.assertEqual(search.execute(**args), 37)
        self.assertEqual(probes, [2]); self.assertEqual(measured, [2] * 3)
        self.assertEqual(search.status()["cpuWorkerVariantsVisited"], 1)
        self.assertFalse(search.status()["complete"])
        payload[0] = 99
        self.assertEqual(search.execute(**args, recalibrate=True), 99)
        self.assertEqual(probes, [2, 4]); self.assertEqual(measured, [2] * 3 + [4] * 3)
        self.assertTrue(search.status()["complete"])
        self.assertEqual(search.status()["cpuWorkerVariantsVisited"], 2)
        self.assertGreaterEqual(search.status()["recalibrationCalls"], 256)
        for _ in range(12): self.assertEqual(search.execute(**args), 99)
        self.assertEqual(probes, [2, 4])
        old_leases = list(self.leases)
        self.assertEqual(search.execute(**{**args, "binding": "changed current budget"}), 99)
        self.assertEqual(probes, [2, 4, 2])
        self.assertTrue(all(lease.released for lease in old_leases))

    def test_mixed_cpu_variant_cursor_does_not_repeat_its_completed_base_plan(self):
        search = self.setup_search()
        probes, base_calls = [], []
        base = (("cpu", 0, 4), ("npu:0", 4, 8))
        def run(plan, axis, stop):
            stop()
            count = sum(name == "cpu" for name, _first, _end in plan)
            if stop.__name__ == "warm_stop": probes.append(count)
            if plan == base: base_calls.append(True)
            self.clock += 1000 if plan[0][0] == "npu:0" else 1_000_000 if count > 1 else 10_000_000
            return 37
        def variants(plan, axis):
            if plan != base: return ()
            return (((("cpu", 0, 2), ("cpu", 2, 4), ("npu:0", 4, 8)), axis),
                ((("cpu", 0, 1), ("cpu", 1, 2), ("cpu", 2, 3), ("cpu", 3, 4), ("npu:0", 4, 8)), axis))
        args = dict(key="mixed bounded families", binding="same actual devices", names=("cpu", "npu:0"), incumbent="cpu",
            extents={"rows": 8}, run=run, matches=lambda value, reference: value == reference, plan_variants=variants)
        self.assertEqual(search.execute(**args), 37)
        self.assertEqual(probes, [2]); self.assertEqual(len(base_calls), 3)
        self.assertEqual(search.execute(**args, recalibrate=True), 37)
        self.assertEqual(probes, [2, 4]); self.assertEqual(len(base_calls), 3)
if __name__ == "__main__":
    unittest.main()
